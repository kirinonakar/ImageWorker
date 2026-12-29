// Fixed-size Swin-L BiRefNet / RMBG 2.0, batch one, NHWC activations.
#include "check.cuh"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <nlohmann/json.hpp>
#include <memory>
#include <cstdio>
#include <array>
#include <map>

std::vector<uint8_t> read_background_pth(const uint8_t *, size_t);
namespace background {
using namespace std;
using F = float *;
struct Tensor {
    shared_ptr<float> storage;
    F p = nullptr;
    int s = 0, c = 0;
    int size() const { return s * s * c; }
    Tensor() = default;
    Tensor(int side, int channels) : s(side), c(channels) {
        GPU(cudaMallocAsync(&p, size_t(size()) * 4, 0));
        storage = shared_ptr<float>(p, [](F ptr) { cudaFreeAsync(ptr, 0); });
    }
};
void blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw runtime_error(cublasGetStatusString(status));
}
__device__ float reduce(float v) {
    for (int i = 16; i; i /= 2)
        v += __shfl_xor_sync(0xffffffff, v, i);
    return v;
}
__global__ void layer_norm(F x, F y, F gain, F bias, int n, int c) {
    int r = blockIdx.x * 8 + threadIdx.x / 32, t = threadIdx.x % 32;
    if (r >= n)
        return;
    x += r * c;
    y += r * c;
    float m = 0, v = 0;
    for (int j = t; j < c; j += 32)
        m += x[j];
    m = reduce(m) / c;
    for (int j = t; j < c; j += 32)
        v += (x[j] - m) * (x[j] - m);
    v = rsqrtf(reduce(v) / c + 1e-5f);
    for (int j = t; j < c; j += 32)
        y[j] = (x[j] - m) * v * gain[j] + bias[j];
}
__global__ void batch_norm(F x, F gain, F bias, F mean, F var, int n, int c, bool relu) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    int j = i % c;
    float v = (x[i] - mean[j]) * rsqrtf(var[j] + 1e-5f) * gain[j] + bias[j];
    x[i] = relu ? fmaxf(v, 0) : v;
}
__global__ void add(F x, F bias, int n, int c, bool gelu = false) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        float v = x[i] + bias[i % c];
        x[i] = gelu ? 0.5f * v * (1 + erff(v * .7071067812f)) : v;
    }
}
__global__ void gate(F x, F a, int n, int c) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        x[i] /= 1 + expf(-a[i / c]);
}
__global__ void pool(F x, F y, int n) {
    int j = blockIdx.x * 8 + threadIdx.x / 32, t = threadIdx.x % 32;
    float v = 0;
    for (int i = t; i < n; i += 32)
        v += x[i * 64 + j];
    v = reduce(v);
    if (!t)
        y[j] = v / n;
}
// Column-major tile order is shared by the decoder's input patches and Swin patch merging.
__global__ void patches(F x, F y, int s, int c, int f, bool merge) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= s * s * c * f * f)
        return;
    int tile = i / c % (f * f), p = i / c / (f * f);
    int r = merge ? (p / s * f + tile % f) : (tile % f * s + p / s);
    int col = merge ? (p % s * f + tile / f) : (tile / f * s + p % s);
    y[i] = x[(r * s * f + col) * c + i % c];
}
__global__ void rgb(F x, F y) {
    int i = blockIdx.x * 256 + threadIdx.x;
    y[i] = x[i % 3 * 1024 * 1024 + i / 3];
}
__device__ float sample(F x, int s, int c, int j, int r, int u) {
    return unsigned(r) < unsigned(s) && unsigned(u) < unsigned(s) ? x[(r * s + u) * c + j] : 0;
}
__device__ float bilinear(F x, int s, int c, int j, float r, float u) {
    if (!(r > -1 && r < s && u > -1 && u < s))
        return 0;
    int a = __float2int_rd(r), b = __float2int_rd(u);
    r -= a;
    u -= b;
    return (1 - r) * ((1 - u) * sample(x, s, c, j, a, b) + u * sample(x, s, c, j, a, b + 1)) +
           r * ((1 - u) * sample(x, s, c, j, a + 1, b) + u * sample(x, s, c, j, a + 1, b + 1));
}
__global__ void combine(F x, F y, int s, int c, int side, int stride, int offset) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= side * side * c)
        return;
    int p = i / c;
    float scale = side > 1 ? float(s - 1) / (side - 1) : 0;
    y[p * stride + offset + i % c] =
        s == side ? x[i] : bilinear(x, s, c, i % c, (p / side) * scale, (p % side) * scale);
}
Tensor join(int side, initializer_list<Tensor> parts) {
    int c = 0;
    for (auto &x : parts)
        c += x.c;
    Tensor y(side, c);
    int offset = 0;
    for (auto &x : parts) {
        combine K(side * side * x.c)(x.p, y.p, x.s, x.c, side, c, offset);
        offset += x.c;
    }
    return y;
}
// Q,K,V are laid out as [3, window, head, token, 32].
__global__ void pack(F x, F y, int s, int c, int nw, int shift, bool reverse) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int n = nw * nw * 144;
    if (i >= n * c)
        return;
    int p = i / c, w = p / 144, j = p % 144, d = i % c;
    int r = (w / nw * 12 + j / 12 + shift) % (nw * 12), u = (w % nw * 12 + j % 12 + shift) % (nw * 12);
    int pos = (w * c / 32 + d / 32) * 144 * 32 + j * 32 + d % 32;
    if (reverse) {
        if (r < s && u < s)
            y[(r * s + u) * c + d] = x[pos];
    } else {
        for (int a = 0; a < 3; a++)
            y[a * n * c + pos] = x[(p * 3 + a) * c + d];
    }
}
__global__ void partition(F x, F y, int s, int c, int nw, int shift) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= nw * nw * 144 * c)
        return;
    int p = i / c, w = p / 144, j = p % 144;
    int r = (w / nw * 12 + j / 12 + shift) % (nw * 12), u = (w % nw * 12 + j % 12 + shift) % (nw * 12);
    y[i] = r < s && u < s ? x[(r * s + u) * c + i % c] : 0;
}
__global__ void softmax(F scores, F bias, int heads, int nw, bool shift) {
    int row = blockIdx.x * 8 + threadIdx.x / 32, t = threadIdx.x % 32;
    int q = row % 144, h = row / 144 % heads, w = row / 144 / heads;
    F a = scores + row * 144;
    float v[5], mx = -CUDART_INF_F;
    for (int k = t; k < 144; k += 32) {
        int idx = (q / 12 - k / 12 + 11) * 23 + q % 12 - k % 12 + 11;
        bool masked = shift && ((w / nw == nw - 1 && (q / 72 != k / 72)) ||
                                (w % nw == nw - 1 && (q % 12 / 6 != k % 12 / 6)));
        float value = a[k] + bias[idx * heads + h] - (masked ? 100.f : 0.f);
        v[k / 32] = value;
        mx = fmaxf(mx, value);
    }
    for (int i = 16; i; i /= 2)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, i));
    float sum = 0;
    for (int k = t; k < 144; k += 32)
        sum += (v[k / 32] = expf(v[k / 32] - mx));
    sum = reduce(sum);
    for (int k = t; k < 144; k += 32)
        a[k] = v[k / 32] / sum;
}
// Transform OIHW to OHWI once at load time for contiguous channel reads.
__global__ void reorder(F src, F dst, int n, int c, int kk) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        dst[i] = src[(i / (c * kk) * c + i % c) * kk + i / c % kk];
}
__global__ void expand_half(__half *src, F dst, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        dst[i] = __half2float(src[i]);
}
__global__ void deform(F x, F col, F offset, F mask, int s, int k, int start, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    int p = start + i / (64 * k * k), j = i / 64 % (k * k), a = p * k * k + j;
    float r = p / s + j / k - k / 2 + offset[2 * a], u = p % s + j % k - k / 2 + offset[2 * a + 1];
    col[i] = bilinear(x, s, 64, i % 64, r, u) * 2.f / (1 + expf(-mask[a]));
}

struct Model {
    cublasHandle_t handle = nullptr;
    cudnnHandle_t dnn = nullptr;
    cudnnTensorDescriptor_t in = nullptr, out = nullptr;
    cudnnConvolutionDescriptor_t cd = nullptr;
    cudnnFilterDescriptor_t filter = nullptr;
    Tensor raw, scratch;
    size_t length = 0;
    nlohmann::json header;
    map<string, Tensor> cache;
    ~Model() {
        if (filter)
            cudnnDestroyFilterDescriptor(filter);
        if (cd)
            cudnnDestroyConvolutionDescriptor(cd);
        if (out)
            cudnnDestroyTensorDescriptor(out);
        if (in)
            cudnnDestroyTensorDescriptor(in);
        if (dnn)
            cudnnDestroy(dnn);
        if (handle)
            cublasDestroy(handle);
    }
    void init(const uint8_t *bytes, size_t size) {
        if (size < 8 || size > 1u << 30)
            throw runtime_error("Invalid background checkpoint size");
        vector<uint8_t> converted;
        if (bytes[0] == 'P' && bytes[1] == 'K') {
            converted = read_background_pth(bytes, size);
            bytes = converted.data();
            size = converted.size();
        }
        uint64_t len;
        memcpy(&len, bytes, 8);
        if (len > size - 8 || len > 4u << 20)
            throw runtime_error("Invalid background model header");
        header = nlohmann::json::parse(bytes + 8, bytes + 8 + len);
        length = size - 8 - len;
        if (!length || !header.contains("bb.patch_embed.proj.weight"))
            throw runtime_error("Expected Swin-L BiRefNet weights");
        raw = Tensor(1, int((length + 3) / 4));
        GPU(cudaMemcpy(raw.p, bytes + 8 + len, length, cudaMemcpyHostToDevice));
        scratch = Tensor(1, 16 << 20);
        blas(cublasCreate(&handle));
        blas(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));
        DNN(cudnnCreate(&dnn));
        DNN(cudnnCreateTensorDescriptor(&in));
        DNN(cudnnCreateTensorDescriptor(&out));
        DNN(cudnnCreateFilterDescriptor(&filter));
        DNN(cudnnCreateConvolutionDescriptor(&cd));
    }
    F weight(const string &name, vector<int> dims) {
        const auto &t = header.at(name);
        int count = 1;
        for (int d : dims)
            count *= d;
        bool fp16 = t.at("dtype") == "F16";
        size_t unit = fp16 ? 2 : 4;
        auto range = t.at("data_offsets").get<vector<size_t>>();
        if ((!fp16 && t.at("dtype") != "F32") || t.at("shape") != dims || range.size() != 2 ||
            range[1] > length || range[0] > range[1] || range[1] - range[0] != unit * count ||
            range[0] % unit)
            throw runtime_error("Invalid tensor: " + name);
        F data = reinterpret_cast<F>(reinterpret_cast<uint8_t *>(raw.p) + range[0]);
        bool transpose = dims.size() == 4 && dims[2] > 1;
        if (!fp16 && !transpose)
            return data;
        auto &w = cache[name];
        if (!w.p) {
            Tensor converted;
            if (fp16) {
                converted = Tensor(1, count);
                expand_half K(count)(reinterpret_cast<__half *>(data), converted.p, count);
                data = converted.p;
            }
            if (transpose) {
                w = Tensor(1, count);
                reorder K(count)(data, w.p, count, dims[1], dims[2] * dims[3]);
            } else
                w = converted;
        }
        return w.p;
    }
    Tensor norm(string name, Tensor x) {
        Tensor y(x.s, x.c);
        layer_norm K(x.s * x.s * 32)(x.p, y.p, weight(name + ".weight", {x.c}), weight(name + ".bias", {x.c}),
                                     x.s * x.s, x.c);
        return y;
    }
    Tensor bn(string name, Tensor x, bool relu = true) {
        batch_norm K(x.size())(x.p, weight(name + ".weight", {x.c}), weight(name + ".bias", {x.c}),
                               weight(name + ".running_mean", {x.c}), weight(name + ".running_var", {x.c}),
                               x.size(), x.c, relu);
        return x;
    }
    void project(F w, F x, F y, int n, int c, int channels) {
        float one = 1, zero = 0;
        blas(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, channels, n, c, &one, w, c, x, c, &zero, y,
                         channels));
    }
    Tensor linear(string name, Tensor x, int channels, bool bias = true, bool gelu = false) {
        Tensor y(x.s, channels);
        project(weight(name + ".weight", {channels, x.c}), x.p, y.p, x.s * x.s, x.c, channels);
        if (bias)
            add K(y.size())(y.p, weight(name + ".bias", {channels}), y.size(), channels, gelu);
        return y;
    }
    Tensor conv(string name, Tensor x, int channels, int k = 3, bool bias = true, int stride = 1) {
        Tensor y(x.s / stride, channels);
        F w = weight(name + ".weight", {channels, x.c, k, k});
        if (k == 1)
            project(w, x.p, y.p, x.s * x.s, x.c, channels);
        else {
            DNN(cudnnSetTensor4dDescriptor(in, CUDNN_TENSOR_NHWC, CUDNN_DATA_FLOAT, 1, x.c, x.s, x.s));
            DNN(cudnnSetTensor4dDescriptor(out, CUDNN_TENSOR_NHWC, CUDNN_DATA_FLOAT, 1, channels, y.s, y.s));
            DNN(cudnnSetFilter4dDescriptor(filter, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NHWC, channels, x.c, k, k));
            int pad = stride == 1 ? k / 2 : 0;
            DNN(cudnnSetConvolution2dDescriptor(cd, pad, pad, stride, stride, 1, 1, CUDNN_CROSS_CORRELATION,
                                                CUDNN_DATA_FLOAT));
            DNN(cudnnSetConvolutionMathType(cd, CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION));
            auto algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
            size_t bytes = 0;
            DNN(cudnnGetConvolutionForwardWorkspaceSize(dnn, in, filter, cd, out, algo, &bytes));
            if (bytes > size_t(scratch.size()) * 4)
                algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
            float one = 1, zero = 0;
            DNN(cudnnConvolutionForward(dnn, &one, in, x.p, filter, w, cd, algo, scratch.p,
                                        scratch.size() * 4, &zero, out, y.p));
        }
        if (bias)
            add K(y.size())(y.p, weight(name + ".bias", {channels}), y.size(), channels);
        return y;
    }
    Tensor attention(string name, Tensor x, int shift) {
        int s = x.s, c = x.c, nw = (s + 11) / 12, pad = nw * 12, n = pad * pad, heads = c / 32,
            b = nw * nw * heads;
        Tensor qkv(pad, 3 * c);
        {
            Tensor windows(pad, c);
            partition K(n * c)(x.p, windows.p, s, c, nw, shift);
            auto projected = linear(name + ".qkv", windows, 3 * c);
            pack K(n * c)(projected.p, qkv.p, s, c, nw, shift, false);
        }
        Tensor score(pad, heads * 144), context(pad, c);
        float scale = 1.f / sqrtf(32.f), one = 1, zero = 0;
        constexpr int vec = 144 * 32, mat = 144 * 144;
        blas(cublasSgemmStridedBatched(handle, CUBLAS_OP_T, CUBLAS_OP_N, 144, 144, 32, &scale, qkv.p + n * c,
                                       32, vec, qkv.p, 32, vec, &zero, score.p, 144, mat, b));
        softmax K(b * 144 * 32)(score.p, weight(name + ".relative_position_bias_table", {529, heads}), heads,
                                nw, shift != 0);
        blas(cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, 32, 144, 144, &one,
                                       qkv.p + 2 * n * c, 32, vec, score.p, 144, mat, &zero, context.p, 32,
                                       vec, b));
        Tensor y(s, c);
        pack K(n * c)(context.p, y.p, s, c, nw, shift, true);
        return linear(name + ".proj", y, c);
    }
    array<Tensor, 4> encode(Tensor image) {
        array<Tensor, 4> features;
        auto x = norm("bb.patch_embed.norm", conv("bb.patch_embed.proj", image, 192, 4, true, 4));
        for (int i = 0; i < 4; i++) {
            string layer = "bb.layers." + to_string(i) + ".";
            for (int j = 0; j < (i == 2 ? 18 : 2); j++) {
                string p = layer + "blocks." + to_string(j) + ".";
                auto a = attention(p + "attn", norm(p + "norm1", x), j % 2 * 6);
                add K(x.size())(x.p, a.p, x.size(), x.size());
                auto h = linear(p + "mlp.fc1", norm(p + "norm2", x), 4 * x.c, true, true);
                auto f = linear(p + "mlp.fc2", h, x.c);
                add K(x.size())(x.p, f.p, x.size(), x.size());
            }
            features[i] = norm("bb.norm" + to_string(i), x);
            if (i < 3) {
                Tensor merged(x.s / 2, x.c * 4);
                patches K(x.size())(x.p, merged.p, merged.s, x.c, 2, true);
                x = linear(layer + "downsample.reduction", norm(layer + "downsample.norm", merged), 2 * x.c,
                           false);
            }
        }
        return features;
    }

    Tensor branch(string name, Tensor x, int k) {
        string p = name + ".atrous_conv.";
        auto offset = conv(p + "offset_conv", x, 2 * k * k, k);
        auto mask = conv(p + "modulator_conv", x, k * k, k);
        F w = weight(p + "regular_conv.weight", {256, 64, k, k});
        Tensor y(x.s, 256);
        int width = 64 * k * k, chunk = min(4096, x.s * x.s);
        for (int start = 0; start < x.s * x.s; start += chunk) {
            deform K(chunk * width)(x.p, scratch.p, offset.p, mask.p, x.s, k, start, chunk * width);
            project(w, scratch.p, y.p + start * 256, chunk, width, 256);
        }
        return bn(name + ".bn", y);
    }
    Tensor decode(string name, Tensor input, int channels) {
        auto x = bn(name + ".bn_in", conv(name + ".conv_in", input, 64));
        string p = name + ".dec_att.";
        Tensor avg(1, 64);
        pool<<<8, 256>>>(x.p, avg.p, x.s * x.s);
        auto global = bn(p + "global_avg_pool.2", conv(p + "global_avg_pool.1", avg, 256, 1, false));
        auto all =
            join(x.s, {branch(p + "aspp1", x, 1), branch(p + "aspp_deforms.0", x, 1),
                       branch(p + "aspp_deforms.1", x, 3), branch(p + "aspp_deforms.2", x, 7), global});
        auto h = bn(p + "bn1", conv(p + "conv1", all, 64, 1, false));
        return bn(name + ".bn_out", conv(name + ".conv_out", h, channels), false);
    }
    Tensor detail(Tensor image, int level, int side, int channels) {
        int f = 1024 / side;
        Tensor tiles(side, 3 * f * f);
        patches K(image.size())(image.p, tiles.p, side, 3, f, false);
        string p = "decoder.ipt_blk" + to_string(level) + ".";
        return conv(p + "conv_out", conv(p + "conv1", tiles, 64), channels);
    }
    Tensor infer(Tensor image) {
        auto features = encode(image);
        {
            auto small = encode(join(512, {image}));
            for (int i = 0; i < 4; i++)
                features[i] = join(features[i].s, {features[i], small[i]});
        }
        auto x =
            decode("squeeze_module.0", join(32, {features[0], features[1], features[2], features[3]}), 3072);
        features[3] = {};
        for (int i = 4; i >= 1; i--) {
            string id = to_string(i);
            int channels = 192 << (i - 1);
            auto extra = detail(image, i + 1, x.s, min(384, channels / 2));
            x = decode("decoder.decoder_block" + id, join(x.s, {x, extra}), channels);
            if (i > 1) {
                string p = "decoder.gdt_convs_" + id;
                auto g = bn(p + ".1", conv(p + ".0", x, 16));
                auto a = conv("decoder.gdt_convs_attn_" + id + ".0", g, 1, 1);
                gate K(x.size())(x.p, a.p, x.size(), x.c);
                auto skip = conv("decoder.lateral_block" + id + ".conv", features[i - 2], channels, 1);
                features[i - 2] = {};
                x = join(skip.s, {x});
                add K(x.size())(x.p, skip.p, x.size(), x.size());
            }
        }
        // A 1x1 projection commutes with bilinear upsampling. Project the
        // coarse channels first to avoid a 1024 x 1024 x 240 concatenation.
        F w = weight("decoder.conv_out1.0.weight", {1, 240, 1, 1});
        Tensor coarse(x.s, 1);
        project(w, x.p, coarse.p, x.s * x.s, 192, 1);
        auto fine = detail(image, 1, 1024, 48);
        Tensor logits(1024, 1);
        project(w + 192, fine.p, logits.p, logits.size(), 48, 1);
        auto up = join(1024, {coarse});
        add K(logits.size())(logits.p, up.p, logits.size(), logits.size());
        add K(logits.size())(logits.p, weight("decoder.conv_out1.0.bias", {1}), logits.size(), 1);
        return logits;
    }
    void run(const float *input, float *output) {
        Tensor image(1024, 3);
        GPU(cudaMemcpy(scratch.p, input, image.size() * 4, cudaMemcpyHostToDevice));
        rgb K(image.size())(scratch.p, image.p);
        auto mask = infer(image);
        GPU(cudaGetLastError());
        GPU(cudaMemcpy(output, mask.p, mask.size() * 4, cudaMemcpyDeviceToHost));
    }
};
} // namespace background
extern "C" __declspec(dllexport) void *bg_create(const uint8_t *bytes, size_t size, char *error) {
    try {
        auto model = std::make_unique<background::Model>();
        model->init(bytes, size);
        return model.release();
    } catch (const std::exception &e) {
        snprintf(error, 512, "%s", e.what());
        return nullptr;
    }
}
extern "C" __declspec(dllexport) int bg_run(background::Model *model, const float *input, float *output,
                                            char *error) {
    try {
        model->run(input, output);
        return 1;
    } catch (const std::exception &e) {
        snprintf(error, 512, "%s", e.what());
        return 0;
    }
}
extern "C" __declspec(dllexport) void bg_free(background::Model *model) { delete model; }
