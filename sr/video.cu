// Optional FP16 NHWC inference for standard RealESRGAN x4 checkpoints.
#include <cstdio>
#include <cuda_fp16.h>
#include <cudnn.h>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <vector>
using namespace std;
using json = nlohmann::json;
#define GPU(x)                                                                                               \
    do {                                                                                                     \
        auto s_ = (x);                                                                                       \
        if (s_)                                                                                              \
            throw runtime_error(cudaGetErrorString(s_));                                                     \
    } while (0)
#define DNN(x)                                                                                               \
    do {                                                                                                     \
        auto s_ = (x);                                                                                       \
        if (s_)                                                                                              \
            throw runtime_error(cudnnGetErrorString(s_));                                                    \
    } while (0)
#define K(n) <<<((n)+255)/256,256>>>
using byte_t = unsigned char;
vector<byte_t> read_pth(const byte_t *, size_t);

__global__ void unpack(const byte_t *src, half *dst, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count)
        dst[i] = __float2half(i % 8 < 3 ? src[i / 8 * 3 + i % 8] / 255.f : 0.f);
}
__global__ void pack(const half *x, const byte_t *src, byte_t *out, int count, int w, bool shuffle,
                     bool residual) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    int p = i / 3, c = i % 3, y = p / (4 * w), col = p % (4 * w), base = y / 4 * w + col / 4;
    float v = shuffle ? __half2float(x[base * 48 + c * 16 + (y % 4) * 4 + col % 4]) +
                            (residual ? src[base * 3 + c] / 255.f : 0.f)
                      : __half2float(x[p * 8 + c]);
    out[i] = __float2uint_rn(255.f * __saturatef(v));
}
// Fuse bias, leaky/PReLU and residual additions into the convolution epilogue.
__global__ void activate(half *x, const float *b, const float *slope, const half *skip, int count,
                         int channels, float scale, bool relu) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    int c = i % channels;
    float v = __half2float(x[i]) + (b ? b[c] : 0.f);
    if (relu && v < 0)
        v *= slope ? slope[c] : 0.2f;
    if (skip)
        v = v * scale + __half2float(skip[i]);
    x[i] = __float2half(v);
}
__global__ void concat(const half *x, const half *y, half *dst, int count, int channels) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    int p = i / (channels + 32), c = i % (channels + 32);
    dst[i] = c < channels ? x[p * channels + c] : y[p * 32 + c - channels];
}
__global__ void nearest(const half *x, half *dst, int count, int w) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count)
        dst[i] = x[((i / 64 / (2 * w)) / 2 * w + (i / 64 % (2 * w)) / 2) * 64 + i % 64];
}

struct Gate {
    float *gain, *bias, *kernel, *offset;
};

__device__ float mish(float x) { return x * tanhf(log1pf(expf(x))); }

__global__ void shift_half(half *x, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count)
        x[i] = __float2half(__half2float(x[i]) - 0.5f);
}

__global__ void mish_add(half *x, const half *skip, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count)
        x[i] = __float2half(mish(__half2float(x[i])) + (skip ? __half2float(skip[i]) - 0.5f : 0.f));
}

__device__ float warp_sum(float v) {
    for (int step = 16; step; step >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, step);
    return v;
}

// One warp normalizes a pixel's 64 channels, two values per lane.
__global__ void normalize64(const half *x, half *out, Gate gate, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int p = i / 32, c = i % 32;
    if (p >= n)
        return;
    int j = p * 64 + c;
    float a = __half2float(x[j]), b = __half2float(x[j + 32]);
    float mean = warp_sum(a + b) / 64.f;
    a -= mean;
    b -= mean;
    float inv = rsqrtf(warp_sum(a * a + b * b) / 64.f + 1e-6f);
    out[j] = __float2half(a * inv * gate.gain[c] + gate.bias[c]);
    out[j + 32] = __float2half(b * inv * gate.gain[c + 32] + gate.bias[c + 32]);
}

// Split 192 channels into 96 gates, 32 bypass and 64 depthwise channels.
__global__ void gated7(const half *x, half *out, Gate gate, int w, int h, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    int p = i / 96, c = i % 96;
    float v;
    if (c < 32)
        v = __half2float(x[p * 192 + 96 + c]);
    else {
        int col = p % w, row = (p / w) % h;
        v = gate.offset[c - 32];
        for (int dy = -3; dy <= 3; dy++) {
            if (row + dy < 0 || row + dy >= h)
                continue;
            for (int dx = -3; dx <= 3; dx++) {
                if (col + dx < 0 || col + dx >= w)
                    continue;
                v += __half2float(x[(p + dy * w + dx) * 192 + 96 + c]) *
                     gate.kernel[(c - 32) * 49 + (dy + 3) * 7 + dx + 3];
            }
        }
    }
    out[i] = __float2half(v * mish(__half2float(x[p * 192 + c])));
}

struct Layer {
    int in, out;
    half *weight;
    float *bias, *slope;
};
struct Model {
    cudnnHandle_t handle{};
    cudnnTensorDescriptor_t input{}, output{};
    cudnnFilterDescriptor_t filter{};
    cudnnConvolutionDescriptor_t conv{};
    vector<void *> buffers;
    vector<Layer> layers;
    bool srvgg, mosr;
    vector<Gate> gates;
    int blocks, w, h, capacity;
    half *a, *b, *first, *body, *dense, *tmp;
    byte_t *src, *dst;
    void *workspace;
    static constexpr size_t space = 128ull << 20;

    ~Model() {
        if (handle)
            cudnnDestroy(handle);
        if (input)
            cudnnDestroyTensorDescriptor(input);
        if (output)
            cudnnDestroyTensorDescriptor(output);
        if (filter)
            cudnnDestroyFilterDescriptor(filter);
        if (conv)
            cudnnDestroyConvolutionDescriptor(conv);
        for (auto p : buffers)
            cudaFree(p);
    }
    template <class T> T *alloc(size_t n, const T *data = nullptr) {
        T *p;
        GPU(cudaMalloc(&p, n * sizeof(T)));
        buffers.push_back(p);
        if (data)
            GPU(cudaMemcpy(p, data, n * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    void init(const byte_t *file, size_t len, int width, int height, int batch) {
        w = width;
        h = height;
        capacity = batch;
        if (w <= 0 || h <= 0 || batch < 1 || batch > 4 || int64_t(w) * h * batch > 2097151 || len < 8)
            throw runtime_error("unsupported dimensions");
        vector<byte_t> converted;
        if (memcmp(file, "PK\x03\x04", 4) == 0) {
            converted = read_pth(file, len);
            file = converted.data();
            len = converted.size();
        }
        uint64_t size;
        memcpy(&size, file, 8);
        if (size > len - 8 || size > 1 << 22)
            throw runtime_error("invalid header");
        auto header = json::parse(file + 8, file + 8 + size);
        auto read = [&](string name, vector<int> shape) {
            auto &t = header.at(name);
            size_t n = 1;
            for (int d : shape)
                n *= d;
            auto offsets = t.at("data_offsets").get<vector<size_t>>();
            if (t.at("dtype") != "F32" || t.at("shape") != json(shape) || offsets.size() != 2 ||
                offsets[1] > len - 8 - size || offsets[0] > offsets[1] || offsets[1] - offsets[0] != 4 * n)
                throw runtime_error("unsupported tensor " + name);
            vector<float> data(n);
            memcpy(data.data(), file + 8 + size + offsets[0], 4 * n);
            return data;
        };
        auto layer = [&](string name, int in, int out, string prelu = "") {
            int ci = in == 3 ? 8 : in, co = out == 3 ? 8 : out;
            // Embed 1x1 projections in the center of a zero-padded 3x3 filter.
            int ksize = (name == "shortcut.conv11" || name == "gblocks.29") ? 1 : 3;
            auto raw = read(name + ".weight", {out, in, ksize, ksize});
            vector<half> weights(co * ci * 9, __float2half(0.f));
            for (int o = 0; o < out; o++)
                for (int i = 0; i < in; i++)
                    for (int k = 0; k < ksize * ksize; k++)
                        weights[(o * 9 + (ksize == 1 ? 4 : k)) * ci + i] =
                            __float2half(raw[(o * in + i) * ksize * ksize + k]);
            auto bias = read(name + ".bias", {out});
            bias.resize(co);
            float *slope = prelu.empty() ? nullptr : alloc<float>(co, read(prelu, {co}).data());
            layers.push_back(
                {ci, co, alloc<half>(weights.size(), weights.data()), alloc<float>(co, bias.data()), slope});
        };
        srvgg = header.contains("body.0.weight");
        mosr = header.contains("gblocks.0.weight");
        header.erase("__metadata__");
        if (mosr) {
            if (header.size() != 208)
                throw runtime_error("unsupported MoSR layout");
            layer("shortcut.block.0", 3, 64);
            layer("shortcut.block.2", 64, 64);
            layer("shortcut.conv11", 3, 64);
            layer("gblocks.0", 3, 64);
            for (int i = 1; i <= 24; i++) {
                string key = "gblocks." + to_string(i) + ".";
                gates.push_back({alloc<float>(64, read(key + "norm.weight", {64}).data()),
                                 alloc<float>(64, read(key + "norm.bias", {64}).data()),
                                 alloc<float>(64 * 49, read(key + "conv.weight", {64, 1, 7, 7}).data()),
                                 alloc<float>(64, read(key + "conv.bias", {64}).data())});
                layer(key + "fc1", 64, 192);
                layer(key + "fc2", 96, 64);
            }
            layer("gblocks.25", 64, 128);
            layer("gblocks.27", 128, 64);
            layer("gblocks.29", 64, 64);
            layer("upsampler.0", 64, 48);
        } else if (srvgg) {
            int last = header.contains("body.66.weight") ? 66 : 34;
            if (header.size() != size_t(last / 2 * 3 + 2))
                throw runtime_error("unsupported SRVGG");
            for (int i = 0; i <= last; i += 2)
                layer("body." + to_string(i), i ? 64 : 3, i == last ? 48 : 64,
                      i == last ? "" : "body." + to_string(i + 1) + ".weight");
        } else {
            blocks = header.contains("body.22.rdb1.conv1.weight") ? 23 : 6;
            if (header.size() != size_t(blocks * 30 + 12))
                throw runtime_error("unsupported RRDB");
            layer("conv_first", 3, 64);
            for (int i = 0; i < blocks; i++)
                for (int j = 1; j <= 3; j++)
                    for (int k = 1; k <= 5; k++)
                        layer("body." + to_string(i) + ".rdb" + to_string(j) + ".conv" + to_string(k),
                              32 + 32 * k, k == 5 ? 64 : 32);
            for (auto name : {"conv_body", "conv_up1", "conv_up2", "conv_hr"})
                layer(name, 64, 64);
            layer("conv_last", 64, 3);
        }
        DNN(cudnnCreate(&handle));
        DNN(cudnnCreateTensorDescriptor(&input));
        DNN(cudnnCreateTensorDescriptor(&output));
        DNN(cudnnCreateFilterDescriptor(&filter));
        DNN(cudnnCreateConvolutionDescriptor(&conv));
        DNN(cudnnSetConvolution2dDescriptor(conv, 1, 1, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION,
                                            CUDNN_DATA_FLOAT));
        DNN(cudnnSetConvolutionMathType(conv, CUDNN_TENSOR_OP_MATH));
        workspace = alloc<byte_t>(space);
        size_t n = size_t(w) * h * batch;
        src = alloc<byte_t>(3 * n);
        dst = alloc<byte_t>(48 * n);
        a = alloc<half>(n * (srvgg ? 64 : mosr ? 192 : 1024));
        b = alloc<half>(n * (srvgg ? 64 : mosr ? 192 : 1024));
        if (!srvgg) {
            first = alloc<half>(64 * n);
            body = alloc<half>((mosr ? 192 : 64) * n);
            if (!mosr) {
                dense = alloc<half>(64 * n);
                tmp = alloc<half>(64 * n);
            }
        }
    }
    void run(const byte_t *rgb, byte_t *out, int batch) {
        if (batch < 1 || batch > capacity)
            throw runtime_error("bad batch");
        int n = w * h * batch, index = 0;
        GPU(cudaMemcpy(src, rgb, n * 3, cudaMemcpyHostToDevice));
        unpack K(n * 8)(src, a, n * 8);
        auto apply = [&](half *x, half *y, int factor = 1, bool relu = true, half *skip = nullptr,
                         float scale = 1.f) {
            auto &l = layers.at(index++);
            DNN(cudnnSetTensor4dDescriptor(input, CUDNN_TENSOR_NHWC, CUDNN_DATA_HALF, batch, l.in, h * factor,
                                           w * factor));
            DNN(cudnnSetTensor4dDescriptor(output, CUDNN_TENSOR_NHWC, CUDNN_DATA_HALF, batch, l.out,
                                           h * factor, w * factor));
            DNN(cudnnSetFilter4dDescriptor(filter, CUDNN_DATA_HALF, CUDNN_TENSOR_NHWC, l.out, l.in, 3, 3));
            float one = 1, zero = 0;
            DNN(cudnnConvolutionForward(handle, &one, input, x, filter, l.weight, conv,
                                        CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, workspace, space,
                                        &zero, output, y));
            int count = n * factor * factor * l.out;
            activate K(count)(y, l.bias, l.slope, skip, count, l.out, scale, relu);
        };
        if (mosr) {
            apply(a, b, 1, false);
            mish_add K(n * 64)(b, nullptr, n * 64);
            apply(b, body, 1, false);
            mish_add K(n * 64)(body, nullptr, n * 64);
            apply(a, first, 1, false, body);
            apply(a, body, 1, false);
            for (auto gate : gates) {
                normalize64 K(n * 32)(body, a, gate, n);
                apply(a, b, 1, false);
                gated7 K(n * 96)(b, a, gate, w, h, n * 96);
                apply(a, b, 1, false);
                mish_add K(n * 64)(b, body, n * 64);
                swap(body, b);
            }
            apply(body, a, 1, false);
            mish_add K(n * 128)(a, nullptr, n * 128);
            apply(a, b, 1, false);
            mish_add K(n * 64)(b, nullptr, n * 64);
            apply(b, body, 1, false, first);
            shift_half K(n * 64)(body, n * 64);
            apply(body, a, 1, false);
        } else if (srvgg) {
            for (size_t i = 0; i < layers.size(); i++) {
                apply(a, b, 1, i + 1 < layers.size());
                swap(a, b);
            }
        } else {
            apply(a, first, 1, false);
            half *x = first;
            for (int i = 0; i < blocks; i++) {
                GPU(cudaMemcpyAsync(body, x, n * 64 * sizeof(half), cudaMemcpyDeviceToDevice));
                half *residual = body;
                // a and b hold up to 192 concatenated channels here. Reuse
                // the unused high-resolution tail for each 32-channel output.
                half *growth = a + size_t(n) * 192;
                for (int j = 0; j < 3; j++) {
                    half *features = x;
                    for (int c = 64; c < 192; c += 32) {
                        apply(features, growth);
                        half *next = features == a ? b : a;
                        concat K(n * (c + 32))(features, growth, next, n * (c + 32), c);
                        features = next;
                    }
                    // The third dense block also closes the outer RRDB skip.
                    half *next = x == dense ? tmp : dense;
                    apply(features, next, 1, false, x, 0.2f);
                    x = next;
                    if (j == 2) {
                        activate K(n * 64)(x, nullptr, nullptr, residual, n * 64, 64, 0.2f, false);
                    }
                }
            }
            apply(x, a, 1, false, first);
            for (int f : {2, 4}) {
                int count = n * 64 * f * f;
                nearest K(count)(a, b, count, w * f / 2);
                apply(b, a, f);
            }
            apply(a, b, 4);
            apply(b, a, 4, false);
        }
        pack K(n * 48)(a, src, dst, n * 48, w, srvgg || mosr, srvgg);
        GPU(cudaGetLastError());
        GPU(cudaMemcpy(out, dst, n * 48, cudaMemcpyDeviceToHost));
    }
};

extern "C" __declspec(dllexport) Model *sr_create(const byte_t *file, size_t len, int w, int h, int batch) {
    try {
        auto model = make_unique<Model>();
        model->init(file, len, w, h, batch);
        return model.release();
    } catch (const exception &e) {
        fprintf(stderr, "cuDNN initialization: %s\n", e.what());
        return nullptr;
    }
}
extern "C" __declspec(dllexport) int sr_run(Model *model, const byte_t *src, byte_t *dst, int batch) {
    try {
        model->run(src, dst, batch);
        return 1;
    } catch (const exception &e) {
        fprintf(stderr, "cuDNN inference: %s\n", e.what());
        return 0;
    }
}
extern "C" __declspec(dllexport) void sr_free(Model *model) { delete model; }
