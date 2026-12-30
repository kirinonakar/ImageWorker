// FP32 x4 DAT and HAT. All activations are pixel-major, weights are PyTorch OIHW.
#include "check.cuh"
#include <cfloat>
#include <cstdio>
#include <cublas_v2.h>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>

std::vector<uint8_t> read_transformer_pth(const char *path);

namespace transformer {
using namespace std;
using Byte = unsigned char;
using F = float *;
constexpr int C = 180, D = 30;

__device__ float mean(int c) { return c == 0 ? .4488f : c == 1 ? .4371f : .4040f; }
__device__ int reflect(int i, int n) {
    if (n == 1)
        return 0;
    i %= 2 * n - 2;
    return min(i, 2 * n - 2 - i);
}
__global__ void unpack(Byte *src, F x, int w, int h, int W, int H) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < W * H * 3) {
        int p = i / 3, c = i % 3;
        x[i] = src[(reflect(p / W, h) * w + reflect(p % W, w)) * 3 + c] / 255.f - mean(c);
    }
}
__global__ void pack(F x, Byte *dst, int w, int h, int W) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < w * h * 48) {
        int p = i / 3, c = i % 3;
        dst[i] = __float2uint_rn(255 * __saturatef(x[(p / (4 * w) * 4 * W + p % (4 * w)) * 3 + c] + mean(c)));
    }
}
__global__ void shuffle2(F x, F y, int w, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n * 256) {
        int p = i / 64, r = p / (2 * w), s = p % (2 * w);
        y[i] = x[(r / 2 * w + s / 2) * 256 + i % 64 * 4 + r % 2 * 2 + s % 2];
    }
}

__device__ float sum(float v) {
    for (int i = 16; i; i /= 2)
        v += __shfl_xor_sync(0xffffffff, v, i);
    return v;
}
__device__ float gelu(float v) { return .5f * v * (1 + erff(.7071067812f * v)); }
__global__ void norm(F x, F y, F gain, F bias, int n, int c, int stride, bool relu) {
    int p = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (p >= n)
        return;
    x += p * stride;
    float a = 0, b = 0;
    for (int j = lane; j < c; j += 32)
        a += x[j];
    a = sum(a) / c;
    for (int j = lane; j < c; j += 32)
        b += (x[j] - a) * (x[j] - a);
    b = rsqrtf(sum(b) / c + 1e-5f);
    for (int j = lane; j < c; j += 32) {
        float v = (x[j] - a) * b * gain[j] + bias[j];
        y[p * c + j] = relu ? fmaxf(v, 0) : v;
    }
}
enum Act { Linear, Gelu, Relu, Leaky };
__global__ void post(F x, F bias, int count, int channels, Act act) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count) {
        float v = x[i] + bias[i % channels];
        x[i] = act == Gelu ? gelu(v) : act == Relu ? fmaxf(v, 0) : act == Leaky && v < 0 ? .01f * v : v;
    }
}
__global__ void bn(F x, F gain, F bias, F mu, F var, int count, int channels) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count) {
        int c = i % channels;
        x[i] = gelu((x[i] - mu[c]) * rsqrtf(var[c] + 1e-5f) * gain[c] + bias[c]);
    }
}
__global__ void residual(F x, F y, int count, F cab = nullptr, F scale = nullptr) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count)
        x[i] += y[i] + (cab ? .01f * cab[i] / (1 + expf(-scale[i % C])) : 0);
}
__global__ void depthwise(F x, F y, F weight, F bias, int W, int H, int c, int stride, F gate) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= W * H * c)
        return;
    int p = i / c, j = i % c;
    float v = bias[j];
    for (int k = 0; k < 9; k++) {
        int r = p / W + k / 3 - 1, s = p % W + k % 3 - 1;
        if (r >= 0 && r < H && s >= 0 && s < W)
            v += weight[j * 9 + k] * x[(r * W + s) * stride + j];
    }
    y[i] = gate ? v * gate[p * (2 * c) + j] : v;
}
__global__ void im2col(F x, F col, int W, int H, int c, int start, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    int p = start + i / (9 * c), k = i % 9, r = p / W + k / 3 - 1, s = p % W + k % 3 - 1;
    col[i] = r >= 0 && r < H && s >= 0 && s < W ? x[(r * W + s) * c + i / 9 % c] : 0;
}
__global__ void reduce_channels(F x, F out, int n, bool l2) {
    int c = blockIdx.x, t = threadIdx.x;
    float v = 0;
    for (int i = t; i < n; i += 256) {
        float a = x[i * (l2 ? 540 : C) + c];
        v += l2 ? a * a : a;
    }
    __shared__ float partial[8];
    v = sum(v);
    if (t % 32 == 0)
        partial[t / 32] = v;
    __syncthreads();
    if (t < 32) {
        v = sum(t < 8 ? partial[t] : 0);
        if (!t)
            out[c] = l2 ? 1 / fmaxf(1e-12f, sqrtf(v)) : v / n;
    }
}
__global__ void scale_qk(F x, F scale, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n * 360)
        x[i / 360 * 540 + i % 360] *= scale[i % 360];
}
__global__ void interact(F channel, F spatial, F cg, F sg, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count)
        channel[i] = channel[i] / (1 + expf(-cg[i % C])) + spatial[i] / (1 + expf(-sg[i / C]));
}

// DAT splits the heads into horizontal and vertical stripes. HAT's overlap
// attention extends only K/V, with a four-pixel zero border around each window.
struct Windows {
    int w, h, W, H;
    bool dat, shift, overlap;
    __device__ int width(int head) const { return dat ? (head < 3 ? 32 : 8) : 16; }
    __device__ int pixel(int b, int i, bool extended) const {
        int a = width(b % 6), d = 256 / a, win = b / 6;
        int r = win / (W / a) * d, s = win % (W / a) * a;
        if (extended) {
            r += i / 24 - 4;
            s += i % 24 - 4;
        } else {
            r = (r + i / a + (shift ? d / 2 : 0)) % H;
            s = (s + i % a + (shift ? a / 2 : 0)) % W;
        }
        return r < 0 || r >= h || s < 0 || s >= w ? -1 : r * w + s;
    }
    __device__ bool masked(int b, int i, int j) const {
        int a = width(b % 6), d = 256 / a, win = b / 6;
        return shift && ((win % (W / a) == W / a - 1 && (i % a >= a / 2) != (j % a >= a / 2)) ||
                         (win / (W / a) == H / d - 1 && (i / a >= d / 2) != (j / a >= d / 2)));
    }
};
__global__ void windows(Windows win, F x, F q, F k, F v, int keys, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    int b = i / (keys * D), j = i / D % keys, c = b % 6 * D + i % D;
    int p = win.pixel(b, j, win.overlap);
    k[i] = p < 0 ? 0 : x[p * 540 + C + c];
    v[i] = p < 0 ? 0 : x[p * 540 + 2 * C + c];
    if (j < 256) {
        p = win.pixel(b, j, false);
        q[(b * 256 + j) * D + i % D] = p < 0 ? 0 : x[p * 540 + c];
    }
}
__global__ void reverse_windows(Windows win, F x, F y, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count) {
        int b = i / (256 * D), p = win.pixel(b, i / D % 256, false);
        if (p >= 0)
            y[p * C + b % 6 * D + i % D] = x[i];
    }
}
// Precompute per-head bias once per model. OCA indices include negative
// PyTorch indices, which wrap from the end of the learned table.
__global__ void lookup(F table, const long long *idx, F out, int rows, int heads, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count * heads) {
        long long j = idx[i % count];
        out[i] = j >= -rows && j < rows ? table[((j + rows) % rows) * heads + i / count] : 0;
    }
}
__global__ void softmax(F scores, F bias, Windows win, int keys, int rows, F temperature) {
    int r = blockIdx.x * 8 + threadIdx.x / 32, t = threadIdx.x % 32;
    if (r >= rows)
        return;
    F row = scores + r * keys;
    float vals[18], maximum = -FLT_MAX;
    for (int j = t; j < keys; j += 32) {
        float v = temperature ? row[j] * temperature[r / D]
                              : row[j] + bias[(r % (6 * 256)) * keys + j] -
                                    (win.masked(r / 256, r % 256, j) ? 100.f : 0.f);
        vals[j / 32] = v;
        maximum = fmaxf(maximum, v);
    }
    for (int i = 16; i; i /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, i));
    float denom = 0;
    for (int j = t; j < keys; j += 32)
        denom += vals[j / 32] = expf(vals[j / 32] - maximum);
    denom = 1 / sum(denom);
    for (int j = t; j < keys; j += 32)
        row[j] = vals[j / 32] * denom;
}
void blas(cublasStatus_t s) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw runtime_error(cublasGetStatusString(s));
}
struct Buffers {
    vector<void *> allocations;
    ~Buffers() {
        for (auto p : allocations)
            cudaFree(p);
    }
    F alloc(size_t count) {
        allocations.push_back(nullptr);
        GPU(cudaMalloc(&allocations.back(), count * sizeof(float)));
        return static_cast<F>(allocations.back());
    }
};
struct Model {
    Buffers storage;
    cublasHandle_t handle = nullptr;
    nlohmann::json header;
    Byte *data;
    size_t length;
    int w, h, W, H, n;
    bool dat;
    int hidden = 360;
    map<string, F> biases;
    F pool;
    size_t used = 0, capacity;
    ~Model() {
        if (handle)
            cublasDestroy(handle);
    }
    // Release block-local activations together. CUDA work is ordered on the default stream.
    struct Scope {
        Model &m;
        size_t mark;
        Scope(Model &model) : m(model), mark(m.used) {}
        ~Scope() { m.used = mark; }
    };
    F temp(size_t count) {
        size_t start = used;
        used += (count + 63) & ~size_t(63);
        if (used > capacity)
            throw runtime_error("Transformer workspace exhausted");
        return pool + start;
    }
    void init(const Byte *bytes, size_t size, int width, int height) {
        if (size < 8 || size > 192u << 20 || width <= 0 || height <= 0 || width > 32768 || height > 32768 ||
            1LL * width * height > 262144)
            throw runtime_error("Invalid transformer input");
        uint64_t len;
        memcpy(&len, bytes, 8);
        if (len > size - 8 || len > 4u << 20)
            throw runtime_error("Invalid transformer header");
        header = nlohmann::json::parse(bytes + 8, bytes + 8 + len);
        length = size - 8 - len;
        data = (Byte *)storage.alloc((length + 3) / 4);
        GPU(cudaMemcpy(data, bytes + 8 + len, length, cudaMemcpyHostToDevice));
        dat = header.contains("before_RG.1.weight");
        if (dat) {
            int width_ffn = header.at("layers.0.blocks.0.ffn.fc1.weight").at("shape").at(0).get<int>();
            if (width_ffn != 360 && width_ffn != 720)
                throw runtime_error("Unsupported DAT feed-forward width");
            hidden = width_ffn / 2;
        }
        w = width;
        h = height;
        W = dat ? max(w, 16) : (w + 15) / 16 * 16;
        H = dat ? max(h, 16) : (h + 15) / 16 * 16;
        n = W * H;
        int padded = dat ? ((W + 31) / 32 * 32) * ((H + 31) / 32 * 32) : n;
        if (padded > 524288)
            throw runtime_error("Tile too large");
        // Peak is the overlapped 6-head score tensor plus packed Q/K/V and skips.
        capacity = size_t(padded) * 5700 + size_t(n) * 1400 + 16384 * 1620;
        pool = storage.alloc(capacity);
        blas(cublasCreate(&handle));
    }
    F weight(const string &key, vector<int> dims, bool index = false) {
        auto &t = header.at(key);
        size_t count = index ? 8 : 4;
        for (int d : dims)
            count *= d;
        auto off = t.at("data_offsets").get<vector<size_t>>();
        if (t.at("dtype") != (index ? "I64" : "F32") || t.at("shape") != dims || off.size() != 2 ||
            off[1] > length || off[1] < off[0] || off[1] - off[0] != count || off[0] % (index ? 8 : 4))
            throw runtime_error("Unexpected tensor: " + key);
        return (F)(data + off[0]);
    }
    F normalize(string name, F x, int N, int c = C, int stride = C, bool relu = false) {
        F y = temp(N * c);
        norm K(N * 32)(x, y, weight(name + ".weight", {c}), weight(name + ".bias", {c}), N, c, stride, relu);
        return y;
    }
    void gemm(F a, F b, F y, int m, int ncols, int k, bool ta, bool tb, int lda, int ldb, int ldc,
              int batches = 1, int sa = 0, int sb = 0, int sy = 0, float alpha = 1) {
        float beta = 0;
        blas(cublasSgemmStridedBatched(handle, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
                                       m, ncols, k, &alpha, a, lda, sa, b, ldb, sb, &beta, y, ldc, sy,
                                       batches));
    }
    F linear(string name, F x, int N, int in, int out, Act act = Linear, bool point = false) {
        F y = temp(N * out);
        F a = weight(name + ".weight", point ? vector<int>{out, in, 1, 1} : vector<int>{out, in});
        gemm(a, x, y, out, N, in, true, false, in, in, out);
        post K(N * out)(y, weight(name + ".bias", {out}), N * out, out, act);
        return y;
    }
    F conv(string name, F x, int in, int out, Act act = Linear, int factor = 1) {
        int N = n * factor * factor;
        F y = temp(N * out), a = weight(name + ".weight", {out, in, 3, 3});
        Scope scratch(*this);
        int k = in * 9;
        F col = temp(min(N, 16384) * k);
        for (int s = 0; s < N; s += 16384) {
            int m = min(N - s, 16384);
            im2col K(m * k)(x, col, W * factor, H * factor, in, s, m * k);
            gemm(a, col, y + s * out, out, m, k, true, false, k, k, out);
        }
        post K(N * out)(y, weight(name + ".bias", {out}), N * out, out, act);
        return y;
    }
    F depth(string name, F x, int c, int stride, F gate = nullptr) {
        F y = temp(n * c);
        depthwise K(n * c)(x, y, weight(name + ".weight", {c, 1, 3, 3}), weight(name + ".bias", {c}), W, H, c,
                           stride, gate);
        return y;
    }
    void batchnorm(string name, F x, int N, int c) {
        bn K(N * c)(x, weight(name + ".weight", {c}), weight(name + ".bias", {c}),
                    weight(name + ".running_mean", {c}), weight(name + ".running_var", {c}), N * c, c);
    }
    F average(F x) {
        F y = temp(C);
        reduce_channels<<<C, 256>>>(x, y, n, false);
        return y;
    }
    F bias_table(string name, bool overlap) {
        if (biases.count(name))
            return biases.at(name);
        int keys = overlap ? 576 : 256;
        F table = storage.alloc(6 * 256 * keys);
        if (dat) {
            for (int i = 0; i < 2; i++) {
                Scope scratch(*this);
                string p = name + "attns." + to_string(i) + ".";
                F x = linear(p + "pos.pos_proj", weight(p + "rpe_biases", {945, 2}), 945, 2, 5);
                for (int j = 1; j <= 3; j++) {
                    string l = p + "pos.pos" + to_string(j) + ".";
                    x = linear(l + "2", normalize(l + "0", x, 945, 5, 5, true), 945, 5, j == 3 ? 3 : 5);
                }
                auto idx = (long long *)weight(p + "relative_position_index", {256, 256}, true);
                lookup K(3 * 65536)(x, idx, table + i * 3 * 65536, 945, 3, 65536);
            }
        } else {
            int rows = overlap ? 1521 : 961;
            auto idx = (long long *)weight(
                overlap ? "relative_position_index_OCA" : "relative_position_index_SA", {256, keys}, true);
            lookup K(6 * 256 * keys)(weight(name + "relative_position_bias_table", {rows, 6}), idx, table,
                                     rows, 6, 256 * keys);
        }
        biases[name] = table;
        return table;
    }
    F spatial(string name, F x, bool shift, bool overlap) {
        F y = temp(n * C);
        Scope scratch(*this);
        Windows win{W, H, dat ? (W + 31) / 32 * 32 : W, dat ? (H + 31) / 32 * 32 : H, dat, shift, overlap};
        int batches = win.W * win.H / 256 * 6, keys = overlap ? 576 : 256;
        int nq = batches * 256 * D, nk = batches * keys * D;
        F q = temp(nq), k = temp(nk), v = temp(nk), scores = temp(batches * 256 * keys);
        windows K(nk)(win, x, q, k, v, keys, nk);
        gemm(k, q, scores, keys, 256, D, true, false, D, D, keys, batches, keys * D, 256 * D, 256 * keys,
             1 / sqrtf(D));
        F bias = bias_table(name, overlap);
        softmax K(batches * 256 * 32)(scores, bias, win, keys, batches * 256, nullptr);
        gemm(v, scores, q, D, 256, keys, false, false, D, keys, D, batches, keys * D, keys * 256, D * 256);
        reverse_windows K(nq)(win, q, y, nq);
        return y;
    }
    // Channels share the pixel stride of the interleaved QKV tensor.
    F channel(string name, F x) {
        F scale = temp(360), scores = temp(6 * D * D), y = temp(n * C);
        reduce_channels<<<360, 256>>>(x, scale, n, true);
        scale_qk K(n * 360)(x, scale, n);
        gemm(x + C, x, scores, D, D, n, false, true, 540, 540, D, 6, D, D, D * D);
        softmax K(C * 32)(scores, nullptr, Windows{}, D, C, weight(name + "temperature", {6, 1, 1}));
        gemm(scores, x + 360, y, D, n, D, true, false, D, 540, C, 6, D * D, D, D);
        return y;
    }
    void dat_attention(string name, F x, F qkv, bool ch, bool shift) {
        F a = ch ? channel(name, qkv) : spatial(name, qkv, shift, false);
        F b = depth(name + "dwconv.0", qkv + 360, C, 540);
        batchnorm(name + "dwconv.1", b, n, C);
        if (ch)
            swap(a, b);
        string ci = name + "channel_interaction.", si = name + "spatial_interaction.";
        F cg = linear(ci + "1", average(b), 1, C, 22, Linear, true);
        batchnorm(ci + "2", cg, 1, 22);
        cg = linear(ci + "4", cg, 1, 22, C, Linear, true);
        F sg = linear(si + "0", a, n, C, 11, Linear, true);
        batchnorm(si + "1", sg, n, 11);
        sg = linear(si + "3", sg, n, 11, 1, Linear, true);
        interact K(n * C)(a, b, cg, sg, n * C);
        residual K(n * C)(x, linear(name + "proj", a, n, C, C), n * C);
    }
    void block(string p, F x, bool shift, bool ch, bool overlap) {
        {
            Scope scratch(*this);
            string attn = p + (overlap ? "" : "attn.");
            F z = normalize(p + "norm1", x, n);
            F qkv = linear(attn + "qkv", z, n, C, 540);
            if (dat)
                dat_attention(attn, x, qkv, ch, shift);
            else {
                F a = spatial(attn, qkv, shift, overlap);
                F cab = nullptr, gain = nullptr;
                if (!overlap) {
                    string l = p + "conv_block.cab.";
                    cab = conv(l + "2", conv(l + "0", z, C, 60, Gelu), 60, C);
                    gain = linear(l + "3.attention.1", average(cab), 1, C, 6, Relu, true);
                    gain = linear(l + "3.attention.3", gain, 1, 6, C, Linear, true);
                }
                residual K(n * C)(x, linear(attn + "proj", a, n, C, C), n * C, cab, gain);
            }
        }
        Scope scratch(*this);
        string mlp = p + (dat ? "ffn." : "mlp.");
        F f = linear(mlp + "fc1", normalize(p + "norm2", x, n), n, C, dat ? 2 * hidden : hidden, Gelu);
        if (dat)
            f = depth(mlp + "sg.conv", normalize(mlp + "sg.norm", f + hidden, n, hidden, 2 * hidden),
                      hidden, hidden, f);
        residual K(n * C)(x, linear(mlp + "fc2", f, n, hidden, C), n * C);
    }
    void run(const Byte *src, Byte *dst) {
        Scope frame(*this);
        Byte *bytes = (Byte *)temp(n * 12);
        GPU(cudaMemcpy(bytes, src, w * h * 3, cudaMemcpyHostToDevice));
        F rgb = temp(n * 3);
        unpack K(n * 3)(bytes, rgb, w, h, W, H);
        F skip = conv("conv_first", rgb, 3, C);
        F x = normalize(dat ? "before_RG.1" : "patch_embed.norm", skip, n);
        for (int i = 0; i < 6; i++) {
            Scope group(*this);
            string layer = "layers." + to_string(i) + ".";
            string p = layer + (dat ? "" : "residual_group.");
            F y = temp(n * C);
            GPU(cudaMemcpyAsync(y, x, n * C * sizeof(float), cudaMemcpyDeviceToDevice));
            for (int j = 0; j < 6; j++) {
                bool shift = dat ? (j % 4 == (i % 2 ? 0 : 2)) : j % 2 == 1;
                block(p + "blocks." + to_string(j) + ".", y, shift, j % 2 == 1, false);
            }
            if (!dat)
                block(p + "overlap_attn.", y, false, false, true);
            residual K(n * C)(x, conv(layer + "conv", y, C, C), n * C);
        }
        residual K(n * C)(skip, conv("conv_after_body", normalize("norm", x, n), C, C), n * C);
        F up = conv("conv_before_upsample.0", skip, C, 64, Leaky);
        for (int f = 1; f <= 2; f *= 2) {
            F y = temp(n * f * f * 256);
            Scope scratch(*this);
            F a = conv(f == 1 ? "upsample.0" : "upsample.2", up, 64, 256, Linear, f);
            shuffle2 K(n * f * f * 256)(a, y, W * f, n * f * f);
            up = y;
        }
        F out = conv("conv_last", up, 64, 3, Linear, 4);
        pack K(w * h * 48)(out, bytes, w, h, W);
        GPU(cudaGetLastError());
        GPU(cudaMemcpy(dst, bytes, w * h * 48, cudaMemcpyDeviceToHost));
    }
};

extern "C" __declspec(dllexport) void *transformer_create(const Byte *bytes, size_t size, int w, int h,
                                                          int batch) {
    try {
        if (batch != 1)
            return nullptr;
        auto m = make_unique<Model>();
        m->init(bytes, size, w, h);
        return m.release();
    } catch (const exception &e) {
        fprintf(stderr, "Transformer load: %s\n", e.what());
        return nullptr;
    }
}
extern "C" __declspec(dllexport) void *transformer_create_pth(const char *path, int w, int h) {
    try {
        auto bytes = read_transformer_pth(path);
        return transformer_create(bytes.data(), bytes.size(), w, h, 1);
    } catch (const exception &e) {
        fprintf(stderr, "Transformer PTH: %s\n", e.what());
        return nullptr;
    }
}
extern "C" __declspec(dllexport) int transformer_run(void *ptr, const Byte *src, Byte *out, int batch) {
    try {
        if (batch != 1)
            return 0;
        static_cast<Model *>(ptr)->run(src, out);
        return 1;
    } catch (const exception &e) {
        fprintf(stderr, "Transformer inference: %s\n", e.what());
        return 0;
    }
}
extern "C" __declspec(dllexport) void transformer_free(void *ptr) { delete static_cast<Model *>(ptr); }
} // namespace transformer
