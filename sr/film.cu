// FILM midpoint network for the hash-checked film_net_fp32.pt.
// All operators run on one CUDA stream. Async frees follow the last use.
#include "check.cuh"
#include "scene_cut.h"
#include "zip.h"
#include <array>
#include <cstdio>
#include <cuda_fp16.h>
#include <fcntl.h>
#include <io.h>
#include <memory>
#include <string>
#include <vector>

namespace {
using namespace std;
using Byte = unsigned char;
void check(bool ok, const char *msg) {
    if (!ok)
        throw runtime_error(msg);
}

template <class T> shared_ptr<T> device(size_t count) {
    T *ptr;
    GPU(cudaMallocAsync(&ptr, count * sizeof(T), 0));
    return shared_ptr<T>(ptr, [](T *p) { cudaFreeAsync(p, 0); });
}

__host__ __device__ int pitch(int c) { return (c + 7) & ~7; }
struct Image {
    int w, h, c;
    shared_ptr<half> storage;
    Image() : w(0), h(0), c(0) {}
    Image(int w, int h, int c) : w(w), h(h), c(c), storage(device<half>(size_t(w) * h * pitch(c))) {}
    half *data() const { return storage.get(); }
    int size() const { return w * h * pitch(c); }
};
struct Features {
    array<Image, 7> rgb, f;
};
using Flow = shared_ptr<float2>;
using Flows = array<Flow, 5>;

__global__ void unpack_rgb(half *dst, const Byte *rgb, int w, int h, int width, int height) {
    int p = blockIdx.x * 256 + threadIdx.x;
    if (p >= w * h)
        return;
    int x = p % w - (w - width) / 2, y = p / w - (h - height) / 2;
    bool valid = x >= 0 && y >= 0 && x < width && y < height;
    for (int c = 0; c < 8; c++)
        dst[p * 8 + c] = __float2half(valid && c < 3 ? rgb[(y * width + x) * 3 + c] / 255.f : 0.f);
}
__global__ void pack_rgb(Byte *dst, const half *x, int w, int h, int width, int height) {
    int p = blockIdx.x * 256 + threadIdx.x;
    if (p >= width * height)
        return;
    int i = ((p / width + (h - height) / 2) * w + p % width + (w - width) / 2) * 8;
    for (int c = 0; c < 3; c++)
        dst[3 * p + c] = __float2uint_rn(255.f * __saturatef(__half2float(x[i + c])));
}
__global__ void bias_relu(half *dst, const float *bias, int count, int c, bool relu) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    float v = __half2float(dst[i]) + bias[i % c];
    dst[i] = __float2half(relu && v < 0 ? v * 0.2f : v);
}
__global__ void pool2(half *dst, const half *x, int count, int w, int c) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    int p = i / c, j = ((p / w) * 4 * w + (p % w) * 2) * c + i % c;
    int stride = 2 * w * c;
    dst[i] = __float2half((__half2float(x[j]) + __half2float(x[j + c]) + __half2float(x[j + stride]) +
                           __half2float(x[j + stride + c])) *
                          .25f);
}
Image pool(const Image &x) {
    Image y(x.w / 2, x.h / 2, x.c);
    pool2 K(y.size())(y.data(), x.data(), y.size(), y.w, pitch(y.c));
    return y;
}
__global__ void join(half *dst, const half *a, const half *b, int count, int ca, int cb) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    int p = i / pitch(ca + cb), c = i % pitch(ca + cb);
    dst[i] = c < ca ? a[p * pitch(ca) + c] : c < ca + cb ? b[p * pitch(cb) + c - ca] : __float2half(0.f);
}
Image cat(const Image &a, const Image &b) {
    check(a.w == b.w && a.h == b.h, "FILM concat shape");
    Image y(a.w, a.h, a.c + b.c);
    join K(y.size())(y.data(), a.data(), b.data(), y.size(), a.c, b.c);
    return y;
}
// Nearest 2x with an extra zero column and row for the asymmetric 2x2 kernel.
__global__ void expand(half *dst, const half *src, int count, int w, int h, int c) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    int p = i / c, x = p % (2 * w + 1), y = p / (2 * w + 1);
    dst[i] = x < 2 * w && y < 2 * h ? src[(y / 2 * w + x / 2) * c + i % c] : __float2half(0.f);
}
__device__ float lerp1(float a, float b, float t) { return a + (b - a) * t; }
__global__ void warp2(half *dst, const half *src, const float2 *flow, int count, int w, int h, int c) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    int p = i / c;
    float x = fminf(w - 1, fmaxf(0.f, p % w + flow[p].x)), y = fminf(h - 1, fmaxf(0.f, p / w + flow[p].y));
    int ix = int(x), iy = int(y), dx = ix + 1 < w ? c : 0, dy = iy + 1 < h ? w * c : 0;
    auto a = src + (iy * w + ix) * c + i % c;
    dst[i] = __float2half(lerp1(lerp1(a[0], a[dx], x - ix), lerp1(a[dy], a[dy + dx], x - ix), y - iy));
}
Image warp(const Image &x, const Flow &flow) {
    Image y(x.w, x.h, x.c);
    warp2 K(x.size())(y.data(), x.data(), flow.get(), x.size(), x.w, x.h, pitch(x.c));
    return y;
}
__global__ void refine_grid(float2 *dst, const float2 *src, int w, int h) {
    int p = blockIdx.x * 256 + threadIdx.x;
    if (p >= w * h)
        return;
    float x = fmaxf(0.f, (p % w) * .5f - .25f), y = fmaxf(0.f, (p / w) * .5f - .25f);
    int ix = int(x), iy = int(y), dx = ix + 1 < w / 2, dy = iy + 1 < h / 2 ? w / 2 : 0;
    auto a = src + iy * (w / 2) + ix;
    float u = x - ix, v = y - iy;
    dst[p] = make_float2(2 * lerp1(lerp1(a[0].x, a[dx].x, u), lerp1(a[dy].x, a[dy + dx].x, u), v),
                         2 * lerp1(lerp1(a[0].y, a[dx].y, u), lerp1(a[dy].y, a[dy + dx].y, u), v));
}
__global__ void add_residual(float2 *v, float2 *mid, const half *x, int n, bool residual) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    float2 r = make_float2(__half2float(x[8 * i]), __half2float(x[8 * i + 1]));
    if (residual) {
        r.x += v[i].x;
        r.y += v[i].y;
    }
    v[i] = r;
    if (mid)
        mid[i] = make_float2(.5f * r.x, .5f * r.y);
}
__global__ void append_flow(half *dst, const half *src, const float2 *back, const float2 *fwd, int count,
                            int channels) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    int p = i / pitch(channels + 4), c = i % pitch(channels + 4);
    if (c < channels)
        dst[i] = src[p * pitch(channels) + c];
    else {
        float2 a = back[p], b = fwd[p];
        int j = c - channels;
        dst[i] = __float2half(j == 0 ? a.x : j == 1 ? a.y : j == 2 ? b.x : j == 3 ? b.y : 0.f);
    }
}

struct Layer {
    int in, out, k;
    shared_ptr<half> weight;
    shared_ptr<float> bias;
};
struct Network {
    cudnnHandle_t handle{};
    cudnnTensorDescriptor_t input{}, output{};
    cudnnFilterDescriptor_t filter{};
    cudnnConvolutionDescriptor_t conv{};
    size_t space = 0;
    shared_ptr<Byte> workspace;
    Layer layers[41];
    ~Network() {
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
    }
    void init(const Byte *data, size_t len) {
        DNN(cudnnCreate(&handle));
        DNN(cudnnCreateTensorDescriptor(&input));
        DNN(cudnnCreateTensorDescriptor(&output));
        DNN(cudnnCreateFilterDescriptor(&filter));
        DNN(cudnnCreateConvolutionDescriptor(&conv));
        DNN(cudnnSetConvolutionMathType(conv, CUDNN_TENSOR_OP_MATH));
        unique_ptr<zip_t, decltype(&zip_stream_close)> archive(
            zip_stream_open(reinterpret_cast<const char *>(data), len, 0, 'r'), zip_stream_close);
        auto z = archive.get();
        check(z, "FILM archive");
        auto read = [&](int id) {
            string name = "saved_model/data/" + to_string(id);
            check(zip_entry_open(z, name.c_str()) == 0, "Missing FILM weights");
            size_t bytes = zip_entry_size(z);
            vector<float> values(bytes / 4);
            check(bytes && bytes % 4 == 0 && zip_entry_noallocread(z, values.data(), bytes) == bytes,
                  "Invalid FILM tensor");
            zip_entry_close(z);
            return values;
        };
        for (int i = 0; i < 41; i++) {
            auto &l = layers[i];
            auto raw = read(2 * i), bias = read(2 * i + 1);
            l.k = i < 8 ? 3 : i < 28 ? ((i - 8) % 5 < 3 ? 3 : 1) : i == 28 ? 1 : (i - 29) % 3 == 0 ? 2 : 3;
            int area = l.k * l.k;
            l.out = int(bias.size());
            l.in = int(raw.size()) / (area * l.out);
            int ci = pitch(l.in), co = pitch(l.out);
            vector<half> weights(ci * co * area, __float2half(0.f));
            for (int o = 0; o < l.out; o++)
                for (int c = 0; c < l.in; c++)
                    for (int k = 0; k < area; k++)
                        weights[(o * area + k) * ci + c] = __float2half(raw[(o * l.in + c) * area + k]);
            bias.resize(co);
            l.weight = device<half>(weights.size());
            l.bias = device<float>(co);
            GPU(cudaMemcpy(l.weight.get(), weights.data(), weights.size() * 2, cudaMemcpyHostToDevice));
            GPU(cudaMemcpy(l.bias.get(), bias.data(), co * 4, cudaMemcpyHostToDevice));
        }
    }
    void configure(const Layer &l, int w, int h) {
        int ci = pitch(l.in), co = pitch(l.out), pad = l.k == 3;
        DNN(cudnnSetTensor4dDescriptor(input, CUDNN_TENSOR_NHWC, CUDNN_DATA_HALF, 1, ci, h + (l.k == 2),
                                       w + (l.k == 2)));
        DNN(cudnnSetTensor4dDescriptor(output, CUDNN_TENSOR_NHWC, CUDNN_DATA_HALF, 1, co, h, w));
        DNN(cudnnSetFilter4dDescriptor(filter, CUDNN_DATA_HALF, CUDNN_TENSOR_NHWC, co, ci, l.k, l.k));
        DNN(cudnnSetConvolution2dDescriptor(conv, pad, pad, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION,
                                            CUDNN_DATA_FLOAT));
    }
    // Find the largest workspace across every pyramid level before consuming
    // stdin. The same predictor weights are used at several resolutions.
    void prepare(int width, int height) {
        int w = (width + 63) & ~63, h = (height + 63) & ~63;
        auto measure = [&](int id, int level) {
            configure(layers[id], w >> level, h >> level);
            size_t bytes = 0;
            DNN(cudnnGetConvolutionForwardWorkspaceSize(handle, input, filter, conv, output,
                                                        CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM,
                                                        &bytes));
            space = max(space, bytes);
        };
        for (int level = 0; level < 7; level++) {
            for (int j = 0; j <= min(3, level); j++) {
                measure(2 * j, level);
                measure(2 * j + 1, level);
            }
            for (int j = 0; j < 5; j++)
                measure(8 + 5 * max(0, 3 - level) + j, level);
            if (level < 4)
                for (int j = 0; j < 3; j++)
                    measure(29 + 3 * (3 - level) + j, level);
        }
        measure(28, 0);
        workspace = device<Byte>(max(space, size_t(1)));
        GPU(cudaDeviceSynchronize());
    }
    Image apply(const Image &image, int id, bool relu = true) {
        auto &l = layers[id];
        check(image.c == l.in, "FILM convolution shape");
        int ci = pitch(l.in), co = pitch(l.out);
        Image x = image;
        if (l.k == 2) {

            // Last row and column are zero.
            x = Image(image.w * 2 + 1, image.h * 2 + 1, image.c);
            expand K(x.size())(x.data(), image.data(), x.size(), image.w, image.h, ci);
        }
        Image y(x.w - (l.k == 2), x.h - (l.k == 2), l.out);
        configure(l, y.w, y.h);
        float one = 1, zero = 0;
        DNN(cudnnConvolutionForward(handle, &one, input, x.data(), filter, l.weight.get(), conv,
                                    CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, workspace.get(), space,
                                    &zero, output, y.data()));
        bias_relu K(y.size())(y.data(), l.bias.get(), y.size(), co, relu);
        return y;
    }
    Features extract(const Byte *rgb, int width, int height) {
        int w = (width + 63) & ~63, h = (height + 63) & ~63;
        Features result;
        result.rgb[0] = Image(w, h, 3);
        unpack_rgb K(w * h)(result.rgb[0].data(), rgb, w, h, width, height);
        for (int i = 0; i < 7; i++) {
            if (i)
                result.rgb[i] = pool(result.rgb[i - 1]);
            Image x = result.rgb[i];
            for (int j = 0; j < 4 && i + j < 7; j++) {
                if (j)
                    x = pool(x);
                x = apply(apply(x, 2 * j), 2 * j + 1);
                auto &f = result.f[i + j];
                f = f.c ? cat(x, f) : x;
            }
        }
        return result;
    }
    Flows predict(const Features &a, const Features &b) {
        Flows result;
        Flow v;
        for (int i = 6; i >= 0; i--) {
            int w = a.f[i].w, h = a.f[i].h;
            auto next = device<float2>(w * h);
            if (v)
                refine_grid K(w * h)(next.get(), v.get(), w, h);
            auto x = cat(a.f[i], v ? warp(b.f[i], next) : b.f[i]);
            int base = 8 + 5 * max(0, 3 - i);
            for (int j = 0; j < 5; j++)
                x = apply(x, base + j, j < 4);
            if (i < 5)
                result[i] = device<float2>(w * h);
            add_residual K(w * h)(next.get(), i < 5 ? result[i].get() : nullptr, x.data(), w * h, bool(v));
            v = next;
        }
        return result;
    }
    void midpoint(const Features &a, const Features &b, Byte *rgb, int width, int height) {
        auto f = predict(a, b), r = predict(b, a);
        Image x;
        for (int i = 4; i >= 0; i--) {
            auto pair = cat(warp(cat(a.rgb[i], a.f[i]), r[i]), warp(cat(b.rgb[i], b.f[i]), f[i]));
            Image aligned(pair.w, pair.h, pair.c + 4);
            append_flow K(aligned.size())(aligned.data(), pair.data(), r[i].get(), f[i].get(), aligned.size(),
                                          pair.c);
            pair = {};
            if (i == 4) {
                x = aligned;
                continue;
            }
            int base = 29 + 3 * (3 - i);
            auto up = apply(x, base, false);
            x = apply(apply(cat(aligned, up), base + 1), base + 2);
        }
        auto y = apply(x, 28, false);
        pack_rgb K(width * height)(rgb, y.data(), y.w, y.h, width, height);
        GPU(cudaGetLastError());
    }
};
} // namespace

extern "C" __declspec(dllexport) int film_filter(const Byte *data, size_t len, int width, int height) {
    bool started = false;
    try {
        check(width > 0 && height > 0 && width <= 8192 && height <= 8192 &&
                  int64_t((width + 63) & ~63) * ((height + 63) & ~63) <= 4194304,
              "Invalid FILM dimensions");
        cudaMemPool_t pool;
        GPU(cudaDeviceGetDefaultMemPool(&pool, 0));
        uint64_t threshold = UINT64_MAX;
        GPU(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
        Network net;
        net.init(data, len);
        net.prepare(width, height);
        vector<Byte> raw(width * height * 3), last(raw.size());
        auto rgb = device<Byte>(raw.size());
        _setmode(_fileno(stdin), _O_BINARY);
        _setmode(_fileno(stdout), _O_BINARY);
        auto write = [](const auto &frame) {
            check(fwrite(frame.data(), 1, frame.size(), stdout) == frame.size(), "Video encoder closed");
        };
        Features previous;
        unsigned count = 0;
        fprintf(stderr, "FILM cuDNN FP16\n");
        started = true;
        for (;;) {
            size_t n = fread(raw.data(), 1, raw.size(), stdin);
            if (!n && feof(stdin))
                break;
            check(n == raw.size(), "Incomplete FILM frame");
            GPU(cudaMemcpy(rgb.get(), raw.data(), n, cudaMemcpyHostToDevice));
            auto current = net.extract(rgb.get(), width, height);
            if (count && !iw::scene_cut(last.data(), raw.data(), width, height)) {
                net.midpoint(previous, current, rgb.get(), width, height);
                GPU(cudaMemcpy(last.data(), rgb.get(), n, cudaMemcpyDeviceToHost));
            }
            if (count)
                write(last);
            write(raw);
            last.swap(raw);
            previous = move(current);
            ++count;
            if (count == 1 || count % 5 == 0)
                fprintf(stderr, "frame %u\n", count);
        }
        check(count >= 2, "FILM needs at least two frames");
        write(last);
        check(fflush(stdout) == 0, "Video encoder closed");
        if (count % 5)
            fprintf(stderr, "frame %u\n", count);
        return 0;
    } catch (const exception &e) {
        fprintf(stderr, "FILM cuDNN: %s\n", e.what());
        return started ? 1 : 2;
    }
}
