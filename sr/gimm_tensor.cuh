#pragma once
#include "check.cuh"
#include <algorithm>
#include <climits>
#include <cublas_v2.h>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

// Small contiguous FP32 tensor primitives used by GIMM. All kernels and
// allocations use one stream in the isolated video worker.
namespace gimm {
cudaStream_t stream = cudaStreamPerThread;
using I = int;
using S = std::string;
using Shape = std::vector<I>;
void require(bool ok, const S &msg = "GIMM shape mismatch") {
    if (!ok)
        throw std::runtime_error(msg);
}
template <class V> std::shared_ptr<V> device(size_t n) {
    V *ptr;
    GPU(cudaMallocAsync(&ptr, n * sizeof(V), stream));
    return std::shared_ptr<V>(ptr, [](V *p) { cudaFreeAsync(p, stream); });
}
template <class F> __global__ void run(int count, F f) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        f(i);
}
template <class F> void each(int n, F f) {
    run<<<(n + 255) / 256, 256, 0, stream>>>(n, f);
}
#define DEVICE [=] __device__(int i)
I count(const Shape &s) {
    int64_t n = 1;
    for (int d : s) {
        require(d > 0 && (n *= d) <= INT_MAX, "GIMM tensor too large");
    }
    return int(n);
}
struct Layout {
    int dims = 0, stride[8] = {}, size[8] = {};
    __device__ int offset(int i) const {
        int off = 0;
        for (int j = dims - 1; j >= 0; j--) {
            off += i % size[j] * stride[j];
            i /= size[j];
        }
        return off;
    }
};
// Transpose contiguous matrix batches without strided global reads.
__global__ void transpose_tiles(float *out, const float *in, int h, int w, int across, int tiles) {
    __shared__ float tile[32][33];
    int base = blockIdx.x / tiles * h * w;
    int x = blockIdx.x % across * 32, y = (blockIdx.x % tiles) / across * 32;
    int u = threadIdx.x, v = threadIdx.y;
    for (int j = v; j < 32; j += 8)
        if (x + u < w && y + j < h)
            tile[j][u] = in[base + (y + j) * w + x + u];
    __syncthreads();
    for (int j = v; j < 32; j += 8)
        if (x + j < w && y + u < h)
            out[base + (x + j) * h + y + u] = tile[u][j];
}
struct T {
    Shape shape;
    std::shared_ptr<float> storage;
    T() = default;
    explicit T(Shape s) : shape(s), storage(device<float>(count(s))) {}
    float *data() const { return storage.get(); }
    bool defined() const { return data() != nullptr; }
    int rank() const { return int(shape.size()); }
    int size(int d) const { return shape.at(d < 0 ? rank() + d : d); }
    int numel() const { return count(shape); }
    int inner(int d) const {
        return std::accumulate(shape.begin() + d + 1, shape.end(), 1, std::multiplies<int>());
    }
    T reshape(Shape s) const {
        auto it = std::find(s.begin(), s.end(), -1);
        if (it != s.end()) {
            *it = 1;
            *it = numel() / count(s);
        }
        require(count(s) == numel(), "GIMM reshape mismatch");
        T y = *this;
        y.shape = s;
        return y;
    }
    T flatten(int start, int end = -1) const {
        auto s = shape;
        if (end < 0)
            end += rank();
        s.erase(s.begin() + start + 1, s.begin() + end + 1);
        s[start] = -1;
        return reshape(s);
    }
    T permute(Shape axes) const {
        Layout l;
        l.dims = rank();
        Shape s;
        for (int j = 0; j < rank(); j++) {
            s.push_back(l.size[j] = size(axes[j]));
            l.stride[j] = inner(axes[j]);
        }
        T y(s);
        auto a = data(), b = y.data();
        each(numel(), DEVICE { b[i] = a[l.offset(i)]; });
        return y;
    }
    T transpose(int a, int b) const {
        if (b == a + 1 && (size(a) == 1 || size(b) == 1)) {
            auto s = shape;
            std::swap(s[a], s[b]);
            return reshape(s);
        }
        if (a == rank() - 2 && b == rank() - 1 && size(a) >= 16 && size(b) >= 16) {
            int h = size(a), w = size(b), across = (w + 31) / 32, tiles = across * ((h + 31) / 32);
            auto s = shape;
            std::swap(s[a], s[b]);
            T y(s);
            transpose_tiles<<<numel() / (w * h) * tiles, dim3(32, 8), 0, stream>>>(
                y.data(), data(), h, w, across, tiles);
            return y;
        }
        Shape axes(rank());
        std::iota(axes.begin(), axes.end(), 0);
        std::swap(axes[a], axes[b]);
        return permute(axes);
    }
    T slice(int d, int start, int end = INT_MAX) const {
        int len = size(d);
        if (start < 0)
            start += len;
        if (end < 0)
            end += len;
        end = std::min(end, len);
        require(start >= 0 && start < end);
        auto s = shape;
        s[d] = end - start;
        T out(s);
        int step = inner(d), n = s[d] * step;
        auto a = data(), b = out.data();
        each(out.numel(), DEVICE { b[i] = a[i / n * len * step + start * step + i % n]; });
        return out;
    }
    std::vector<T> chunk(int n, int d) const {
        int step = size(d) / n;
        std::vector<T> out;
        for (int i = 0; i < n; i++)
            out.push_back(slice(d, i * step, (i + 1) * step));
        return out;
    }
    T expand(Shape s) const;
    T softmax(int axis) const;
    T sum(int axis, bool keep = false) const;
    T mean(int axis, bool keep = false) const;
    T square() const;
    T abs() const;
    T sqrt() const;
    T sin() const;
    T reciprocal() const;
    T clamp_min(float v) const;
};
T cat(const std::vector<T> &inputs, int d) {
    auto s = inputs.front().shape;
    if (d < 0)
        d += int(s.size());
    s[d] = 0;
    for (auto &x : inputs) {
        for (int j = 0; j < x.rank(); j++)
            require(j == d || x.size(j) == s[j], "GIMM concat mismatch");
        s[d] += x.size(d);
    }
    T y(s);
    int off = 0, step = y.inner(d) * s[d];
    for (auto &x : inputs) {
        int n = x.inner(d) * x.size(d);
        auto a = x.data(), b = y.data();
        each(x.numel(), DEVICE { b[i / n * step + off + i % n] = a[i]; });
        off += n;
    }
    return y;
}
Layout broadcast(T x, Shape out) {
    Layout l;
    l.dims = int(out.size());
    for (int j = 0; j < l.dims; j++) {
        int k = j + x.rank() - l.dims;
        l.size[j] = out[j];
        if (k >= 0 && x.size(k) != 1) {
            require(x.size(k) == out[j], "GIMM broadcast mismatch");
            l.stride[j] = x.inner(k);
        }
    }
    return l;
}
T T::expand(Shape s) const {
    for (int j = 0; j < rank(); j++)
        if (s[j] == -1)
            s[j] = size(j);
    if (s == shape)
        return *this;
    T y(s);
    auto a = data(), b = y.data();
    auto l = broadcast(*this, s);
    each(y.numel(), DEVICE { b[i] = a[l.offset(i)]; });
    return y;
}
template <class F> T unary(T x, F f) {
    T y(x.shape);
    auto a = x.data(), b = y.data();
    each(x.numel(), DEVICE { b[i] = f(a[i]); });
    return y;
}
template <class F> T binary(T x, T y, F f) {
    int n = std::max(x.rank(), y.rank());
    Shape s(n);
    for (int j = 0; j < n; j++)
        s[j] = std::max(j < x.rank() ? x.size(-1 - j) : 1, j < y.rank() ? y.size(-1 - j) : 1);
    std::reverse(s.begin(), s.end());
    T z(s);
    auto a = x.data(), b = y.data(), c = z.data();
    auto u = broadcast(x, s), v = broadcast(y, s);
    bool ax = x.shape == s, by = y.shape == s;
    each(z.numel(), DEVICE { c[i] = f(a[ax ? i : u.offset(i)], b[by ? i : v.offset(i)]); });
    return z;
}
#define BINARY(op)                                                                                           \
    T operator op(T x, T y) {                                                                                \
        return binary(x, y, [] __device__(float a, float b) { return a op b; });                             \
    }                                                                                                        \
    T operator op(T x, float b) {                                                                            \
        return unary(x, [=] __device__(float a) { return a op b; });                                         \
    }                                                                                                        \
    T operator op(float a, T y) {                                                                            \
        return unary(y, [=] __device__(float b) { return a op b; });                                         \
    }
BINARY(+)
BINARY(-)
BINARY(*)
BINARY(/)
#undef BINARY
T operator-(T x) {
    return x * (-1.f);
}
T T::abs() const {
    return unary(*this, [] __device__(float a) { return fabsf(a); });
}
T T::sin() const {
    return unary(*this, [] __device__(float a) { return sinf(a); });
}
T T::square() const {
    return *this * *this;
}
T T::sqrt() const {
    return unary(*this, [] __device__(float a) { return sqrtf(a); });
}
T T::reciprocal() const {
    return 1.f / *this;
}
T T::clamp_min(float v) const {
    return unary(*this, [=] __device__(float a) { return fmaxf(v, a); });
}
T relu(T x) {
    return x.clamp_min(0);
}
T leaky_relu(T x, float v) {
    return unary(x, [=] __device__(float a) { return a >= 0 ? a : a * v; });
}
T gelu(T x) {
    return unary(x, [] __device__(float a) { return .5f * a * (1 + erff(a * .70710678f)); });
}
T sigmoid(T x) {
    return unary(x, [] __device__(float a) { return 1.f / (1.f + expf(-a)); });
}
T tanh(T x) {
    return unary(x, [] __device__(float a) { return tanhf(a); });
}
T T::sum(int axis, bool keep) const {
    int step = inner(axis), n = size(axis);
    Shape s = shape;
    if (keep)
        s[axis] = 1;
    else
        s.erase(s.begin() + axis);
    T y(s);
    auto a = data(), b = y.data();
    each(
        y.numel(), DEVICE {
            float v = 0;
            for (int j = 0; j < n; j++)
                v += a[(i / step * n + j) * step + i % step];
            b[i] = v;
        });
    return y;
}
T T::mean(int axis, bool keep) const {
    return sum(axis, keep) / float(size(axis));
}
__global__ void normalize_rows(const float *a, float *b, int n, int step) {
    __shared__ float buf[256];
    int t = threadIdx.x;
    int start = blockIdx.x / step * n * step + blockIdx.x % step;
    float v = -3.4028234e38f;
    for (int j = t; j < n; j += blockDim.x)
        v = fmaxf(v, a[start + j * step]);
    buf[t] = v;
    __syncthreads();
    for (int k = blockDim.x / 2; k; k /= 2) {
        if (t < k)
            buf[t] = fmaxf(buf[t], buf[t + k]);
        __syncthreads();
    }
    float m = buf[0];
    __syncthreads();
    v = 0;
    for (int j = t; j < n; j += blockDim.x) {
        float e = expf(a[start + j * step] - m);
        b[start + j * step] = e;
        v += e;
    }
    buf[t] = v;
    __syncthreads();
    for (int k = blockDim.x / 2; k; k /= 2) {
        if (t < k)
            buf[t] += buf[t + k];
        __syncthreads();
    }
    for (int j = t; j < n; j += blockDim.x)
        b[start + j * step] /= buf[0];
}
T T::softmax(int axis) const {
    T y(shape);
    int n = size(axis);
    normalize_rows<<<numel() / n, n <= 32 ? 32 : 256, 0, stream>>>(data(), y.data(), n, inner(axis));
    return y;
}
cublasHandle_t blas;
cudnnHandle_t dnn;
// cuBLAS uses column-major matrices. Reverse the operands and dimensions
// to multiply contiguous row-major batches. A zero stride shares weights.
T mm(T x, T y, bool trans = false, float alpha = 1) {
    int m = x.size(-2), k = x.size(-1), n = y.size(trans ? -2 : -1);
    int a = x.numel() / (m * k), b = y.numel() / (k * n);
    require(y.size(trans ? -1 : -2) == k && (a == b || a == 1 || b == 1), "GIMM matmul mismatch");
    auto s = a < b ? y.shape : x.shape;
    s[s.size() - 2] = m;
    s.back() = n;
    T z(s);
    float zero = 0;
    require(cublasSgemmStridedBatched(blas, trans ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                                      y.data(), trans ? k : n, b == 1 ? 0 : n * k, x.data(), k,
                                      a == 1 ? 0 : m * k, &zero, z.data(), n, m * n,
                                      std::max(a, b)) == CUBLAS_STATUS_SUCCESS,
            "GIMM GEMM failed");
    return z;
}
void convolve(const void *x, const void *w, void *z, int n, int c, int h, int width, int out, int kh,
              int kw, int stride, int ph, int pw, int groups, bool packed) {
    int oh = (h + 2 * ph - kh) / stride + 1, ow = (width + 2 * pw - kw) / stride + 1;
    auto format = packed ? CUDNN_TENSOR_NHWC : CUDNN_TENSOR_NCHW;
    auto type = packed ? CUDNN_DATA_HALF : CUDNN_DATA_FLOAT;
    cudnnTensorDescriptor_t a, b;
    cudnnFilterDescriptor_t f;
    cudnnConvolutionDescriptor_t d;
    DNN(cudnnCreateTensorDescriptor(&a));
    DNN(cudnnCreateTensorDescriptor(&b));
    DNN(cudnnCreateFilterDescriptor(&f));
    DNN(cudnnCreateConvolutionDescriptor(&d));
    DNN(cudnnSetTensor4dDescriptor(a, format, type, n, c, h, width));
    DNN(cudnnSetTensor4dDescriptor(b, format, type, n, out, oh, ow));
    DNN(cudnnSetFilter4dDescriptor(f, type, format, out, c / groups, kh, kw));
    DNN(cudnnSetConvolution2dDescriptor(d, ph, pw, stride, stride, 1, 1, CUDNN_CROSS_CORRELATION,
                                        CUDNN_DATA_FLOAT));
    DNN(cudnnSetConvolutionGroupCount(d, groups));
    if (packed)
        DNN(cudnnSetConvolutionMathType(d, CUDNN_TENSOR_OP_MATH));

    auto algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
    size_t bytes = 0;
    if (groups > 1 ||
        cudnnGetConvolutionForwardWorkspaceSize(dnn, a, f, d, b, algo, &bytes) != CUDNN_STATUS_SUCCESS ||
        bytes > (256ull << 20)) {
        algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
        bytes = 0;
    }
    auto tmp = device<unsigned char>(std::max<size_t>(1, bytes));
    float one = 1, zero = 0;
    DNN(cudnnConvolutionForward(dnn, &one, a, x, f, w, d, algo, tmp.get(), bytes, &zero, b, z));
    cudnnDestroyTensorDescriptor(a);
    cudnnDestroyTensorDescriptor(b);
    cudnnDestroyFilterDescriptor(f);
    cudnnDestroyConvolutionDescriptor(d);
}
T convolution(T x, T w, T bias, int stride, int ph, int pw, int groups) {
    int n = x.size(0), c = x.size(1), h = x.size(2), width = x.size(3), out = w.size(0), kh = w.size(2),
        kw = w.size(3);
    require(c == w.size(1) * groups, "GIMM convolution channels");
    int oh = (h + 2 * ph - kh) / stride + 1, ow = (width + 2 * pw - kw) / stride + 1;
    T z({n, out, oh, ow});
    convolve(x.data(), w.data(), z.data(), n, c, h, width, out, kh, kw, stride, ph, pw, groups, false);
    if (bias.defined()) {
        auto p = z.data(), q = bias.data();
        each(z.numel(), DEVICE { p[i] += q[i / (oh * ow) % out]; });
    }
    return z;
}
} // namespace gimm
