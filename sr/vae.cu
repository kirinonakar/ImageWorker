#include <array>
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cudnn.h>
#include <map>

namespace {
// Convert contiguous NCHW/NCDHW activations and OIHW/OIDHW filters to channels last.
template <class T, class U> __global__ void transpose(const T *src, U *dst, int pixels, int channels) {
    __shared__ U tile[32][33];
    constexpr bool restore = sizeof(U) == sizeof(float);
    int c = (restore ? blockIdx.x : blockIdx.y) * 32;
    int p = (restore ? blockIdx.y : blockIdx.x) * 32;
    int x = threadIdx.x, y = threadIdx.y;
    int base = blockIdx.z * channels * pixels;
    for (int i = y; i < 32; i += 8)
        if (p + x < pixels && c + i < channels)
            tile[i][x] = U(src[base + (c + i) * pixels + p + x]);
    __syncthreads();
    for (int i = y; i < 32; i += 8)
        if (p + i < pixels && c + x < channels)
            dst[base + (p + i) * channels + c + x] = tile[x][i];
}

void check(cudnnStatus_t status) {
    if (status != CUDNN_STATUS_SUCCESS)
        throw status;
}

struct Desc {
    cudnnBackendDescriptor_t ptr{};
    Desc(cudnnBackendDescriptorType_t type) { check(cudnnBackendCreateDescriptor(type, &ptr)); }
    Desc(const Desc &) = delete;
    ~Desc() { cudnnBackendDestroyDescriptor(ptr); }
    void set(cudnnBackendAttributeName_t name, cudnnBackendAttributeType_t type, const void *v, int count = 1) {
        check(cudnnBackendSetAttribute(ptr, name, type, count, v));
    }
    void link(cudnnBackendAttributeName_t name, const Desc &v) {
        set(name, CUDNN_TYPE_BACKEND_DESCRIPTOR, &v.ptr);
    }
    void finish() { check(cudnnBackendFinalize(ptr)); }
};

void tensor(Desc &desc, int64_t id, cudnnDataType_t type, int rank, int64_t *dims) {
    int64_t strides[5] = {0, 1}, size = dims[1], alignment = 16;
    for (int i = rank - 1; i >= 2; --i) {
        strides[i] = size;
        size *= dims[i];
    }
    strides[0] = size;
    desc.set(CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, &id);
    desc.set(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, &type);
    desc.set(CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, dims, rank);
    desc.set(CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, strides, rank);
    desc.set(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, &alignment);
    bool virt = true;
    if (id == 4)
        desc.set(CUDNN_ATTR_TENSOR_IS_VIRTUAL, CUDNN_TYPE_BOOLEAN, &virt);
    desc.finish();
}

using Shape = std::array<int, 8>;
struct Plan {
    Desc plan{CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR};
    bool ready = false;
    int64_t workspace = 0;
    void build(cudnnHandle_t handle, const Shape &shape) {
        auto [n, d, h, w, ic, oc, stride, pad] = shape;
        int64_t spatial = d ? 3 : 2;
        int oh = (h + 2 * pad - 3) / stride + 1, ow = (w + 2 * pad - 3) / stride + 1;
        int64_t input[] = {n, ic, d, h, w}, weight[] = {oc, ic, 3, 3, 3}, output[] = {n, oc, d - 2, oh, ow};
        if (!d) {
            input[2] = h;
            input[3] = w;
            output[2] = oh;
            output[3] = ow;
        }
        Desc x(CUDNN_BACKEND_TENSOR_DESCRIPTOR), k(CUDNN_BACKEND_TENSOR_DESCRIPTOR),
            y(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
        tensor(x, 1, CUDNN_DATA_HALF, spatial + 2, input);
        tensor(k, 2, CUDNN_DATA_HALF, spatial + 2, weight);
        tensor(y, 3, CUDNN_DATA_FLOAT, spatial + 2, output);

        // The virtual FP32 output and fused identity permit FP16 inputs with
        // FP32 storage. A standalone legacy convolution rounds to FP16.
        Desc tmp(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
        tensor(tmp, 4, CUDNN_DATA_FLOAT, spatial + 2, output);
        Desc conv(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR);
        int64_t pads[] = {0, pad, pad}, strides[] = {1, stride, stride}, dilation[] = {1, 1, 1};
        auto fp32 = CUDNN_DATA_FLOAT;
        auto mode = CUDNN_CROSS_CORRELATION;
        conv.set(CUDNN_ATTR_CONVOLUTION_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, &fp32);
        conv.set(CUDNN_ATTR_CONVOLUTION_CONV_MODE, CUDNN_TYPE_CONVOLUTION_MODE, &mode);
        conv.set(CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, CUDNN_TYPE_INT64, &spatial);
        conv.set(CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, CUDNN_TYPE_INT64, pads + (!d), spatial);
        conv.set(CUDNN_ATTR_CONVOLUTION_POST_PADDINGS, CUDNN_TYPE_INT64, pads + (!d), spatial);
        conv.set(CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES, CUDNN_TYPE_INT64, strides + (!d), spatial);
        conv.set(CUDNN_ATTR_CONVOLUTION_DILATIONS, CUDNN_TYPE_INT64, dilation, spatial);
        conv.finish();

        Desc op(CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR);
        op.link(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X, x);
        op.link(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W, k);
        op.link(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y, tmp);
        op.link(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC, conv);
        op.finish();
        Desc identity(CUDNN_BACKEND_POINTWISE_DESCRIPTOR);
        auto id = CUDNN_POINTWISE_IDENTITY;
        identity.set(CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, &id);
        identity.set(CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_TYPE_DATA_TYPE, &fp32);
        identity.finish();
        Desc cast(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR);
        cast.link(CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR, identity);
        cast.link(CUDNN_ATTR_OPERATION_POINTWISE_XDESC, tmp);
        cast.link(CUDNN_ATTR_OPERATION_POINTWISE_YDESC, y);
        cast.finish();
        Desc graph(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
        graph.set(CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, &handle);
        cudnnBackendDescriptor_t ops[] = {op.ptr, cast.ptr};
        graph.set(CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, ops, 2);
        graph.finish();
        Desc heur(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
        auto instant = CUDNN_HEUR_MODE_A;
        heur.link(CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, graph);
        heur.set(CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, &instant);
        heur.finish();
        Desc config(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
        int64_t count = 0;
        check(cudnnBackendGetAttribute(heur.ptr, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1, &count, &config.ptr));
        if (!count)
            return;
        plan.set(CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, &handle);
        plan.link(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, config);
        plan.finish();
        check(cudnnBackendGetAttribute(plan.ptr, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64, 1,
                                       &count, &workspace));
        ready = count == 1;
    }
};

struct State {
    cudnnHandle_t handle{};
    std::map<Shape, Plan> cache;
    int device = -1;
    bool ready = cudaGetDevice(&device) == cudaSuccess && cudnnGetCudartVersion() / 1000 == 13 &&
                 cudnnCreate(&handle) == 0;
    ~State() {
        cache.clear();
        if (handle)
            cudnnDestroy(handle);
    }
};
} // namespace

extern "C" __declspec(dllexport) bool iw_vae_conv_v1(cudaStream_t stream, const float *input,
                                                     const void *weight, float *output, bool f32, int n, int d,
                                                     int h, int w, int ic, int oc, int stride, int pad, void *x,
                                                     void *k, void *scratch, size_t bytes) try {
    static thread_local State s;
    int device;
    if (!s.ready || cudaGetDevice(&device) != cudaSuccess || device != s.device)
        return false;
    check(cudnnSetStream(s.handle, stream));
    Shape shape{n, d, h, w, ic, oc, stride, pad};
    if (s.cache.size() >= 256)
        s.cache.clear();
    auto [it, fresh] = s.cache.try_emplace(shape);
    auto &plan = it->second;
    // Cache rejected shapes as well so fallback does not repeat expensive planning.
    if (fresh)
        plan.build(s.handle, shape);
    if (!plan.ready || plan.workspace > (8 << 20))
        return false;
    const int pixels = (d ? d : 1) * h * w, taps = d ? 27 : 9;
    int positions = ((h + 2 * pad - 3) / stride + 1) * ((w + 2 * pad - 3) / stride + 1) * (d ? d - 2 : 1);
    if (size_t(n) * positions * oc * sizeof(float) + (8 << 20) != bytes)
        return false;
    float *y = (float *)((char *)scratch + (8 << 20));
    int64_t ids[] = {1, 2, 3};
    void *buffers[] = {x, k, y};
    Desc pack(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    pack.set(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, ids, 3);
    pack.set(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, buffers, 3);
    pack.set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, &scratch);
    pack.finish();
    dim3 block(32, 8), grid((pixels + 31) / 32, (ic + 31) / 32, n), filters(1, (ic + 31) / 32, oc);
    transpose<<<grid, block, 0, stream>>>(input, (half *)x, pixels, ic);
    if (f32)
        transpose<<<filters, block, 0, stream>>>((const float *)weight, (half *)k, taps, ic);
    else
        transpose<<<filters, block, 0, stream>>>((const half *)weight, (half *)k, taps, ic);
    check(cudnnBackendExecute(s.handle, plan.plan.ptr, pack.ptr));
    dim3 restore((positions + 31) / 32, (oc + 31) / 32, n);
    transpose<<<restore, block, 0, stream>>>(y, output, oc, positions);
    if (fresh && std::getenv("IW_VAE_TRACE"))
        fprintf(stderr, "VAE %dD OK %dx%dx%d %d->%d\n", d ? 3 : 2, w, h, d, ic, oc);
    return true;
} catch (cudnnStatus_t status) {
    if (std::getenv("IW_VAE_TRACE"))
        fprintf(stderr, "VAE: %s\n", cudnnGetErrorString(status));
    return false;
} catch (...) {
    return false;
}
