// Optional RTX 50-series operator regression for tests/check-sage-fp4.ps1.
// Compile once with the pinned original headers and once with the installed patch.
// The two executables must emit the same FP32 output bytes (including GQA,
// unequal lengths, FP16/FP32, padded channels, and a split-head tail).
#include "sage_kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace sd_cuda::sage;

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 2; } } while (0)

template<class T> __global__ void fill_input(T* ptr, int count, unsigned seed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned v = unsigned(i) * 747796405U + 2891336453U + seed;
    v = ((v >> ((v >> 28) + 4)) ^ v) * 277803737U;
    v = (v >> 22) ^ v;
    ptr[i] = T(float(int(v >> 8) - 8388608) / 4194304.f);
}

int main(int argc, char** argv) {
    if (argc != 10) {
        std::fprintf(stderr, "usage: check dim query keys heads kvheads batch fp16 repeats output\n");
        return 1;
    }
    const int d=std::atoi(argv[1]), nq=std::atoi(argv[2]), nk=std::atoi(argv[3]);
    const int h=std::atoi(argv[4]), hk=std::atoi(argv[5]), b=std::atoi(argv[6]), repeats=std::atoi(argv[8]);
    const bool fp16=std::atoi(argv[7])!=0;
    if (d < 1 || d > 128 || nq < 1 || nk < 1 || h < 1 || hk < 1 || h % hk != 0 || b < 1 || repeats < 1) return 1;
    const int64_t Q=int64_t(nq)*h*d*b, K=int64_t(nk)*hk*d*b;
    if (Q > 0x7fffffffu - 256 || K > 0x7fffffffu - 256) return 1;
    void *q=nullptr, *k=nullptr, *v=nullptr;
    float* out=nullptr;
    CHECK(cudaMalloc(&q, size_t(Q)*(fp16 ? 2 : 4)));
    CHECK(cudaMalloc(&k, size_t(K)*(fp16 ? 2 : 4)));
    CHECK(cudaMalloc(&v, size_t(K)*(fp16 ? 2 : 4)));
    CHECK(cudaMalloc(&out, size_t(Q)*sizeof(float)));
    // Initialize output to NaN so a missed write cannot pass a byte comparison.
    CHECK(cudaMemset(out, 0xff, size_t(Q)*sizeof(float)));
    auto fill = [fp16](void* ptr, int count, int seed) {
        if (fp16) fill_input<<<(count+255)/256,256>>>(static_cast<half*>(ptr), count, seed);
        else      fill_input<<<(count+255)/256,256>>>(static_cast<float*>(ptr), count, seed);
    };
    fill(q,static_cast<int>(Q),100); fill(k,static_cast<int>(K),200); fill(v,static_cast<int>(K),300);
    Problem p;
    p.q={q,fp16,d,int64_t(nq)*d,int64_t(nq)*d*h};
    p.k={k,fp16,d,int64_t(nk)*d,int64_t(nk)*d*hk};
    // Strided V, in the layout used by MiniMax-H3.
    p.v={v,fp16,d*hk,d,int64_t(nk)*d*hk};
    p.out=out; p.head_dim=d; p.lq=nq; p.lk=nk; p.hq=h; p.hk=hk; p.batch=b; p.scale=1.f/std::sqrt(float(d));
    const Workspace work(p,Kernel::Fp4);
    char* scratch=nullptr;
    CHECK(cudaMalloc(&scratch,work.size));
    cudaEvent_t start, end;
    CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&end));
    std::vector<float> elapsed;
    for (int i=-2;i<repeats;++i) {
        CHECK(cudaEventRecord(start));
        const bool ok = d<=64 ? run_fp4<64>(nullptr,p,scratch,work) : run_fp4<128>(nullptr,p,scratch,work);
        if (!ok) return 3;
        CHECK(cudaEventRecord(end)); CHECK(cudaEventSynchronize(end));
        float ms=0.f;
        CHECK(cudaEventElapsedTime(&ms,start,end));
        if (i>=0) elapsed.push_back(ms);
    }
    std::sort(elapsed.begin(),elapsed.end());
    std::printf("d=%d q/k=%d/%d heads=%d/%d b=%d fp%d %.3f ms (median of %d), %.1f MiB workspace\n",
                d,nq,nk,h,hk,b,fp16 ? 16 : 32,elapsed[elapsed.size()/2],repeats,work.size/1048576.0);
    std::vector<float> host(size_t(std::min<int64_t>(Q, 1<<20)));
    FILE* fp=std::fopen(argv[9],"wb"); if (!fp) return 4;
    for (size_t offset=0;offset<size_t(Q);offset+=host.size()) {
        const size_t n=std::min(host.size(),size_t(Q)-offset);
        CHECK(cudaMemcpy(host.data(),out+offset,n*sizeof(float),cudaMemcpyDeviceToHost));
        for (size_t j=0;j<n;++j) if(!std::isfinite(host[j])) { std::fprintf(stderr,"nonfinite output\n"); return 5; }
        if(std::fwrite(host.data(),sizeof(float),n,fp)!=n) return 6;
    }
    return std::fclose(fp) ? 6 : 0;
}

