#pragma once
#include <cuda_runtime.h>
#include <cudnn.h>
#include <stdexcept>
#define GPU(x)                                                                                               \
    do {                                                                                                     \
        auto s_ = (x);                                                                                       \
        if (s_)                                                                                              \
            throw std::runtime_error(cudaGetErrorString(s_));                                                \
    } while (0)
#define DNN(x)                                                                                               \
    do {                                                                                                     \
        auto s_ = (x);                                                                                       \
        if (s_)                                                                                              \
            throw std::runtime_error(cudnnGetErrorString(s_));                                               \
    } while (0)
#define K(n) <<<((n)+255)/256,256>>>
