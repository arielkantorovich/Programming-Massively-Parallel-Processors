#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

/** @brief Abort with file:line and the CUDA error string if err != cudaSuccess. */
inline void cudaCheck(cudaError_t err, const char* file, int line)
{
    if (err != cudaSuccess)
    {
        fprintf(stderr, "CUDA error at %s:%d: %s (%s)\n",
                file, line, cudaGetErrorString(err), cudaGetErrorName(err));
        exit(EXIT_FAILURE);
    }
}

/** @brief Wrap any CUDA runtime call: CUDA_CHECK(cudaMalloc(...)); */
#define CUDA_CHECK(call) cudaCheck((call), __FILE__, __LINE__)

/**
 * @brief Check a kernel launch. Launch errors are always checked.
 * Execution errors need a synchronize, so that part runs only when `sync` is true
 * (pass the `debug` flag to avoid blocking the CPU in release runs).
 */
#define CUDA_CHECK_LAST(sync)                                   \
    do {                                                        \
        CUDA_CHECK(cudaGetLastError());                         \
        if (sync) CUDA_CHECK(cudaDeviceSynchronize());          \
    } while (0)
