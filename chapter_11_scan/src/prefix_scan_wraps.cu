#include "prefix_scan_wraps.cuh"
#include <cstdio>

bool prefix_scan(const float* h_in, float* h_out, unsigned int N, ScanAlgo_type algo)
{
    if (N == 0 || N > SEGSIZE)
    {
        fprintf(stderr, "prefix_scan: N must be in [1, %d] (single block), got %u\n", SEGSIZE, N);
        return false;
    }
    const size_t bytes = N * sizeof(float);

    // device memory
    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc((void**)&d_in, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_out, bytes));

    // host -> device
    CUDA_CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));

    // one block of SEGSIZE threads: blockDim.x must match the shared array size
    switch (algo)
    {
        case ScanAlgo_type::NAIVE:
            scan_prefiex_sum<<<1, SEGSIZE>>>(d_in, d_out, N);
            break;
        case ScanAlgo_type::DOUBLE_BUFF:
            doubleBuff_scan_prefiex_sum<<<1, SEGSIZE>>>(d_in, d_out, N);
            break;
        case ScanAlgo_type::WARP_SCAN:
            scan_prefx_sum_warp<<<1, SEGSIZE>>>(d_in, d_out, N);
            break;
    }
    CUDA_CHECK_LAST(true);

    // device -> host
    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    return true;
}
