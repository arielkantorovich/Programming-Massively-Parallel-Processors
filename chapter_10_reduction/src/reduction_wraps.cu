#include "reduction_wraps.cuh"
#include <cmath>
#include <iostream>

bool is_single_block(ReductionAlgorithm algo)
{
    return algo != ReductionAlgorithm::Segment && algo != ReductionAlgorithm::Coarse;
}

const char* to_string(ReductionAlgorithm algo)
{
    switch (algo)
    {
    case ReductionAlgorithm::Naive:      return "naive";
    case ReductionAlgorithm::Convergent: return "convergent";
    case ReductionAlgorithm::SharedMem:  return "smem";
    case ReductionAlgorithm::WarpSmem:   return "warp_smem";
    case ReductionAlgorithm::TwoStage:   return "two_stage";
    case ReductionAlgorithm::Segment:    return "segment";
    case ReductionAlgorithm::Coarse:     return "coarse";
    }
    return "unknown";
}

/** @brief number of blocks of the launch (1 for the single-block kernels) */
static unsigned int grid_size(ReductionAlgorithm algo, size_t N, unsigned int B)
{
    switch (algo)
    {
    case ReductionAlgorithm::Segment: return (unsigned int)((N + 2ull * B - 1) / (2ull * B));
    case ReductionAlgorithm::Coarse:
    {
        size_t seg = 2ull * B * COARSE_FACTOR;
        return (unsigned int)((N + seg - 1) / seg);
    }
    default: return 1;
    }
}

/** @brief launch the kernel of `algo` with BLOCK_DIM = B (compile-time) threads */
template <unsigned int B>
static void launch(ReductionAlgorithm algo, float* d_in, float* d_out, unsigned int N, unsigned int blocks)
{
    switch (algo)
    {
    case ReductionAlgorithm::Naive:      naive_sum_reduction_kernel<<<1, B>>>(d_in, d_out); break;
    case ReductionAlgorithm::Convergent: reduce_div_reduction_sum<<<1, B>>>(d_in, d_out); break;
    case ReductionAlgorithm::SharedMem:  smem_sum_reduction_kernel<B><<<1, B>>>(d_in, d_out); break;
    case ReductionAlgorithm::WarpSmem:   warp_smem_reduction_kernel<B><<<1, B>>>(d_in, d_out); break;
    case ReductionAlgorithm::TwoStage:   twoStage_warp_reduction_kernel<B><<<1, B>>>(d_in, d_out); break;
    case ReductionAlgorithm::Segment:    segment_warp_reduction_kernel<B><<<blocks, B>>>(d_in, d_out, N); break;
    case ReductionAlgorithm::Coarse:     coarse_sum_reduction_kernel<B><<<blocks, B>>>(d_in, d_out, N); break;
    }
}

/** @brief map the run-time thread count to the compile-time BLOCK_DIM template argument */
static void dispatch(ReductionAlgorithm algo, int threads, float* d_in, float* d_out,
                     unsigned int N, unsigned int blocks)
{
    switch (threads)
    {
    case 64:   launch<64>(algo, d_in, d_out, N, blocks);   break;
    case 128:  launch<128>(algo, d_in, d_out, N, blocks);  break;
    case 256:  launch<256>(algo, d_in, d_out, N, blocks);  break;
    case 512:  launch<512>(algo, d_in, d_out, N, blocks);  break;
    case 1024: launch<1024>(algo, d_in, d_out, N, blocks); break;
    }
}

/** @brief prepare the buffers before a launch (not timed) */
static void prepare(ReductionAlgorithm algo, float* d_work, const float* d_orig, float* d_out, size_t bytes)
{
    if (algo == ReductionAlgorithm::Naive || algo == ReductionAlgorithm::Convergent)
        CUDA_CHECK(cudaMemcpy(d_work, d_orig, bytes, cudaMemcpyDeviceToDevice));  // they modify the input
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));                              // atomic kernels accumulate
}

ReductionResult run_reduction(const float* h_in, size_t N, ReductionAlgorithm algo,
                              int threads, int iters, bool debug)
{
    ReductionResult res;
    const bool pow2 = threads >= 64 && threads <= 1024 && (threads & (threads - 1)) == 0;
    if (!pow2 || N == 0 || N >= (1ull << 31)) return res;
    if (is_single_block(algo) && N != 2ull * threads) return res;

    const unsigned int B = (unsigned int)threads;
    res.blocks = grid_size(algo, N, B);
    const size_t bytes = N * sizeof(float);
    const bool in_place = (algo == ReductionAlgorithm::Naive || algo == ReductionAlgorithm::Convergent);

    float *d_orig = nullptr, *d_work = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_orig, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_orig, h_in, bytes, cudaMemcpyHostToDevice));
    if (in_place) CUDA_CHECK(cudaMalloc((void**)&d_work, bytes));
    float* d_in = in_place ? d_work : d_orig;

    // one run for the result
    prepare(algo, d_work, d_orig, d_out, bytes);
    dispatch(algo, threads, d_in, d_out, (unsigned int)N, res.blocks);
    CUDA_CHECK_LAST(true);
    CUDA_CHECK(cudaMemcpy(&res.value, d_out, sizeof(float), cudaMemcpyDeviceToHost));
    res.supported = true;

    // optional benchmark: warmup, then average over `iters` launches (only the kernel is timed)
    if (iters > 0)
    {
        for (int i = 0; i < 3; i++)
        {
            prepare(algo, d_work, d_orig, d_out, bytes);
            dispatch(algo, threads, d_in, d_out, (unsigned int)N, res.blocks);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t t0, t1;
        CUDA_CHECK(cudaEventCreate(&t0));
        CUDA_CHECK(cudaEventCreate(&t1));
        float total_ms = 0.f;
        for (int i = 0; i < iters; i++)
        {
            prepare(algo, d_work, d_orig, d_out, bytes);
            CUDA_CHECK(cudaEventRecord(t0));
            dispatch(algo, threads, d_in, d_out, (unsigned int)N, res.blocks);
            CUDA_CHECK(cudaEventRecord(t1));
            CUDA_CHECK(cudaEventSynchronize(t1));
            float ms = 0.f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
            total_ms += ms;
        }
        CUDA_CHECK(cudaGetLastError());
        res.avg_ms = total_ms / iters;
        res.gbps = (double)bytes / (res.avg_ms * 1e-3) / 1e9;
        CUDA_CHECK(cudaEventDestroy(t0));
        CUDA_CHECK(cudaEventDestroy(t1));
    }

    if (debug)
    {
        double ref = 0.0;
        for (size_t i = 0; i < N; i++) ref += h_in[i];
        res.ref = ref;
        // the float sum order differs from the CPU one (and atomics reorder blocks)
        res.correct = std::fabs((double)res.value - ref) <= 1e-4 * std::fabs(ref) + 1e-3;
    }

    CUDA_CHECK(cudaFree(d_orig));
    CUDA_CHECK(cudaFree(d_out));
    if (d_work) CUDA_CHECK(cudaFree(d_work));
    return res;
}
