#pragma once
#include "reduction_kernel.cuh"
#include "cuda_utils.cuh"
#include <cstddef>

/** @brief which reduction kernel to run */
enum class ReductionAlgorithm {
    Naive,        // tree with stride 1,2,4.. (high divergence), in place in global memory, 1 block
    Convergent,   // convergent tree, in place in global memory, 1 block
    SharedMem,    // convergent tree in shared memory, 1 block
    WarpSmem,     // shared memory down to 32 values, then warp shuffles, 1 block
    TwoStage,     // warp shuffles, per-warp sums in shared memory, 1 block
    Segment,      // any N: one segment of 2*BLOCK_DIM per block, atomicAdd per block
    Coarse        // any N: segment of 2*BLOCK_DIM*COARSE_FACTOR per block, atomicAdd per block
};

constexpr int NUM_REDUCTION_ALGORITHMS = 7;

/** @brief true for the kernels that handle exactly one block (N must be 2 * threads) */
bool is_single_block(ReductionAlgorithm algo);

/** @brief short printable name */
const char* to_string(ReductionAlgorithm algo);

/** @brief result of one run_reduction call */
struct ReductionResult {
    bool   supported = false;   // false: the algorithm cannot run with this N / threads
    bool   correct   = false;   // result matches the CPU sum (only checked when debug)
    float  value     = 0.f;     // sum computed on the GPU
    double ref       = 0.0;     // CPU reference sum (only when debug)
    unsigned int blocks = 0;    // grid size used
    float  avg_ms    = 0.f;     // average kernel time (only when iters > 0)
    double gbps      = 0.0;     // effective bandwidth, N * 4 bytes / avg_ms
};

/**
 * @brief run one reduction algorithm: allocate device memory, copy the input, launch the kernel,
 * optionally verify against the CPU and time the kernel with cudaEvent.
 * @param h_in host input array of N floats
 * @param N number of elements (< 2^31)
 * @param algo algorithm
 * @param threads threads per block: 64, 128, 256, 512 or 1024 (the instantiated BLOCK_DIM values)
 * @param iters if > 0: 3 warmup launches, then the average of `iters` timed launches
 * @param debug compare the result with a CPU (double) sum
 * @return result. `supported` is false for an unsupported combination (nothing is run).
 */
ReductionResult run_reduction(const float* h_in, size_t N, ReductionAlgorithm algo,
                              int threads = 256, int iters = 0, bool debug = true);
