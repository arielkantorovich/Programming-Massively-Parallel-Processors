#pragma once
#include "prefix_scan.cuh"
#include "cuda_utils.cuh"

/**
 * @brief inclusive prefix sum on the GPU: h_out[i] = h_in[0] + ... + h_in[i].
 * Copies the input to the GPU, runs scan_prefiex_sum with one block of SEGSIZE threads,
 * and copies the result back.
 * @param h_in  input array of N floats (host)
 * @param h_out output array of N floats (host, allocated by the caller)
 * @param N     number of elements, 1 <= N <= SEGSIZE (single block)
 * @return false if N is out of range (nothing is run)
 */
bool prefix_scan(const float* h_in, float* h_out, unsigned int N);
