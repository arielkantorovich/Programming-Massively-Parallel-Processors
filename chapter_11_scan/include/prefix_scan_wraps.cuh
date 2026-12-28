#pragma once
#include "prefix_scan.cuh"
#include "cuda_utils.cuh"



/** @brief which scan kernel to run */
enum class ScanAlgo_type
{
    NAIVE,
    DOUBLE_BUFF,
    WARP_SCAN
};

/**
 * @brief inclusive prefix sum on the GPU: h_out[i] = h_in[0] + ... + h_in[i].
 * Copies the input to the GPU, runs the chosen kernel with one block of SEGSIZE threads,
 * and copies the result back.
 * @param h_in  input array of N floats (host)
 * @param h_out output array of N floats (host, allocated by the caller)
 * @param N     number of elements, 1 <= N <= SEGSIZE (single block)
 * @param algo  NAIVE (scan_prefiex_sum), DOUBLE_BUFF (doubleBuff_scan_prefiex_sum) or
 *              WARP_SCAN (scan_prefx_sum_warp), default NAIVE
 * @return false if N is out of range (nothing is run)
 */
bool prefix_scan(const float* h_in, float* h_out, unsigned int N, ScanAlgo_type algo = ScanAlgo_type::NAIVE);
