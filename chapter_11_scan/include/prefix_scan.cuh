#pragma once
#include <cuda_runtime.h>



/**
 * @brief define constant pre compile parameters
 */
#ifndef SEGSIZE
#define SEGSIZE 256
#endif



/**
 * @brief included prefiex sum implementation using Kogge-stone algorithm
 * @param input 1D array
 * @param output 1D array same size as input
 * @param N size of the array
 */
__global__
void scan_prefiex_sum(const float* __restrict__ input,
                        float* __restrict__ output, unsigned int N);



/**
 * @brief implement using Kogge-stone algorithm with double buffering reduce 
 * stall thread block synchrnization 
 * @param input 1D array
 * @param output 1D array same size as input 
 * @param N size of the array
 */
__global__
void doubleBuff_scan_prefiex_sum(const float* __restrict__ input,
                                float* __restrict__ output, unsigned int N);