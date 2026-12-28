#pragma once
#include <cuda_runtime.h>



/**
 * @brief define constant pre compile parameters
 */
#ifndef SEGSIZE
#define SEGSIZE 256
#endif


#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif


#ifndef NUM_WARPS
#define NUM_WARPS (SEGSIZE / WARP_SIZE)
#endif

__device__ __forceinline__
unsigned int warpIdx() {return threadIdx.x / WARP_SIZE;}

__device__ __forceinline__
unsigned int laneIdx() {return threadIdx.x % WARP_SIZE;}


/**
 * @brief implement prefiex sum inside the warp using register sync
 * @param val the value that thread idx share and evolve during the scan
 * @return the prefiex scan on specific lane in the warp
 */
__device__ __forceinline__
float warpScan(float val)
{
    #pragma unroll
    for (unsigned int stride=1; stride < WARP_SIZE; stride <<= 1)
    {
        float leftVal = __shfl_up_sync(0xffffffff, val, stride);
        if (laneIdx() >= stride)
        {
            val += leftVal;
        }
    }
    return val;
}

/**
 * @brief main block/segment level scan isomg warpScan.
 * @param val thread register value
 * @return prefiex scan in the block for specific threadIdx
 */
__device__ __forceinline__
float blockScan(float val)
{
    // start with warp level scan
    val = warpScan(val);
    // write intermediate reults in shared memory.
    __shared__ float warpSumBuff[NUM_WARPS];
    if (laneIdx() == WARP_SIZE - 1)
    {
        warpSumBuff[warpIdx()] = val;
    }
    __syncthreads();
    // calcaulte prefiex sum on the shared memory
    if (warpIdx() == 0)
    {
        float warpSum = (threadIdx.x < NUM_WARPS) ? warpSumBuff[threadIdx.x] : 0.0f;
        warpSum = warpScan(warpSum);
        if (threadIdx.x < NUM_WARPS)
            warpSumBuff[threadIdx.x] = warpSum;
    }
    __syncthreads();

    // last stage add the warp sum from smem to relvant threads in the block
    if (warpIdx() > 0)
    {
        val += warpSumBuff[warpIdx()-1];
    }
    return val;
}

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




/**
 * @brief implement using Kogge-stone algorithm warp scan technique
 * @param input 1D array
 * @param output 1D array same size as input 
 * @param N size of the array
 */
__global__
void scan_prefx_sum_warp(const float* __restrict__ input,
                                float* __restrict__ output, unsigned int N);