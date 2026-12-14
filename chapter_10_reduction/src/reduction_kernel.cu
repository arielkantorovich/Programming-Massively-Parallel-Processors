#include "reduction_kernel.cuh"


__global__
void naive_sum_reduction_kernel(float* __restrict__ input, float* __restrict__ output)
{
    unsigned int idx = 2 * threadIdx.x;
    for (unsigned int stride = 1; stride <= blockDim.x; stride <<= 1)
    {
        if (threadIdx.x % stride == 0)
        {
            input[idx] += input[idx + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) 
        *output = input[0];
}


__global__ 
void reduce_div_reduction_sum(float* __restrict__ input, float* __restrict__ output)
{
    for (unsigned int stride=blockDim.x; stride > 0; stride >>=1)
    {
        if (threadIdx.x < stride)
        {
            input[threadIdx.x] += input[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) *output = input[0];
}