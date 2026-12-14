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

template <unsigned int BLOCK_DIM>
__global__
void smem_sum_reduction_kernel(const float* __restrict__ input, float* __restrict__ output)
{
    static_assert((BLOCK_DIM & (BLOCK_DIM - 1)) == 0, "BLOCK_DIM must be a power of two");
    __shared__ float input_sm[BLOCK_DIM];
    input_sm[threadIdx.x] = input[threadIdx.x] + input[threadIdx.x + BLOCK_DIM];
    __syncthreads();
    
    for (unsigned int stride = BLOCK_DIM / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
        {
            input_sm[threadIdx.x] += input_sm[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) *output = input_sm[0];
}


// Explicit instantiations: a template is compiled only for the values listed here.
// Other files (main.cpp) see just the declaration in the header and link to these.
template __global__ void smem_sum_reduction_kernel<64>(const float*, float*);
template __global__ void smem_sum_reduction_kernel<128>(const float*, float*);
template __global__ void smem_sum_reduction_kernel<256>(const float*, float*);
template __global__ void smem_sum_reduction_kernel<512>(const float*, float*);
template __global__ void smem_sum_reduction_kernel<1024>(const float*, float*);
