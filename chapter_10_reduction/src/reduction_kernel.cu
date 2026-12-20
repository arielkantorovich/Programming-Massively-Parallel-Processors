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


template <unsigned int BLOCK_DIM>
__global__
void warp_smem_reduction_kernel(const float* __restrict__ input, float* __restrict__ output)
{
    static_assert((BLOCK_DIM & (BLOCK_DIM - 1)) == 0, "BLOCK_DIM must be a power of two");
    static_assert(BLOCK_DIM >= 2 * WARP_SIZE, "BLOCK_DIM must be at least 64");
    __shared__ float input_s[BLOCK_DIM];
    input_s[threadIdx.x] = input[threadIdx.x] + input[threadIdx.x + BLOCK_DIM];
    __syncthreads();

    // data crosses warps while stride >= WARP_SIZE: block barrier needed
    #pragma unroll
    for (unsigned int stride = BLOCK_DIM / 2; stride >= WARP_SIZE; stride >>= 1)
    {
        if (threadIdx.x < stride)
            input_s[threadIdx.x] += input_s[threadIdx.x + stride];
        __syncthreads();
    }

    // 32 partial sums left: warp 0 finishes in registers
    if (threadIdx.x < WARP_SIZE)
    {
        float v = warp_reduce_sum(input_s[threadIdx.x]);
        if (threadIdx.x == 0) *output = v;
    }
}


template <unsigned int BLOCK_DIM>
__global__
void twoStage_warp_reduction_kernel(const float* __restrict__ input, float* __restrict__ output)
{
    static_assert((BLOCK_DIM & (BLOCK_DIM - 1)) == 0, "BLOCK_DIM must be a power of two");
    static_assert(BLOCK_DIM >= WARP_SIZE, "BLOCK_DIM must be at least one warp");
    constexpr unsigned int NUM_WARPS = BLOCK_DIM / WARP_SIZE;
    __shared__ float input_s[NUM_WARPS];

    float v = input[threadIdx.x] + input[threadIdx.x + BLOCK_DIM];
    v = warp_reduce_sum(v);
    if (laneIdx() == 0)
        input_s[warpIdx()] = v;
    __syncthreads();

    if (warpIdx() == 0)
    {
        float total = (laneIdx() < NUM_WARPS) ? input_s[laneIdx()] : 0.0f;
        total = warp_reduce_sum(total);
        if (threadIdx.x == 0) *output = total;
    }
}




template <unsigned int BLOCK_DIM>
__global__
void segment_warp_reduction_kernel(const float* __restrict__ input,
                                   float* __restrict__ output, unsigned int N)
{
    static_assert((BLOCK_DIM & (BLOCK_DIM - 1)) == 0, "BLOCK_DIM must be a power of two");
    static_assert(BLOCK_DIM >= WARP_SIZE, "BLOCK_DIM must be at least one warp");
    constexpr unsigned int NUM_WARPS = BLOCK_DIM / WARP_SIZE;
    __shared__ float warp_sums[NUM_WARPS];

    unsigned int segment = 2 * BLOCK_DIM * blockIdx.x;
    unsigned int idx = segment + threadIdx.x;
    float a = (idx < N) ? input[idx] : 0.0f;
    float b = (idx + BLOCK_DIM < N) ? input[idx + BLOCK_DIM] : 0.0f;

    float v = warp_reduce_sum(a + b);
    if (laneIdx() == 0) warp_sums[warpIdx()] = v;
    __syncthreads();

    if (warpIdx() == 0)
    {
        float total = (laneIdx() < NUM_WARPS) ? warp_sums[laneIdx()] : 0.0f;
        total = warp_reduce_sum(total);
        if (threadIdx.x == 0) atomicAdd(output, total);
    }
}

template <unsigned int BLOCK_DIM>
__global__ 
void coarse_sum_reduction_kernel(const float* __restrict__ input,
                                float* __restrict__ output, 
                                unsigned int N)
                                {
                                    static_assert((BLOCK_DIM & (BLOCK_DIM - 1)) == 0, "BLOCK_DIM must be a power of two");
                                    static_assert(BLOCK_DIM >= WARP_SIZE, "BLOCK_DIM must be at least one warp");
                                    constexpr unsigned int NUM_WARPS = BLOCK_DIM / WARP_SIZE;
                                    __shared__ float warp_sums[NUM_WARPS];
                                    unsigned int segment = 2 * BLOCK_DIM * blockIdx.x * COARSE_FACTOR;
                                    unsigned int idx = segment + threadIdx.x;
                                    float v = (idx < N) ? input[idx] : 0.0f;
                                    for (unsigned int c=1; c < 2 * COARSE_FACTOR; c++)
                                    {
                                        v+= (idx + BLOCK_DIM * c < N) ? input[idx + BLOCK_DIM * c] : 0.0f;
                                    }
                                    
                                    v = warp_reduce_sum(v);
                                    if (laneIdx() == 0) warp_sums[warpIdx()] = v;
                                    __syncthreads();

                                    if (warpIdx() == 0)
                                    {
                                        float total = (laneIdx() < NUM_WARPS) ? warp_sums[laneIdx()] : 0.0f;
                                        total = warp_reduce_sum(total);
                                        if (threadIdx.x == 0) atomicAdd(output, total);
                                    }
                                }


template <unsigned int BLOCK_DIM>
__global__
void coarse_max_reduction_kernel(const float* __restrict__ input,
                                 float* __restrict__ output,
                                 unsigned int N)
{
    static_assert((BLOCK_DIM & (BLOCK_DIM - 1)) == 0, "BLOCK_DIM must be a power of two");
    static_assert(BLOCK_DIM >= WARP_SIZE, "BLOCK_DIM must be at least one warp");
    constexpr unsigned int NUM_WARPS = BLOCK_DIM / WARP_SIZE;
    __shared__ float warp_max[NUM_WARPS];

    unsigned int segment = 2 * BLOCK_DIM * blockIdx.x * COARSE_FACTOR;
    unsigned int idx = segment + threadIdx.x;
    float v = -INFINITY;                       // identity of max
    for (unsigned int c = 0; c < 2 * COARSE_FACTOR; c++)
    {
        unsigned int i = idx + BLOCK_DIM * c;
        if (i < N) v = fmaxf(v, input[i]);
    }

    v = warp_reduce_max(v);
    if (laneIdx() == 0) warp_max[warpIdx()] = v;
    __syncthreads();

    if (warpIdx() == 0)
    {
        float m = (laneIdx() < NUM_WARPS) ? warp_max[laneIdx()] : -INFINITY;
        m = warp_reduce_max(m);
        if (threadIdx.x == 0) atomicMaxFloat(output, m);
    }
}


// Explicit instantiations: a template is compiled only for the values listed here.
// Other files (main.cpp) see just the declaration in the header and link to these.
template __global__ void smem_sum_reduction_kernel<64>(const float*, float*);
template __global__ void smem_sum_reduction_kernel<128>(const float*, float*);
template __global__ void smem_sum_reduction_kernel<256>(const float*, float*);
template __global__ void smem_sum_reduction_kernel<512>(const float*, float*);
template __global__ void smem_sum_reduction_kernel<1024>(const float*, float*);

template __global__ void warp_smem_reduction_kernel<64>(const float*, float*);
template __global__ void warp_smem_reduction_kernel<128>(const float*, float*);
template __global__ void warp_smem_reduction_kernel<256>(const float*, float*);
template __global__ void warp_smem_reduction_kernel<512>(const float*, float*);
template __global__ void warp_smem_reduction_kernel<1024>(const float*, float*);

template __global__ void twoStage_warp_reduction_kernel<64>(const float*, float*);
template __global__ void twoStage_warp_reduction_kernel<128>(const float*, float*);
template __global__ void twoStage_warp_reduction_kernel<256>(const float*, float*);
template __global__ void twoStage_warp_reduction_kernel<512>(const float*, float*);
template __global__ void twoStage_warp_reduction_kernel<1024>(const float*, float*);

template __global__ void segment_warp_reduction_kernel<64>(const float*, float*, unsigned int);
template __global__ void segment_warp_reduction_kernel<128>(const float*, float*, unsigned int);
template __global__ void segment_warp_reduction_kernel<256>(const float*, float*, unsigned int);
template __global__ void segment_warp_reduction_kernel<512>(const float*, float*, unsigned int);
template __global__ void segment_warp_reduction_kernel<1024>(const float*, float*, unsigned int);


template __global__ void coarse_sum_reduction_kernel<64>(const float*, float*, unsigned int);
template __global__ void coarse_sum_reduction_kernel<128>(const float*, float*, unsigned int);
template __global__ void coarse_sum_reduction_kernel<256>(const float*, float*, unsigned int);
template __global__ void coarse_sum_reduction_kernel<512>(const float*, float*, unsigned int);
template __global__ void coarse_sum_reduction_kernel<1024>(const float*, float*, unsigned int);

template __global__ void coarse_max_reduction_kernel<64>(const float*, float*, unsigned int);
template __global__ void coarse_max_reduction_kernel<128>(const float*, float*, unsigned int);
template __global__ void coarse_max_reduction_kernel<256>(const float*, float*, unsigned int);
template __global__ void coarse_max_reduction_kernel<512>(const float*, float*, unsigned int);
template __global__ void coarse_max_reduction_kernel<1024>(const float*, float*, unsigned int);
