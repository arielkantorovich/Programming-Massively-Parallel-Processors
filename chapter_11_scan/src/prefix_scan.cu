#include "prefix_scan.cuh"



__global__
void scan_prefiex_sum(const float* __restrict__ input,
                        float* __restrict__ output, unsigned int N)
                        {
                            __shared__ float buff_s[SEGSIZE];
                            unsigned int idx = threadIdx.x + blockDim.x * blockIdx.x;
                            buff_s[threadIdx.x] = (idx < N) ? input[idx] : 0.0f;
                            for (unsigned int stride=1; stride < blockDim.x; stride <<= 1)
                            {
                                __syncthreads();
                                float tmp;
                                if (threadIdx.x >= stride)
                                {
                                    tmp = buff_s[threadIdx.x] + buff_s[threadIdx.x - stride];
                                }
                                __syncthreads();
                                if (threadIdx.x >= stride)
                                    buff_s[threadIdx.x] = tmp;
                            }
                            if (idx < N) 
                                output[idx] = buff_s[threadIdx.x];
                        }


__global__
void doubleBuff_scan_prefiex_sum(const float* __restrict__ input,
                                float* __restrict__ output, unsigned int N)
                                {
                                    __shared__ float buffA_s[SEGSIZE];
                                    __shared__ float buffB_s[SEGSIZE];
                                    float* inBuff_s = buffA_s;
                                    float* ouBuff_s = buffB_s;
                                    unsigned int idx = threadIdx.x + blockDim.x * blockIdx.x;

                                    inBuff_s[threadIdx.x] = (idx < N) ? input[idx] : 0.0f;
                                    __syncthreads();
                                    for (unsigned int stride=1; stride < blockDim.x; stride <<= 1)
                                    {
                                        if (threadIdx.x >= stride)
                                        {
                                            ouBuff_s[threadIdx.x] = inBuff_s[threadIdx.x] + inBuff_s[threadIdx.x - stride];
                                        }
                                        else
                                        {
                                            ouBuff_s[threadIdx.x] = inBuff_s[threadIdx.x];
                                        }
                                        __syncthreads();
                                        //swap double buff buff
                                        float* temp = inBuff_s;
                                        inBuff_s = ouBuff_s;
                                        ouBuff_s = temp;
                                    }
                                    if (idx < N)
                                    {
                                        output[idx] = inBuff_s[threadIdx.x];
                                    }
                                }


__global__
void scan_prefx_sum_warp(const float* __restrict__ input,
                                float* __restrict__ output, unsigned int N)
                                {
                                    unsigned int idx = threadIdx.x + blockDim.x * blockIdx.x;
                                    float val = (idx < N) ? input[idx] : 0.0f;
                                    val = blockScan(val);
                                    if (idx < N) output[idx] = val;
                                }