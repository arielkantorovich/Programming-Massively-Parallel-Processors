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