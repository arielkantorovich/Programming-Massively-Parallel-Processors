#include "histo_kernels.cuh"


/**
 * @brief naive histogram kernel using atomic operation
 * @param img input image (`ch = 1`)
 * @param hist histogram 1D array 
 * @param size whice height * width
 */
__global__
void naive_hist_kernel(const unsigned char* __restrict__ img, 
                       unsigned int* __restrict__ hist,
                       int size)
                        {
                            int idx = threadIdx.x + blockIdx.x * blockDim.x;
                            if (idx < size)
                            {
                                unsigned char bin = img[idx];
                                // add to specific hist[bin] plus one using atomic operation
                                cuda::atomic_ref<unsigned int, cuda::thread_scope_device> bins_ref(hist[bin]);
                                bins_ref.fetch_add(1, cuda::memory_order_relaxed);
                            }
                        }


/**
 * @brief privatization histogram kernel with shared memory.
 * @param img input image (`ch = 1`)
 * @param hist histogram 1D array 
 * @param size whice height * width
 */
__global__ 
void privat_hist_kernel(const unsigned char* __restrict__ img,
                                   unsigned int* __restrict__ hist,
                                   int size)
                                   {
                                        __shared__ unsigned int priv_hist[NUM_BINS];
                                        for (int b=threadIdx.x; b < NUM_BINS; b+=blockDim.x)
                                        {
                                            priv_hist[b] = 0u;
                                        }
                                        __syncthreads();

                                        int idx = threadIdx.x + blockIdx.x * blockDim.x;
                                        if (idx < size)
                                        {
                                            unsigned char bin = img[idx];
                                            cuda::atomic_ref<unsigned int, cuda::thread_scope_block> bins_ref(priv_hist[bin]);
                                            bins_ref.fetch_add(1, cuda::memory_order_relaxed);
                                        }
                                        __syncthreads();

                                        for (int b=threadIdx.x; b < NUM_BINS; b+=blockDim.x)
                                        {
                                            unsigned int val = priv_hist[b];
                                            if (val > 0)
                                            {
                                                cuda::atomic_ref<unsigned int, cuda::thread_scope_device> bins_ref(hist[b]);
                                                bins_ref.fetch_add(val, cuda::memory_order_relaxed);
                                            }
                                        }
                                   }


                          