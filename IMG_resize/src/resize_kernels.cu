#include "resize_kernels.cuh"





template <int CHANNEL>
__global__
void nearest_kernel(const unsigned char* __restrict__ src, size_t srcPitch,
                    unsigned char* __restrict__ dst, size_t dstPitch,
                    int dstW, int dstH,
                    int srcW, int srcH,
                    float Sx, float Sy)
                    {
                        // calculate dst pixels (x', y')
                        int firstByte = (threadIdx.x + blockIdx.x * blockDim.x) * BYTES_PER_THREAD;
                        int y_dst = threadIdx.y + blockIdx.y * blockDim.y;
                        if (firstByte >= dstW * CHANNEL || y_dst >= dstH) return;

                        
                        int y_src = static_cast<int>(floorf((y_dst + 0.5f) * Sy));
                        y_src = max(0, min(y_src, srcH - 1));

                        // read 4 bytes and write them in one transection 
                        unsigned char v[BYTES_PER_THREAD];
                        #pragma unroll
                        for (int i = 0; i < BYTES_PER_THREAD; i++)
                        {
                            int byte = firstByte + i;
                            int x_dst = byte / CHANNEL;
                            int ch = byte % CHANNEL;
                            int x_src = static_cast<int>(floorf((x_dst + 0.5f) * Sx));
                            x_src = max(0, min(x_src, srcW - 1));
                            v[i] = src[ch + x_src * CHANNEL + y_src * srcPitch];
                        }
                        // write all 4 bytes in one store
                        *reinterpret_cast<uchar4*>(dst + y_dst * dstPitch + firstByte) = make_uchar4(v[0], v[1], v[2], v[3]);

                    }

// build one version for gray and one for BGR
template __global__ void nearest_kernel<1>(const unsigned char*, size_t, unsigned char*, size_t, int, int, int, int, float, float);
template __global__ void nearest_kernel<3>(const unsigned char*, size_t, unsigned char*, size_t, int, int, int, int, float, float);



__global__
void naive_nearest_kernel(const unsigned char* __restrict__ src, size_t srcPitch,
                    unsigned char* __restrict__ dst, size_t dstPitch,
                    int dstW, int dstH,
                    int srcW, int srcH,
                    int channel,
                    float Sx, float Sy)
                    {
                        // calculate dst pixels (x', y')
                        int x_dst = threadIdx.x + blockIdx.x * blockDim.x;
                        int y_dst = threadIdx.y + blockIdx.y * blockDim.y;
                        if (x_dst >= dstW || y_dst >= dstH) return;
                        // where the pixel map to orignal image (x', y') -> (x, y) nearest neigboor
                        int x_src = static_cast<int>(floorf((x_dst + 0.5f) * Sx));
                        int y_src = static_cast<int>(floorf((y_dst + 0.5f) * Sy));
                        x_src = max(0, min(x_src, srcW - 1));
                        y_src = max(0, min(y_src, srcH - 1));
                        // the pitch in chaneel in clude W * C + padd
                        for (int c = 0; c < channel; c++)
                        {
                            dst[c + x_dst * channel + y_dst * dstPitch] = src[c + x_src * channel + y_src * srcPitch];
                        }
                    }