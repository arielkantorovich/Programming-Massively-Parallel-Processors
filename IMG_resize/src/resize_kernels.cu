#include "resize_kernels.cuh"



__global__
void nearest_kernel(const unsigned char* __restrict__ src, size_t srcPitch,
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