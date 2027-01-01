#pragma once
#include <cuda_runtime.h>

constexpr int BYTES_PER_THREAD = sizeof(uchar4);   // 4

/**
 * @brief nearest neighbbor resize include interpolation for gray or BGR (interleaved) image.
 * @param (src, dst) input/output image size `(srcH x srcW)`/`(dstH x dstW)`.
 * @param (srcPitch, dstPitch) pitch in bytes the width include padded per row (`pitch >= width * channel`).
 * @param (dstW, dstH) dst image size.
 * @param (srcW, srcH) src image size.
 * @param channel 1 for gray (`CV_8UC1`) or 3 for BGR (`CV_8UC3`)
 * @param (Sx, Sy) which is scale factor `In / Out`.
 */
__global__
void naive_nearest_kernel(const unsigned char* __restrict__ src, size_t srcPitch,
                    unsigned char* __restrict__ dst, size_t dstPitch,
                    int dstW, int dstH,
                    int srcW, int srcH,
                    int channel,
                    float Sx, float Sy);



/**
 * @brief nearest neighbbor resize include interpolation for gray or BGR (interleaved) image.
 * solve transection write in L2 by each thread reponssble the write 4 consecutive bytes.
 * @param (src, dst) input/output image size `(srcH x srcW)`/`(dstH x dstW)`.
 * @param (srcPitch, dstPitch) pitch in bytes the width include padded per row (`pitch >= width * channel`).
 * @param (dstW, dstH) dst image size.
 * @param (srcW, srcH) src image size.
 * @param CHANNEL (in compile time) 1 for gray (`CV_8UC1`) or 3 for BGR (`CV_8UC3`)
 * @param (Sx, Sy) which is scale factor `In / Out`.
 */
template <int CHANNEL>
__global__
void nearest_kernel(const unsigned char* __restrict__ src, size_t srcPitch,
                    unsigned char* __restrict__ dst, size_t dstPitch,
                    int dstW, int dstH,
                    int srcW, int srcH,
                    float Sx, float Sy);
