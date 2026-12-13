#pragma once
#include <cuda_runtime.h>
#include <cuda/atomic>


// set from the Makefile (-DNUM_BINS=... -DCOARSE_FACTOR=...); defaults if not given
#ifndef NUM_BINS
#define NUM_BINS 256
#endif

#ifndef COARSE_FACTOR
#define COARSE_FACTOR 4
#endif

#ifndef AGGREGATED_COARSE_FACTOR
#define AGGREGATED_COARSE_FACTOR 64
#endif

enum class HistoAlgorithm {
    Naive,            // global atomics
    Privatized,       // shared-memory bins, merged to global
    Contiguous,       // several elements per thread each thread is Contiguous
    Interleaved,      // several elements per thread, interleaved (coalesced) partitioning
    Aggregated        // run-length aggregation before atomic
};

__global__
void naive_hist_kernel(const unsigned char* __restrict__ img, 
                       unsigned int* __restrict__ hist,
                        int size);


                        
__global__
void privat_hist_kernel(const unsigned char* __restrict__ img,
                                   unsigned int* __restrict__ hist,
                                   int size);



__global__
void contiguous_hist_kernel(const unsigned char* __restrict__ img,
                            unsigned int* __restrict__ hist,
                            int size);


__global__
void interleaved_hist_kernel(const unsigned char* __restrict__ img,
                            unsigned int* __restrict__ hist,
                            int size);

__global__
void aggregated_hist_kernel(const unsigned char* __restrict__ img,
                            unsigned int* __restrict__ hist,
                            int size);