#pragma once
#include <cuda_runtime.h>
#include <cuda/atomic>


#define NUM_BINS 256
#define COARSE_FACTOR 4

enum class HistoAlgorithm {
    Naive,            // global atomics
    Privatized,       // shared-memory bins, merged to global
    Contiguous,       // several elements per thread each thread is Contiguous
    Interval,         // several elements per thread group thread is Contiguous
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