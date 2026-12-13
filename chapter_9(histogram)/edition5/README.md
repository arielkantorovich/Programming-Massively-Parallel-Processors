# Histogram

## Atomic operations with `<cuda/atomic>` (libcu++)

A histogram has a **race condition**: many threads may increment the same bin at once. A plain `bins[x]++` is read, add, write, so concurrent updates are lost. An atomic operation makes the read-modify-write indivisible.

### Two ways to do atomics in CUDA

**1. Classic intrinsics** (`atomicAdd`, `atomicMax`, `atomicCAS`, ...). Always available, no extra include, device scope only.
```cpp
atomicAdd(&bins[bin], 1u);
```

**2. libcu++ (`#include <cuda/atomic>`)**. C++-style atomics with an explicit memory order and scope. It needs CUDA 11 or newer and a C++17 build (nvcc default is fine on recent toolkits).
```cpp
#include <cuda/atomic>
```

### Types

| Type | Meaning |
|---|---|
| `cuda::atomic<T, Scope>` | Atomic object that owns its value. Needs to be constructed/stored in memory. |
| `cuda::atomic_ref<T, Scope>` | Atomic view over an **existing plain variable** (CUDA 11.6+ / libcu++ 1.7+). It is the best fit for a histogram, because the bins stay a normal `unsigned int*` array that you can `cudaMemcpy` and `cudaMemset`. |

### Thread scope (the second template argument)

| Scope | Synchronizes |
|---|---|
| `cuda::thread_scope_thread` | One thread only |
| `cuda::thread_scope_block` | Threads of the same block (use for **shared memory** bins) |
| `cuda::thread_scope_device` | All threads on the GPU (use for **global memory** bins) |
| `cuda::thread_scope_system` | GPU plus the CPU and other GPUs |

Choose the narrowest scope that is correct. A narrower scope can be cheaper. A plain `atomicAdd` is the same as device scope.

### Operations

```cpp
a.fetch_add(v, order);   // returns the old value, adds v
a.fetch_sub / fetch_and / fetch_or / fetch_xor / fetch_min / fetch_max
a.load(order);  a.store(v, order);
a.exchange(v, order);
a.compare_exchange_strong(expected, desired, order);
```

### Memory order

Use `cuda::memory_order_relaxed` for histogram counting. Only the atomicity of each increment matters, and no other data is published through it. Stronger orders (`acquire`, `release`, `seq_cst`) add cost and are needed only when atomics are used to hand over other data between threads.

### Histogram kernel with `atomic_ref`

```cpp
#include <cuda/atomic>

#define NUM_BINS 256

__global__
void histo_naive(const unsigned char* __restrict__ data,
                 unsigned int* bins, int size)
{
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < size)
    {
        cuda::atomic_ref<unsigned int, cuda::thread_scope_device> bin(bins[data[i]]);
        bin.fetch_add(1u, cuda::memory_order_relaxed);
    }
}
```

Equivalent to `atomicAdd(&bins[data[i]], 1u);`.

Host side: allocate the bins as a plain array and clear them before launch.
```cpp
unsigned int* d_bins;
cudaMalloc(&d_bins, NUM_BINS * sizeof(unsigned int));
cudaMemset(d_bins, 0, NUM_BINS * sizeof(unsigned int));
```

### Privatization with block-scope atomics (shared memory)

Each block keeps its own histogram in shared memory, using the cheaper block scope, then merges it into the global one with device scope:

```cpp
__global__
void histo_private(const unsigned char* __restrict__ data,
                   unsigned int* bins, int size)
{
    __shared__ unsigned int s_bins[NUM_BINS];
    for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) s_bins[b] = 0;
    __syncthreads();

    int i = threadIdx.x + blockIdx.x * blockDim.x;
    for (; i < size; i += blockDim.x * gridDim.x)
    {
        cuda::atomic_ref<unsigned int, cuda::thread_scope_block> sb(s_bins[data[i]]);
        sb.fetch_add(1u, cuda::memory_order_relaxed);
    }
    __syncthreads();

    for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x)
    {
        if (s_bins[b])
        {
            cuda::atomic_ref<unsigned int, cuda::thread_scope_device> gb(bins[b]);
            gb.fetch_add(s_bins[b], cuda::memory_order_relaxed);
        }
    }
}
```

### Which one to use

| Need | Use |
|---|---|
| Simple counter, any toolkit | `atomicAdd` |
| Explicit scope and memory order, portable C++ style | `cuda::atomic_ref` / `cuda::atomic` |
| Bins stay a plain array (memcpy, memset) | `cuda::atomic_ref` |

### Performance notes

- Atomics on the same address serialize. Heavy contention (for example an image with a few dominant values) makes the naive kernel slow, which is the reason for privatization.
- Global atomics are resolved in the L2 cache. Shared memory atomics are much faster.
- Use `unsigned int` (32-bit) counters. They are the best supported.
- Verify against a CPU histogram. A mismatch usually means a missing atomic or an uninitialized bin array.

### Build

```
nvcc -O2 -lineinfo -arch=sm_86 -std=c++17 naive_histo.cu -o histo
```
If `cuda/atomic` is not found, update the CUDA toolkit (it ships with CUDA 11 and later), or check that `-I` does not point to an old include folder. `atomic_ref` needs CUDA 11.6 or newer.

## Building and running the demo

### Project layout
```
edition5/
├── include/   cuda_utils.cuh  histo_kernels.cuh  histo_wraps.cuh
├── src/       histo_kernels.cu  histo_wraps.cu  main.cpp
└── Makefile
```

### Build
```
make                                   # default parameters
make clean && make COARSE_FACTOR=8     # override a kernel parameter
make clean && make AGGREGATED_COARSE_FACTOR=32
```
Parameters passed from the Makefile as `-D` flags:

| Variable | Default | Meaning |
|---|---|---|
| `NUM_BINS` | 256 | Number of bins. Must stay 256 for 8-bit images (the kernels use the pixel value as the bin index). |
| `COARSE_FACTOR` | 4 | Elements per thread in the contiguous and interleaved kernels. |
| `AGGREGATED_COARSE_FACTOR` | 64 | Elements per thread in the aggregated kernel. Needs to be larger so that runs of equal pixels appear. |
| `ARCH` | sm_86 | GPU architecture (`<cuda/atomic>` needs sm_60 or newer). |

`make` does not detect a changed variable, so run `make clean` before rebuilding with a new value. The OpenCV location is `OPENCV_PREFIX` (default `/usr/local`).

### Usage
```
./histo <image> <algo|all> [threadsPerBlock=256] [debug=1] [iters=0]
```

| Argument | Meaning |
|---|---|
| `image` | Path to the image. It is read as grayscale (`CV_8UC1`). |
| `algo` | `0\|naive`, `1\|privatized`, `2\|contiguous`, `3\|interleaved`, `4\|aggregated`, or `all` to run every algorithm. |
| `threadsPerBlock` | A multiple of 32 between 32 and 1024. |
| `debug` | `1` compares the result with `cv::calcHist` and synchronizes after the launch. Use `0` for timing runs. |
| `iters` | If above 0, also measures the average kernel time with `cudaEvent` (3 warmup launches, then `iters` timed launches). |

The program returns 0 on success and a non-zero value on an error or a mismatch.

### Example commands and expected output

**Correctness check of all algorithms**
```
$ ./histo Images/lenna.jpg all
[naive] The results are correct...
[privatized] The results are correct...
[contiguous] The results are correct...
[interleaved] The results are correct...
[aggregated] The results are correct...
```

**One algorithm, 128 threads per block**
```
$ ./histo Images/lenna.jpg aggregated 128
[aggregated] The results are correct...
```

**Correctness and timing (20 timed runs)**
```
$ ./histo Images/lenna.jpg all 256 1 20
[naive]   kernel avg 0.0260 ms over 20 runs (1.95 Gpixel/s)
The results are correct...
[privatized]   kernel avg 0.0115 ms over 20 runs (4.41 Gpixel/s)
The results are correct...
...
```
The numbers depend on the GPU. `lenna` has only about 260K pixels, so the times are tiny and noisy. Use a large image for comparisons.

**Benchmark only (no OpenCV check), large image**
```
./histo big_8000x8000.png all 256 0 50
```

### Error cases
```
$ ./histo Images/lenna.jpg foo
Unknown algorithm: foo
Usage: ./histo <ImagePath> <algo|all> [threadsPerBlock=256] [debug=1] [iters=0]
...                                                   (exit code 255)

$ ./histo Images/lenna.jpg contiguous 100
threadsPerBlock must be a multiple of 32 in [32, 1024]  (exit code 255)

$ ./histo /nonexistent.jpg all
Img is empty, can be error in image path...             (exit code 255)
```
If a result differs from OpenCV, it prints `Different values histCUDA[i]=... != histCV[i]=...` and exits with 1.

### Reference timings
Kernel only, 8000x8000 pixels (64M), 256 threads, `./histo <image> all 256 1 50`, measured on the development machine's GPU (not necessarily the same as yours). The order is what matters, not the absolute values.

| Algorithm | Noisy (random pixels) | Flat (large uniform areas) |
|---|---|---|
| naive | 20.2 ms | 22.7 ms |
| privatized | 5.97 ms | 3.84 ms |
| contiguous | 1.24 ms | 2.40 ms |
| interleaved | 1.42 ms | 2.57 ms |
| aggregated | 1.57 ms | 1.26 ms |

What to take from it:
- Privatization (shared-memory bins) is several times faster than global atomics.
- Coarsening adds a further gain, because fewer blocks merge into the global histogram.
- Aggregation pays off only when the data has runs of equal pixels (the flat image). On random data it is slightly slower than plain coarsening.
- The best algorithm depends on the data, so measure with your own images.

### Profiling
```
nsys profile --stats=true ./histo big.png all 256 0 20
ncu --set full -k aggregated_hist_kernel -c 1 -f -o agg ./histo big.png aggregated 256 0
```
Use nsys for timing and ncu to see why a kernel is slow. ncu locks the clocks, so its times are higher than nsys.
