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
