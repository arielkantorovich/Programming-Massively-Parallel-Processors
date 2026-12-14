# Chapter 10: Reduction

## Warp primitives in CUDA

A warp is 32 threads that the SM schedules together. Warp-level primitives let those threads cooperate **directly, through registers**, without shared memory or `__syncthreads()`. All of them take a **mask** (a 32-bit value, bit `i` set means lane `i` takes part). Use `0xffffffff` when the whole warp participates. Every lane named in the mask must execute the same call.

Lane id: `int lane = threadIdx.x % 32;` (for a 1D block). Warp id: `threadIdx.x / 32`.

### Synchronization

| Primitive | What it does |
|---|---|
| `__syncwarp(mask)` | Barrier for the lanes in `mask`, plus memory ordering among them. Cheaper than `__syncthreads()`. Needed since Volta, because lanes of a warp are no longer guaranteed to run in lockstep (independent thread scheduling). |
| `__syncthreads()` | Barrier for the whole block. Every thread of the block must reach it. |

### Shuffle: exchange a register value between lanes

```cpp
T __shfl_sync(mask, var, srcLane);          // read var from lane srcLane (broadcast)
T __shfl_up_sync(mask, var, delta);         // read from lane (lane - delta)
T __shfl_down_sync(mask, var, delta);       // read from lane (lane + delta)
T __shfl_xor_sync(mask, var, laneMask);     // read from lane (lane ^ laneMask), butterfly
```
- A lane that reads from an out-of-range lane gets its own value back.
- No shared memory is used, and the call also synchronizes the lanes in the mask.

### Vote: a decision across the warp

| Primitive | Result |
|---|---|
| `__all_sync(mask, pred)` | Non-zero if `pred` is true for all lanes in the mask. |
| `__any_sync(mask, pred)` | Non-zero if `pred` is true for at least one lane. |
| `__ballot_sync(mask, pred)` | A 32-bit mask with bit `i` set if lane `i` has `pred` true. |
| `__activemask()` | Mask of the lanes currently executing this call. Do not use it as a substitute for a proper mask. |

`__popc(__ballot_sync(0xffffffff, pred))` counts how many lanes satisfy the predicate.

### Match: group lanes with equal values

| Primitive | Result |
|---|---|
| `__match_any_sync(mask, value)` | For each lane, the mask of lanes that hold the same `value`. |
| `__match_all_sync(mask, value, &pred)` | The full mask if all lanes hold the same value, and sets `pred`. |

Useful for the histogram: lanes with the same bin can combine their counts, and one lane does a single atomic.

### Warp reduce (compute capability 8.0 and newer, integer types only)

```cpp
unsigned __reduce_add_sync(mask, unsigned value);   // also min, max, and, or, xor
```
One instruction for an integer reduction across the warp. For floats use the shuffle loop below.

### Cooperative groups equivalent

`cooperative_groups` offers the same operations as a C++ API: `auto warp = cg::tiled_partition<32>(cg::this_thread_block());`, then `warp.shfl_down(v, offset)`, `warp.sync()`, and `cg::reduce(warp, v, cg::plus<float>())`.

## Typical usages

### 1. Warp-level sum with `__shfl_down_sync`

```cpp
__device__ float warp_reduce_sum(float v)
{
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;                      // lane 0 holds the sum of the 32 values
}
```

Step by step for one warp: offset 16 adds lane i+16 into lane i (lanes 0 to 15 now hold sums of 2), offset 8 adds lane i+8, and so on. After 5 steps lane 0 has the sum of all 32 lanes. No shared memory, no barrier.

### 2. Block reduction with warp shuffles

```cpp
__device__ float block_reduce_sum(float v)
{
    __shared__ float warp_sums[32];            // one slot per warp (max 32 warps)
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;

    v = warp_reduce_sum(v);                    // 1. each warp reduces its 32 values
    if (lane == 0) warp_sums[warp] = v;        // 2. lane 0 publishes the warp sum
    __syncthreads();                           // 3. block barrier, warps exchange data

    int nWarps = blockDim.x / 32;
    v = (threadIdx.x < nWarps) ? warp_sums[lane] : 0.0f;
    if (warp == 0) v = warp_reduce_sum(v);     // 4. warp 0 reduces the warp sums
    return v;                                  // valid in thread 0
}
```
This replaces the last 5 levels of the shared-memory loop (strides 16 to 1) with shuffles, and uses a single `__syncthreads()`. It also avoids the problem in the figure above where only warp 0 is busy while the others wait at many barriers.

### 3. Replacing the tail of the shared-memory kernel

Keep the loop for strides of 32 and above (data crosses warps, so `__syncthreads()` is required), then finish inside warp 0 with shuffles:

```cpp
for (unsigned int stride = BLOCK_DIM / 2; stride >= 32; stride >>= 1)
{
    if (threadIdx.x < stride) input_sm[threadIdx.x] += input_sm[threadIdx.x + stride];
    __syncthreads();
}
if (threadIdx.x < 32)
{
    float v = input_sm[threadIdx.x];
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    if (threadIdx.x == 0) *output = v;
}
```

### 4. Other common uses

| Use | Primitive |
|---|---|
| Broadcast a value from lane 0 (for example one atomic result) to the warp | `__shfl_sync(mask, v, 0)` |
| Inclusive prefix sum (scan) inside a warp | `__shfl_up_sync` loop |
| Butterfly reduction where every lane ends with the total | `__shfl_xor_sync` loop |
| Stream compaction: position of a lane among the lanes that pass a test | `__ballot_sync` + `__popc` on the lower lanes |
| Warp-aggregated atomics: one atomic per warp instead of 32 | `__ballot_sync`, `__popc`, `__shfl_sync` |
| Histogram: combine equal bins before the atomic | `__match_any_sync` |
| Detect divergence, or take a fast path if all lanes agree | `__all_sync`, `__any_sync` |

## When to use `__syncwarp` and when `__syncthreads`

- **Strides of 32 and above:** the data crosses warps (warp 0 reads what warp 2 wrote), so only `__syncthreads()` orders it.
- **Strides below 32:** only warp 0 works and the data stays inside the warp, so `__syncwarp()` or shuffles are enough.
- Inactive warps do not finish early in the shared-memory kernel: the barrier is outside the `if`, so every warp reaches every `__syncthreads()`. Never place `__syncthreads()` inside a branch that only some threads of the block take.
- The gain from replacing the last 5 barriers is small on its own (the warps waiting at a barrier don't use execution units), but shuffles also remove the shared-memory traffic of those steps. Measure with `cudaEvent` timing and the ncu `Barrier` stall reason.

## Rules to remember

1. The mask must name exactly the lanes that execute the call, and all of them must call it with the same mask.
2. Since Volta, do not assume lockstep execution inside a warp. Use the `_sync` versions (the old `__shfl`, `__ballot` without `_sync` are removed).
3. Shuffles work on 32-bit values (`int`, `float`) and, in the templated versions, on 64-bit types (`double`, `long long`).
4. Warp primitives work inside a warp only. To combine across warps, use shared memory and `__syncthreads()`, as in `block_reduce_sum`.

## Build and test notes

- Build with `-arch=sm_86` (or your GPU). The explicit instantiations in the `.cu` limit `smem_sum_reduction_kernel<BLOCK_DIM>` to 64, 128, 256, 512 and 1024. Launch with `BLOCK_DIM` threads: `smem_sum_reduction_kernel<256><<<1, 256>>>(d_in, d_out)`.
- Test with input filled with 1.0f (the sum must be `2 * blockDim.x`), then with random values compared to a CPU sum with a small float tolerance, because the order of additions differs.
- The warp primitives above are described from the CUDA Programming Guide. Check the guide for your toolkit version for the exact signatures. The `warp_reduce_sum`, `block_reduce_sum` and shared-memory-tail samples were compiled and run for a 256-thread block with all-ones input and gave the expected sums. The other snippets (vote, match, scan, cooperative groups) were not compiled.
