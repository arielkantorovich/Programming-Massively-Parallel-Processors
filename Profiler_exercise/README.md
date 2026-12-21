# Preformense consideration
To check and anaylze our algorithms such shared memory consideration kernel size etc. We going to use NVIDIA profiler tools such:
1. NVIDIA Nsight Systems (Give memory observation and time dealys)
2. NVIDIA Nsight Compute (Dive Analyze to kernel)

### Example
1. Compile .cu file using nvcc compiler
```
nvcc -O2 -arch=sm_xy -lineinfo  -Xptxas -v name.cu -o name
```
* -O3 / -O2: Host-side optimization. Keep -O3 for host code.
* -arch=sm_xy: Generate native SASS for your GPU. Wrong arch causes JIT recompilation (slow first launch).
* -Xptxas -v: Prints registers/thread and shared-mem/block at compile time. Very useful.

2. Generate nsight system report
```
nsys profile \
  --stats=true \
  --force-overwrite=true \
  -o <report name> \
  --trace=cuda,nvtx,osrt \
  <cuda exe>
```
*  nsys profile: run the app under the system profiler.
*  --stats=true: print summary tables to the terminal after the run.
*  --force-overwrite=true: overwrite the previous report file.
*  -o <report name>: output basename.
*  --trace=cuda,nvtx,osrt: trace CUDA API + kernels, your NVTX ranges, and OS runtime (thread blocking).

3. Generate nsight compute report
```
ncu \
  --set full \
  --kernel-name <kernel/function name> \
  --launch-skip 10 \
  --launch-count 1 \
  -f -o <report name> \
  <cuda exe>
```

*  --set full: collect the full metric set (roofline, memory chart, occupancy, stalls).
*  --kernel-name: profile only this kernel (regex match).
*  --launch-skip 10: skip the first 10 launches (your warm-up).
*  --launch-count 1: profile exactly one representative invocation.
*  -f: overwrite existing report.
*  -o tile_report: write tile_report.ncu-rep (GUI).

sample version:
```
ncu -o report <cuda exe>
```

4. Now we can analyze the reports using nsys and ncu on windows computer or in linux use gui such

```
nsys-ui
```

```
ncu-ui
```

## Optimization strategies summary

![Optimization strategies](optimization_table_stategy.jpg)

The table groups the common GPU optimizations by what they improve. For each one it lists the benefit to the compute cores, the benefit to memory, and the strategy.

| Category | Optimizations |
|---|---|
| Compute utilization | Occupancy tuning, loop unrolling, reducing control divergence |
| Memory utilization | Coalesced global accesses, shared memory tiling, register tiling, vector loads and stores, avoiding shared memory bank conflicts, privatization |
| Synchronization latency | Warp-level primitives, double buffering |
| General | Thread coarsening |

### How to use the table with the profilers
Profile first, then choose the optimization that matches the bottleneck. Do not apply them blindly.

| What you see in Nsight Compute | Likely cause | Optimizations from the table |
|---|---|---|
| Low "Eligible warps", high `Long Scoreboard` or `LG Throttle` stalls | Waiting on global memory | Coalescing, shared memory tiling, vector loads, occupancy tuning |
| Low sectors-per-request efficiency ("only X of 32 bytes used") | Uncoalesced access | Rearrange the thread-to-data mapping or the data layout |
| High `Short Scoreboard` or `MIO Throttle`, shared bank conflicts | Shared memory pressure | Register tiling, avoiding bank conflicts (padding) |
| High `Barrier` stall | Block-wide syncs | Warp-level primitives, smaller blocks, more blocks per SM |
| Low active threads per warp instruction | Control divergence | Reduce divergence (reassign work to threads, rearrange data) |
| Heavy atomics on the same address | Contention | Privatization, thread coarsening |
| Low achieved occupancy, few waves | Too few warps or resources limited | Occupancy tuning (registers, shared memory, block size) |
| Many tiny blocks, fixed cost per block dominates | Parallelization overhead | Thread coarsening |

### Where each one appears in this course
- **Naive to tiled matmul:** shared memory tiling (less global traffic, arithmetic intensity grows by the tile size).
- **Histogram:** privatization, then thread coarsening, then aggregation.
- **Reduction:** reducing control divergence (convergent tree), shared memory, warp-level primitives (shuffles), thread coarsening.
- **Convolution:** constant memory, tiling with halo cells.

### Workflow
1. Measure: nsys for the whole program and the kernel time, ncu for the kernel.
2. Find the limiter in the Speed Of Light section (compute, memory or latency bound), then the stall reasons.
3. Pick one optimization from the table that attacks that limiter.
4. Change one thing, re-measure with nsys (real time) and compare with ncu **Baseline** (metrics).
5. Repeat. Stop when the kernel is near the roofline or the memory bandwidth limit.

The table comes from a textbook summary, so some items (for example privatization) are covered in later chapters. Optimizations interact: for example, a bigger tile improves reuse but can lower occupancy.
