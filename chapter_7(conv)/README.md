## Some important points
### Constant memory
To use constant memory, the host code needs to allocate and copy constant memory variables in a different way than global memory variables. most of time we define global var such:
```
__constant__ float F[KERNEL_SIZE * KERNEL_SIZE];
```

The memory transfer from host to device in constant memory is follow:
```
cudaMemcpyToSymbol(void* devPtr, void* srcPtr, size_t sizeInBytes);
```

### Pinned Memory
**Pageability:**

By default, memory allocated on the host (e.g., using malloc in C++) is "pageable." This means the operating system can move these memory pages between physical RAM and disk (virtual memory) as needed. 

**GPU Access:**

The GPU cannot directly access pageable host memory. When a data transfer from pageable host memory to device memory is initiated, the CUDA driver first performs an implicit copy of the data to a temporary, internal, page-locked (pinned) host buffer. Then, the data is transferred from this pinned buffer to the GPU's device memory. 

**Pinned(Page-Locked) Allocation:**
When you allocate pinned memory using functions like cudaMallocHost() or cudaHostAlloc(), you are explicitly telling the operating system to keep these memory pages in physical RAM and prevent them from being swapped out.

**Direct Transfer (Pinned Memory):**

If the memory is already pinned using ```cudaMallocHost(void **ptr, size_t size)``` or ```cudaHostAlloc(void ** pHost, size_t size, unsigned int flags)```, the device can access this memory directly, making transfers faster.
free pinned memory using ```cudaFreeHost```.

flags:
* ```cudaHostAllocDefault``` Default, allocates pinned memory, same behavior as calling cudaMallocHost().
* ```cudaHostAllocMapped```Allocates pinned memory that can also be mapped into the devices address space, allowing the device to directly access host memory. In other words zero-copy memory that is directly accessible from the GPU.
* ```cudaHostAllocPortable```Memory that can be shared across different GPUs in the system.

**Zero-Copy Memory:**

Zero-copy memory allows the device to directly access host memory without the need to explicitly copy data between host and device. This is useful for applications that need to avoid redundant copies of data.

Allocated using ```cudaHostAlloc()``` with the ```cudaHostAllocMapped``` flag.
Mapped to the device using ```cudaHostGetDevicePointer()```.

example: ```cudaHostGetDevicePointer(void **pDevice, void *pHost, unsigned int flags)```
### cudaHostRegister (pin an existing buffer)
```
cudaHostRegister(void *ptr, size_t bytes, unsigned int flags);
cudaHostUnregister(void *ptr);
```
It page-locks memory that was **already allocated** (`malloc`, `new`, a `cv::Mat` buffer, a library array) in place. The pointer stays the same, and no new buffer or pixel copy is created.

flags:
* ```cudaHostRegisterDefault``` pin only.
* ```cudaHostRegisterMapped``` also map into the device address space (zero-copy, get the pointer with ```cudaHostGetDevicePointer()```).
* ```cudaHostRegisterPortable``` pinned for all CUDA contexts.
* ```cudaHostRegisterReadOnly``` the device only reads the buffer.

Rules:
* The cost is paid **once per registration**, not per copy. Every later copy from the same pointer reuses the pinned mapping.
* Call ```cudaHostUnregister``` before the memory is freed. Never free or reallocate (e.g. resize a `cv::Mat`) while registered.
* Register **before** the copies you want to speed up.
* For a `cv::Mat`, `isContinuous()` must be true.
* Registering is not free (system call plus per-page work). For a small buffer it costs more than it saves.

### Comparing the techniques
| Technique | Who allocates | Extra host copy | Cost | Use when |
|---|---|---|---|---|
| Pageable (`malloc`/`new`) + `cudaMemcpy` | you | no (driver stages internally through a small pinned buffer) | none | One transfer, small data. Simplest. |
| `cudaMallocHost` / `cudaHostAlloc` | CUDA | only if the data must first be produced elsewhere and copied in | slow allocation, so allocate once and reuse | You control the allocation, repeated or async transfers, streams, video pipelines. |
| `cudaHostRegister` | someone else (`cv::Mat`, library, file buffer) | none, pins in place | one-time pinning, plus unregister | You cannot change the allocation, and the same buffer is transferred many times or needs async copies. |
| Zero-copy (`cudaHostAllocMapped` / `cudaHostRegisterMapped`) | CUDA or you | none | each kernel access goes over PCIe | Data read once or tiny data. Slow if the kernel reuses it. |

Rules of thumb:
* `cudaMallocHost` vs `cudaHostRegister`: same result (pinned memory). Prefer `cudaMallocHost` when you own the allocation. Use `cudaHostRegister` when the buffer already exists and copying it into a pinned buffer would add a DRAM-to-DRAM copy.
* `cv::imread` always allocates its own pageable buffer, so you cannot decode straight into `cudaMallocHost` memory. Either register the Mat (`cudaHostRegister`), or copy into a pinned buffer once (extra copy).
* Only `cudaMemcpyAsync` from pinned memory is truly asynchronous and can overlap with kernels. Plain `cudaMemcpy` is always blocking.
* Pinned memory cannot be swapped out. Do not pin large total amounts.