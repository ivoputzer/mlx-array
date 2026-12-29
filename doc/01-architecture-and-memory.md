# 01 — Architecture & Unified Memory Lifecycle

`mlx-array` links Apple's `mlx` + `mlx-c` (`v0.8.0`) statically into a single C11 N-API v8 binary (`mlx.node`) paired with a colocated Metal shader library (`default.metallib`). On Apple Silicon (`M1`–`M5`), CPU and GPU cores share the same physical **Unified Memory** pool, eliminating PCIe host-to-device copies.

---

## Runtime Metadata & Hardware Detection

### `version`

```ts
const version: string
```

Exact package version string compiled into `mlx.node` and re-exported by `index.js` (e.g. `'1.0.0'`). Importing `mlx-array` and reading `version` does **not** initialize a Metal device.

### `isMetalAvailable()`

```ts
function isMetalAvailable(): boolean
```

Probes whether an Apple Silicon Metal GPU device is accessible in the current process (`MTLCreateSystemDefaultDevice()`). Returns `false` inside headless sandboxes or non-GPU runners instead of aborting the Node.js process.

### `deviceInfo()`

```ts
interface DeviceInfo {
  deviceName: string                    // e.g. "Apple M4 Pro"
  architecture: string                  // e.g. "applegpu_g16s"
  maxBufferLength: number               // max single MTLBuffer byte size
  maxRecommendedWorkingSetSize: number  // recommended wired working set bytes
  memorySize: number                    // total system Unified RAM bytes
  resourceLimit: number                 // descriptor / resource limit
}

function deviceInfo(): DeviceInfo
```

Queries Metal GPU architecture and Unified Memory capacity. Throws `MLXError` (`MLX_ERR_NO_METAL_DEVICE`) when `!isMetalAvailable()`.

---

## How Tensors Live in Unified Memory

Every `MLXArray` wraps a ref-counted native `mlx_array` handle pointing to a 1D Unified Memory allocation plus three metadata fields:

1. **`dtype`** — element representation (`'float32'` = 4 B, `'float16'` / `'bfloat16'` = 2 B, `'int64'` = 8 B, `'uint8'` / `'bool'` = 1 B).
2. **`shape`** — logical dimension sizes (`[]` for a 0D scalar, `[768]` for a 1D vector, `[64, 768]` for a 2D matrix, `[1, 128, 128, 3]` for 4D `NHWC` RGB).
3. **`strides`** — step distance (in elements) along each axis.
   - Operations like `transpose`, `slice`, `broadcastTo`, `squeeze`, and `expandDims` are **`O(1)` zero-copy views**: they create a new `MLXArray` header referencing the *same* Unified Memory buffer with modified `shape` and `strides`.
   - Readback methods (`.toTypedArray()`, `.toFloat32Array()`, `.toArray()`, `.item()`) and disk writers (`saveSafetensors`, `saveNpy`) automatically call `mlx_contiguous` on the GPU stream before copying bytes into V8, so strided or transposed views never return scrambled memory order.

---

## Lazy Computation Graphs, `evalSync`, and `evalAsync`

Tensor operations in `mlx-array` are **lazy**. Calling `const y = silu(matmul(x, w))` builds a lightweight DAG in C++ without launching Metal shaders yet. That lets MLX fuse chains of elementwise ops and avoid materializing intermediate buffers.

Execution occurs when you explicitly evaluate or read a tensor:

### `evalSync(...arrays)`

```ts
function evalSync(...arrays: Array<MLXArray | MLXArray[]>): void
```

- Accepts variadic `MLXArray` arguments or arrays of `MLXArray`s (empty calls are a no-op).
- Submits all unscheduled upstream graph nodes onto the Metal stream and blocks the calling JS thread until the GPU signals completion.
- Evaluate multiple independent outputs together (`evalSync(loss, ...gradLeaves)`) so MLX schedules them in a single command-buffer submission rather than serializing separate round-trips.

### `evalAsync(...args)`

```ts
interface EvalAsyncOptions {
  signal?: AbortSignal
}

function evalAsync(...args: Array<MLXArray | MLXArray[] | EvalAsyncOptions>): Promise<void>
```

- Runs graph evaluation on a background `libuv` worker thread (`napi_async_work`), keeping the Node.js V8 event loop responsive (`< 1 ms` timer jitter during large RAG or prefill batches).
- Pass an optional trailing `{ signal }` (`AbortSignal`):
  - If `signal.aborted` is already `true`, rejects synchronously (as a rejected `Promise`) without scheduling native work.
  - If aborted mid-flight, rejects the `Promise` immediately with `signal.reason` (or `DOMException('AbortError')`) while the native worker safely finishes and releases its temporary vector reference.
- **In-flight disposal safety**: Native `EvalAsyncWork` clones underlying `mlx_array` ref-counts before leaving the main thread, so calling `tensor.dispose()` after `evalAsync` is aborted cannot trigger a C++ use-after-free.

> **Pitfall — Unbounded Lazy Graphs in Loops**:
> Never accumulate `state = add(state, stepDelta)` across hundreds of iterations without calling `evalSync(state)` or `await evalAsync(state)` each step. Without periodic evaluation, `state` retains the entire multi-hundred-step unevaluated DAG in memory.

---

## Deterministic Handle Lifecycle: `MLXResource`, `MLXArray`, `using`, `tidy`, `asyncTidy`

V8's garbage collector only sees a small JS wrapper object per `MLXArray` (though `mlx-array` also reports `nbytes` via `napi_adjust_external_memory`). Relying solely on GC for gigabyte-scale GPU tensors causes unpredictable memory spikes. `mlx-array` provides three complementary deterministic cleanup mechanisms:

### `MLXResource` & `MLXArray` Lifecycle API

```ts
class MLXResource {
  readonly ref: object | null
  readonly available: boolean
  assertAvailable(): void
  dispose(): boolean
  [Symbol.dispose](): void
}

class MLXArray extends MLXResource {
  readonly isZeroCopy: boolean
  readonly shape: number[]
  readonly ndim: number
  readonly dtype: DTypeName
  readonly size: number
  readonly itemsize: number
  readonly nbytes: number
  readonly T: MLXArray
  // ...ops & readback methods (see Chapter 02)
}

function isMLXArray(value: unknown): value is MLXArray
function disposeAll(container: unknown): number
```

- **Idempotent tombstoning**: `tensor.dispose()` frees the native `mlx_array` handle immediately, subtracts tracked external memory from V8, sets `tensor.available === false`, and returns `true` on the first call (`false` on subsequent calls).
- **Post-disposal guard**: Accessing `.shape`, `.dtype`, `.nbytes`, or passing a disposed tensor into any op throws `MLXError` with `code: 'MLX_ERR_DISPOSED'` (never a segfault).
- **Node 24+ Explicit Resource Management (`using`)**:
  ```js
  {
    using x = ones([1024, 1024])
    using y = x.matmul(x)
    evalSync(y)
  } // y and x are disposed deterministically on block exit (even if an exception throws)
  ```
- **`disposeAll(container)`**: Recursively traverses arrays, plain objects, `Map`s, `Set`s, `SafetensorsBundle`s, or single `MLXArray`s (cycle-safe), disposes every live `MLXArray` found, and returns the count of freed handles.

### `tidy(fn)` & `keep(tensor)`

```ts
function tidy<T>(fn: () => T): T
function keep<T extends MLXArray>(tensor: T): T
```

- Runs synchronous callback `fn()` inside a lexical tracking frame.
- Every `MLXArray` allocated inside `fn()` (including hidden intermediates like `transpose(b)` or scalar coercions) is automatically `.dispose()`d when `fn()` returns **except**:
  1. Tensors returned directly or nested inside returned arrays, plain objects, `Map`s, `Set`s, or `SafetensorsBundle`s (cycle-safe traversal). If nested inside an outer `tidy()`, escaped tensors are promoted to the outer frame.
  2. Tensors explicitly marked with `keep(tensor)`.
- **Pitfall**: Passing an `async` function (returning a `Promise`) to synchronous `tidy()` throws `MLXError` (`MLX_ERR_INVALID_ARG`) and disposes any tensors created before the first `await`. Use `asyncTidy()` for async workflows.

### `asyncTidy(fn)`

```ts
function asyncTidy<T>(fn: () => T | PromiseLike<T>): Promise<Awaited<T>>
```

- Backed by Node's `AsyncLocalStorage`, `asyncTidy()` isolates tensor tracking across `await evalAsync(...)` and `await loadSafetensors(...)` boundaries—even when dozens of concurrent HTTP/WebSocket requests interleave on the same event loop.
- On fulfillment, preserves returned `MLXArray` leaves (or `SafetensorsBundle` tensors) and disposes all intermediates; on rejection, disposes every non-`keep()` tensor allocated within that async context.

---

## 16 KB Page-Aligned Zero-Copy Ingest

Apple Silicon Metal requires `MTLBuffer` `bytesNoCopy` allocations to start on a **16 KB (`16,384`-byte) virtual memory page boundary** with a **16 KB-multiple byte length**. Standard V8 `new Float32Array(n)` buffers are 8- or 16-byte aligned, forcing a memory copy.

### `createAlignedBuffer(byteLength)` & `createAlignedFloat32Array(length)`

```ts
interface AlignedBufferResult {
  buffer: ArrayBuffer
  isPageAligned: boolean
  byteLength: number
  alignedByteLength: number // rounded up to multiple of 16,384
}

type AlignedFloat32Array = Float32Array & { readonly isPageAligned: boolean }

function createAlignedBuffer(byteLength: number): AlignedBufferResult
function createAlignedFloat32Array(length: number): AlignedFloat32Array
```

Allocates a `posix_memalign(16384, alignedBytes)` buffer wrapped in an external `ArrayBuffer` (capped at `4 GiB` per buffer with integer-overflow checks; falls back cleanly to a V8 `ArrayBuffer` with `isPageAligned: false` if the V8 memory cage disallows external buffers).

### `fromBufferZeroCopy(input, shapeOrOptions?, options?)`

```ts
function fromBufferZeroCopy(
  input: ArrayBufferView,
  shapeOrOptions?: readonly number[] | Int32Array | DTypeOptions | DTypeName,
  options?: DTypeOptions | DTypeName
): MLXArray
```

- When `input`'s pointer AND byte length are 16 KB page-aligned (and `isPageAligned` holds across the underlying allocation), wraps the memory directly via `mlx_array_new_data_managed` with **`arr.isZeroCopy === true`** (~`4.5×` faster ingest on 50 MB batches) and retains a N-API reference to the backing `ArrayBuffer` until MLX releases the buffer.
- When `input` is not 16 KB-aligned (e.g. a sub-view of length `100`), transparently falls back to a safe copy (`arr.isZeroCopy === false`).
- **Pitfall — In-Place Mutation**: While `arr.isZeroCopy === true` is live or referenced by an unevaluated graph, mutating `alignedView[i]` in JS mutates the live GPU buffer directly. Treat zero-copy backing views as immutable until `arr.dispose()`.

---

## Unified Memory Pool & Telemetry Controls

MLX pools freed Metal buffers in a recyclable cache to avoid expensive `MTLDevice::newBuffer` kernel transitions on every step.

```ts
interface MemorySnapshot {
  active: number        // bytes currently owned by live tensors / in-flight graphs
  cache: number         // recyclable bytes sitting idle in MLX's allocator pool
  peak: number          // high-water active bytes since startup or resetPeakMemory()
  total: number         // active + cache
  memoryLimit: number   // configured active memory ceiling
  cacheLimit: number    // configured recyclable cache ceiling
  usage: number         // active / memoryLimit ratio (0 when memoryLimit === 0)
  usagePercent: number  // usage * 100
}

function memorySnapshot(): MemorySnapshot
function clearCache(): void
function resetPeakMemory(): void
function setCacheLimit(bytes: number): number
function setMemoryLimit(bytes: number): number
function formatBytes(bytes: number): string
function formatMemory(snapshot?: Partial<MemorySnapshot>): string
```

- **`clearCache()`**: Synchronizes both `g_gpu_stream` and `g_cpu_stream` under `g_eval_mutex` (waiting for any committed `MTLCommandBuffer` and its `libdispatch` `addCompletedHandler` block to release temporary intermediate buffers) and then purges MLX's recyclable buffer cache. Always call `clearCache()` before asserting `memorySnapshot().active` leak deltas in tests.
- **`resetPeakMemory()`**: Resets `memorySnapshot().peak` to current active usage.
- **`setCacheLimit(bytes)` / `setMemoryLimit(bytes)`**: Require finite non-negative safe integers (`MLX_ERR_INVALID_ARG` otherwise) and return the previous limit in bytes so callers can restore limits in `finally`.
- **`formatBytes(bytes)` / `formatMemory(snapshot?)`**: Format byte counts (`'48.05 KB'`, `'24 GB'`) and human-readable telemetry summaries (`Active: ... | Cache: ... | Peak: ...`).
