# 06 — Disk I/O, Error Reference & Building from Source

---

## Safetensors Serialization (`loadSafetensors`, `saveSafetensors`, `SafetensorsBundle`)

`mlx-array` treats Hugging Face `.safetensors` as its primary zero-overhead weight format (`MLX_BUILD_GGUF=OFF` by design to keep the binary lean and free of legacy quantization baggage). Both `loadSafetensors` and `saveSafetensors` execute disk I/O off the V8 main thread via `napi_async_work` and expand leading `~/` paths against `os.homedir()`.

```ts
class SafetensorsBundle {
  tensors: Record<string, MLXArray>
  metadata: Record<string, string>
  readonly available: boolean
  dispose(): number
  [Symbol.dispose](): void
}

function loadSafetensors(filePath: string): Promise<SafetensorsBundle>
function saveSafetensors(
  filePath: string,
  tensors: Record<string, MLXArray>,
  metadata?: Record<string, string>
): Promise<void>
```

- **Disposable bundle**: `using bundle = await loadSafetensors('~/models/adapter.safetensors')` disposes **every** loaded tensor in `bundle.tensors` deterministically on block exit (`bundle.dispose()` returns the count of freed tensors). Inside `asyncTidy()`, returning `bundle` (or selected tensors from `bundle.tensors`) preserves the returned tensors and disposes the rest.
- **Atomic crash-safe writes**: `saveSafetensors` evaluates pending graphs, materializes row-major contiguity, writes to a sibling temporary `.safetensors.<pid>.<ts>.tmp` file, and atomically `rename()`s into `filePath` (unlinking the temp file on failure so partial/corrupt destination files are never left behind).
- **Security hardening**:
  - Embedded NUL bytes (`'\0'`) in `filePath`, tensor names, or metadata keys/values are rejected before crossing into C (`MLX_ERR_INVALID_ARG`).
  - Untrusted `.safetensors` headers containing `"__proto__"`, `"constructor"`, or `"prototype"` tensor/metadata keys are defined via raw data-property descriptors (`napi_define_properties`), preventing prototype pollution.
  - Truncated headers, out-of-bounds `data_offsets`, 0-byte files, and directories reject cleanly with `MLXError` (`MLX_ERR_IO`) with `0` leaked file descriptors and `0 B` leaked Unified Memory.

---

## NumPy `.npy` Serialization (`loadNpy`, `saveNpy`)

```ts
function loadNpy(filePath: string): Promise<MLXArray>
function saveNpy(filePath: string, array: MLXArray): Promise<void>
```

- Reads and writes single-tensor NumPy `.npy` binary files (`~/...` supported) asynchronously off the V8 thread, using the same atomic temporary-file + `rename()` guarantee as `saveSafetensors`.
- Ideal for lossless binary tensor exchange between Node.js and Python `numpy` / `scipy` / `mlx.core`.

---

## Standardized Error Handling (`MLXError` & `ERR_CODES`)

Every validation failure, disposed-handle access, Metal shader error, or disk failure in `mlx-array` throws (or rejects with) an instance of `MLXError` carrying a machine-readable `err.code`:

```ts
class MLXError extends Error {
  readonly code: MLXErrorCode | string
  constructor(code: MLXErrorCode | string, message: string, options?: ErrorOptions)
}
```

| `ERR_CODES` Key | `err.code` String Value | When Thrown |
| :--- | :--- | :--- |
| `ERR_CODES.NO_METAL_DEVICE` | `'MLX_ERR_NO_METAL_DEVICE'` | Calling a GPU/device operation when no Apple Silicon Metal GPU is accessible (`!isMetalAvailable()`). |
| `ERR_CODES.DISPOSED` | `'MLX_ERR_DISPOSED'` | Reading metadata or operating on an `MLXArray`, `MLXMetalKernel`, or transform runner after `.dispose()` / `using` exit (including re-entrant getter TOCTOU disposal). |
| `ERR_CODES.INVALID_RESOURCE` | `'MLX_ERR_INVALID_RESOURCE'` | Passing a non-`MLXArray` value (or cross-magic forged external handle) where a native tensor/kernel/closure resource is required. |
| `ERR_CODES.INVALID_ARG` | `'MLX_ERR_INVALID_ARG'` | Invalid option type, embedded NUL byte (`\0`), bad `einsum` subscript, invalid MSL identifier, negative byte limit, or async callback passed to sync `tidy()`. |
| `ERR_CODES.INVALID_DTYPE` | `'MLX_ERR_INVALID_DTYPE'` | Unsupported dtype string, non-floating input to norms/convs/quantize, integer loss in `grad`/`valueAndGrad`, or float indices in `takeAlongAxis`/`putAlongAxis`. |
| `ERR_CODES.FLOAT64_UNSUPPORTED` | `'MLX_ERR_FLOAT64_UNSUPPORTED'` | Passing a `Float64Array` or `{ dtype: 'float64' }` without explicit `{ dtype: 'float32' }` (or `'int64'`) downcast opt-in. |
| `ERR_CODES.SHAPE_MISMATCH` | `'MLX_ERR_SHAPE_MISMATCH'` | Incompatible `matmul`/`conv` dimensions, non-broadcastable shapes, ragged nested arrays, rank `> 64`, `int32` spatial overflow, or non-`0D` loss in `valueAndGrad`. |
| `ERR_CODES.OUT_OF_BOUNDS` | `'MLX_ERR_OUT_OF_BOUNDS'` | Out-of-range `axis`, invalid `slice` bounds/strides, or invalid `topK` `k`. |
| `ERR_CODES.EVAL_FAILED` | `'MLX_ERR_EVAL_FAILED'` | Native `mlx-c` / Metal command execution failure, singular matrix in `linalgInv`/`linalgCholesky`/`linalgSolve`, or custom MSL JIT compilation error. |
| `ERR_CODES.IO` | `'MLX_ERR_IO'` | Missing file, unwritable parent directory, directory passed as file path, or corrupt/truncated `.safetensors` / `.npy` binary payload. |

---

## Building from Source & Headless CI Behavior

Published npm releases (`npm install mlx-array`) ship precompiled `darwin-arm64` `mlx.node` (`N-API v8`) and `default.metallib` out of the box—end users never need Xcode or CMake installed.

When developing on the `mlx-array` repository itself, two workflows are supported:

### 1. "Go Lite" (JavaScript / Docs / Tests Only — Zero C++ Compile)

Downloads the latest continuous `mlx.node` + `default.metallib` artifacts from the repository's `edge` GitHub release:

```bash
npm install
npm run setup:lite
npm test
```

### 2. "Go Full" (Native C11 + `mlx` + Metal Shader Compilation)

Requires macOS 14.0+ (`arm64`), Node.js `>= 24.0.0`, CMake `>= 3.25`, and Xcode Command Line Tools with the Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`). Optional `ninja` and `ccache` (`brew install ninja ccache`) are auto-detected by `scripts/build.js`.

```bash
npm install
npm run build           # compiles mlx.node + default.metallib & ad-hoc codesigns mlx.node
npm run lint            # neostandard / eslint
npm run typecheck       # TypeScript index.d.ts & driver.d.ts check
npm test                # Tier-1 mocked unit + Tier-2 Metal GPU suite (100% coverage gate)
npm run test:examples   # end-to-end execution of examples/01..09
npm run fuzz            # yieldx O(1)-memory tensor, autograd & corrupt-binary fuzzing
npm run test:parity     # cross-engine numerical parity vs Python NumPy & mlx.core (optional)
npm run bench           # 5-suite / 36-case Apple Silicon Metal benchmark harness
```

### Headless & Sandboxed CI Behavior

- `mlx.node` initializes Metal lazily (`EnsureMetalReady` via `pthread_once`) rather than inside `NAPI_MODULE_INIT`.
- Importing `mlx-array`, inspecting `DType` / `ERR_CODES` / `version`, and running the entire Tier-1 mocked driver unit suite (`npm run test:unit`) succeed even in restricted sandboxes or containers where `isMetalAvailable() === false`.
- Tier-2 hardware suites (`test/native/*.test.js`), `examples/01..09`, and `bench/run.js` detect `isMetalAvailable()` cleanly at runtime.
