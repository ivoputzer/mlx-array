# Security Policy

## Supported Versions

Security fixes are released on the latest minor version line targeting Node.js `>= 24.0.0` on Apple Silicon (`darwin-arm64`).

| Version | Supported |
| :--- | :---: |
| `0.5.x` | Yes |
| `< 0.5.0` | No |

---

## Threat Model

`mlx-array` bridges V8 JavaScript and Apple's native C++/Metal `mlx` + `mlx-c` compute engine inside the same Node.js process via an ABI-stable C11 Node-API (`N-API v8`) addon (`mlx.node` + `default.metallib`).

### Untrusted Inputs (In Scope)

`mlx-array` treats **external model artifacts and runtime data inputs** as untrusted and enforces memory, type, and process-stability invariants against them:

1. **Untrusted `.safetensors` and `.npy` files from disk or remote hubs**:
   - Regular-file enforcement via `fstat` (`S_ISREG`) rejecting directories, FIFOs, and device nodes (e.g., `/dev/zero`) before opening readers.
   - Preflight header-length bounds validation preventing oversized `.npy` v2 `uint32` or `.safetensors` `uint64` header-allocation DoS bombs and truncated header reads.
   - Post-parse validation of loaded tensor ranks (`<= 64`), non-negative dimensions, `size_t` byte-product overflow, supported Metal `DType`s (rejecting unsupported `float64`, `uint64`, and `complex64` payloads), and backing payload byte bounds, with immediate off-thread materialization so file descriptors close deterministically (`0` leaked fds).
   - Prototype-pollution immunity when materializing untrusted tensor names and `__metadata__` keys (using `[[DefineOwnProperty]]` via `napi_define_properties` / `Object.defineProperty` and `Object.create(null)` tensor dictionaries so `"__proto__"`, `"constructor"`, and `"prototype"` keys never mutate prototypes or drop native handles).
2. **Untrusted JavaScript strings, shapes, options, and parameter trees**:
   - Embedded NUL-byte (`\0`) rejection across all C UTF-8 string boundaries (file paths, tensor/metadata keys, `einsum` subscripts, quantization/padding modes, and Metal kernel identifiers/sources) so strings cannot truncate silently at the C boundary.
   - Strict `size_t` / `int32` / `int64` overflow checks across tensor shape products, `4 GiB` page-aligned host buffer allocations, strided views (`asStrided`), repetitions/tiling/padding, and 1D/2D convolution / transposed-convolution output spatial formulas.
   - Re-entrant JS getter / `Proxy` TOCTOU defense: native resource handles (`MLXArray`, `MLXMetalKernel`, `ClosureResource`, `ValueAndGradResource`) re-verify liveness (`alive` + non-null `ctx`) and 32-bit magic tags *after* all JS option/element getters execute.
   - Cross-handle type safety: distinct 32-bit magic tags (`ARRAY_RESOURCE_MAGIC`, `METAL_KERNEL_RESOURCE_MAGIC`, `CLOSURE_RESOURCE_MAGIC`, `VALUE_AND_GRAD_RESOURCE_MAGIC`) reject forged or cross-passed `napi_external` handles with `MLXError` (`MLX_ERR_INVALID_RESOURCE`).
   - Safe parameter-tree reconstruction (`treeFlatten` / `treeUnflatten` / `treeMap`) using `Object.defineProperty` and cycle detection.

### Trusted Caller Boundary (Out of Scope)

- **Inline Custom Metal Shading Language (`fastMetalKernel`)**: Custom `.metal` compute shader source strings execute directly on the local Apple Silicon Metal GPU driver with the privileges of the host Node.js process. Never pass untrusted user-supplied MSL shader strings to `fastMetalKernel()`. (Compilation failures are trapped cleanly into `MLXError`, whereas out-of-bounds GPU pointer indexing inside custom MSL code is governed by Apple's Metal driver command-buffer fault model.)
- **Arbitrary Local JavaScript Execution**: Code running inside the same V8 isolate already shares process memory and filesystem permissions with Node.js.

---

## Process & Memory-Safety Guarantees

- **Zero runtime npm dependencies** (`"dependencies": {}`), eliminating transitive JavaScript supply-chain risk.
- **No process crashes on invalid API inputs**: All `mlx-c` exceptions are trapped into thread-local error state (`Bridge_OnMLXError`) and surfaced as typed `MLXError` instances (`err.code = 'MLX_ERR_*'`).
- **Thread safety**: Stream dispatch and synchronous C++-to-V8 autograd/compile trampolines serialize through a recursive `pthread_mutex_t` (`g_eval_mutex`), while off-thread `evalAsync` closure reference releases defer `napi_delete_reference` safely back to the owning V8 thread and register `napi_add_env_cleanup_hook` teardown hooks.

---

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for suspected memory-safety, crash, or file-parsing vulnerabilities.

Instead, report vulnerabilities privately via **[GitHub Private Vulnerability Reporting](https://github.com/ivoputzer/mlx-array/security/advisories/new)** (or directly to the maintainer address listed in `package.json`), including:

1. Affected `mlx-array` version, macOS version, Apple Silicon chip, and Node.js version (`node -v`).
2. Minimal reproduction script or crafted binary fixture demonstrating the issue.
3. Expected vs. observed behavior (error code, leak delta, or crash trace).

We aim to acknowledge reports within **72 hours** and ship a patched release with regression coverage promptly.
