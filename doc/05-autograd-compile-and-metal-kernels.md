# 05 — Autograd, Parameter Trees, `compile()` & Custom Metal Kernels

`mlx-array` bridges MLX's functional automatic differentiation and graph compiler across the C11 / N-API boundary using a recursive-mutex C closure trampoline (`g_eval_mutex`) that preserves JavaScript exception identity across C++ stack unwinding and protects V8 thread affinity even when `evalAsync` detaches traced graphs off-thread.

---

## Structured Parameter Trees (`treeFlatten`, `treeUnflatten`, `treeMap`)

Neural network parameters and optimizer states are naturally nested plain objects and arrays (e.g. `{ loraA, loraB }` or `{ params, m, v, step }`), whereas C++ closures consume flat `mlx_vector_array` lists.

```ts
interface TreeDef {
  readonly numLeaves: number
  readonly key: string
}

function treeFlatten(tree: unknown): { leaves: MLXArray[]; treedef: TreeDef }
function treeUnflatten<T = unknown>(treedef: TreeDef, leaves: readonly MLXArray[]): T
function treeMap<T = unknown>(fn: (...leaves: MLXArray[]) => MLXArray, tree: T, ...restTrees: T[]): T
```

- `treeFlatten` performs a deterministic depth-first traversal over plain objects (using `Object.keys`, null-prototype safe, cycle-checked) and arrays, extracting every `MLXArray` leaf while freezing non-tensor static values (`number`, `string`, `boolean`, `null`) into `treedef`.
- `treeUnflatten` reconstructs a fresh container tree matching `treedef` (defining properties safely via `Object.defineProperty` so untrusted `"__proto__"` keys can never pollute `Object.prototype`).
- `treeMap` zips 1 or more trees with identical `treedef.key` blueprints—ideal for functional SGD/AdamW updates:
  ```js
  const nextParams = treeMap((p, g) => p.sub(g.mul(lr)), params, grads)
  ```

---

## Reverse & Forward Autograd (`valueAndGrad`, `grad`, `vjp`, `jvp`, `checkpoint`, `stopGradient`)

### `stopGradient(a)` & `a.stopGradient()`

```ts
function stopGradient(a: MLXArray): MLXArray
```

Acts as an identity no-op in the forward pass while cutting reverse/forward gradient flow through `a` (e.g. freezing reference targets or detached Switch-Transformer token-fraction counts $f_e$).

### `valueAndGrad(fn, options?)` & `grad(fn, options?)`

```ts
interface GradOptions {
  argnums?: number | readonly number[] | Int32Array | null // default 0
  hasAux?: boolean                                         // default false
}

function valueAndGrad(fn: (...args: any[]) => any, options?: GradOptions | number | readonly number[] | Int32Array | null): DisposableTransformCallable<(...args: any[]) => any>
function grad(fn: (...args: any[]) => any, options?: GradOptions | number | readonly number[] | Int32Array | null): DisposableTransformCallable<(...args: any[]) => any>
```

- **Structured parameter trees**: Differentiated argument(s) selected by `argnums` (`0` default, or multi-argument `[0, 1]`) may be single `MLXArray`s or arbitrarily nested plain objects/arrays of `MLXArray`s. Returned gradients mirror the exact input tree structure (`{ loraA: dA, loraB: dB }`), while non-differentiated arguments (`xBatch`, `yBatch`) pass through untouched.
- **Strict `0D` scalar loss requirement**: The primary loss tensor must be a **0D floating-point scalar** (`loss.ndim === 0`, e.g. from `mean(...)` or `sum(...)`). Returning a 1D/2D tensor throws `MLXError` (`MLX_ERR_SHAPE_MISMATCH`); returning an integer tensor throws `MLX_ERR_INVALID_DTYPE`.
- **Auxiliary outputs (`{ hasAux: true }`)**: When `hasAux: true`, `fn` returns `[lossScalar, aux]` (where `aux` can hold logits, accuracy metrics, or nested tensor trees, automatically detached from differentiation):
  - `valueAndGrad(fn, { hasAux: true })(...args)` returns `[[loss, aux], grads]`.
  - `grad(fn, { hasAux: true })(...args)` returns `[grads, aux]`.
- **Callable + `using`-disposable**: Both `valueAndGrad` and `grad` return a directly callable JS function exposing `.dispose()`, `[Symbol.dispose]()`, `.available`, and `.disposed`. The runner itself is **exempt from `tidy()` auto-disposal** so you can instantiate `using stepGrad = valueAndGrad(lossFn)` once outside your training loop and call `stepGrad(params, batch)` inside `tidy()` across thousands of steps with `0 B` leaked handles.

### Low-Level Directional Derivatives: `vjp` & `jvp`

```ts
function vjp(fn: (p: MLXArray) => MLXArray, primals: MLXArray, cotangents: MLXArray): [MLXArray, MLXArray]
function vjp(fn: (...p: MLXArray[]) => MLXArray | MLXArray[], primals: readonly MLXArray[], cotangents: readonly MLXArray[]): [MLXArray[], MLXArray[]]

function jvp(fn: (p: MLXArray) => MLXArray, primals: MLXArray, tangents: MLXArray): [MLXArray, MLXArray]
function jvp(fn: (...p: MLXArray[]) => MLXArray | MLXArray[], primals: readonly MLXArray[], tangents: readonly MLXArray[]): [MLXArray[], MLXArray[]]
```

- `vjp` computes `[outputs, vjpGrads]` (reverse-mode Vector-Jacobian Product $v^\top J$; `cotangents` must match `outputs` count and shapes).
- `jvp` computes `[outputs, jvpTangents]` (forward-mode Jacobian-Vector Product $J v$; `tangents` must match `primals` count and shapes).

### Activation Checkpointing: `checkpoint(fn)`

```ts
function checkpoint<Fn extends (...args: any[]) => any>(fn: Fn): DisposableTransformCallable<Fn>
```

Wraps a pure tensor/tree function `fn` so intermediate activations created inside `fn` are discarded after the forward pass and recomputed on demand during the backward `vjp` / `valueAndGrad` pass, trading ~1 extra forward sub-pass for $O(1)$ per-block activation memory on deep stacks.

---

## Graph Compilation (`compile`, `enableCompile`, `disableCompile`, `setCompileMode`)

```ts
type CompileMode = 'disabled' | 'no_simplify' | 'no_fuse' | 'enabled'

function compile<Fn extends (...args: any[]) => any>(fn: Fn, options?: { shapeless?: boolean } | null): DisposableTransformCallable<Fn>
function enableCompile(): void
function disableCompile(): void
function setCompileMode(mode: CompileMode): void
```

- **What `compile(fn)` fuses**: On the first call for a given input tree signature, MLX traces `fn` once in JS, simplifies algebraic redundancies, and fuses multi-op chains (e.g. `valueAndGrad` + 15-op AdamW update tree) into consolidated Metal compute dispatches. On subsequent calls with matching shapes/dtypes/statics, MLX replays the compiled C++ tape **without re-invoking the JS callback** (`3.46×` faster LoRA AdamW steps on M4 Pro: `0.931 ms/step` vs `3.22 ms/step` eager).
- **Rules & Pitfalls for Compiled Functions**:
  1. **Pure tensor math only**: Do **not** call `evalSync`, `.item()`, `.toTypedArray()`, or mutate external JS counters inside `fn` expecting them to run on every step—side effects execute only during trace misses.
  2. **Pass evolving scalars as `MLXArray`s**: Store optimizer step counters as `scalar(0.0)` inside your state tree (`add(st.step, 1.0)`) rather than passing a changing JS primitive `number` (each distinct JS primitive static value creates a new trace cache key).
  3. **`{ shapeless: true }` caveats**: Compiles a shape-agnostic tape that replays across varying batch/sequence lengths (`B = 4, 9, 17`) without re-tracing. Avoid hardcoded shape-dependent `reshape([B, D])` constants inside `shapeless: true` functions—use relative reductions, `expandDims`, `squeeze`, or `reshape(x, [-1, D])`.
- **Debugging toggles**: `disableCompile()` (or `setCompileMode('disabled')`) makes all `compile(fn)` wrappers execute `fn` eagerly so you can inspect intermediate tensors, then re-enable via `enableCompile()`.

---

## Inline Custom Metal Kernels (`fastMetalKernel` & `MLXMetalKernel`)

When you need a domain-specific fused operation not built into MLX, `fastMetalKernel` JIT-compiles Apple Metal Shading Language (`.metal`) source directly from JavaScript strings and caches the compiled `MTLComputePipelineState`.

```ts
function fastMetalKernel(spec: FastMetalKernelSpec): MLXMetalKernel
```

### `FastMetalKernelSpec` & Auto-Bound MSL Symbols

| Field | Type | Description |
| :--- | :--- | :--- |
| `name` | `string` | Valid C/MSL identifier (`[A-Za-z_][A-Za-z0-9_]*`) naming the kernel. |
| `inputNames` | `string[]` | Parameter names bound to each input `MLXArray` (may be empty `[]` for generator kernels). |
| `outputNames` | `string[]` | Parameter names bound to each output `MLXArray` (`>= 1` required). |
| `source` | `string` | MSL kernel body (do **not** write the outer `[[kernel]] void ...` signature—MLX generates it automatically!). |
| `header` | `string?` | Optional MSL helper functions, structs, or `#include`s placed above the kernel signature. |
| `ensureRowContiguous` | `boolean?` | Materialize strided inputs into dense row-major buffers before launch (`true` default). |
| `atomicOutputs` | `boolean?` | Bind output pointers as `device metal::atomic<T>*` for lock-free atomic reductions (`false` default). |

Inside `source`, MLX automatically binds Metal thread builtins (`thread_position_in_grid`, `thread_position_in_threadgroup`, `threadgroup_position_in_grid`, `threads_per_threadgroup`, `simdgroup_index_in_threadgroup`, `thread_index_in_simdgroup`) plus `<inputName>_shape`, `<inputName>_strides`, and `<inputName>_ndim` whenever your `source` references them (useful when `ensureRowContiguous: false`).

### Executing & Specializing Templates (`kernel.execute(inputs, config)`)

```js
using swigluRes = fastMetalKernel({
  name: 'swiglu_residual',
  inputNames: ['gate', 'up', 'res'],
  outputNames: ['out'],
  source: `
    uint idx = thread_position_in_grid.x;
    if (idx < N) {
      float g = static_cast<float>(gate[idx]);
      float s = g / (1.0f + metal::exp(-g));
      out[idx] = static_cast<T>(s * static_cast<float>(up[idx]) + static_cast<float>(res[idx]));
    }
  `
})

using out = tidy(() => {
  const [y] = swigluRes.execute([gate, up, res], {
    outputShapes: [gate.shape],
    outputDtypes: ['float16'],
    grid: [gate.size, 1, 1],        // total threads across grid (dispatchThreads semantics!)
    threadgroup: [256, 1, 1],
    templateArgs: { T: 'float16', N: gate.size }
  })
  return y
})
```

- **Important — `grid` uses `dispatchThreads` (total threads), NOT threadgroup count**: For `N` elements with 1 element per thread and `threadgroup: [256, 1, 1]`, set `grid: [N, 1, 1]` (not `Math.ceil(N / 256)`) and guard `if (idx < N)` when `N` is not a multiple of threadgroup size or vector width.
- **`templateArgs`**: Accepts a plain object `{ T: 'float16', BLOCK: 64, FAST: true }` or pairs `[['T', 'float16'], ['BLOCK', 64]]`. Strings matching a valid `DTypeName` specialize C++ type parameters (`T -> float16_t` / `float`); booleans and 32-bit integers specialize non-type template constants.
- **MSL compile error safety**: Syntax errors in `source` or `header` never crash Node—MLX's JIT compiler error is trapped cleanly via `Bridge_OnMLXError` and thrown as a catchable `MLXError` (`MLX_ERR_EVAL_FAILED`).
