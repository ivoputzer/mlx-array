# 02 — Tensors, Elementwise Math, Reductions & Strided Views

All shape/view, elementwise, and reduction functions are exported as top-level functions (`add(a, b)`, `reshape(x, [2, 4])`) and mirrored as chainable methods on `MLXArray.prototype` (`a.add(b)`, `x.reshape([2, 4])`).

---

## `DType` System & Readback Semantics

### `DType` & `astype(a, targetDtype)`

```ts
type DTypeName =
  | 'bool'
  | 'uint8' | 'uint16' | 'uint32'
  | 'int8'  | 'int16'  | 'int32' | 'int64'
  | 'float16' | 'bfloat16' | 'float32'

const DType: Readonly<{ [K in DTypeName]: K }>
function astype(a: MLXArray, targetDtype: DTypeName): MLXArray
```

| `DType` | `itemsize` | JS Input Mapping (`array()` / `scalar()`) | `.toTypedArray()` Return | `.toFloat32Array()` |
| :--- | :---: | :--- | :--- | :--- |
| `'bool'` | 1 B | `boolean` / `Uint8Array` (`{ dtype: 'bool' }`) | `Uint8Array` (`0` / `1`) | `Float32Array` (`0` / `1`) |
| `'uint8'` | 1 B | `Uint8Array` / `Uint8ClampedArray` | `Uint8Array` | `Float32Array` |
| `'uint16'` | 2 B | `Uint16Array` | `Uint16Array` | `Float32Array` |
| `'uint32'` | 4 B | `Uint32Array` | `Uint32Array` | `Float32Array` |
| `'int8'` | 1 B | `Int8Array` | `Int8Array` | `Float32Array` |
| `'int16'` | 2 B | `Int16Array` | `Int16Array` | `Float32Array` |
| `'int32'` | 4 B | `Int32Array` | `Int32Array` | `Float32Array` |
| `'int64'` | 8 B | `bigint` / `BigInt64Array` | `BigInt64Array` | `Float32Array` (GPU cast) |
| `'float16'` | 2 B | `Float16Array` (Node 24+) / `Uint16Array` (`{ dtype: 'float16' }`) | `Uint16Array` (raw IEEE FP16 bits) | **`Float32Array`** (GPU cast) |
| `'bfloat16'` | 2 B | `Uint16Array` (`{ dtype: 'bfloat16' }`) or `{ dtype: 'bfloat16' }` | `Uint16Array` (raw BF16 bits) | **`Float32Array`** (GPU cast) |
| `'float32'` | 4 B | `number` *(default)* / `Float32Array` | `Float32Array` | `Float32Array` |

- **No `float64` on Metal GPUs**: Apple Silicon Metal shaders do not execute 64-bit IEEE `double`. Passing a `Float64Array` or `{ dtype: 'float64' }` throws `MLXError` (`MLX_ERR_FLOAT64_UNSUPPORTED`) unless you opt into downcasting via `array(f64View, shape, { dtype: 'float32' })` (or `'int64'`).
- **Reading 16-bit floats in JS**: `.toTypedArray()` returns raw 16-bit `Uint16Array` patterns for `'float16'` and `'bfloat16'`. Always call **`.toFloat32Array()`** (or `.item()` / `.toArray()`) when you want decoded JS numbers—the conversion runs on the Metal GPU without allocating leaked temporaries.
- **Readback methods on `MLXArray.prototype`**:
  - `arr.toTypedArray()` — evaluates, ensures contiguity, and copies into an independent V8 `TypedArray`.
  - `arr.toFloat32Array()` — evaluates, casts to `float32` on Metal if needed, and returns a `Float32Array`.
  - `arr.item()` — returns a JS `number`, `boolean` (`'bool'`), or `bigint` (`'int64'`); throws `MLX_ERR_SHAPE_MISMATCH` unless `arr.size === 1`.
  - `arr.toArray()` — reconstructs nested JS arrays matching `arr.shape` (handles `0`-sized dimensions like `[2, 0, 3]` cleanly; returns scalar when `arr.ndim === 0`).
  - `arr.toString()` — human-readable summary `MLXArray(dtype=float32, shape=[2, 3])`.

---

## Tensor Creation

All creation functions accept options as either `{ dtype: 'float16' }` or a bare dtype string `'float16'`, and enforce rank `<= 64` and non-negative 32-bit integer dimensions.

### `array(input, shapeOrOptions?, options?)` & `scalar(value, options?)`

```ts
function array(
  input: ArrayBufferView | unknown[] | ScalarLike,
  shapeOrOptions?: readonly number[] | Int32Array | DTypeOptions | DTypeName,
  options?: DTypeOptions | DTypeName
): MLXArray

function scalar(value: number | boolean | bigint, options?: DTypeOptions | DTypeName): MLXArray
```

- Infers rectangular nested array shapes (`[[1, 2], [3, 4]] -> [2, 2]`) and rejects ragged arrays (`[[1, 2], [3]]`) with `MLX_ERR_SHAPE_MISMATCH`.
- Default dtype inference: `boolean -> 'bool'`, `bigint -> 'int64'`, `number -> 'float32'`, TypedArrays -> matching integer/float `DType` (`Float16Array -> 'float16'`).
- Passing a primitive scalar with an explicit shape (`array(5, [1, 1])`) requires `product(shape) === 1`; use `full([2, 2], 5)` to broadcast-fill multi-element shapes.

### `zeros`, `ones`, `full`, `arange`, `linspace`, `eye`

```ts
function zeros(shape: readonly number[] | Int32Array, options?: DTypeOptions | DTypeName): MLXArray
function ones(shape: readonly number[] | Int32Array, options?: DTypeOptions | DTypeName): MLXArray
function full(shape: readonly number[] | Int32Array, fillValue: ScalarLike | MLXArray, options?: DTypeOptions | DTypeName): MLXArray
function arange(startOrStop: number, stopOrOptions?: number | DTypeOptions | DTypeName, stepOrOptions?: number | DTypeOptions | DTypeName, options?: DTypeOptions | DTypeName): MLXArray
function linspace(start: number, stop: number, numOrOptions?: number | DTypeOptions | DTypeName, options?: DTypeOptions | DTypeName): MLXArray
function eye(n: number, mOrOptions?: number | DTypeOptions | DTypeName, kOrOptions?: number | DTypeOptions | DTypeName, options?: DTypeOptions | DTypeName): MLXArray
```

- `arange(stop)` defaults to `start = 0, step = 1`; rejects `step === 0` or non-finite bounds (`MLX_ERR_INVALID_ARG`).
- `linspace(start, stop, num = 50)` includes both endpoints (`num >= 0`).
- `eye(n, m = n, k = 0)` places `1`s along diagonal offset `k` (`0` = main, `> 0` = superdiagonal, `< 0` = subdiagonal).

---

## Shapes, Strided Views & Structural Manipulation

- **`reshape(a, shape)`**: Supports at most one `-1` inferred dimension (`reshape(x, [batch, -1])`). Zero-copy when `a` is row-contiguous.
- **`flatten(a, startAxis = 0, endAxis = -1)`**: Collapses axes `[startAxis..endAxis]` into 1 axis (a 0D scalar `[]` flattens to `[1]`).
- **`squeeze(a, axes?)`**: Drops unit (`1`-length) axes (all unit axes when `axes` is omitted, or specific axis/axes; throws `MLX_ERR_SHAPE_MISMATCH` if an explicit axis has size `!== 1`).
- **`expandDims(a, axes)`**: Inserts unit (`1`-length) axis/axes at `axes` (supports negative axis indices relative to the *new* rank).
- **`transpose(a, axes?)` & `a.T`**: Permutes dimensions without copying (`axes` must be a permutation of `0..ndim-1`; omitting `axes` or reading `.T` reverses all axes).
- **`broadcastTo(a, shape)`**: Virtually stretches `a` to `shape` following right-to-left broadcasting (`dim === targetDim || dim === 1`) with zero memory allocation.
- **`contiguous(a)`**: Materializes strided/transposed views into dense row-major order.
- **`slice(a, start, stop, strides?)`**: Zero-copy sub-view. Partial `start`/`stop`/`strides` arrays pad remaining trailing axes to full range (`start = 0, stop = dim, stride = 1`, or reversed full bounds when `stride < 0`). Rejects `stride === 0`.
- **`concat(arrays, optionsOrAxis = 0)`**: Concatenates non-empty `MLXArray[]` along an existing `axis` (or flattens all inputs first when `{ axis: null }`). All non-concatenated dimensions must match.
- **`stack(arrays, optionsOrAxis = 0)`**: Stacks equal-shaped `MLXArray[]` along a newly created `axis`.
- **`split(a, indicesOrSections, optionsOrAxis = 0)`**: If `indicesOrSections` is an integer `N`, divides `axis` into `N` equal parts (`dim % N === 0` required); if an integer array `[i0, i1, ...]`, splits at explicit offsets `[0..i0]`, `[i0..i1]`, `[i1..end]`.
- **`repeat(a, repeats, options?)`**: Repeats each element `repeats >= 0` times along `axis` (`null` default flattens first).
- **`tile(a, reps)`**: Repeats the whole tensor block `reps` times per axis (prepends unit axes if `reps.length > a.ndim`).
- **`pad(a, padWidth, options?)`**: Pads `a` by `number` (symmetric all axes), `[before, after]` (all axes), or `[[before0, after0], ...]` (per axis). Supports `mode: 'constant'` (`value = 0` default) or `mode: 'edge'` (replicates boundary values; rejects empty size-`0` padded axes).
- **`tril(x, k = 0)` / `triu(x, k = 0)`**: Zeroes elements above (`tril`) or below (`triu`) diagonal `k` on 2D+ tensors (`k` accepts integer or `{ k }`).

---

## Indexing, Gather & Scatter

### `take(a, indices, options?)`

```ts
function take(
  a: MLXArray,
  indices: MLXArray | Int32Array | readonly number[] | number,
  options?: { axis?: number | null } | number
): MLXArray
```

Gathers slices along `axis` (or from flattened `a` when `axis` is omitted/`null`). Output rank is `a.ndim - 1 + indices.ndim` when `axis` is an integer (e.g. embedding lookup `take(embedTable, tokenIds, { axis: 0 })`: `[Vocab, Dim]` + `[Batch, Seq] -> [Batch, Seq, Dim]`). Temporary index tensors coerced from JS arrays/TypedArrays are disposed automatically in `finally`.

### `takeAlongAxis(a, indices, options?)` & `putAlongAxis(a, indices, values, options?)`

```ts
function takeAlongAxis(
  a: MLXArray,
  indices: MLXArray | ArrayBufferView | readonly unknown[],
  options?: { axis?: number | null } | number | null
): MLXArray

function putAlongAxis(
  a: MLXArray,
  indices: MLXArray | ArrayBufferView | readonly unknown[],
  values: MLXArray | ArrayBufferView | readonly unknown[] | ScalarLike,
  options?: { axis?: number | null } | number | null
): MLXArray
```

- When `axis` is an integer (default `-1`), `indices.ndim` **must equal** `a.ndim` (`MLX_ERR_SHAPE_MISMATCH` otherwise), and `indices` must have an integer dtype (`MLX_ERR_INVALID_DTYPE` for float/bool).
- When `axis === null`, `a` is indexed in flattened 1D form (`indices.ndim === 1`).
- `putAlongAxis` is functional (non-mutating): it returns a new `MLXArray` with `values` (broadcastable to `indices.shape`) scattered at `indices` (negative indices wrap around the target axis dimension on Metal GPU).

---

## Broadcasting & Elementwise Math

### Right-to-Left Broadcasting & Scalar Coercion

Binary and ternary elementwise ops align operand shapes from **right to left** (`[64, 768]` and `[768]` -> `[64, 768]`; `[64, 1]` and `[1, 128]` -> `[64, 128]`).

Passing a JS `number`, `boolean`, or `bigint` (`add(x, 1.0)`, `where(mask, x, -Infinity)`, `atan2(y, 1.0)`) automatically wraps a temporary 0D scalar tensor matching the peer tensor's dtype (preserving `float16` / `bfloat16` without unwanted promotion to `float32`!) and **disposes the temporary scalar handle immediately** inside `finally`, leaking `0` handles even outside `tidy()`.

### Binary & Comparison Ops

- **Arithmetic**: `add(a, b)`, `sub(a, b)`, `mul(a, b)`, `div(a, b)`, `pow(a, b)`, `atan2(y, x)`, `minimum(a, b)`, `maximum(a, b)`
- **Comparisons** (return `'bool'` `MLXArray`): `equal(a, b)`, `notEqual(a, b)`, `less(a, b)`, `lessEqual(a, b)`, `greater(a, b)`, `greaterEqual(a, b)`

### Unary Math, Rounding, Selection & IEEE-754 Predicates

- **Algebraic & transcendental**: `neg(a)`, `abs(a)`, `sqrt(a)`, `rsqrt(a)` ($1/\sqrt{a}$), `square(a)` ($a^2$), `exp(a)`, `expm1(a)` ($\exp(a)-1$, accurate near `0`), `log(a)`, `log1p(a)` ($\ln(1+a)$, accurate near `0`), `sin(a)`, `cos(a)`
- **Rounding & sign**:
  - `floor(a)`, `ceil(a)`, `sign(a)`
  - `round(a, decimalsOrOptions = 0)` — round-half-to-even; accepts integer `decimals` (`round(x, 2)`, `round(x, -1)`) or `{ decimals }`.
- **IEEE-754 predicates** (return `'bool'` `MLXArray`): `isnan(a)`, `isinf(a)`, `isfinite(a)` (on integer/bool tensors, `isnan` and `isinf` return `false` and `isfinite` returns `true`).
- **Conditional & clamping**:
  - `where(condition, x, y)` — selects `x` where `condition` is truthy, `y` otherwise.
  - `clip(a, min?, max?)` — clamps to `[min, max]`; pass `null` for one-sided clamping (`clip(x, 0, null)` or `clip(x, null, 1)`). At least one bound must be non-null.

---

## Reductions, Sorting, Prefix Scans & `einsum`

### Reductions

```ts
function sum(a: MLXArray, options?: ReductionOptions | number | readonly number[]): MLXArray
function mean(a: MLXArray, options?: ReductionOptions | number | readonly number[]): MLXArray
function min(a: MLXArray, options?: ReductionOptions | number | readonly number[]): MLXArray
function max(a: MLXArray, options?: ReductionOptions | number | readonly number[]): MLXArray
function logsumexp(a: MLXArray, options?: ReductionOptions | number | readonly number[]): MLXArray
function variance(a: MLXArray, options?: MomentReductionOptions | number | readonly number[]): MLXArray
export { variance as var }
function std(a: MLXArray, options?: MomentReductionOptions | number | readonly number[]): MLXArray
function norm(a: MLXArray, options?: NormOptions | number | readonly number[]): MLXArray
function argmax(a: MLXArray, options?: ArgReductionOptions | number): MLXArray
function argmin(a: MLXArray, options?: ArgReductionOptions | number): MLXArray
```

- `options` accepts `{ axis, keepDims = false }` or a shorthand axis number / axis array (`sum(x, -1)`, `mean(x, [1, 2])`). Omitting `axis` (or `axis: null`) reduces all elements to a `0D` scalar (`[]`, or `[1, 1, ...]` when `keepDims: true`).
- `variance` (also exported as `var`) and `std` accept `{ ddof = 0 }` (`0` = population divisor $N$, `1` = sample divisor $N-1$).
- `norm` computes Euclidean L2 norm (`ord: 2`, the currently supported order in `norm()`).
- `logsumexp` uses max-shifted exponentiation on Metal GPU, avoiding overflow on inputs like `[1000, 1001, 1002]` (even in `float16`) and returning `-Infinity` (never `NaN`) on all-`-Infinity` masked rows.
- `argmax` / `argmin` take a single integer `axis` (or `null`/omitted for flat index) and return `'uint32'` indices.

### Sorting, Partitioning, `topK`, and Cumulative Scans

- **`sort(a, options?)`**: Ascending values along `axis` (`-1` default, or `null` to flatten).
- **`argsort(a, options?)`**: `'uint32'` indices sorting `a` ascending along `axis` (`-1` default, or `null`).
- **`argpartition(a, kth, options?)`**: `O(N)` partition around rank `kth` along `axis` (`-1` default), returning `'uint32'` indices.
- **`topK(a, k, options?)`**: Returns `{ values, indices }` for the `k` largest elements along `axis` (`-1` default), **guaranteed sorted strictly descending** (`values[..., 0] >= ... >= values[..., k - 1]`, `indices` as `'int32'`).
- **`cumsum(a, options?)` & `cumprod(a, options?)`**: Prefix sum / product along `axis` (`null` default flattens; pass integer `axis` for per-axis scan). Supports `{ axis, reverse = false, inclusive = true, dtype }`.

### `einsum(subscripts, ...operands)`

```ts
function einsum(
  subscripts: string,
  ...operands: [readonly MLXArray[]] | MLXArray[]
): MLXArray
```

Evaluates arbitrary Einstein summation contractions with automatic contraction-path optimization on Metal GPU. Accepts either variadic operands or an operand array:

```js
// Batched multi-head attention logits: [B, H, Q, D] x [B, H, K, D] -> [B, H, Q, K]
using scores = einsum('bhqd,bhkd->bhqk', q, k)

// 2D Axial RoPE outer frequency grid: [Pos] x [Freq] -> [Pos, Freq]
using grid = einsum('i,j->ij', [positions, invFreqs])
```
