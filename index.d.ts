/**
 * Package version string (matches `package.json`).
 */
export declare const version: string

/**
 * Standardized error codes attached to every `MLXError.prototype.code`.
 */
export declare const ERR_CODES: Readonly<{
  NO_METAL_DEVICE: 'MLX_ERR_NO_METAL_DEVICE'
  DISPOSED: 'MLX_ERR_DISPOSED'
  INVALID_RESOURCE: 'MLX_ERR_INVALID_RESOURCE'
  INVALID_ARG: 'MLX_ERR_INVALID_ARG'
  INVALID_DTYPE: 'MLX_ERR_INVALID_DTYPE'
  FLOAT64_UNSUPPORTED: 'MLX_ERR_FLOAT64_UNSUPPORTED'
  SHAPE_MISMATCH: 'MLX_ERR_SHAPE_MISMATCH'
  OUT_OF_BOUNDS: 'MLX_ERR_OUT_OF_BOUNDS'
  EVAL_FAILED: 'MLX_ERR_EVAL_FAILED'
  IO: 'MLX_ERR_IO'
}>

export type MLXErrorCode = (typeof ERR_CODES)[keyof typeof ERR_CODES]

/**
 * Typed error thrown by all `mlx-array` validation, GPU evaluation, and I/O operations.
 */
export declare class MLXError extends Error {
  readonly code: MLXErrorCode | string
  constructor (code: MLXErrorCode | string, message: string, options?: ErrorOptions)
}

/**
 * Supported Apple Silicon Metal GPU element data types.
 * Note: Metal GPUs do not support `float64`; pass `{ dtype: 'float32' }` to downcast `Float64Array`.
 */
export type DTypeName =
  | 'bool'
  | 'uint8'
  | 'uint16'
  | 'uint32'
  | 'int8'
  | 'int16'
  | 'int32'
  | 'int64'
  | 'float16'
  | 'bfloat16'
  | 'float32'

/**
 * Frozen lookup map of all 11 supported `DType` identifiers.
 */
export declare const DType: Readonly<{
  [K in DTypeName]: K
}>

export interface DTypeOptions {
  dtype?: DTypeName
}

export interface AxisOption {
  /**
   * Axis index to operate along (`0` = down rows, `1` = across columns, `-1` = last axis).
   */
  axis?: number | null
}

export interface ReductionOptions {
  /**
   * Axis or axes to collapse. Omit or pass `null` to collapse all elements into a 0D scalar.
   * Example on `[50, 768]`: `{ axis: 0 }` -> `[768]`; `{ axis: -1 }` -> `[50]`.
   */
  axis?: number | readonly number[] | Int32Array | null
  /**
   * Keep collapsed axes with size `1` (e.g. `[50, 768]` with `{ axis: -1, keepDims: true }` -> `[50, 1]`)
   * so broadcasting back against `[50, 768]` works without reshaping.
   */
  keepDims?: boolean
}

export interface MomentReductionOptions extends ReductionOptions {
  /**
   * Delta degrees of freedom (`0` = population divisor `N`, `1` = sample divisor `N - 1`). Defaults to `0`.
   */
  ddof?: number
}

export interface NormOptions extends ReductionOptions {
  /**
   * Vector/matrix norm order (defaults to L2 Euclidean norm `2`).
   */
  ord?: number
}

export interface ArgReductionOptions {
  /**
   * Single axis along which to find the index of the maximum/minimum value, or `null`/omitted for flat index.
   */
  axis?: number | null
  keepDims?: boolean
}

export interface RoundOptions {
  /** Number of decimal places to round to (`0` default; supports negative values for tens/hundreds). */
  decimals?: number
}

export interface SoftmaxOptions {
  /**
   * Axis or axes over which probabilities sum to `1.0` (defaults to `-1`, the last axis).
   */
  axis?: number | readonly number[] | Int32Array | null
  /**
   * Compute internal exponentials in `float32` when input is `float16` / `bfloat16` (defaults to `true`).
   */
  precise?: boolean
}

export interface L2NormalizeOptions {
  /**
   * Axis along which to compute each vector's L2 length (defaults to `-1`).
   */
  axis?: number | readonly number[] | Int32Array | null
  /**
   * Small floor (`1e-12` default) preventing division-by-zero `NaN` on all-zero vectors.
   */
  eps?: number
}

export interface CosineSimilarityOptions {
  /**
   * Set `true` when `a` and `b` are already L2-normalized to skip redundant norm computation.
   */
  normalized?: boolean
  eps?: number
}

export interface MeanPoolOptions {
  eps?: number
}

export type ImageLayout = 'NCHW' | 'NHWC' | 'CHW' | 'HWC'

export interface PrepareImageOptions {
  /** Image width in pixels (`W`). */
  width: number
  /** Image height in pixels (`H`). */
  height: number
  /** Output color channels (`3` strips alpha from 4-channel RGBA buffers automatically). Defaults to `3`. */
  channels?: 1 | 3 | 4
  /** Per-channel mean subtracted after scaling `[0..255] -> [0..1]`, or `null` to skip. Defaults to ImageNet `[0.485, 0.456, 0.406]`. */
  mean?: readonly number[] | null
  /** Per-channel standard deviation divisor, or `null` to skip. Defaults to ImageNet `[0.229, 0.224, 0.225]`. */
  std?: readonly number[] | null
  /** Target tensor dimension layout: `'NCHW'` (`[1, C, H, W]`, default), `'NHWC'` (`[1, H, W, C]`), `'CHW'`, or `'HWC'`. */
  layout?: ImageLayout
  /** Target floating-point dtype (`'float32'` default, or `'float16'` / `'bfloat16'` for 16-bit VLM encoders). */
  dtype?: DTypeName
}

export interface TopKResult {
  /** Top `k` values sorted strictly descending (`values[..., 0] >= values[..., 1] >= ...`). */
  values: MLXArray
  /** Corresponding `int32` indices along the target axis. */
  indices: MLXArray
}

export interface AlignedBufferResult {
  buffer: ArrayBuffer
  isPageAligned: boolean
  byteLength: number
  alignedByteLength: number
}

export type AlignedFloat32Array = Float32Array & {
  readonly isPageAligned: boolean
}

export type ScalarLike = number | boolean | bigint
export type TensorOrScalar = MLXArray | ScalarLike

export interface EvalAsyncOptions {
  signal?: AbortSignal
}

export type ReadbackTypedArray =
  | Float32Array
  | Int32Array
  | Int16Array
  | Int8Array
  | Uint32Array
  | Uint16Array
  | Uint8Array
  | BigInt64Array

/**
 * Base native handle wrapper supporting Node 22+ `using` (`[Symbol.dispose]()`) and tombstoned `.dispose()`.
 */
export declare class MLXResource {
  constructor (ref: object)
  readonly ref: object | null
  readonly available: boolean
  assertAvailable (): void
  /** Releases underlying Unified Memory handle immediately; returns `true` on first call, `false` if already disposed. */
  dispose (): boolean
  [Symbol.dispose] (): void
}

/**
 * N-dimensional tensor backed by Apple Silicon Unified Memory and lazy Metal GPU evaluation.
 *
 * Shape quick-reference:
 * - `[]` (0D scalar): 1 number (`size === 1`)
 * - `[768]` (1D vector): 768 numbers
 * - `[50, 768]` (2D matrix): 50 rows × 768 columns
 * - `[1, 3, 224, 224]` (4D batch): 1 image × 3 RGB channels × 224 height × 224 width
 */
export declare class MLXArray extends MLXResource {
  constructor (ref: object, options?: { isZeroCopy?: boolean })
  /** `true` if backed directly by a 16 KB page-aligned JS `ArrayBuffer` without copying. */
  readonly isZeroCopy: boolean
  /** Array of dimension lengths, e.g. `[50, 768]` or `[]` for a 0D scalar. Never triggers GPU evaluation. */
  readonly shape: number[]
  /** Number of dimensions (`shape.length`). */
  readonly ndim: number
  /** Element data type name (`'float32'`, `'float16'`, `'bfloat16'`, `'int32'`, `'uint8'`, etc.). */
  readonly dtype: DTypeName
  /** Total element count (`product(shape)`). */
  readonly size: number
  /** Bytes per element (`4` for `float32`/`int32`, `2` for `float16`/`bfloat16`, `1` for `uint8`/`bool`). */
  readonly itemsize: number
  /** Total tensor byte size (`size * itemsize`). Never triggers GPU evaluation. */
  readonly nbytes: number
  /** Zero-copy view with all axes reversed (2D matrix transpose `[Rows, Cols] -> [Cols, Rows]`). */
  readonly T: MLXArray

  /** Lazy GPU cast to `targetDtype`. */
  astype (targetDtype: DTypeName): MLXArray
  /** Reshapes tensor to `shape` (allowing at most one `-1` inferred dimension). */
  reshape (shape: readonly number[] | Int32Array): MLXArray
  /** Collapses axes from `startAxis` through `endAxis` into a single dimension. */
  flatten (startAxis?: number, endAxis?: number): MLXArray
  /** Removes axes of length `1`. */
  squeeze (axes?: number | readonly number[] | Int32Array | null): MLXArray
  /** Inserts new length-`1` axis/axes at the specified position(s). */
  expandDims (axes: number | readonly number[] | Int32Array): MLXArray
  /** Zero-copy axis permutation view (reverses all axes when `axes` is omitted). */
  transpose (axes?: readonly number[] | Int32Array | null): MLXArray
  /** Zero-copy virtual stretch to `shape` (right-aligned broadcasting). */
  broadcastTo (shape: readonly number[] | Int32Array): MLXArray
  /** Materializes strided views into dense row-major memory layout. */
  contiguous (): MLXArray
  /** Zero-copy strided sub-region view `[start[i] .. stop[i]]` stepping by `strides[i]`. */
  slice (
    start: readonly number[] | Int32Array,
    stop: readonly number[] | Int32Array,
    strides?: readonly number[] | Int32Array
  ): MLXArray
  /** Gathers elements or slices (e.g. embedding rows `{ axis: 0 }`) at integer `indices`. */
  take (
    indices: MLXArray | Int32Array | readonly number[] | number,
    options?: AxisOption | number
  ): MLXArray
  /** Splits tensor into equal sections (`number`) or at explicit split offsets (`number[]`) along `axis`. */
  split (
    indicesOrSections: number | readonly number[] | Int32Array,
    options?: AxisOption | number
  ): MLXArray[]

  add (other: TensorOrScalar): MLXArray
  sub (other: TensorOrScalar): MLXArray
  mul (other: TensorOrScalar): MLXArray
  div (other: TensorOrScalar): MLXArray
  pow (other: TensorOrScalar): MLXArray
  neg (): MLXArray
  abs (): MLXArray
  sqrt (): MLXArray
  rsqrt (): MLXArray
  square (): MLXArray
  exp (): MLXArray
  log (): MLXArray
  log1p (): MLXArray
  expm1 (): MLXArray
  sin (): MLXArray
  cos (): MLXArray
  floor (): MLXArray
  ceil (): MLXArray
  round (decimalsOrOptions?: number | RoundOptions): MLXArray
  sign (): MLXArray
  isnan (): MLXArray
  isinf (): MLXArray
  isfinite (): MLXArray
  clip (min?: TensorOrScalar | null, max?: TensorOrScalar | null): MLXArray
  sum (options?: ReductionOptions | number | readonly number[]): MLXArray
  mean (options?: ReductionOptions | number | readonly number[]): MLXArray
  min (options?: ReductionOptions | number | readonly number[]): MLXArray
  max (options?: ReductionOptions | number | readonly number[]): MLXArray
  logsumexp (options?: ReductionOptions | number | readonly number[]): MLXArray
  variance (options?: MomentReductionOptions | number | readonly number[]): MLXArray
  std (options?: MomentReductionOptions | number | readonly number[]): MLXArray
  norm (options?: NormOptions | number | readonly number[]): MLXArray
  argmax (options?: ArgReductionOptions | number): MLXArray
  argmin (options?: ArgReductionOptions | number): MLXArray
  /** Acts as identity in forward pass while blocking reverse/forward autograd gradient flow. */
  stopGradient (): MLXArray
  matmul (other: MLXArray): MLXArray
  softmax (options?: SoftmaxOptions | number): MLXArray
  logSoftmax (options?: SoftmaxOptions | number): MLXArray

  /** Evaluates pending graph, ensures dense row-major contiguity, and copies into an independent V8 `TypedArray`. */
  toTypedArray (): ReadbackTypedArray
  /** Universal `Float32Array` readback — casts `float16`, `bfloat16`, or integer tensors on Metal GPU automatically. */
  toFloat32Array (): Float32Array
  /** Extracts the single JS value (`number | boolean | bigint`) from a 1-element tensor (`size === 1`). */
  item (): number | boolean | bigint
  /** Reconstructs nested JS arrays matching `this.shape` (or scalar value when `ndim === 0`). */
  toArray (): unknown
  toString (): string
}

/**
 * Disposable container returned by `loadSafetensors()`, supporting `using bundle = await loadSafetensors(path)`.
 */
export declare class SafetensorsBundle {
  tensors: Record<string, MLXArray>
  metadata: Record<string, string>
  constructor (tensors: Record<string, MLXArray>, metadata: Record<string, string>)
  readonly available: boolean
  /** Disposes every `MLXArray` inside `this.tensors` and returns the count of freed tensors. */
  dispose (): number
  [Symbol.dispose] (): void
}

/** Disposes all `MLXArray` instances found inside an object, array, `Map`, `Set`, or `SafetensorsBundle`. */
export declare function disposeAll (container: unknown): number

/** Loads a `.safetensors` file (`~/...` supported) off-thread, returning `{ tensors, metadata }` with `[Symbol.dispose]()`. */
export declare function loadSafetensors (filePath: string): Promise<SafetensorsBundle>

/** Atomically writes a named map of `MLXArray`s (and optional string `metadata`) to a `.safetensors` file. */
export declare function saveSafetensors (
  filePath: string,
  tensors: Record<string, MLXArray>,
  metadata?: Record<string, string>
): Promise<void>

/** Loads a `.npy` file (`~/...` supported) off-thread into an `MLXArray`. */
export declare function loadNpy (filePath: string): Promise<MLXArray>

/** Atomically writes an `MLXArray` (evaluating lazy graphs & ensuring row-major contiguity) to a `.npy` file. */
export declare function saveNpy (filePath: string, array: MLXArray): Promise<void>

/** Casts `a` to `targetDtype` lazily on the GPU. */
export declare function astype (a: MLXArray, targetDtype: DTypeName): MLXArray
/** Reshapes `a` to `shape` without copying when contiguous (at most one `-1` dimension may be inferred). */
export declare function reshape (a: MLXArray, shape: readonly number[] | Int32Array): MLXArray
/** Flattens dimensions from `startAxis` (default `0`) through `endAxis` (default `-1`) into a single axis. */
export declare function flatten (a: MLXArray, startAxis?: number, endAxis?: number): MLXArray
/** Removes length-`1` dimensions (all unit axes when `axes` is omitted, or the specified axis/axes). */
export declare function squeeze (a: MLXArray, axes?: number | readonly number[] | Int32Array | null): MLXArray
/** Inserts length-`1` dimension(s) at `axes` (e.g. `[768]` with `axis: 0` -> `[1, 768]`). */
export declare function expandDims (a: MLXArray, axes: number | readonly number[] | Int32Array): MLXArray
/** Zero-copy view permuting dimensions (reverses axes when `axes` is omitted, e.g. `[50, 768] -> [768, 50]`). */
export declare function transpose (a: MLXArray, axes?: readonly number[] | Int32Array | null): MLXArray
/** Zero-copy view virtually stretching `a` to `shape` using right-to-left broadcasting rules. */
export declare function broadcastTo (a: MLXArray, shape: readonly number[] | Int32Array): MLXArray
/** Ensures dense row-major contiguous layout in memory. */
export declare function contiguous (a: MLXArray): MLXArray
/** Zero-copy strided slice along leading or all axes (supports negative indices and stepped strides). */
export declare function slice (
  a: MLXArray,
  start: readonly number[] | Int32Array,
  stop: readonly number[] | Int32Array,
  strides?: readonly number[] | Int32Array
): MLXArray
/** Gathers elements or slices along `axis` at integer `indices` (e.g. embedding lookup `take(weights, tokenIds, { axis: 0 })`). */
export declare function take (
  a: MLXArray,
  indices: MLXArray | Int32Array | readonly number[] | number,
  options?: AxisOption | number
): MLXArray
/** Concatenates multiple `MLXArray`s along an existing `axis` (default `0`). */
export declare function concat (arrays: readonly MLXArray[], options?: AxisOption | number): MLXArray
/** Stacks equal-shaped `MLXArray`s along a newly inserted `axis` (default `0`). */
export declare function stack (arrays: readonly MLXArray[], options?: AxisOption | number): MLXArray
/** Splits `a` into `N` equal parts (`number`) or at explicit split indices (`number[]`) along `axis` (default `0`). */
export declare function split (
  a: MLXArray,
  indicesOrSections: number | readonly number[] | Int32Array,
  options?: AxisOption | number
): MLXArray[]

export declare function add (a: TensorOrScalar, b: TensorOrScalar): MLXArray
export declare function sub (a: TensorOrScalar, b: TensorOrScalar): MLXArray
export declare function mul (a: TensorOrScalar, b: TensorOrScalar): MLXArray
export declare function div (a: TensorOrScalar, b: TensorOrScalar): MLXArray
export declare function pow (a: TensorOrScalar, b: TensorOrScalar): MLXArray
export declare function minimum (a: TensorOrScalar, b: TensorOrScalar): MLXArray
export declare function maximum (a: TensorOrScalar, b: TensorOrScalar): MLXArray
export declare function equal (a: TensorOrScalar, b: TensorOrScalar): MLXArray
export declare function notEqual (a: TensorOrScalar, b: TensorOrScalar): MLXArray
export declare function less (a: TensorOrScalar, b: TensorOrScalar): MLXArray
export declare function lessEqual (a: TensorOrScalar, b: TensorOrScalar): MLXArray
export declare function greater (a: TensorOrScalar, b: TensorOrScalar): MLXArray
export declare function greaterEqual (a: TensorOrScalar, b: TensorOrScalar): MLXArray
/** Elementwise four-quadrant inverse tangent `atan2(y, x)` in radians `[-pi, pi]`, supporting scalar coercion on either operand. */
export declare function atan2 (y: TensorOrScalar, x: TensorOrScalar): MLXArray

export declare function neg (a: MLXArray): MLXArray
export declare function abs (a: MLXArray): MLXArray
export declare function sqrt (a: MLXArray): MLXArray
export declare function rsqrt (a: MLXArray): MLXArray
export declare function square (a: MLXArray): MLXArray
export declare function exp (a: MLXArray): MLXArray
export declare function log (a: MLXArray): MLXArray
/** Numerically accurate elementwise `log(1 + a)` for small magnitudes `|a| << 1`. */
export declare function log1p (a: MLXArray): MLXArray
/** Numerically accurate elementwise `exp(a) - 1` for small magnitudes `|a| << 1`. */
export declare function expm1 (a: MLXArray): MLXArray
export declare function sin (a: MLXArray): MLXArray
export declare function cos (a: MLXArray): MLXArray
/** Elementwise largest integer `<= a` (preserving dtype). */
export declare function floor (a: MLXArray): MLXArray
/** Elementwise smallest integer `>= a` (preserving dtype). */
export declare function ceil (a: MLXArray): MLXArray
/** Elementwise round-to-nearest-even to `decimals` places (`0` default; accepts `number` or `{ decimals }`). */
export declare function round (a: MLXArray, decimalsOrOptions?: number | RoundOptions): MLXArray
/** Elementwise numerical sign (`-1`, `0`, or `+1`). */
export declare function sign (a: MLXArray): MLXArray
/** Elementwise IEEE-754 `NaN` predicate returning a `bool` `MLXArray`. */
export declare function isnan (a: MLXArray): MLXArray
/** Elementwise IEEE-754 `±Infinity` predicate returning a `bool` `MLXArray`. */
export declare function isinf (a: MLXArray): MLXArray
/** Elementwise IEEE-754 finite-number predicate (`!isnan && !isinf`) returning a `bool` `MLXArray`. */
export declare function isfinite (a: MLXArray): MLXArray

/** Elementwise ternary selection: picks `x` where `condition` is truthy, `y` otherwise. */
export declare function where (
  condition: TensorOrScalar,
  x: TensorOrScalar,
  y: TensorOrScalar
): MLXArray
/** Clamps elements of `a` to `[min, max]` (pass `null` for `min` or `max` for one-sided clamping). */
export declare function clip (
  a: MLXArray,
  min?: TensorOrScalar | null,
  max?: TensorOrScalar | null
): MLXArray

export declare function sum (a: MLXArray, options?: ReductionOptions | number | readonly number[]): MLXArray
export declare function mean (a: MLXArray, options?: ReductionOptions | number | readonly number[]): MLXArray
export declare function min (a: MLXArray, options?: ReductionOptions | number | readonly number[]): MLXArray
export declare function max (a: MLXArray, options?: ReductionOptions | number | readonly number[]): MLXArray
/** Numerically stable `log(sum(exp(a)))` reduction along `axis` (single integer, array of axes, or `null`/omitted for full tensor). */
export declare function logsumexp (a: MLXArray, options?: ReductionOptions | number | readonly number[]): MLXArray
export declare function variance (a: MLXArray, options?: MomentReductionOptions | number | readonly number[]): MLXArray
export { variance as var }
export declare function std (a: MLXArray, options?: MomentReductionOptions | number | readonly number[]): MLXArray
export declare function norm (a: MLXArray, options?: NormOptions | number | readonly number[]): MLXArray
export declare function argmax (a: MLXArray, options?: ArgReductionOptions | number): MLXArray
export declare function argmin (a: MLXArray, options?: ArgReductionOptions | number): MLXArray

/**
 * Matrix / batched tensor multiplication on Metal GPU.
 * Examples: `[M, K] @ [K, N] -> [M, N]`, `[B, H, M, K] @ [B, H, K, N] -> [B, H, M, N]`.
 */
export declare function matmul (a: MLXArray, b: MLXArray): MLXArray

/** Inner product for 1D vectors (`[D], [D] -> []`), scalar multiply for 0D scalars, or `matmul` for 2D+ tensors. */
export declare function dot (a: MLXArray, b: MLXArray): MLXArray

/** Fused Metal `softmax` along `axis` (default `-1`). */
export declare function softmax (a: MLXArray, options?: SoftmaxOptions | number): MLXArray

/** Numerically stable max-shifted `logSoftmax` along `axis` (default `-1`). */
export declare function logSoftmax (a: MLXArray, options?: SoftmaxOptions | number): MLXArray

/**
 * Returns the top `k` largest elements and their `int32` indices along `axis` (default `-1`),
 * guaranteed in **strictly descending order** (`values[..., 0] >= ... >= values[..., k - 1]`).
 */
export declare function topK (a: MLXArray, k: number, options?: AxisOption | number): TopKResult

/**
 * Scales vectors along `axis` (default `-1`) to unit L2 length (`||x||_2 = 1`),
 * safely returning `0`s (never `NaN`) for all-zero vectors. Leaks zero intermediate handles.
 */
export declare function l2Normalize (x: MLXArray, options?: L2NormalizeOptions | number): MLXArray

/**
 * Computes cosine similarity between 1D (`[D]`) or 2D (`[N, D]`) embedding tensors:
 * - `[D]` vs `[D]` -> `[]` (0D scalar)
 * - `[D]` vs `[N, D]` -> `[N]` (1D corpus scores)
 * - `[M, D]` vs `[N, D]` -> `[M, N]` (all-pairs similarity matrix in one Metal GEMM)
 */
export declare function cosineSimilarity (
  a: MLXArray,
  b: MLXArray,
  options?: CosineSimilarityOptions
): MLXArray

/**
 * Attention-mask-aware mean pooling over sequence tokens:
 * `[Batch, SeqLen, HiddenDim]` + optional `[Batch, SeqLen]` (`1` = real token, `0` = pad) -> `[Batch, HiddenDim]`.
 */
export declare function meanPool (
  hiddenStates: MLXArray,
  attentionMask?: MLXArray | readonly number[] | readonly number[][] | null,
  options?: MeanPoolOptions
): MLXArray

/** Extracts token index `0` (`[CLS]` / BOS embedding): `[Batch, SeqLen, HiddenDim] -> [Batch, HiddenDim]`. */
export declare function clsPool (hiddenStates: MLXArray): MLXArray

/**
 * Fused GPU vision preprocessing: converts raw `Uint8Array` RGB/RGBA pixels (`[H, W, C]`),
 * strips alpha if RGBA -> RGB, scales `/ 255`, normalizes `(x - mean) / std`, and transposes to `'NCHW'` or `'NHWC'`.
 */
export declare function prepareImageTensor (
  pixels: Uint8Array | Uint8ClampedArray | MLXArray,
  options: PrepareImageOptions
): MLXArray

/** Allocates an Apple Silicon 16 KB (`16384`-byte) page-aligned `ArrayBuffer` (with safe V8 sandbox fallback). */
export declare function createAlignedBuffer (byteLength: number): AlignedBufferResult

/** Allocates a `Float32Array` backed by 16 KB page-aligned memory for zero-copy `fromBufferZeroCopy()` sharing. */
export declare function createAlignedFloat32Array (length: number): AlignedFloat32Array

/**
 * Wraps a `TypedArray` directly into Metal Unified Memory without copying when pointer and byte length
 * are 16 KB (`16384`-byte) page-aligned, falling back transparently to a safe copy otherwise (`arr.isZeroCopy`).
 */
export declare function fromBufferZeroCopy (
  input: ArrayBufferView,
  shapeOrOptions?: readonly number[] | Int32Array | DTypeOptions | DTypeName,
  options?: DTypeOptions | DTypeName
): MLXArray

/** Synchronously executes pending lazy GPU computation graphs for one or more `MLXArray`s. */
export declare function evalSync (...arrays: Array<MLXArray | MLXArray[]>): void

/** Executes pending lazy GPU computation graphs off the V8 main thread via `napi_async_work`. */
export declare function evalAsync (
  ...args: Array<MLXArray | MLXArray[] | EvalAsyncOptions>
): Promise<void>

/** Type guard returning `true` when `value` is an `MLXArray` instance. */
export declare function isMLXArray (value: unknown): value is MLXArray

/**
 * Executes synchronous graph construction `fn()` and automatically `.dispose()`s every intermediate `MLXArray`
 * created inside `fn()` except those returned directly or inside arrays, plain objects, `Map`s, `Set`s, or marked via `keep()`.
 */
export declare function tidy<T> (fn: () => T): T

/**
 * Executes an async (or synchronous) graph/evaluation workflow `fn()` inside an isolated `AsyncLocalStorage` scope,
 * automatically `.dispose()`ing every intermediate `MLXArray` created across `await` boundaries except those returned
 * directly or inside arrays, plain objects, `Map`s, `Set`s, `SafetensorsBundle`s, or marked via `keep()`.
 */
export declare function asyncTidy<T> (fn: () => T | PromiseLike<T>): Promise<Awaited<T>>

/** Marks `tensor` inside an active `tidy()` scope so it is not automatically disposed when `tidy()` exits. */
export declare function keep<T extends MLXArray> (tensor: T): T

/** Constructs a 0D scalar `MLXArray` (`shape = []`) from a JS `number`, `boolean`, or `bigint`. */
export declare function scalar (value: ScalarLike, options?: DTypeOptions | DTypeName): MLXArray

/**
 * Constructs an `MLXArray` from a `TypedArray`, rectangular nested JS array, or scalar primitive.
 *Example: `using m = array([[1, 2, 3], [4, 5, 6]])` -> `shape = [2, 3]`, `dtype = 'float32'`.
 */
export declare function array (
  input: ArrayBufferView | unknown[] | ScalarLike,
  shapeOrOptions?: readonly number[] | Int32Array | DTypeOptions | DTypeName,
  options?: DTypeOptions | DTypeName
): MLXArray

/** Constructs a tensor of `shape` filled with `0`s (default `dtype = 'float32'`). */
export declare function zeros (shape: readonly number[] | Int32Array, options?: DTypeOptions | DTypeName): MLXArray
/** Constructs a tensor of `shape` filled with `1`s (default `dtype = 'float32'`). */
export declare function ones (shape: readonly number[] | Int32Array, options?: DTypeOptions | DTypeName): MLXArray
/** Constructs a tensor of `shape` filled with `fillValue`. */
export declare function full (
  shape: readonly number[] | Int32Array,
  fillValue: ScalarLike | MLXArray,
  options?: DTypeOptions | DTypeName
): MLXArray
/** Constructs a 1D evenly spaced range `[start, start + step, ...)` stopping before `stop`. */
export declare function arange (
  startOrStop: number,
  stopOrOptions?: number | DTypeOptions | DTypeName,
  stepOrOptions?: number | DTypeOptions | DTypeName,
  options?: DTypeOptions | DTypeName
): MLXArray
/** Constructs `num` (default `50`) evenly spaced values over `[start, stop]` inclusive. */
export declare function linspace (
  start: number,
  stop: number,
  numOrOptions?: number | DTypeOptions | DTypeName,
  options?: DTypeOptions | DTypeName
): MLXArray
/** Constructs an `[n, m]` 2D matrix with `1`s on the `k`-th diagonal and `0`s elsewhere. */
export declare function eye (
  n: number,
  mOrOptions?: number | DTypeOptions | DTypeName,
  kOrOptions?: number | DTypeOptions | DTypeName,
  options?: DTypeOptions | DTypeName
): MLXArray

export interface DeviceInfo {
  deviceName: string
  architecture: string
  maxBufferLength: number
  maxRecommendedWorkingSetSize: number
  memorySize: number
  resourceLimit: number
}

export interface MemorySnapshot {
  active: number
  cache: number
  peak: number
  total: number
  memoryLimit: number
  cacheLimit: number
  usage: number
  usagePercent: number
}

/** Returns `true` when an Apple Silicon Metal GPU device is accessible in the current process. */
export declare function isMetalAvailable (): boolean
/** Queries Apple Silicon Metal GPU architecture and Unified Memory hardware limits. */
export declare function deviceInfo (): DeviceInfo
/** Reads current MLX Unified Memory allocator metrics (`active`, `cache`, `peak`, `total`, `usagePercent`). */
export declare function memorySnapshot (): MemorySnapshot
/** Releases recyclable buffers currently held in MLX's Metal allocator pool. */
export declare function clearCache (): void
/** Resets MLX's high-water `peak` Unified Memory counter. */
export declare function resetPeakMemory (): void
/** Sets MLX's recyclable buffer cache limit in bytes and returns the previous limit. */
export declare function setCacheLimit (bytes: number): number
/** Sets MLX's active memory limit in bytes and returns the previous limit. */
export declare function setMemoryLimit (bytes: number): number
/** Formats a byte count into human-readable units (`'0 B'`, `'64 MB'`, `'1.5 GB'`). */
export declare function formatBytes (bytes: number): string
/** Formats a `MemorySnapshot` into a multi-line human-readable telemetry summary. */
export declare function formatMemory (snapshot?: Partial<MemorySnapshot>): string

// ============================================================================
// v0.2: ACTIVATIONS, FUSED TRANSFORMER KERNELS & AFFINE QUANTIZATION
// ============================================================================

export type GeluApproximation = 'none' | 'tanh'

export interface GeluOptions {
  /** Approximation mode (`'none'` / `false` for exact `erf` GELU; `'tanh'` / `true` for fast `tanh` GELU). */
  approximate?: GeluApproximation | boolean
}

export interface DiagonalOffsetOptions {
  /** Diagonal offset (`0` = main diagonal, `> 0` = above main, `< 0` = below main). */
  k?: number
}

export interface NormEpsOptions {
  /** Numerical stability floor added inside reciprocal square root (`1e-5` default). */
  eps?: number
}

export interface FastRopeOptions {
  /** Interleaved adjacent pair rotation (`true`, Llama/GPT-J) vs half-rotated (`false`, GPT-NeoX/Qwen). Defaults to `false`. */
  traditional?: boolean
  /** Geometric frequency base (`10000` default). Omit or pass `undefined` when providing custom `freqs`. */
  base?: number | null
  /** Position scaling factor (`1.0` default). */
  scale?: number
  /** Integer token position offset or dynamic integer `MLXArray` offset (scalar or `[Batch]`). Defaults to `0`. */
  offset?: number | MLXArray
  /** Optional custom 1D inverse frequency tensor of shape `[dims / 2]`. */
  freqs?: MLXArray | null
}

export type SdpaMaskMode = '' | 'causal' | 'array'

export interface FastSdpaOptions {
  /** Query-key dot-product scale factor (defaults to `1 / Math.sqrt(headDim)`). */
  scale?: number
  /** Masking mode: `''` (unmasked), `'causal'` (autoregressive lower-triangular), or `'array'` (explicit `mask`). */
  maskMode?: SdpaMaskMode
  /** Optional boolean/additive attention mask `MLXArray` (broadcastable to `[B, H_q, L_q, L_k]`) or `'causal'`. */
  mask?: MLXArray | 'causal' | null
}

export type QuantizationMode = 'affine' | 'mxfp4' | 'mxfp8' | 'nvfp4'
export type FloatingDTypeName = 'float16' | 'bfloat16' | 'float32'
export type IntegerDTypeName = 'int8' | 'int16' | 'int32' | 'int64' | 'uint8' | 'uint16' | 'uint32'

export interface QuantizeOptions {
  /** Quantization block size along the last axis (`64` default for `'affine'`; `32`/`64`/`128` supported). */
  groupSize?: number
  /** Bits per quantized weight (`4` default for `'affine'`; `1 | 2 | 3 | 4 | 5 | 6 | 8` supported). */
  bits?: number
  /** Quantization scheme (`'affine'` default, or `'mxfp4'` / `'mxfp8'` / `'nvfp4'`). */
  mode?: QuantizationMode
}

export interface QuantizedResult {
  /** Bit-packed `uint32` weight matrix. */
  weights: MLXArray
  /** Per-group scale factors. */
  scales: MLXArray
  /** Per-group affine zero-point biases (`MLXArray` for `'affine'`, `null` for non-affine modes). */
  biases: MLXArray | null
}

export interface DequantizeOptions extends QuantizeOptions {
  /** Target floating-point dtype (`'float16'` default). */
  dtype?: FloatingDTypeName | null
  /** Optional biases tensor when using 3-argument `dequantize(weights, scales, options)` form. */
  biases?: MLXArray | null
}

export interface QuantizedMatmulOptions extends QuantizeOptions {
  /** Whether quantized weights are stored transposed `[Out, In_packed]` (`true` default). */
  transpose?: boolean
  /** Optional biases tensor when using 4-argument `quantizedMatmul(x, weights, scales, options)` form. */
  biases?: MLXArray | null
}

export interface GatherQmmOptions extends QuantizedMatmulOptions {
  /** Optional integer indices gathering rows/batches from `x` (`MLXArray`, integer `TypedArray`, or nested integer array). */
  lhsIndices?: MLXArray | ArrayBufferView | readonly unknown[] | null
  /** Optional integer expert indices gathering expert matrices from `[numExperts, Out, In_packed]` `weights`. */
  rhsIndices?: MLXArray | ArrayBufferView | readonly unknown[] | null
  /** Optional per-expert `float32` global scale tensor (supported for `'nvfp4'` mode with expert indices). */
  globalScale?: MLXArray | null
  /** Hint that expert indices are pre-sorted ascending for coalesced MoE Metal dispatch (`false` default). */
  sortedIndices?: boolean
}

export type MetalDim3 =
  | number
  | readonly [number]
  | readonly [number, number]
  | readonly [number, number, number]
  | readonly number[]
  | Int32Array

export type MetalTemplateArgValue = DTypeName | number | boolean

export interface FastMetalKernelSpec {
  /** C/MSL identifier suffix for the generated Metal compute function (`custom_kernel_<name>`). */
  name: string
  /** Ordered C/MSL parameter names bound to each input `MLXArray` (`<name>_shape`, `<name>_strides`, `<name>_ndim` auto-bound when referenced). */
  inputNames: readonly string[]
  /** Ordered C/MSL parameter names bound to each output `MLXArray` (must contain at least 1 output). */
  outputNames: readonly string[]
  /** Metal Shading Language function body (MLX wraps the `[[kernel]] void ...` signature automatically). */
  source: string
  /** Optional Metal Shading Language preamble placed above the kernel signature (helper functions/structs/constants). */
  header?: string | null
  /** Materialize strided input views into dense row-major buffers before kernel launch (`true` default). */
  ensureRowContiguous?: boolean
  /** Declare output pointers as `device atomic<T>*` for lock-free MSL atomic updates (`false` default). */
  atomicOutputs?: boolean
}

export interface FastMetalKernelExecuteConfig {
  /** Output tensor shapes matching `outputNames` 1-to-1. */
  outputShapes: ReadonlyArray<readonly number[] | Int32Array>
  /** Output tensor `DType`s matching `outputNames` 1-to-1. */
  outputDtypes: readonly DTypeName[]
  /** Total Metal dispatch threads `[gridX, gridY = 1, gridZ = 1]` (all `>= 1`, `dispatchThreads` semantics). */
  grid: MetalDim3
  /** Metal threadgroup dimensions `[tgX, tgY = 1, tgZ = 1]` (all `>= 1`). */
  threadgroup: MetalDim3
  /** Optional C++ template specializations as `[[name, value], ...]` pairs or `{ T: 'float32', BLOCK: 64, FAST: true }`. */
  templateArgs?:
    | ReadonlyArray<readonly [string, MetalTemplateArgValue]>
    | Readonly<Record<string, MetalTemplateArgValue>>
    | null
  /** Optional scalar value pre-filled into every output buffer prior to kernel execution (useful with `atomicOutputs: true`). */
  initValue?: number | null
  /** Print MLX-generated full MSL kernel source to stdout for debugging (`false` default). */
  verbose?: boolean
}

/**
 * Reusable custom Apple Metal Shading Language (MSL) compute kernel runner.
 * Exempt from `tidy()` auto-disposal so compiled kernels can be reused across `tidy()` loops,
 * while every output `MLXArray` returned by `.execute()` is tracked by active `tidy()` scopes.
 */
export declare class MLXMetalKernel {
  constructor (
    ref: object,
    meta: { name: string; inputNames: readonly string[]; outputNames: readonly string[] }
  )
  readonly name: string
  readonly inputNames: readonly string[]
  readonly outputNames: readonly string[]
  readonly ref: object | null
  readonly available: boolean
  assertAvailable (): void
  /** Enqueues the custom Metal kernel onto the GPU stream and returns output `MLXArray[]` matching `outputNames`. */
  execute (inputs: readonly MLXArray[] | MLXArray, config: FastMetalKernelExecuteConfig): MLXArray[]
  /** Releases the native custom Metal kernel closure; returns `true` on first call, `false` thereafter. */
  dispose (): boolean
  [Symbol.dispose] (): void
}

/** Elementwise logistic sigmoid `1 / (1 + exp(-x))`. */
export declare function sigmoid (x: TensorOrScalar): MLXArray
/** Elementwise hyperbolic tangent `tanh(x)`. */
export declare function tanh (x: TensorOrScalar): MLXArray
/** Elementwise Gauss error function `erf(x)`. */
export declare function erf (x: TensorOrScalar): MLXArray
/** Elementwise Rectified Linear Unit `max(x, 0)`. */
export declare function relu (x: TensorOrScalar): MLXArray
/** Elementwise SiLU / Swish activation `x * sigmoid(x)`. */
export declare function silu (x: TensorOrScalar): MLXArray
/** Elementwise Gaussian Error Linear Unit (exact `erf` default, or `{ approximate: 'tanh' }` / `true`). */
export declare function gelu (
  x: TensorOrScalar,
  options?: GeluOptions | GeluApproximation | boolean | null
): MLXArray
/** Zeroes elements above the `k`-th diagonal of a 2D+ tensor (`k = 0` default). */
export declare function tril (x: MLXArray, k?: number | DiagonalOffsetOptions): MLXArray
/** Zeroes elements below the `k`-th diagonal of a 2D+ tensor (`k = 0` default). */
export declare function triu (x: MLXArray, k?: number | DiagonalOffsetOptions): MLXArray

/** Fused Metal Root Mean Square Layer Normalization over the last dimension (`weight` may be `null`). */
export declare function fastRmsNorm (
  x: MLXArray,
  weight?: MLXArray | NormEpsOptions | null,
  eps?: number | NormEpsOptions
): MLXArray

/** Fused Metal Layer Normalization over the last dimension (`weight` and `bias` may be `null`). */
export declare function fastLayerNorm (
  x: MLXArray,
  weight?: MLXArray | null,
  bias?: MLXArray | null,
  eps?: number | NormEpsOptions
): MLXArray

/** Fused Metal Rotary Position Embedding (RoPE) over `[Batch, Heads, SeqLen, HeadDim]` or 3D+ tensors. */
export declare function fastRope (x: MLXArray, dims: number, options?: FastRopeOptions): MLXArray

/**
 * Fused Metal Scaled Dot-Product Attention (SDPA) supporting Multi-Head and Grouped-Query Attention (GQA),
 * causal masking (`{ maskMode: 'causal' }`), and boolean/additive attention masks (`[B, H, L, D]`).
 */
export declare function fastScaledDotProductAttention (
  q: MLXArray,
  k: MLXArray,
  v: MLXArray,
  options?: FastSdpaOptions
): MLXArray

export type GroupNormLayout = 'NHWC' | 'NCHW' | 'NLC' | 'NCL' | 'NC'

export interface GroupNormOptions {
  /** Number of channel groups (`32` default; must divide channel count `C`). */
  numGroups?: number
  /** Numerical stability epsilon (`1e-5` default). */
  eps?: number
  /** Channel/spatial layout: `'NHWC'` (4D default), `'NCHW'` (4D), `'NLC'` (3D default), `'NCL'` (3D), or `'NC'` (2D). */
  layout?: GroupNormLayout
}

/**
 * Pure-GPU Group Normalization over 2D, 3D (`'NLC'` / `'NCL'`), or 4D (`'NHWC'` / `'NCHW'`) tensors,
 * backed by fused Metal `fastLayerNorm` (`float32` variance accumulation) inside `tidy()`.
 */
export declare function groupNorm (
  x: MLXArray,
  weight?: MLXArray | GroupNormOptions | null,
  bias?: MLXArray | null,
  options?: GroupNormOptions
): MLXArray

/**
 * Compiles/binds an inline Apple Metal Shading Language (`.metal`) compute kernel from JS strings,
 * returning a reusable disposable `MLXMetalKernel` runner (`using kernel = fastMetalKernel(...)`).
 */
export declare function fastMetalKernel (spec: FastMetalKernelSpec): MLXMetalKernel

/** Quantizes a floating-point 2D+ weight matrix into packed `uint32` weights, `scales`, and `biases`. */
export declare function quantize (w: MLXArray, options?: QuantizeOptions): QuantizedResult

/** Dequantizes bit-packed `uint32` `weights`, `scales`, and optional `biases` back to floating-point. */
export declare function dequantize (
  weights: MLXArray,
  scales: MLXArray,
  biasesOrOptions?: MLXArray | DequantizeOptions | null,
  options?: DequantizeOptions
): MLXArray

/** Fused Metal matrix multiplication `x @ dequantize(weights)^T` without materializing full FP16 weights in RAM. */
export declare function quantizedMatmul (
  x: MLXArray,
  weights: MLXArray,
  scales: MLXArray,
  biasesOrOptions?: MLXArray | QuantizedMatmulOptions | null,
  options?: QuantizedMatmulOptions
): MLXArray

/**
 * Mixture-of-Experts (MoE) routed quantized matrix multiplication on Metal GPU (`mlx_gather_qmm`),
 * gathering expert weights via `rhsIndices` (and optional token batches via `lhsIndices`) without dequantizing in RAM.
 */
export declare function gatherQmm (
  x: MLXArray,
  weights: MLXArray,
  scales: MLXArray,
  biasesOrOptions?: MLXArray | GatherQmmOptions | null,
  options?: GatherQmmOptions
): MLXArray

// ============================================================================
// v0.2: DETERMINISTIC GPU PRNG & ON-GPU LLM TOKEN SAMPLERS
// ============================================================================

export interface RandomKeyOption {
  /** Optional explicit PRNG key (`uint32` `MLXArray` of shape `[2]`) for stateless deterministic generation. */
  key?: MLXArray | null
}

export interface RandomUniformOptions extends RandomKeyOption {
  low?: number | MLXArray
  high?: number | MLXArray
  dtype?: FloatingDTypeName
}

export interface RandomNormalOptions extends RandomKeyOption {
  loc?: number | MLXArray
  scale?: number | MLXArray
  dtype?: FloatingDTypeName
}

export interface RandomBernoulliOptions extends RandomKeyOption {
  shape?: readonly number[] | Int32Array | null
}

export interface RandomRandintOptions extends RandomKeyOption {
  dtype?: IntegerDTypeName
}

export interface RandomCategoricalOptions extends RandomKeyOption {
  axis?: number
  numSamples?: number | null
  shape?: readonly number[] | Int32Array | null
}

export interface SampleLogitsOptions extends RandomKeyOption {
  /** Softmax temperature (`>= 0`; `0` takes the deterministic greedy `argmax` fast-path). Defaults to `1.0`. */
  temperature?: number
  /** Keep only the `topK` highest-logit tokens (`0` = disabled). Defaults to `0`. */
  topK?: number
  /** Nucleus sampling cumulative probability threshold in `(0, 1]` (`1.0` = disabled). Defaults to `1.0`. */
  topP?: number
  /** Minimum relative probability floor `minP * maxProb` in `[0, 1]` (`0.0` = disabled). Defaults to `0.0`. */
  minP?: number
}

/** Seeds MLX's default global GPU PRNG state from a non-negative integer or `uint64` `BigInt`. */
export declare function randomSeed (seed: number | bigint): void
/** Creates a stateless 2-element `uint32` Threefry PRNG key (`shape = [2]`) from `seed`. */
export declare function randomKey (seed: number | bigint): MLXArray
/** Splits a `[2]` `uint32` PRNG `key` into `num` (default `2`) independent `[2]` `uint32` subkeys. */
export declare function randomSplit (key: MLXArray, num?: number): MLXArray[]
/** Samples uniform floating-point values over `[low, high)` on Metal GPU. */
export declare function randomUniform (
  shape?: readonly number[] | Int32Array,
  options?: RandomUniformOptions
): MLXArray
/** Samples Gaussian normal values `N(loc, scale^2)` on Metal GPU. */
export declare function randomNormal (
  shape?: readonly number[] | Int32Array,
  options?: RandomNormalOptions
): MLXArray
/** Samples boolean Bernoulli trials with success probability `p` (default `0.5`). */
export declare function randomBernoulli (
  p?: number | MLXArray,
  options?: RandomBernoulliOptions
): MLXArray
/** Samples uniform integers in `[low, high)` of `shape` and integer `dtype` (`'int32'` default). */
export declare function randomRandint (
  low: number | bigint | MLXArray,
  high: number | bigint | MLXArray,
  shape?: readonly number[] | Int32Array,
  options?: RandomRandintOptions
): MLXArray
/** Samples categorical indices (`uint32`) from unnormalized `logits` along `axis` (default `-1`). */
export declare function randomCategorical (
  logits: MLXArray,
  options?: RandomCategoricalOptions
): MLXArray
/**
 * Composed 100% on-GPU LLM token sampler (`temperature`, `topK`, `minP`, `topP` nucleus, greedy `temperature: 0`),
 * returning `uint32` vocabulary token IDs with zero intermediate leaks or CPU readback.
 */
export declare function sampleLogits (logits: MLXArray, options?: SampleLogitsOptions): MLXArray

// ============================================================================
// v0.2: SPECTRAL AUDIO / DSP (FFT, STFT) & 1D/2D CONVOLUTIONS
// ============================================================================

export type FftNormMode = 'backward' | 'ortho' | 'forward'
export type StftPadMode = 'reflect' | 'constant' | 'symmetric' | 'edge'

export interface RfftOptions {
  /** Transform length along `axis` (truncates or zero-pads input when specified). */
  n?: number | null
  /** Axis along which to compute the 1D real FFT (defaults to `-1`). */
  axis?: number
  /** Normalization mode (`'backward'` default, `'ortho'`, or `'forward'`). */
  norm?: FftNormMode
}

export interface RfftMagnitudeOptions extends RfftOptions {
  /** Return power spectrum `real^2 + imag^2` (`true`) instead of magnitude `sqrt(real^2 + imag^2)` (`false`, default). */
  power?: boolean
}

export interface ComplexSpectrumPair {
  /** Real part (`float32` `MLXArray`). */
  real: MLXArray
  /** Imaginary part (`float32` `MLXArray`). */
  imag: MLXArray
  /** Deterministically disposes both `real` and `imag` handles; returns `true` if either handle was freed. */
  dispose (): boolean
  [Symbol.dispose] (): void
}

export interface Fft2Options {
  /** 2D transform output sizes `[n0, n1]` along `axes` (NumPy alias for `n`; truncates or zero-pads). */
  s?: readonly [number, number] | readonly number[] | Int32Array | null
  /** 2D transform output sizes `[n0, n1]` along `axes` (alias for `s`). */
  n?: readonly [number, number] | readonly number[] | Int32Array | null
  /** Pair of distinct axes over which to compute the 2D FFT (defaults to `[-2, -1]`). */
  axes?: readonly [number, number] | readonly number[] | Int32Array
  /** Normalization mode (`'backward'` default, `'ortho'`, or `'forward'`). */
  norm?: FftNormMode
}

export interface HannWindowOptions extends DTypeOptions {
  /** Generate a periodic DFT/STFT window (`true`, default) vs symmetric filter-design window (`false`). */
  periodic?: boolean
}

export interface StftMagnitudeOptions {
  /** FFT size (`400` default — 25 ms @ 16 kHz Whisper standard; produces `Math.floor(nFft / 2) + 1` frequency bins). */
  nFft?: number
  /** Frame hop stride in samples (`160` default — 10 ms @ 16 kHz). */
  hopLength?: number
  /** Window length (`<= nFft`, defaults to `nFft`). */
  winLength?: number
  /** Custom 1D window tensor of length `winLength` (defaults to periodic `hannWindow(winLength)`). */
  window?: MLXArray | null
  /** Center frames by padding `Math.floor(nFft / 2)` on both ends (`false` default, `true`, or explicit `StftPadMode`). */
  center?: boolean | StftPadMode
  /** Signal padding mode when `center` is enabled (`'reflect'` default). */
  padMode?: StftPadMode
  /** FFT normalization mode (`'backward'` default). */
  norm?: FftNormMode
  /** Return power spectrogram (`true`) instead of magnitude spectrogram (`false`, default). */
  power?: boolean
}

export type Conv1dLayout = 'NLC' | 'NCL'
export type Conv1dWeightLayout = 'OKI' | 'OIK'
export type ConvTranspose1dWeightLayout = 'OKI' | 'OIK' | 'IOK'
export type Conv2dLayout = 'NHWC' | 'NCHW'
export type Conv2dWeightLayout = 'OHWI' | 'OIHW'
export type ConvTranspose2dWeightLayout = 'OHWI' | 'OIHW' | 'IOHW'

export interface Conv1dOptions {
  stride?: number | readonly [number] | Int32Array
  padding?: number | readonly [number] | Int32Array
  dilation?: number | readonly [number] | Int32Array
  groups?: number
  bias?: MLXArray | null
  /** Input/output tensor layout: MLX-native `'NLC'` (`[N, L, C]`, default) or PyTorch-style `'NCL'` (`[N, C, L]`). */
  layout?: Conv1dLayout
  /** Weight tensor layout: MLX-native `'OKI'` (`[C_out, K, C_in/groups]`, default) or `'OIK'` (`[C_out, C_in/groups, K]`). */
  weightLayout?: Conv1dWeightLayout
}

export interface Conv2dOptions {
  stride?: number | readonly [number, number] | Int32Array
  padding?: number | readonly [number, number] | Int32Array
  dilation?: number | readonly [number, number] | Int32Array
  groups?: number
  bias?: MLXArray | null
  /** Input/output tensor layout: MLX-native `'NHWC'` (`[N, H, W, C]`, default) or `'NCHW'` (`[N, C, H, W]`). */
  layout?: Conv2dLayout
  /** Weight tensor layout: MLX-native `'OHWI'` (`[C_out, Kh, Kw, C_in/groups]`, default) or `'OIHW'`. */
  weightLayout?: Conv2dWeightLayout
}

/** 1D real-to-complex discrete Fourier transform returning `{ real, imag }` (`float32` `MLXArray`s, zero `complex64` exposure). */
export declare function rfft (a: MLXArray, options?: RfftOptions): ComplexSpectrumPair
/** Fused 1D real FFT magnitude (`|X[k]|`) or power (`|X[k]|^2`) spectrum in `float32`. */
export declare function rfftMagnitude (a: MLXArray, options?: RfftMagnitudeOptions): MLXArray
/** Inverse 1D real FFT from `{ real, imag }` or `(real, imag)` back to real `float32` time-domain samples. */
export declare function irfft (
  realOrPair: ComplexSpectrumPair | { real: MLXArray; imag: MLXArray } | MLXArray,
  imagOrOptions?: MLXArray | RfftOptions,
  options?: RfftOptions
): MLXArray
/**
 * 2D discrete Fourier transform over `axes` (default `[-2, -1]`) for real tensors or `{ real, imag }` complex pairs,
 * returning a disposable `{ real, imag }` `float32` pair (`using freq = fft2(img)`).
 */
export declare function fft2 (
  realOrPair: ComplexSpectrumPair | { real: MLXArray; imag?: MLXArray | null } | MLXArray,
  imagOrOptions?: MLXArray | Fft2Options | null,
  options?: Fft2Options
): ComplexSpectrumPair
/**
 * 2D inverse discrete Fourier transform over `axes` (default `[-2, -1]`) for `{ real, imag }` complex pairs or real tensors,
 * returning a disposable `{ real, imag }` `float32` pair (`using spatial = ifft2(freq)`).
 */
export declare function ifft2 (
  realOrPair: ComplexSpectrumPair | { real: MLXArray; imag?: MLXArray | null } | MLXArray,
  imagOrOptions?: MLXArray | Fft2Options | null,
  options?: Fft2Options
): ComplexSpectrumPair
/** Generates a 1D Hann window tensor `0.5 - 0.5 * cos(2 * pi * n / denom)` on Metal GPU. */
export declare function hannWindow (length: number, options?: HannWindowOptions): MLXArray
/**
 * Short-Time Fourier Transform (STFT) magnitude / power spectrogram on Metal GPU using zero-copy strided framing,
 * supporting 1D `[numSamples]` (`Float32Array` or `MLXArray`) and batched 2D `[batch, numSamples]` audio waveforms.
 */
export declare function stftMagnitude (
  pcm: MLXArray | Float32Array,
  options?: StftMagnitudeOptions
): MLXArray

/** 1D convolution over 3D audio/sequence tensors (`'NLC'` or `'NCL'`, with optional `groups` and `bias`). */
export declare function conv1d (
  input: MLXArray,
  weight: MLXArray,
  options?: Conv1dOptions
): MLXArray
/** 2D spatial convolution over 4D image/feature tensors (`'NHWC'` or `'NCHW'`, with optional `groups` and `bias`). */
export declare function conv2d (
  input: MLXArray,
  weight: MLXArray,
  options?: Conv2dOptions
): MLXArray

export interface ConvTranspose1dOptions {
  stride?: number | readonly [number] | Int32Array
  padding?: number | readonly [number] | Int32Array
  dilation?: number | readonly [number] | Int32Array
  outputPadding?: number | readonly [number] | Int32Array
  groups?: number
  bias?: MLXArray | null
  /** Input/output tensor layout: MLX-native `'NLC'` (`[N, L, C]`, default) or `'NCL'` (`[N, C, L]`). */
  layout?: Conv1dLayout
  /** Weight tensor layout: MLX-native `'OKI'` (`[C_out, K, C_in/groups]`, default), `'OIK'`, or PyTorch `'IOK'` (`[C_in, C_out/groups, K]`). */
  weightLayout?: ConvTranspose1dWeightLayout
}

export interface ConvTranspose2dOptions {
  stride?: number | readonly [number, number] | Int32Array
  padding?: number | readonly [number, number] | Int32Array
  dilation?: number | readonly [number, number] | Int32Array
  outputPadding?: number | readonly [number, number] | Int32Array
  groups?: number
  bias?: MLXArray | null
  /** Input/output tensor layout: MLX-native `'NHWC'` (`[N, H, W, C]`, default) or `'NCHW'` (`[N, C, H, W]`). */
  layout?: Conv2dLayout
  /** Weight tensor layout: MLX-native `'OHWI'` (`[C_out, Kh, Kw, C_in/groups]`, default), `'OIHW'`, or PyTorch `'IOHW'` (`[C_in, C_out/groups, Kh, Kw]`). */
  weightLayout?: ConvTranspose2dWeightLayout
}

export interface UpsampleNearest2dOptions {
  /** Spatial upsampling factor (`2` default) or `[scaleH, scaleW]` integer tuple. */
  scaleFactor?: number | readonly [number, number] | Int32Array
  /** Input/output 4D spatial layout: `'NHWC'` (default) or `'NCHW'`. */
  layout?: Conv2dLayout
}

/** 1D transposed convolution (audio vocoder upsampling) over 3D `'NLC'` or `'NCL'` tensors. */
export declare function convTranspose1d (
  input: MLXArray,
  weight: MLXArray,
  options?: ConvTranspose1dOptions
): MLXArray

/** 2D spatial transposed convolution over 4D `'NHWC'` or `'NCHW'` tensors. */
export declare function convTranspose2d (
  input: MLXArray,
  weight: MLXArray,
  options?: ConvTranspose2dOptions
): MLXArray

/** Pure-GPU 2D nearest-neighbor spatial upsampling (`'NHWC'` or `'NCHW'`) inside `tidy()`. */
export declare function upsampleNearest2d (
  input: MLXArray,
  options?: UpsampleNearest2dOptions
): MLXArray

// ============================================================================
// v0.2: SORTING, STRUCTURAL INDEXING/PADDING & LINEAR ALGEBRA DECOMPOSITIONS
// ============================================================================

export interface CumsumOptions extends AxisOption {
  /** Accumulate in reverse order (`false` default). */
  reverse?: boolean
  /** Include current element in running sum (`true` default; `false` = exclusive prefix sum). */
  inclusive?: boolean
  /** Optional output accumulator dtype. */
  dtype?: DTypeName | null
}

export type PadMode = 'constant' | 'edge'
export type PadWidthSpec =
  | number
  | readonly [number, number]
  | Int32Array
  | ReadonlyArray<readonly [number, number] | Int32Array>

export interface PadOptions {
  /** Padding mode (`'constant'` default or `'edge'` boundary replication). */
  mode?: PadMode
  /** Constant fill value when `mode === 'constant'` (`0` default). */
  value?: TensorOrScalar
}

export interface QrResult {
  /** Orthonormal/orthogonal factor `Q`. */
  q: MLXArray
  /** Upper-triangular factor `R`. */
  r: MLXArray
}

export interface SvdResult {
  /** Left singular vectors `U`. */
  u: MLXArray
  /** Singular values `S` (1D or batched `[..., min(M, N)]`, descending). */
  s: MLXArray
  /** Transposed right singular vectors `V^T`. */
  vt: MLXArray
}

export interface LinalgSvdOptions {
  /** Compute full `U`, `S`, `V^T` factors (`true`, default) or singular values `S` only (`false`). */
  computeUv?: boolean
}

export interface LinalgCholeskyOptions {
  /** Return upper-triangular `U` (`U^T U = A`) instead of lower-triangular `L` (`L L^T = A`, default `false`). */
  upper?: boolean
}

/** Sorts elements in ascending order along `axis` (`-1` default, or `null` to sort flattened tensor). */
export declare function sort (a: MLXArray, options?: AxisOption | number | null): MLXArray
/** Returns `uint32` indices that sort `a` in ascending order along `axis` (`-1` default, or `null` for flat). */
export declare function argsort (a: MLXArray, options?: AxisOption | number | null): MLXArray
/** Partitions `a` around the `kth` element in `O(N)` time, returning `uint32` partition indices along `axis` (`-1` default). */
export declare function argpartition (
  a: MLXArray,
  kth: number,
  options?: AxisOption | number | null
): MLXArray
/** Gathers values along `axis` (`-1` default, or `null`) using rank-matching integer `indices`. */
export declare function takeAlongAxis (
  a: MLXArray,
  indices: MLXArray | ArrayBufferView | readonly unknown[],
  options?: AxisOption | number | null
): MLXArray
/** Returns a new tensor with `values` scattered at integer `indices` along `axis` (`-1` default, or `null` for flattened 1D indexing). */
export declare function putAlongAxis (
  a: MLXArray,
  indices: MLXArray | ArrayBufferView | readonly unknown[],
  values: MLXArray | ArrayBufferView | readonly unknown[] | ScalarLike,
  options?: AxisOption | number | null
): MLXArray
/** Cumulative prefix sum along `axis` (`null` default = flattened, or integer axis; supports `reverse` and `inclusive`). */
export declare function cumsum (a: MLXArray, options?: CumsumOptions | number | null): MLXArray
export type CumprodOptions = CumsumOptions
/** Cumulative prefix product along `axis` (`null` default = flattened, or integer axis; supports `reverse` and `inclusive`). */
export declare function cumprod (a: MLXArray, options?: CumprodOptions | number | null): MLXArray
/**
 * Einstein summation convention contraction (`einsum('bhqd,bhkd->bhqk', q, k)` or `einsum(subscripts, [op1, op2, ...])`)
 * with automatic optimal contraction path selection on Metal GPU.
 */
export declare function einsum (
  subscripts: string,
  ...operands: [readonly MLXArray[]] | MLXArray[]
): MLXArray
/** Repeats each element `repeats` times along `axis` (`null` default = flattened, or integer axis). */
export declare function repeat (
  a: MLXArray,
  repeats: number,
  options?: AxisOption | number | null
): MLXArray
/** Tiles `a` according to `reps` repetition counts per axis. */
export declare function tile (a: MLXArray, reps: number | readonly number[] | Int32Array): MLXArray
/** Pads `a` with symmetric `number`, `[before, after]`, or per-axis `[[before, after], ...]` widths (`'constant'` or `'edge'`). */
export declare function pad (a: MLXArray, padWidth: PadWidthSpec, options?: PadOptions): MLXArray

/** QR factorization `A = Q @ R` (auto-routed via Unified Memory Accelerate LAPACK stream). */
export declare function linalgQr (a: MLXArray): QrResult
/** Singular Value Decomposition `A = U @ diag(S) @ V^T` (or singular values `S` only when `computeUv: false`). */
export declare function linalgSvd (a: MLXArray, options?: { computeUv?: true }): SvdResult
export declare function linalgSvd (a: MLXArray, options: { computeUv: false }): MLXArray
export declare function linalgSvd (a: MLXArray, options?: LinalgSvdOptions): SvdResult | MLXArray
/** Matrix inverse `A^-1` for square `[..., N, N]` matrices. */
export declare function linalgInv (a: MLXArray): MLXArray
/** Cholesky factorization of symmetric positive-definite `[..., N, N]` matrices (`L @ L^T = A` or `U^T @ U = A`). */
export declare function linalgCholesky (a: MLXArray, options?: LinalgCholeskyOptions): MLXArray
/** Solves linear system `A @ X = B` for square `[..., N, N]` matrix `a` and RHS `b`. */
export declare function linalgSolve (a: MLXArray, b: MLXArray): MLXArray
/** 3D vector cross product `a x b` along `axis` (`-1` default, dimension size `3`) on Metal GPU. */
export declare function linalgCross (
  a: MLXArray,
  b: MLXArray,
  options?: AxisOption | number
): MLXArray

// ============================================================================
// v0.4: AUTOGRAD, PARAMETER TREES & FUNCTION TRANSFORMS
// ============================================================================

/** Opaque structural descriptor produced by `treeFlatten()` and consumed by `treeUnflatten()`. */
export interface TreeDef {
  readonly numLeaves: number
  readonly key: string
}

export interface TreeFlattenResult {
  /** Flat DFS list of `MLXArray` tensor leaves extracted from `tree`. */
  leaves: MLXArray[]
  /** Structural blueprint for reconstructing a matching tree via `treeUnflatten()`. */
  treedef: TreeDef
}

/** Mixin properties attached to callable transform runners (`valueAndGrad`, `grad`, `checkpoint`). */
export interface DisposableTransformCallable<Fn extends (...args: any[]) => any> {
  (...args: Parameters<Fn>): ReturnType<Fn>
  readonly disposed: boolean
  readonly available: boolean
  /** Releases underlying native C/C++ transform closures; returns `true` on first call, `false` thereafter. */
  dispose (): boolean
  [Symbol.dispose] (): void
}

export interface GradOptions {
  /** Differentiated argument index (`0` default) or array of argument indices (e.g. `[0, 1]`). */
  argnums?: number | readonly number[] | Int32Array | null
  /** When `true`, `fn` returns `[loss, aux]` (`0D` scalar `loss` plus arbitrary `aux` tensor/tree/metadata). */
  hasAux?: boolean
}

/** Extracts all `MLXArray` leaves from an arbitrary nested plain-object / array parameter tree. */
export declare function treeFlatten (tree: unknown): TreeFlattenResult

/** Reconstructs a nested parameter tree from `treedef` and a flat `leaves` list of matching length. */
export declare function treeUnflatten<T = unknown> (treedef: TreeDef, leaves: readonly MLXArray[]): T

/** Maps `fn` across corresponding `MLXArray` leaves of one or more structurally identical parameter trees. */
export declare function treeMap<T = unknown> (
  fn: (...leaves: MLXArray[]) => MLXArray,
  tree: T,
  ...restTrees: T[]
): T

/** Acts as identity in the forward pass while stopping gradient propagation through `a` during autograd. */
export declare function stopGradient (a: MLXArray): MLXArray

/** Reverse-mode Vector-Jacobian Product (`[output, vjpGrad]` for single tensor or `[outputs, vjps]` for `MLXArray[]`). */
export declare function vjp (
  fn: (primal: MLXArray) => MLXArray,
  primals: MLXArray,
  cotangents: MLXArray
): [MLXArray, MLXArray]
export declare function vjp (
  fn: (...primals: MLXArray[]) => MLXArray | MLXArray[],
  primals: readonly MLXArray[],
  cotangents: readonly MLXArray[]
): [MLXArray[], MLXArray[]]

/** Forward-mode Jacobian-Vector Product (`[output, jvpTangent]` for single tensor or `[outputs, jvps]` for `MLXArray[]`). */
export declare function jvp (
  fn: (primal: MLXArray) => MLXArray,
  primals: MLXArray,
  tangents: MLXArray
): [MLXArray, MLXArray]
export declare function jvp (
  fn: (...primals: MLXArray[]) => MLXArray | MLXArray[],
  primals: readonly MLXArray[],
  tangents: readonly MLXArray[]
): [MLXArray[], MLXArray[]]

/**
 * Returns a callable, `using`-disposable function computing both the `0D` scalar loss (plus optional `aux` when
 * `{ hasAux: true }`) and structured gradients matching the differentiated argument tree(s).
 */
export declare function valueAndGrad<P, Rest extends unknown[], Aux> (
  fn: (params: P, ...rest: Rest) => [MLXArray, Aux],
  options: { argnums?: number | null; hasAux: true }
): DisposableTransformCallable<(params: P, ...rest: Rest) => [[MLXArray, Aux], P]>
export declare function valueAndGrad<Args extends unknown[], Aux> (
  fn: (...args: Args) => [MLXArray, Aux],
  options: { argnums: readonly number[] | Int32Array; hasAux: true }
): DisposableTransformCallable<(...args: Args) => [[MLXArray, Aux], unknown[]]>
export declare function valueAndGrad<P, Rest extends unknown[]> (
  fn: (params: P, ...rest: Rest) => MLXArray,
  options?: { argnums?: number | null; hasAux?: false } | number | null
): DisposableTransformCallable<(params: P, ...rest: Rest) => [MLXArray, P]>
export declare function valueAndGrad<Args extends unknown[]> (
  fn: (...args: Args) => MLXArray,
  options: { argnums: readonly number[] | Int32Array; hasAux?: false } | readonly number[] | Int32Array
): DisposableTransformCallable<(...args: Args) => [MLXArray, unknown[]]>
export declare function valueAndGrad (
  fn: (...args: any[]) => any,
  options?: GradOptions | number | readonly number[] | Int32Array | null
): DisposableTransformCallable<(...args: any[]) => any>

/**
 * Returns a callable, `using`-disposable function computing structured gradients of a `0D` scalar loss
 * (or `[grads, aux]` when `{ hasAux: true }`) matching the differentiated argument tree(s).
 */
export declare function grad<P, Rest extends unknown[], Aux> (
  fn: (params: P, ...rest: Rest) => [MLXArray, Aux],
  options: { argnums?: number | null; hasAux: true }
): DisposableTransformCallable<(params: P, ...rest: Rest) => [P, Aux]>
export declare function grad<Args extends unknown[], Aux> (
  fn: (...args: Args) => [MLXArray, Aux],
  options: { argnums: readonly number[] | Int32Array; hasAux: true }
): DisposableTransformCallable<(...args: Args) => [unknown[], Aux]>
export declare function grad<P, Rest extends unknown[]> (
  fn: (params: P, ...rest: Rest) => MLXArray,
  options?: { argnums?: number | null; hasAux?: false } | number | null
): DisposableTransformCallable<(params: P, ...rest: Rest) => P>
export declare function grad<Args extends unknown[]> (
  fn: (...args: Args) => MLXArray,
  options: { argnums: readonly number[] | Int32Array; hasAux?: false } | readonly number[] | Int32Array
): DisposableTransformCallable<(...args: Args) => unknown[]>
export declare function grad (
  fn: (...args: any[]) => any,
  options?: GradOptions | number | readonly number[] | Int32Array | null
): DisposableTransformCallable<(...args: any[]) => any>

/**
 * Gradient activation checkpointing: discards intermediate activations inside `fn` after the forward pass
 * and recomputes them during reverse-mode autograd (`vjp` / `valueAndGrad` / `grad`) to save Unified Memory.
 */
export declare function checkpoint<Fn extends (...args: any[]) => any> (
  fn: Fn
): DisposableTransformCallable<Fn>

export type CompileMode = 'disabled' | 'no_simplify' | 'no_fuse' | 'enabled'

export interface CompileOptions {
  /**
   * Compile a shape-agnostic computation graph (`false` default) that replays across varying batch/sequence
   * dimensions of matching rank & dtype without re-tracing.
   */
  shapeless?: boolean
}

export type MLXCompiledFunction<Fn extends (...args: any[]) => any> = DisposableTransformCallable<Fn>

/**
 * Compiles `fn` into simplified, fused Apple Silicon Metal kernels, supporting arbitrary nested parameter/output
 * trees (including `valueAndGrad()` + functional optimizer steppers) and `using` disposal.
 */
export declare function compile<Fn extends (...args: any[]) => any> (
  fn: Fn,
  options?: CompileOptions | null
): MLXCompiledFunction<Fn>

/** Enables global MLX graph compilation (`'enabled'` mode, default). */
export declare function enableCompile (): void

/** Dynamically disables MLX graph compilation globally (`compile()` wrappers execute `fn` eagerly). */
export declare function disableCompile (): void

/** Sets the global MLX compilation mode (`'disabled' | 'no_simplify' | 'no_fuse' | 'enabled'`). */
export declare function setCompileMode (mode: CompileMode): void
