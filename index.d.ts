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
  sin (): MLXArray
  cos (): MLXArray
  clip (min?: TensorOrScalar | null, max?: TensorOrScalar | null): MLXArray
  sum (options?: ReductionOptions | number | readonly number[]): MLXArray
  mean (options?: ReductionOptions | number | readonly number[]): MLXArray
  min (options?: ReductionOptions | number | readonly number[]): MLXArray
  max (options?: ReductionOptions | number | readonly number[]): MLXArray
  variance (options?: MomentReductionOptions | number | readonly number[]): MLXArray
  std (options?: MomentReductionOptions | number | readonly number[]): MLXArray
  norm (options?: NormOptions | number | readonly number[]): MLXArray
  argmax (options?: ArgReductionOptions | number): MLXArray
  argmin (options?: ArgReductionOptions | number): MLXArray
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

export declare function neg (a: MLXArray): MLXArray
export declare function abs (a: MLXArray): MLXArray
export declare function sqrt (a: MLXArray): MLXArray
export declare function rsqrt (a: MLXArray): MLXArray
export declare function square (a: MLXArray): MLXArray
export declare function exp (a: MLXArray): MLXArray
export declare function log (a: MLXArray): MLXArray
export declare function sin (a: MLXArray): MLXArray
export declare function cos (a: MLXArray): MLXArray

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
