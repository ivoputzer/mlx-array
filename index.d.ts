export declare const version: string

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

export declare class MLXError extends Error {
  readonly code: string
  constructor (code: string, message: string, options?: ErrorOptions)
}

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

export declare const DType: Readonly<{
  [K in DTypeName]: K
}>

export interface DTypeOptions {
  dtype?: DTypeName
}

export interface AxisOption {
  axis?: number | null
}

export interface ReductionOptions {
  axis?: number | readonly number[] | Int32Array | null
  keepDims?: boolean
}

export interface MomentReductionOptions extends ReductionOptions {
  ddof?: number
}

export interface NormOptions extends ReductionOptions {
  ord?: number
}

export interface ArgReductionOptions {
  axis?: number | null
  keepDims?: boolean
}

export interface SoftmaxOptions {
  axis?: number | readonly number[] | Int32Array | null
  precise?: boolean
}

export interface L2NormalizeOptions {
  axis?: number | readonly number[] | Int32Array | null
  eps?: number
}

export interface CosineSimilarityOptions {
  normalized?: boolean
  eps?: number
}

export interface MeanPoolOptions {
  eps?: number
}

export type ImageLayout = 'NCHW' | 'NHWC' | 'CHW' | 'HWC'

export interface PrepareImageOptions {
  width: number
  height: number
  channels?: 1 | 3 | 4
  mean?: readonly number[] | null
  std?: readonly number[] | null
  layout?: ImageLayout
  dtype?: DTypeName
}

export interface TopKResult {
  values: MLXArray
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

export declare class MLXResource {
  constructor (ref: object)
  readonly ref: object | null
  readonly available: boolean
  assertAvailable (): void
  dispose (): boolean
  [Symbol.dispose] (): void
}

export declare class MLXArray extends MLXResource {
  constructor (ref: object, options?: { isZeroCopy?: boolean })
  readonly isZeroCopy: boolean
  readonly shape: number[]
  readonly ndim: number
  readonly dtype: DTypeName
  readonly size: number
  readonly itemsize: number
  readonly nbytes: number
  readonly T: MLXArray
  astype (targetDtype: DTypeName): MLXArray
  reshape (shape: readonly number[] | Int32Array): MLXArray
  flatten (startAxis?: number, endAxis?: number): MLXArray
  squeeze (axes?: number | readonly number[] | Int32Array | null): MLXArray
  expandDims (axes: number | readonly number[] | Int32Array): MLXArray
  transpose (axes?: readonly number[] | Int32Array | null): MLXArray
  broadcastTo (shape: readonly number[] | Int32Array): MLXArray
  contiguous (): MLXArray
  slice (
    start: readonly number[] | Int32Array,
    stop: readonly number[] | Int32Array,
    strides?: readonly number[] | Int32Array
  ): MLXArray
  take (
    indices: MLXArray | Int32Array | readonly number[] | number,
    options?: AxisOption | number
  ): MLXArray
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
  toTypedArray (): ReadbackTypedArray
  toFloat32Array (): Float32Array
  item (): number | boolean | bigint
  toArray (): unknown
  toString (): string
}

export declare class SafetensorsBundle {
  tensors: Record<string, MLXArray>
  metadata: Record<string, string>
  constructor (tensors: Record<string, MLXArray>, metadata: Record<string, string>)
  readonly available: boolean
  dispose (): number
  [Symbol.dispose] (): void
}

export declare function disposeAll (container: unknown): number
export declare function loadSafetensors (filePath: string): Promise<SafetensorsBundle>
export declare function saveSafetensors (
  filePath: string,
  tensors: Record<string, MLXArray>,
  metadata?: Record<string, string>
): Promise<void>
export declare function loadNpy (filePath: string): Promise<MLXArray>
export declare function saveNpy (filePath: string, array: MLXArray): Promise<void>

export declare function astype (a: MLXArray, targetDtype: DTypeName): MLXArray
export declare function reshape (a: MLXArray, shape: readonly number[] | Int32Array): MLXArray
export declare function flatten (a: MLXArray, startAxis?: number, endAxis?: number): MLXArray
export declare function squeeze (a: MLXArray, axes?: number | readonly number[] | Int32Array | null): MLXArray
export declare function expandDims (a: MLXArray, axes: number | readonly number[] | Int32Array): MLXArray
export declare function transpose (a: MLXArray, axes?: readonly number[] | Int32Array | null): MLXArray
export declare function broadcastTo (a: MLXArray, shape: readonly number[] | Int32Array): MLXArray
export declare function contiguous (a: MLXArray): MLXArray
export declare function slice (
  a: MLXArray,
  start: readonly number[] | Int32Array,
  stop: readonly number[] | Int32Array,
  strides?: readonly number[] | Int32Array
): MLXArray
export declare function take (
  a: MLXArray,
  indices: MLXArray | Int32Array | readonly number[] | number,
  options?: AxisOption | number
): MLXArray
export declare function concat (arrays: readonly MLXArray[], options?: AxisOption | number): MLXArray
export declare function stack (arrays: readonly MLXArray[], options?: AxisOption | number): MLXArray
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

export declare function where (
  condition: TensorOrScalar,
  x: TensorOrScalar,
  y: TensorOrScalar
): MLXArray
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

export declare function matmul (a: MLXArray, b: MLXArray): MLXArray
export declare function dot (a: MLXArray, b: MLXArray): MLXArray
export declare function softmax (a: MLXArray, options?: SoftmaxOptions | number): MLXArray
export declare function logSoftmax (a: MLXArray, options?: SoftmaxOptions | number): MLXArray
export declare function topK (a: MLXArray, k: number, options?: AxisOption | number): TopKResult
export declare function l2Normalize (x: MLXArray, options?: L2NormalizeOptions | number): MLXArray
export declare function cosineSimilarity (
  a: MLXArray,
  b: MLXArray,
  options?: CosineSimilarityOptions
): MLXArray
export declare function meanPool (
  hiddenStates: MLXArray,
  attentionMask?: MLXArray | readonly number[] | readonly number[][] | null,
  options?: MeanPoolOptions
): MLXArray
export declare function clsPool (hiddenStates: MLXArray): MLXArray
export declare function prepareImageTensor (
  pixels: Uint8Array | Uint8ClampedArray | MLXArray,
  options: PrepareImageOptions
): MLXArray

export declare function createAlignedBuffer (byteLength: number): AlignedBufferResult
export declare function createAlignedFloat32Array (length: number): AlignedFloat32Array
export declare function fromBufferZeroCopy (
  input: ArrayBufferView,
  shapeOrOptions?: readonly number[] | Int32Array | DTypeOptions | DTypeName,
  options?: DTypeOptions | DTypeName
): MLXArray

export declare function evalSync (...arrays: Array<MLXArray | MLXArray[]>): void
export declare function evalAsync (
  ...args: Array<MLXArray | MLXArray[] | EvalAsyncOptions>
): Promise<void>

export declare function isMLXArray (value: unknown): value is MLXArray
export declare function tidy<T> (fn: () => T): T
export declare function keep<T extends MLXArray> (tensor: T): T

export declare function scalar (value: ScalarLike, options?: DTypeOptions | DTypeName): MLXArray
export declare function array (
  input: ArrayBufferView | unknown[] | ScalarLike,
  shapeOrOptions?: readonly number[] | Int32Array | DTypeOptions | DTypeName,
  options?: DTypeOptions | DTypeName
): MLXArray
export declare function zeros (shape: readonly number[] | Int32Array, options?: DTypeOptions | DTypeName): MLXArray
export declare function ones (shape: readonly number[] | Int32Array, options?: DTypeOptions | DTypeName): MLXArray
export declare function full (
  shape: readonly number[] | Int32Array,
  fillValue: ScalarLike | MLXArray,
  options?: DTypeOptions | DTypeName
): MLXArray
export declare function arange (
  startOrStop: number,
  stopOrOptions?: number | DTypeOptions | DTypeName,
  stepOrOptions?: number | DTypeOptions | DTypeName,
  options?: DTypeOptions | DTypeName
): MLXArray
export declare function linspace (
  start: number,
  stop: number,
  numOrOptions?: number | DTypeOptions | DTypeName,
  options?: DTypeOptions | DTypeName
): MLXArray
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

export declare function isMetalAvailable (): boolean
export declare function deviceInfo (): DeviceInfo
export declare function memorySnapshot (): MemorySnapshot
export declare function clearCache (): void
export declare function resetPeakMemory (): void
export declare function setCacheLimit (bytes: number): number
export declare function setMemoryLimit (bytes: number): number
export declare function formatBytes (bytes: number): string
export declare function formatMemory (snapshot?: Partial<MemorySnapshot>): string
