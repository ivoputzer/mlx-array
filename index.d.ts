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
  toTypedArray (): ReadbackTypedArray
  toFloat32Array (): Float32Array
  item (): number | boolean | bigint
  toArray (): unknown
  toString (): string
}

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

export declare function evalSync (...arrays: Array<MLXArray | MLXArray[]>): void
export declare function evalAsync (
  ...args: Array<MLXArray | MLXArray[] | EvalAsyncOptions>
): Promise<void>

export declare function isMLXArray (value: unknown): value is MLXArray
export declare function tidy<T> (fn: () => T): T
export declare function keep<T extends MLXArray> (tensor: T): T

export declare function scalar (value: number | boolean | bigint, options?: DTypeOptions | DTypeName): MLXArray
export declare function array (
  input: ArrayBufferView | unknown[] | number | boolean | bigint,
  shapeOrOptions?: readonly number[] | Int32Array | DTypeOptions | DTypeName,
  options?: DTypeOptions | DTypeName
): MLXArray
export declare function zeros (shape: readonly number[] | Int32Array, options?: DTypeOptions | DTypeName): MLXArray
export declare function ones (shape: readonly number[] | Int32Array, options?: DTypeOptions | DTypeName): MLXArray
export declare function full (
  shape: readonly number[] | Int32Array,
  fillValue: number | boolean | bigint | MLXArray,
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
