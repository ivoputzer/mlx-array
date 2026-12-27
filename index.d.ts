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
