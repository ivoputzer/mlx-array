export interface RawDeviceInfo {
  deviceName: string
  architecture: string
  maxBufferLength: number
  maxRecommendedWorkingSetSize: number
  memorySize: number
  resourceLimit: number
}

export interface RawMemorySnapshot {
  active: number
  cache: number
  peak: number
  memoryLimit: number
  cacheLimit: number
}

export interface MLXDriver {
  version: string
  isMetalAvailable (): boolean
  deviceInfo (): RawDeviceInfo
  memorySnapshot (): RawMemorySnapshot
  resetPeakMemory (): void
  clearCache (): void
  setCacheLimit (bytes: number): number
  setMemoryLimit (bytes: number): number
}

declare const driver: MLXDriver
export default driver
