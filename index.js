import driver from './driver.js'

export const version = driver.version
export { MLXError, ERR_CODES } from './lib/errors.js'
export {
  isMetalAvailable,
  deviceInfo,
  memorySnapshot,
  clearCache,
  resetPeakMemory,
  setCacheLimit,
  setMemoryLimit,
  formatBytes,
  formatMemory
} from './lib/memory.js'
