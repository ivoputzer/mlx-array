import driver from './driver.js'

export const version = driver.version
export { MLXError, ERR_CODES } from './lib/errors.js'
export { DType } from './lib/dtype.js'
export { MLXResource } from './lib/resource.js'
export { MLXArray, astype } from './lib/array.js'
export { tidy, keep, isMLXArray } from './lib/tidy.js'
export { evalSync, evalAsync } from './lib/eval.js'
export {
  array,
  scalar,
  zeros,
  ones,
  full,
  arange,
  linspace,
  eye
} from './lib/create.js'
export {
  reshape,
  flatten,
  squeeze,
  expandDims,
  transpose,
  broadcastTo,
  contiguous,
  slice,
  take,
  concat,
  stack,
  split
} from './lib/ops.js'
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
