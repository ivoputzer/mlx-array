import driver from './driver.js'

export const version = driver.version
export { MLXError, ERR_CODES } from './lib/errors.js'
export { DType } from './lib/dtype.js'
export { MLXResource } from './lib/resource.js'
export { MLXArray, astype } from './lib/array.js'
export { tidy, asyncTidy, keep, isMLXArray } from './lib/tidy.js'
export { evalSync, evalAsync } from './lib/eval.js'
export {
  array,
  scalar,
  zeros,
  ones,
  full,
  arange,
  linspace,
  eye,
  createAlignedBuffer,
  createAlignedFloat32Array,
  fromBufferZeroCopy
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
  split,
  add,
  sub,
  mul,
  div,
  pow,
  minimum,
  maximum,
  equal,
  notEqual,
  less,
  lessEqual,
  greater,
  greaterEqual,
  atan2,
  neg,
  abs,
  sqrt,
  rsqrt,
  square,
  exp,
  log,
  log1p,
  expm1,
  sin,
  cos,
  floor,
  ceil,
  round,
  sign,
  isnan,
  isinf,
  isfinite,
  where,
  clip,
  sum,
  mean,
  min,
  max,
  logsumexp,
  variance,
  variance as var,
  std,
  norm,
  argmax,
  argmin
} from './lib/ops.js'
export {
  matmul,
  dot,
  softmax,
  logSoftmax,
  topK,
  l2Normalize,
  cosineSimilarity,
  meanPool,
  clsPool,
  prepareImageTensor
} from './lib/nn.js'
export {
  SafetensorsBundle,
  disposeAll,
  loadSafetensors,
  saveSafetensors,
  loadNpy,
  saveNpy
} from './lib/io.js'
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
export {
  sigmoid,
  tanh,
  erf,
  relu,
  silu,
  gelu,
  tril,
  triu,
  fastRmsNorm,
  fastLayerNorm,
  fastRope,
  fastScaledDotProductAttention,
  groupNorm,
  MLXMetalKernel,
  fastMetalKernel
} from './lib/fast.js'
export {
  quantize,
  dequantize,
  quantizedMatmul,
  gatherQmm
} from './lib/quant.js'
export {
  randomSeed,
  randomKey,
  randomSplit,
  randomUniform,
  randomNormal,
  randomBernoulli,
  randomRandint,
  randomCategorical,
  sampleLogits
} from './lib/random.js'
export {
  rfft,
  rfftMagnitude,
  irfft,
  fft2,
  ifft2,
  hannWindow,
  stftMagnitude
} from './lib/fft.js'
export {
  conv1d,
  conv2d,
  convTranspose1d,
  convTranspose2d,
  upsampleNearest2d
} from './lib/conv.js'
export {
  sort,
  argsort,
  argpartition,
  takeAlongAxis,
  putAlongAxis,
  cumsum,
  cumprod,
  einsum,
  repeat,
  tile,
  pad,
  linalgQr,
  linalgSvd,
  linalgInv,
  linalgCholesky,
  linalgSolve,
  linalgCross
} from './lib/linalg.js'
export {
  treeFlatten,
  treeUnflatten,
  treeMap,
  stopGradient,
  vjp,
  jvp,
  valueAndGrad,
  grad,
  checkpoint,
  compile,
  enableCompile,
  disableCompile,
  setCompileMode
} from './lib/transforms.js'
