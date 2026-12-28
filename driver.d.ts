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

export type NativeArrayHandle = object
export type NativeMetalKernelHandle = object
export type NativeClosureHandle = object
export type NativeValueAndGradHandle = object
export type NativeTraceCallback = (inputs: NativeArrayHandle[]) => NativeArrayHandle[]
export type RawMetalTemplateArgTuple =
  | [string, 0, number]
  | [string, 1, number]
  | [string, 2, boolean]

export interface RawVjpResult {
  outputs: NativeArrayHandle[]
  vjps: NativeArrayHandle[]
}

export interface RawJvpResult {
  outputs: NativeArrayHandle[]
  jvps: NativeArrayHandle[]
}

export interface RawValueAndGradResult {
  values: NativeArrayHandle[]
  grads: NativeArrayHandle[]
}

export interface RawTopKResult {
  values: NativeArrayHandle
  indices: NativeArrayHandle
}

export interface RawAlignedBufferResult {
  buffer: ArrayBuffer
  isPageAligned: boolean
  byteLength: number
  alignedByteLength: number
}

export interface RawZeroCopyResult {
  handle: NativeArrayHandle
  isZeroCopy: boolean
}

export interface RawSafetensorsResult {
  tensors: Record<string, NativeArrayHandle>
  metadata: Record<string, string>
}

export interface RawTopPFilterResult {
  sortedLogits: NativeArrayHandle
  sortedIndices: NativeArrayHandle
}

export interface RawComplexPairResult {
  real: NativeArrayHandle
  imag: NativeArrayHandle
}

export interface RawQrResult {
  q: NativeArrayHandle
  r: NativeArrayHandle
}

export interface RawSvdResult {
  u: NativeArrayHandle
  s: NativeArrayHandle
  vt: NativeArrayHandle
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

  freeArray (handle: NativeArrayHandle): boolean
  arrayShape (handle: NativeArrayHandle): number[]
  arrayDtype (handle: NativeArrayHandle): number
  arraySize (handle: NativeArrayHandle): number
  arrayItemsize (handle: NativeArrayHandle): number
  arrayNbytes (handle: NativeArrayHandle): number

  fromTypedArray (
    data: ArrayBufferView,
    shape: Int32Array,
    srcDtypeCode: number,
    targetDtypeCode: number
  ): NativeArrayHandle
  fromScalarBool (value: boolean, targetDtypeCode: number): NativeArrayHandle
  fromScalarInt (value: number, targetDtypeCode: number): NativeArrayHandle
  fromScalarFloat (value: number, targetDtypeCode: number): NativeArrayHandle
  zeros (shape: Int32Array, dtypeCode: number): NativeArrayHandle
  ones (shape: Int32Array, dtypeCode: number): NativeArrayHandle
  full (shape: Int32Array, valueHandle: NativeArrayHandle, dtypeCode: number): NativeArrayHandle
  arange (start: number, stop: number, step: number, dtypeCode: number): NativeArrayHandle
  linspace (start: number, stop: number, num: number, dtypeCode: number): NativeArrayHandle
  eye (n: number, m: number, k: number, dtypeCode: number): NativeArrayHandle

  evalSync (handles: NativeArrayHandle[]): void
  evalAsync (handles: NativeArrayHandle[], callback: (err: Error | null) => void): void
  astype (handle: NativeArrayHandle, targetDtypeCode: number): NativeArrayHandle
  toTypedArray (
    handle: NativeArrayHandle
  ):
    | Float32Array
    | Int32Array
    | Int16Array
    | Int8Array
    | Uint32Array
    | Uint16Array
    | Uint8Array
    | BigInt64Array

  reshape (handle: NativeArrayHandle, shape: Int32Array): NativeArrayHandle
  flatten (handle: NativeArrayHandle, startAxis: number, endAxis: number): NativeArrayHandle
  squeeze (handle: NativeArrayHandle, axes: Int32Array | null): NativeArrayHandle
  expandDims (handle: NativeArrayHandle, axes: Int32Array): NativeArrayHandle
  transpose (handle: NativeArrayHandle, axes: Int32Array | null): NativeArrayHandle
  broadcastTo (handle: NativeArrayHandle, shape: Int32Array): NativeArrayHandle
  contiguous (handle: NativeArrayHandle): NativeArrayHandle
  slice (
    handle: NativeArrayHandle,
    start: Int32Array,
    stop: Int32Array,
    strides: Int32Array
  ): NativeArrayHandle
  take (
    handle: NativeArrayHandle,
    indicesHandle: NativeArrayHandle,
    axis: number | null
  ): NativeArrayHandle
  concat (handles: NativeArrayHandle[], axis: number | null): NativeArrayHandle
  stack (handles: NativeArrayHandle[], axis: number): NativeArrayHandle
  splitEqual (handle: NativeArrayHandle, numSplits: number, axis: number): NativeArrayHandle[]
  splitSections (handle: NativeArrayHandle, indices: Int32Array, axis: number): NativeArrayHandle[]

  add (a: NativeArrayHandle, b: NativeArrayHandle): NativeArrayHandle
  sub (a: NativeArrayHandle, b: NativeArrayHandle): NativeArrayHandle
  mul (a: NativeArrayHandle, b: NativeArrayHandle): NativeArrayHandle
  div (a: NativeArrayHandle, b: NativeArrayHandle): NativeArrayHandle
  pow (a: NativeArrayHandle, b: NativeArrayHandle): NativeArrayHandle
  minimum (a: NativeArrayHandle, b: NativeArrayHandle): NativeArrayHandle
  maximum (a: NativeArrayHandle, b: NativeArrayHandle): NativeArrayHandle
  equal (a: NativeArrayHandle, b: NativeArrayHandle): NativeArrayHandle
  notEqual (a: NativeArrayHandle, b: NativeArrayHandle): NativeArrayHandle
  less (a: NativeArrayHandle, b: NativeArrayHandle): NativeArrayHandle
  lessEqual (a: NativeArrayHandle, b: NativeArrayHandle): NativeArrayHandle
  greater (a: NativeArrayHandle, b: NativeArrayHandle): NativeArrayHandle
  greaterEqual (a: NativeArrayHandle, b: NativeArrayHandle): NativeArrayHandle
  atan2 (y: NativeArrayHandle, x: NativeArrayHandle): NativeArrayHandle

  neg (a: NativeArrayHandle): NativeArrayHandle
  abs (a: NativeArrayHandle): NativeArrayHandle
  sqrt (a: NativeArrayHandle): NativeArrayHandle
  rsqrt (a: NativeArrayHandle): NativeArrayHandle
  square (a: NativeArrayHandle): NativeArrayHandle
  exp (a: NativeArrayHandle): NativeArrayHandle
  log (a: NativeArrayHandle): NativeArrayHandle
  log1p (a: NativeArrayHandle): NativeArrayHandle
  expm1 (a: NativeArrayHandle): NativeArrayHandle
  sin (a: NativeArrayHandle): NativeArrayHandle
  cos (a: NativeArrayHandle): NativeArrayHandle
  floor (a: NativeArrayHandle): NativeArrayHandle
  ceil (a: NativeArrayHandle): NativeArrayHandle
  round (a: NativeArrayHandle, decimals: number): NativeArrayHandle
  sign (a: NativeArrayHandle): NativeArrayHandle
  isnan (a: NativeArrayHandle): NativeArrayHandle
  isinf (a: NativeArrayHandle): NativeArrayHandle
  isfinite (a: NativeArrayHandle): NativeArrayHandle

  where (cond: NativeArrayHandle, x: NativeArrayHandle, y: NativeArrayHandle): NativeArrayHandle
  clip (
    a: NativeArrayHandle,
    min: NativeArrayHandle | null,
    max: NativeArrayHandle | null
  ): NativeArrayHandle

  sum (a: NativeArrayHandle, axes: Int32Array | null, keepDims: boolean): NativeArrayHandle
  mean (a: NativeArrayHandle, axes: Int32Array | null, keepDims: boolean): NativeArrayHandle
  min (a: NativeArrayHandle, axes: Int32Array | null, keepDims: boolean): NativeArrayHandle
  max (a: NativeArrayHandle, axes: Int32Array | null, keepDims: boolean): NativeArrayHandle
  logsumexp (a: NativeArrayHandle, axes: Int32Array | null, keepDims: boolean): NativeArrayHandle
  variance (
    a: NativeArrayHandle,
    axes: Int32Array | null,
    keepDims: boolean,
    ddof: number
  ): NativeArrayHandle
  std (
    a: NativeArrayHandle,
    axes: Int32Array | null,
    keepDims: boolean,
    ddof: number
  ): NativeArrayHandle
  norm (
    a: NativeArrayHandle,
    ord: number | null,
    axes: Int32Array | null,
    keepDims: boolean
  ): NativeArrayHandle
  argmax (a: NativeArrayHandle, axis: number | null, keepDims: boolean): NativeArrayHandle
  argmin (a: NativeArrayHandle, axis: number | null, keepDims: boolean): NativeArrayHandle

  matmul (a: NativeArrayHandle, b: NativeArrayHandle): NativeArrayHandle
  softmax (a: NativeArrayHandle, axes: Int32Array | null, precise: boolean): NativeArrayHandle
  logSoftmax (a: NativeArrayHandle, axes: Int32Array | null): NativeArrayHandle
  topK (a: NativeArrayHandle, k: number, axis: number): RawTopKResult
  allocateAlignedBuffer (byteLength: number): RawAlignedBufferResult
  fromBufferZeroCopy (
    data: ArrayBufferView,
    shape: Int32Array,
    dtypeCode: number
  ): RawZeroCopyResult

  saveNpy (filePath: string, handle: NativeArrayHandle, callback: (err: Error | null) => void): void
  loadNpy (
    filePath: string,
    callback: (err: Error | null, handle: NativeArrayHandle | null) => void
  ): void
  saveSafetensors (
    filePath: string,
    tensorKeys: string[],
    handles: NativeArrayHandle[],
    metaKeys: string[],
    metaValues: string[],
    callback: (err: Error | null) => void
  ): void
  loadSafetensors (
    filePath: string,
    callback: (err: Error | null, result: RawSafetensorsResult | null) => void
  ): void

  sigmoid (a: NativeArrayHandle): NativeArrayHandle
  tanh (a: NativeArrayHandle): NativeArrayHandle
  erf (a: NativeArrayHandle): NativeArrayHandle
  tril (a: NativeArrayHandle, k: number): NativeArrayHandle
  triu (a: NativeArrayHandle, k: number): NativeArrayHandle
  fastRmsNorm (
    x: NativeArrayHandle,
    weight: NativeArrayHandle | null,
    eps: number
  ): NativeArrayHandle
  fastLayerNorm (
    x: NativeArrayHandle,
    weight: NativeArrayHandle | null,
    bias: NativeArrayHandle | null,
    eps: number
  ): NativeArrayHandle
  fastRope (
    x: NativeArrayHandle,
    dims: number,
    traditional: boolean,
    base: number | null,
    scale: number,
    offset: number | NativeArrayHandle,
    freqs: NativeArrayHandle | null
  ): NativeArrayHandle
  fastScaledDotProductAttention (
    q: NativeArrayHandle,
    k: NativeArrayHandle,
    v: NativeArrayHandle,
    scale: number,
    maskMode: '' | 'causal' | 'array',
    mask: NativeArrayHandle | null
  ): NativeArrayHandle
  fastMetalKernelNew (
    name: string,
    inputNames: string[],
    outputNames: string[],
    source: string,
    header: string,
    ensureRowContiguous: boolean,
    atomicOutputs: boolean
  ): NativeMetalKernelHandle
  freeMetalKernel (handle: NativeMetalKernelHandle): boolean
  fastMetalKernelApply (
    kernel: NativeMetalKernelHandle,
    inputs: NativeArrayHandle[],
    outputShapes: Int32Array[],
    outputDtypeCodes: Int32Array,
    grid: Int32Array,
    threadgroup: Int32Array,
    templateArgs: RawMetalTemplateArgTuple[],
    initValue: number | null,
    verbose: boolean
  ): NativeArrayHandle[]
  quantize (
    w: NativeArrayHandle,
    groupSize: number,
    bits: number,
    mode: string
  ): NativeArrayHandle[]
  dequantize (
    w: NativeArrayHandle,
    scales: NativeArrayHandle,
    biases: NativeArrayHandle | null,
    groupSize: number,
    bits: number,
    dtypeCode: number | null,
    mode: string
  ): NativeArrayHandle
  quantizedMatmul (
    x: NativeArrayHandle,
    w: NativeArrayHandle,
    scales: NativeArrayHandle,
    biases: NativeArrayHandle | null,
    transpose: boolean,
    groupSize: number,
    bits: number,
    mode: string
  ): NativeArrayHandle
  gatherQmm (
    x: NativeArrayHandle,
    w: NativeArrayHandle,
    scales: NativeArrayHandle,
    biases: NativeArrayHandle | null,
    lhsIndices: NativeArrayHandle | null,
    rhsIndices: NativeArrayHandle | null,
    transpose: boolean,
    groupSize: number,
    bits: number,
    mode: string,
    globalScale: NativeArrayHandle | null,
    sortedIndices: boolean
  ): NativeArrayHandle

  randomSeed (seed: bigint | number): void
  randomKey (seed: bigint | number): NativeArrayHandle
  randomSplit (key: NativeArrayHandle, num: number): NativeArrayHandle[]
  randomUniform (
    shape: Int32Array,
    low: NativeArrayHandle,
    high: NativeArrayHandle,
    dtypeCode: number,
    key: NativeArrayHandle | null
  ): NativeArrayHandle
  randomNormal (
    shape: Int32Array,
    dtypeCode: number,
    loc: number,
    scale: number,
    key: NativeArrayHandle | null
  ): NativeArrayHandle
  randomNormalBroadcast (
    shape: Int32Array,
    dtypeCode: number,
    loc: NativeArrayHandle | null,
    scale: NativeArrayHandle | null,
    key: NativeArrayHandle | null
  ): NativeArrayHandle
  randomBernoulli (
    p: NativeArrayHandle,
    shape: Int32Array,
    key: NativeArrayHandle | null
  ): NativeArrayHandle
  randomRandint (
    low: NativeArrayHandle,
    high: NativeArrayHandle,
    shape: Int32Array,
    dtypeCode: number,
    key: NativeArrayHandle | null
  ): NativeArrayHandle
  randomCategorical (
    logits: NativeArrayHandle,
    axis: number,
    key: NativeArrayHandle | null
  ): NativeArrayHandle
  randomCategoricalNumSamples (
    logits: NativeArrayHandle,
    axis: number,
    numSamples: number,
    key: NativeArrayHandle | null
  ): NativeArrayHandle
  randomCategoricalShape (
    logits: NativeArrayHandle,
    axis: number,
    shape: Int32Array,
    key: NativeArrayHandle | null
  ): NativeArrayHandle
  randomTopKMask (logits: NativeArrayHandle, k: number): NativeArrayHandle
  randomTopPFilter (logits: NativeArrayHandle, topP: number): RawTopPFilterResult
  randomTakeSortedTokens (
    sortedIndices: NativeArrayHandle,
    sampledIdx: NativeArrayHandle
  ): NativeArrayHandle

  rfft (a: NativeArrayHandle, n: number, axis: number, normCode: number): RawComplexPairResult
  rfftMagnitude (
    a: NativeArrayHandle,
    n: number,
    axis: number,
    normCode: number,
    power: boolean
  ): NativeArrayHandle
  irfft (
    real: NativeArrayHandle,
    imag: NativeArrayHandle,
    n: number,
    axis: number,
    normCode: number
  ): NativeArrayHandle
  fft2 (
    real: NativeArrayHandle,
    imag: NativeArrayHandle | null,
    n: Int32Array,
    axes: Int32Array,
    normCode: number
  ): RawComplexPairResult
  ifft2 (
    real: NativeArrayHandle,
    imag: NativeArrayHandle | null,
    n: Int32Array,
    axes: Int32Array,
    normCode: number
  ): RawComplexPairResult
  asStrided (
    a: NativeArrayHandle,
    shape: Int32Array,
    strides: Int32Array | BigInt64Array,
    offset: number
  ): NativeArrayHandle
  stftPad (
    a: NativeArrayHandle,
    axis: number,
    padLeft: number,
    padRight: number,
    mode: 'reflect' | 'constant' | 'symmetric' | 'edge'
  ): NativeArrayHandle
  conv1d (
    input: NativeArrayHandle,
    weight: NativeArrayHandle,
    stride: number,
    padding: number,
    dilation: number,
    groups: number
  ): NativeArrayHandle
  conv2d (
    input: NativeArrayHandle,
    weight: NativeArrayHandle,
    strideH: number,
    strideW: number,
    padH: number,
    padW: number,
    dilH: number,
    dilW: number,
    groups: number
  ): NativeArrayHandle
  convTranspose1d (
    input: NativeArrayHandle,
    weight: NativeArrayHandle,
    stride: number,
    padding: number,
    dilation: number,
    outputPadding: number,
    groups: number
  ): NativeArrayHandle
  convTranspose2d (
    input: NativeArrayHandle,
    weight: NativeArrayHandle,
    strideH: number,
    strideW: number,
    padH: number,
    padW: number,
    dilH: number,
    dilW: number,
    outPadH: number,
    outPadW: number,
    groups: number
  ): NativeArrayHandle

  sort (a: NativeArrayHandle, axis: number | null): NativeArrayHandle
  argsort (a: NativeArrayHandle, axis: number | null): NativeArrayHandle
  argpartition (a: NativeArrayHandle, kth: number, axis: number | null): NativeArrayHandle
  takeAlongAxis (
    a: NativeArrayHandle,
    indices: NativeArrayHandle,
    axis: number | null
  ): NativeArrayHandle
  putAlongAxis (
    a: NativeArrayHandle,
    indices: NativeArrayHandle,
    values: NativeArrayHandle,
    axis: number | null
  ): NativeArrayHandle
  cumsum (
    a: NativeArrayHandle,
    axis: number | null,
    reverse: boolean,
    inclusive: boolean,
    dtypeCode?: number | null
  ): NativeArrayHandle
  cumprod (
    a: NativeArrayHandle,
    axis: number | null,
    reverse: boolean,
    inclusive: boolean,
    dtypeCode?: number | null
  ): NativeArrayHandle
  einsum (subscripts: string, operands: NativeArrayHandle[]): NativeArrayHandle
  repeat (a: NativeArrayHandle, repeats: number, axis: number | null): NativeArrayHandle
  tile (a: NativeArrayHandle, reps: Int32Array): NativeArrayHandle
  pad (
    a: NativeArrayHandle,
    axes: Int32Array,
    lowPad: Int32Array,
    highPad: Int32Array,
    padValue: NativeArrayHandle,
    mode: 'constant' | 'edge'
  ): NativeArrayHandle
  linalgQr (a: NativeArrayHandle): RawQrResult
  linalgSvd (a: NativeArrayHandle, computeUv: boolean): RawSvdResult | NativeArrayHandle
  linalgInv (a: NativeArrayHandle): NativeArrayHandle
  linalgCholesky (a: NativeArrayHandle, upper: boolean): NativeArrayHandle
  linalgSolve (a: NativeArrayHandle, b: NativeArrayHandle): NativeArrayHandle
  linalgCross (a: NativeArrayHandle, b: NativeArrayHandle, axis: number): NativeArrayHandle

  stopGradient (a: NativeArrayHandle): NativeArrayHandle
  cloneArrayRef (a: NativeArrayHandle): NativeArrayHandle
  vjp (
    fn: NativeTraceCallback,
    primals: NativeArrayHandle[],
    cotangents: NativeArrayHandle[]
  ): RawVjpResult
  jvp (
    fn: NativeTraceCallback,
    primals: NativeArrayHandle[],
    tangents: NativeArrayHandle[]
  ): RawJvpResult
  valueAndGradNew (
    fn: NativeTraceCallback,
    argnums: Int32Array
  ): NativeValueAndGradHandle
  valueAndGradApply (
    handle: NativeValueAndGradHandle,
    inputs: NativeArrayHandle[]
  ): RawValueAndGradResult
  freeValueAndGrad (handle: NativeValueAndGradHandle): boolean
  checkpointNew (fn: NativeTraceCallback): NativeClosureHandle
  closureApply (
    handle: NativeClosureHandle,
    inputs: NativeArrayHandle[]
  ): NativeArrayHandle[]
  freeClosure (handle: NativeClosureHandle): boolean
  compileNew (fn: NativeTraceCallback, shapeless: boolean): NativeClosureHandle
  enableCompile (): void
  disableCompile (): void
  setCompileMode (modeCode: 0 | 1 | 2 | 3): void
}

declare const driver: MLXDriver
export default driver
