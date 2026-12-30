import driver, { type MLXDriver } from '../../driver.js'
import subpathDriver, { type MLXDriver as SubpathMLXDriver } from 'mlx-core/driver'
import * as mxRoot from 'mlx-core'
import {
  fastRope as subpathFastRope,
  fastScaledDotProductAttention as subpathSdpa,
  MLXMetalKernel as SubpathMetalKernel,
  fastMetalKernel as subpathFastMetalKernel,
  type FastRopeOptions,
  type FastSdpaOptions
} from 'mlx-core/fast'
import {
  linalgSvd as subpathLinalgSvd,
  linalgQr as subpathLinalgQr,
  einsum as subpathEinsum,
  type SvdResult as SubpathSvdResult,
  type QrResult as SubpathQrResult
} from 'mlx-core/linalg'
import {
  rfft as subpathRfft,
  fft2 as subpathFft2,
  stftMagnitude as subpathStftMagnitude,
  type ComplexSpectrumPair as SubpathComplexPair,
  type StftMagnitudeOptions
} from 'mlx-core/fft'
import {
  conv1d as subpathConv1d,
  conv2d as subpathConv2d,
  convTranspose2d as subpathConvTranspose2d,
  upsampleNearest2d as subpathUpsampleNearest2d,
  type Conv2dOptions
} from 'mlx-core/conv'
import {
  randomKey as subpathRandomKey,
  randomNormal as subpathRandomNormal,
  sampleLogits as subpathSampleLogits,
  type SampleLogitsOptions
} from 'mlx-core/random'
import {
  quantize as subpathQuantize,
  dequantize as subpathDequantize,
  quantizedMatmul as subpathQuantizedMatmul,
  gatherQmm as subpathGatherQmm,
  type QuantizeOptions
} from 'mlx-core/quant'
import {
  SafetensorsBundle as SubpathSafetensorsBundle,
  loadSafetensors as subpathLoadSafetensors,
  saveSafetensors as subpathSaveSafetensors,
  loadNpy as subpathLoadNpy,
  saveNpy as subpathSaveNpy,
  disposeAll as subpathDisposeAll
} from 'mlx-core/io'
import {
  isMetalAvailable as subpathIsMetalAvailable,
  memorySnapshot as subpathMemorySnapshot,
  deviceInfo as subpathDeviceInfo,
  type MemorySnapshot as SubpathMemorySnapshot,
  type DeviceInfo as SubpathDeviceInfo
} from 'mlx-core/memory'
import {
  treeFlatten as subpathTreeFlatten,
  valueAndGrad as subpathValueAndGrad,
  compile as subpathCompile,
  type CompileMode as SubpathCompileMode,
  type MLXCompiledFunction as SubpathCompiledFn
} from 'mlx-core/transforms'
import * as mx from '../../index.js'
import {
  MLXArray,
  MLXResource,
  MLXError,
  ERR_CODES,
  DType,
  SafetensorsBundle,
  tidy,
  asyncTidy,
  keep,
  array,
  scalar,
  zeros,
  ones,
  full,
  arange,
  linspace,
  eye,
  createAlignedFloat32Array,
  fromBufferZeroCopy,
  evalSync,
  evalAsync,
  reshape,
  transpose,
  slice,
  take,
  concat,
  stack,
  split,
  add,
  mul,
  atan2,
  log1p,
  expm1,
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
  logsumexp,
  norm,
  argmax,
  matmul,
  softmax,
  logSoftmax,
  topK,
  l2Normalize,
  cosineSimilarity,
  meanPool,
  clsPool,
  prepareImageTensor,
  loadSafetensors,
  saveSafetensors,
  loadNpy,
  saveNpy,
  memorySnapshot,
  deviceInfo,
  isMetalAvailable,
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
  fastMetalKernel,
  quantize,
  dequantize,
  quantizedMatmul,
  gatherQmm,
  randomSeed,
  randomKey,
  randomSplit,
  randomUniform,
  randomNormal,
  randomBernoulli,
  randomRandint,
  randomCategorical,
  sampleLogits,
  rfft,
  rfftMagnitude,
  irfft,
  fft2,
  ifft2,
  hannWindow,
  stftMagnitude,
  conv1d,
  conv2d,
  convTranspose1d,
  convTranspose2d,
  upsampleNearest2d,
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
  linalgCross,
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
  setCompileMode,
  type DTypeName,
  type RoundOptions,
  type Fft2Options,
  type CumprodOptions,
  type GatherQmmOptions,
  type FastMetalKernelSpec,
  type FastMetalKernelExecuteConfig,
  type TreeFlattenResult,
  type GradOptions,
  type DisposableTransformCallable,
  type CompileMode,
  type CompileOptions,
  type MLXCompiledFunction,
  type TopKResult,
  type QuantizedResult,
  type ComplexSpectrumPair,
  type QrResult,
  type SvdResult,
  type GroupNormOptions,
  type ConvTranspose1dOptions,
  type ConvTranspose2dOptions,
  type UpsampleNearest2dOptions,
  type MemorySnapshot,
  type DeviceInfo
} from '../../index.js'

const drv: MLXDriver = driver
const subDrv: SubpathMLXDriver = subpathDriver
const ver: string = mx.version
const rootVer: string = mxRoot.version
void drv
void subDrv
void ver
void rootVer

function verifySubpathImports (
  ropeOpts: FastRopeOptions,
  sdpaOpts: FastSdpaOptions,
  stftOpts: StftMagnitudeOptions,
  convOpts: Conv2dOptions,
  sampleOpts: SampleLogitsOptions,
  quantOpts: QuantizeOptions,
  mode: SubpathCompileMode
): void {
  const fnRefs = [
    subpathFastRope,
    subpathSdpa,
    subpathFastMetalKernel,
    subpathLinalgSvd,
    subpathLinalgQr,
    subpathEinsum,
    subpathRfft,
    subpathFft2,
    subpathStftMagnitude,
    subpathConv1d,
    subpathConv2d,
    subpathConvTranspose2d,
    subpathUpsampleNearest2d,
    subpathRandomKey,
    subpathRandomNormal,
    subpathSampleLogits,
    subpathQuantize,
    subpathDequantize,
    subpathQuantizedMatmul,
    subpathGatherQmm,
    subpathLoadSafetensors,
    subpathSaveSafetensors,
    subpathLoadNpy,
    subpathSaveNpy,
    subpathDisposeAll,
    subpathIsMetalAvailable,
    subpathMemorySnapshot,
    subpathDeviceInfo,
    subpathTreeFlatten,
    subpathValueAndGrad,
    subpathCompile
  ]
  const ctorRefs: [typeof MLXMetalKernel, typeof SafetensorsBundle] = [
    SubpathMetalKernel,
    SubpathSafetensorsBundle
  ]
  type SubpathTypeChecks = [
    SubpathSvdResult,
    SubpathQrResult,
    SubpathComplexPair,
    SubpathMemorySnapshot,
    SubpathDeviceInfo,
    SubpathCompiledFn<(x: MLXArray) => MLXArray>
  ]
  const nullChecks: SubpathTypeChecks | null = null
  void ropeOpts
  void sdpaOpts
  void stftOpts
  void convOpts
  void sampleOpts
  void quantOpts
  void mode
  void fnRefs
  void ctorRefs
  void nullChecks
}
void verifySubpathImports

async function verifyTypes (): Promise<void> {
  const hasGpu: boolean = isMetalAvailable()
  if (hasGpu) {
    const info: DeviceInfo = deviceInfo()
    const snap: MemorySnapshot = memorySnapshot()
    void info.architecture
    void snap.usagePercent
  }

  using a: MLXArray = array([[1, 2, 3], [4, 5, 6]], [2, 3], { dtype: DType.float32 })
  using b: MLXArray = zeros([3, 2], 'float16')
  using c: MLXArray = ones([2, 3])
  using f: MLXArray = full([2, 2], 7, { dtype: 'int32' })
  using s: MLXArray = scalar(42n)
  using r: MLXArray = arange(0, 10, 2)
  using l: MLXArray = linspace(0, 1, 10)
  using id: MLXArray = eye(4)
  void b
  void f
  void s
  void r
  void l
  void id

  const resBase: MLXResource = a
  void resBase.available

  const dt: DTypeName = a.dtype
  const sh: number[] = a.shape
  const f32: Float32Array = a.toFloat32Array()
  const itemVal: number | boolean | bigint = scalar(1).item()
  void dt
  void sh
  void f32
  void itemVal

  using probs: MLXArray = tidy(() => {
    const kept = keep(ones([2, 2]))
    kept.dispose()
    const scores = matmul(a, transpose(c))
    const sm = softmax(scores, { axis: -1, precise: true })
    return logSoftmax(sm)
  })

  evalSync(a, probs)
  await evalAsync([a, probs], { signal: new AbortController().signal })

  using asyncProbs: MLXArray = await asyncTidy(async () => {
    const tmp = add(a, c)
    await evalAsync(tmp)
    return softmax(tmp, { axis: -1 })
  })
  const asyncBundle: { score: MLXArray } = await asyncTidy(async () => ({
    score: sum(asyncProbs)
  }))
  asyncBundle.score.dispose()

  using reshaped: MLXArray = reshape(a, [-1, 2])
  using sliced: MLXArray = slice(a, [0, 0], [2, 2], [1, 1])
  using gathered: MLXArray = take(a, new Int32Array([0, 1]), { axis: 0 })
  using catted: MLXArray = concat([a, c], { axis: 0 })
  using stacked: MLXArray = stack([a, c], { axis: 0 })
  const parts: MLXArray[] = split(a, 2, { axis: 0 })
  void reshaped
  void sliced
  void gathered
  void catted
  void stacked
  void parts

  using mathOut: MLXArray = clip(where(array([true, false]), add(mul(a, 2), 1), 0), 0, 10)
  using reduced: MLXArray = sum(mean(mathOut, { axis: -1, keepDims: true }))
  using nrm: MLXArray = norm(a, { ord: 2, axis: -1 })
  using idx: MLXArray = argmax(a, { axis: -1 })
  using vAlias: MLXArray = mx.var(a)
  void reduced
  void nrm
  void idx
  void vAlias

  const tk: TopKResult = topK(a, 2, { axis: -1 })
  using normed: MLXArray = l2Normalize(a, { axis: -1, eps: 1e-12 })
  using sim: MLXArray = cosineSimilarity(normed, c, { normalized: false })
  using hidden: MLXArray = zeros([2, 5, 16])
  using pooled: MLXArray = meanPool(hidden, [[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]])
  using cls: MLXArray = clsPool(hidden)
  using img: MLXArray = prepareImageTensor(new Uint8Array(224 * 224 * 4), {
    width: 224,
    height: 224,
    channels: 3,
    layout: 'NCHW',
    dtype: 'float16'
  })
  void tk
  void sim
  void pooled
  void cls
  void img

  const aligned = createAlignedFloat32Array(4096)
  const isAligned: boolean = aligned.isPageAligned
  using zc: MLXArray = fromBufferZeroCopy(aligned, [64, 64])
  const zcFlag: boolean = zc.isZeroCopy
  void isAligned
  void zcFlag

  await saveNpy('/tmp/a.npy', a)
  using loadedNpy: MLXArray = await loadNpy('/tmp/a.npy')
  void loadedNpy

  await saveSafetensors('/tmp/w.safetensors', { a }, { model: 'test' })
  using bundle: SafetensorsBundle = await loadSafetensors('/tmp/w.safetensors')
  const metaModel: string = bundle.metadata.model
  void metaModel

  const err = new MLXError(ERR_CODES.SHAPE_MISMATCH, 'bad shape')
  void err.code

  // v0.2: Activations, Fused Transformer Kernels & Quantization
  using act1: MLXArray = silu(gelu(relu(sigmoid(tanh(erf(a)))), { approximate: 'tanh' }))
  using act2: MLXArray = gelu(0.5, true)
  using triL: MLXArray = tril(eye(4), -1)
  using triU: MLXArray = triu(eye(4), { k: 1 })
  using rms1: MLXArray = fastRmsNorm(a, ones([3]), 1e-5)
  using rms2: MLXArray = fastRmsNorm(a, null, { eps: 1e-6 })
  using ln1: MLXArray = fastLayerNorm(a, ones([3]), zeros([3]), 1e-5)
  using q4d: MLXArray = zeros([1, 8, 16, 64], 'float16')
  using k4d: MLXArray = zeros([1, 2, 16, 64], 'float16')
  using v4d: MLXArray = zeros([1, 2, 16, 64], 'float16')
  using roped: MLXArray = fastRope(q4d, 64, { traditional: false, base: 10000, scale: 1.0, offset: 0 })
  using sdpaOut: MLXArray = fastScaledDotProductAttention(roped, k4d, v4d, { maskMode: 'causal' })
  const qRes: QuantizedResult = quantize(zeros([32, 64], 'float16'), { groupSize: 64, bits: 4, mode: 'affine' })
  using dq1: MLXArray = dequantize(qRes.weights, qRes.scales, qRes.biases, { groupSize: 64, bits: 4, dtype: 'float16' })
  using dq2: MLXArray = dequantize(qRes.weights, qRes.scales, { biases: qRes.biases, groupSize: 64, bits: 4 })
  using qmm1: MLXArray = quantizedMatmul(zeros([2, 64], 'float16'), qRes.weights, qRes.scales, qRes.biases, { transpose: true })
  using qmm2: MLXArray = quantizedMatmul(zeros([2, 64], 'float16'), qRes.weights, qRes.scales, { biases: qRes.biases })
  void act1
  void act2
  void triL
  void triU
  void rms1
  void rms2
  void ln1
  void sdpaOut
  void dq1
  void dq2
  void qmm1
  void qmm2

  // v0.2: Deterministic PRNG & On-GPU Samplers
  randomSeed(42)
  randomSeed(42n)
  using key0: MLXArray = randomKey(1234n)
  const [k1, k2]: MLXArray[] = randomSplit(key0, 2)
  using ru: MLXArray = randomUniform([2, 4], { low: -1, high: 1, dtype: 'float32', key: k1 })
  using rn: MLXArray = randomNormal([2, 4], { loc: 0, scale: 1, dtype: 'float16', key: k2 })
  using rb: MLXArray = randomBernoulli(0.25, { shape: [4, 4], key: k1 })
  using ri: MLXArray = randomRandint(0, 100, [8], { dtype: 'int32', key: k2 })
  using rc: MLXArray = randomCategorical(a, { axis: -1, numSamples: 2, key: k1 })
  using sampled: MLXArray = sampleLogits(a, { temperature: 0.7, topK: 2, topP: 0.9, minP: 0.05, key: k2 })
  void ru
  void rn
  void rb
  void ri
  void rc
  void sampled

  // v0.2: Audio / DSP FFT, STFT & Convolutions
  const spec: ComplexSpectrumPair = rfft(zeros([256]), { n: 256, axis: -1, norm: 'ortho' })
  using mag: MLXArray = rfftMagnitude(zeros([256]), { power: true })
  using wave1: MLXArray = irfft(spec, { n: 256, norm: 'ortho' })
  using wave2: MLXArray = irfft(spec.real, spec.imag, { n: 256, norm: 'ortho' })
  using win: MLXArray = hannWindow(400, { periodic: true, dtype: 'float32' })
  using stft: MLXArray = stftMagnitude(new Float32Array(16000), { nFft: 400, hopLength: 160, center: true, power: true })
  using c1dOut: MLXArray = conv1d(zeros([1, 100, 16]), zeros([32, 3, 16]), { stride: 1, padding: 1, layout: 'NLC' })
  using c2dOut: MLXArray = conv2d(zeros([1, 32, 32, 3]), zeros([16, 3, 3, 3]), { stride: [2, 2], padding: [1, 1], layout: 'NHWC' })
  const ct1Opts: ConvTranspose1dOptions = { stride: 2, padding: 1, outputPadding: 1, layout: 'NCL', weightLayout: 'IOK' }
  const ct2Opts: ConvTranspose2dOptions = { stride: [2, 2], padding: [1, 1], outputPadding: [0, 1], layout: 'NHWC', weightLayout: 'OHWI' }
  const upOpts: UpsampleNearest2dOptions = { scaleFactor: [2, 2], layout: 'NHWC' }
  const gnOpts: GroupNormOptions = { numGroups: 8, eps: 1e-5, layout: 'NHWC' }
  using ct1Out: MLXArray = convTranspose1d(zeros([1, 16, 50]), zeros([16, 32, 4]), ct1Opts)
  using ct2Out: MLXArray = convTranspose2d(zeros([1, 16, 16, 32]), zeros([16, 3, 3, 32]), ct2Opts)
  using upOut: MLXArray = upsampleNearest2d(zeros([1, 16, 16, 32]), upOpts)
  using gnOut1: MLXArray = groupNorm(zeros([1, 16, 16, 32]), ones([32]), zeros([32]), gnOpts)
  using gnOut2: MLXArray = groupNorm(zeros([1, 16, 16, 32]), { numGroups: 8 })
  void mag
  void wave1
  void wave2
  void win
  void stft
  void c1dOut
  void c2dOut
  void ct1Out
  void ct2Out
  void upOut
  void gnOut1
  void gnOut2

  // v0.2: Sorting, Structural Ops & Linear Algebra Decompositions
  using sorted: MLXArray = sort(a, { axis: -1 })
  using sIdx: MLXArray = argsort(a, -1)
  using pIdx: MLXArray = argpartition(a, 1, { axis: -1 })
  using gatheredAxis: MLXArray = takeAlongAxis(a, sIdx, { axis: -1 })
  using csum: MLXArray = cumsum(a, { axis: -1, reverse: false, inclusive: true })
  using rep: MLXArray = repeat(a, 2, { axis: 0 })
  using tiled: MLXArray = tile(a, [2, 1])
  using padded: MLXArray = pad(a, [[1, 1], [0, 2]], { mode: 'constant', value: 0 })
  const qr: QrResult = linalgQr(eye(4))
  const svdFull: SvdResult = linalgSvd(eye(4))
  using svdVals: MLXArray = linalgSvd(eye(4), { computeUv: false })
  using invA: MLXArray = linalgInv(eye(4))
  using cholA: MLXArray = linalgCholesky(eye(4), { upper: false })
  using solvedX: MLXArray = linalgSolve(eye(4), ones([4, 1]))
  using crossed: MLXArray = linalgCross(ones([2, 3]), zeros([2, 3]), { axis: -1 })
  qr.q.dispose()
  qr.r.dispose()
  svdFull.u.dispose()
  svdFull.s.dispose()
  svdFull.vt.dispose()
  void sorted
  void pIdx
  void gatheredAxis
  void csum
  void rep
  void tiled
  void padded
  void svdVals
  void invA
  void cholA
  void solvedX
  void crossed

  // v0.3-m2: einsum, 2D FFT, putAlongAxis, cumprod, logsumexp & extended math/predicates
  const rOpts: RoundOptions = { decimals: 2 }
  const f2Opts: Fft2Options = { s: [8, 8], n: [8, 8], axes: [-2, -1], norm: 'ortho' }
  const cpOpts: CumprodOptions = { axis: -1, reverse: true, inclusive: false, dtype: 'float32' }
  using ang: MLXArray = atan2(a, 1.0)
  using mChain: MLXArray = round(ceil(floor(expm1(log1p(sign(a))))), rOpts)
  using mProto: MLXArray = a.log1p().expm1().floor().ceil().round(2).sign()
  using pNan: MLXArray = isnan(a).isnan()
  using pInf: MLXArray = isinf(a).isinf()
  using pFin: MLXArray = isfinite(a).isfinite()
  using lse1: MLXArray = logsumexp(a, { axis: -1, keepDims: true })
  using lse2: MLXArray = a.logsumexp([0, 1])
  using freq2d: ComplexSpectrumPair = fft2(zeros([8, 8]), f2Opts)
  using spat2d: ComplexSpectrumPair = ifft2(freq2d, { n: [8, 8], norm: 'ortho' })
  const freedPair: boolean = spat2d.dispose()
  using putOut: MLXArray = putAlongAxis(a, sIdx, 0, { axis: -1 })
  using cprod: MLXArray = cumprod(a, cpOpts)
  using ein1: MLXArray = einsum('ij,jk->ik', eye(3), eye(3))
  using ein2: MLXArray = einsum('ij,jk->ik', [eye(3), eye(3)])
  void ang
  void mChain
  void mProto
  void pNan
  void pInf
  void pFin
  void lse1
  void lse2
  void freedPair
  void putOut
  void cprod
  void ein1
  void ein2

  // v0.3-m3: MoE gatherQmm & inline custom Apple Metal kernels (fastMetalKernel)
  const gqOpts: GatherQmmOptions = {
    rhsIndices: array([[0, 1]], { dtype: 'uint32' }),
    transpose: true,
    groupSize: 64,
    bits: 4,
    mode: 'affine',
    sortedIndices: false,
    globalScale: null
  }
  using moeW: MLXArray = zeros([2, 32, 8], 'uint32')
  using moeS: MLXArray = ones([2, 32, 1], 'float16')
  using moeB: MLXArray = zeros([2, 32, 1], 'float16')
  using moeOut1: MLXArray = gatherQmm(zeros([1, 1, 1, 64], 'float16'), moeW, moeS, moeB, gqOpts)
  using moeOut2: MLXArray = gatherQmm(zeros([1, 1, 1, 64], 'float16'), moeW, moeS, { ...gqOpts, biases: moeB })

  const kSpec: FastMetalKernelSpec = {
    name: 'axpby_test',
    inputNames: ['x', 'y'],
    outputNames: ['out'],
    header: 'constant float kAlpha = 2.0f;',
    source: 'uint elem = thread_position_in_grid.x; out[elem] = static_cast<T>(kAlpha) * x[elem] + y[elem];',
    ensureRowContiguous: true,
    atomicOutputs: false
  }
  using customKernel: MLXMetalKernel = fastMetalKernel(kSpec)
  const execCfgObj: FastMetalKernelExecuteConfig = {
    outputShapes: [[16]],
    outputDtypes: ['float32'],
    grid: [16, 1, 1],
    threadgroup: [16, 1, 1],
    templateArgs: { T: 'float32', BLOCK: 16, FAST: true },
    initValue: 0,
    verbose: false
  }
  const execCfgArr: FastMetalKernelExecuteConfig = {
    outputShapes: [[16]],
    outputDtypes: ['float32'],
    grid: 16,
    threadgroup: 16,
    templateArgs: [['T', 'float32'], ['BLOCK', 16], ['FAST', true]]
  }
  const [kOut1]: MLXArray[] = customKernel.execute([zeros([16]), ones([16])], execCfgObj)
  const [kOut2]: MLXArray[] = customKernel.execute([zeros([16]), ones([16])], execCfgArr)
  kOut1.dispose()
  kOut2.dispose()
  if (gqOpts.rhsIndices instanceof MLXArray) gqOpts.rhsIndices.dispose()
  void moeOut1
  void moeOut2

  // v0.4-m1: Autograd, parameter trees & function transforms
  const paramTree = { loraA: zeros([4, 2]), loraB: ones([2, 4]), scale: 2.0 }
  const flatTree: TreeFlattenResult = treeFlatten(paramTree)
  const rebuiltTree = treeUnflatten<typeof paramTree>(flatTree.treedef, flatTree.leaves)
  const mappedTree = treeMap((p, g) => add(p, g), paramTree, rebuiltTree)
  using stopped1: MLXArray = stopGradient(a)
  using stopped2: MLXArray = a.stopGradient()

  const [vjpOut1, vjpGrad1]: [MLXArray, MLXArray] = vjp(x => mul(x, x), a, ones([2, 3]))
  const [vjpOuts, vjpGrads]: [MLXArray[], MLXArray[]] = vjp((x, y) => add(x, y), [a, c], [ones([2, 3]), ones([2, 3])])
  const [jvpOut1, jvpTan1]: [MLXArray, MLXArray] = jvp(x => mul(x, x), a, ones([2, 3]))
  const [jvpOuts, jvpTans]: [MLXArray[], MLXArray[]] = jvp((x, y) => [add(x, y)], [a, c], [ones([2, 3]), ones([2, 3])])

  const gOpts: GradOptions = { argnums: 0, hasAux: false }
  using vagTree = valueAndGrad((p: typeof paramTree, x: MLXArray) => sum(matmul(x, matmul(p.loraA, p.loraB))), gOpts)
  const [lossVal, treeGrads] = vagTree(mappedTree, ones([2, 4]))
  const isVagDisposed: boolean = vagTree.disposed

  using vagAux = valueAndGrad(
    (p: { w: MLXArray }) => [sum(p.w), { norm: norm(p.w) }] as [MLXArray, { norm: MLXArray }],
    { hasAux: true }
  )
  const [[lossAux, auxObj], gradsAux] = vagAux({ w: ones([3, 3]) })

  using gradFn: DisposableTransformCallable<(x: MLXArray) => MLXArray> = grad((x: MLXArray) => sum(x))
  using dx: MLXArray = gradFn(a)
  using gradAuxFn = grad((x: MLXArray) => [sum(x), mean(x)] as [MLXArray, MLXArray], { hasAux: true })
  const [dx2, auxMean] = gradAuxFn(a)

  using ckptBlock = checkpoint((x: MLXArray, w: MLXArray) => silu(matmul(x, w)))
  using ckptOut: MLXArray = ckptBlock(ones([2, 4]), ones([4, 4]))

  const cMode: CompileMode = 'enabled'
  setCompileMode(cMode)
  disableCompile()
  enableCompile()
  const cOpts: CompileOptions = { shapeless: true }
  using compiledStep: MLXCompiledFunction<(state: typeof paramTree, x: MLXArray) => [MLXArray, typeof paramTree]> = compile(
    (state: typeof paramTree, x: MLXArray) => [sum(x), state],
    cOpts
  )
  const [compLoss, compState] = compiledStep(paramTree, ones([2, 4]))
  const isCompiledAvailable: boolean = compiledStep.available

  compLoss.dispose()
  compState.loraA.dispose()
  compState.loraB.dispose()
  paramTree.loraA.dispose()
  paramTree.loraB.dispose()
  mappedTree.loraA.dispose()
  mappedTree.loraB.dispose()
  vjpOut1.dispose()
  vjpGrad1.dispose()
  for (const t of [...vjpOuts, ...vjpGrads, ...jvpOuts, ...jvpTans]) t.dispose()
  jvpOut1.dispose()
  jvpTan1.dispose()
  lossVal.dispose()
  treeGrads.loraA.dispose()
  treeGrads.loraB.dispose()
  lossAux.dispose()
  auxObj.norm.dispose()
  gradsAux.w.dispose()
  dx2.dispose()
  auxMean.dispose()
  void stopped1
  void stopped2
  void isVagDisposed
  void dx
  void ckptOut
  void isCompiledAvailable

  // @ts-expect-error float64 is intentionally rejected at compile-time
  zeros([2, 2], { dtype: 'float64' })
}

void verifyTypes
