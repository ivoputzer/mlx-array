import driver, { type MLXDriver } from '../../driver.js'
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
  where,
  clip,
  sum,
  mean,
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
  type DTypeName,
  type TopKResult,
  type MemorySnapshot,
  type DeviceInfo
} from '../../index.js'

const drv: MLXDriver = driver
const ver: string = mx.version
void drv
void ver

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

  // @ts-expect-error float64 is intentionally rejected at compile-time
  zeros([2, 2], { dtype: 'float64' })
}

void verifyTypes
