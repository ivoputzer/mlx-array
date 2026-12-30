import assert from 'node:assert/strict'
import { mock } from 'node:test'
import driver from '../../driver.js'
import { DTYPE_TO_CODE } from '../../lib/dtype.js'

const BINARY_DRIVER_OPS = [
  'add', 'sub', 'mul', 'div', 'pow', 'minimum', 'maximum',
  'equal', 'notEqual', 'less', 'lessEqual', 'greater', 'greaterEqual', 'atan2'
]

const UNARY_DRIVER_OPS = [
  'neg', 'abs', 'sqrt', 'rsqrt', 'square', 'exp', 'log', 'log1p', 'expm1',
  'sin', 'cos', 'floor', 'ceil', 'sign', 'isnan', 'isinf', 'isfinite', 'round',
  'sigmoid', 'tanh', 'erf', 'contiguous', 'tril', 'triu', 'fastRmsNorm',
  'fastLayerNorm', 'fastRope', 'softmax', 'logSoftmax', 'randomTopKMask',
  'sort', 'cumsum', 'cumprod', 'stopGradient'
]

export function assertDriverFault (method, call, expectedCode) {
  const m = mock.method(driver, method, () => {
    throw new Error(`${method} fault`)
  })
  try {
    assert.throws(call, err => err.code === expectedCode)
  } finally {
    m.mock.restore()
  }
}

export function assertDriverFaultFrees (freed, expectedTemps, method, call, expectedCode) {
  const before = freed.size
  assertDriverFault(method, call, expectedCode)
  assert.equal(freed.size, before + expectedTemps)
}

export function installCoreDriverMocks (defaultShape = [2, 2]) {
  const freed = new Set()
  let nextId = 1
  const makeHandle = (shape = defaultShape, dtypeCode = DTYPE_TO_CODE.float32, data = null) => ({
    id: nextId++,
    shape,
    dtypeCode,
    data
  })

  mock.method(driver, 'freeArray', h => {
    if (freed.has(h)) return false
    freed.add(h)
    return true
  })
  mock.method(driver, 'cloneArrayRef', h => makeHandle(h.shape, h.dtypeCode, h.data))
  mock.method(driver, 'arrayShape', h => [...h.shape])
  mock.method(driver, 'arrayDtype', h => h.dtypeCode)
  mock.method(driver, 'arraySize', h => h.shape.reduce((a, b) => a * b, 1))
  mock.method(driver, 'arrayItemsize', () => 4)
  mock.method(driver, 'arrayNbytes', h => h.shape.reduce((a, b) => a * b, 1) * 4)
  mock.method(driver, 'astype', (h, code) => makeHandle(h.shape, code, h.data))
  mock.method(driver, 'fromTypedArray', (view, shapeInt32, _srcCode, targetCode) =>
    makeHandle(Array.from(shapeInt32), targetCode, view)
  )
  mock.method(driver, 'fromScalarBool', (v, code) => makeHandle([], code, Uint8Array.of(v ? 1 : 0)))
  mock.method(driver, 'fromScalarInt', (v, code) => makeHandle([], code, Int32Array.of(v)))
  mock.method(driver, 'fromScalarFloat', (v, code) => makeHandle([], code, Float32Array.of(v)))
  mock.method(driver, 'zeros', (shapeInt32, code) => makeHandle(Array.from(shapeInt32), code))
  mock.method(driver, 'ones', (shapeInt32, code) => makeHandle(Array.from(shapeInt32), code))
  mock.method(driver, 'full', (shapeInt32, _valRef, code) => makeHandle(Array.from(shapeInt32), code))
  mock.method(driver, 'arange', (_start, stop, _step, code) => makeHandle([stop], code))
  mock.method(driver, 'linspace', (_start, _stop, num, code) => makeHandle([num], code))
  mock.method(driver, 'eye', (n, m, _k, code) => makeHandle([n, m], code))
  mock.method(driver, 'allocateAlignedBuffer', len => ({ buffer: new ArrayBuffer(len), isPageAligned: true }))
  mock.method(driver, 'fromBufferZeroCopy', (_view, shapeInt32, code) => ({
    handle: makeHandle(Array.from(shapeInt32), code),
    isZeroCopy: true
  }))

  // Shape, view & reductions
  mock.method(driver, 'reshape', (_r, shapeInt32) => makeHandle(Array.from(shapeInt32)))
  mock.method(driver, 'flatten', h => makeHandle([h.shape.reduce((a, b) => a * b, 1)]))
  mock.method(driver, 'squeeze', () => makeHandle([2]))
  mock.method(driver, 'expandDims', (h, axes) => {
    const out = [...h.shape]
    for (const ax of axes) out.splice(ax, 0, 1)
    return makeHandle(out)
  })
  mock.method(driver, 'transpose', (h, axes) => {
    const perm = axes ? Array.from(axes) : h.shape.map((_, i) => h.shape.length - 1 - i)
    return makeHandle(perm.map(i => h.shape[i]), h.dtypeCode)
  })
  mock.method(driver, 'broadcastTo', (_h, shapeInt32) => makeHandle(Array.from(shapeInt32)))
  mock.method(driver, 'slice', (_h, start, stop) =>
    makeHandle(Array.from(start, (s, i) => Math.max(1, Math.abs(stop[i] - s))))
  )
  mock.method(driver, 'take', (_h, idx) => makeHandle(idx.shape))
  mock.method(driver, 'concat', (refs, axis) => makeHandle(axis === null ? [4] : refs[0].shape))
  mock.method(driver, 'stack', refs => makeHandle([refs.length, ...refs[0].shape]))
  mock.method(driver, 'splitEqual', (h, n) => Array.from({ length: n }, () => makeHandle(h.shape)))
  mock.method(driver, 'splitSections', (h, idx) => Array.from({ length: idx.length + 1 }, () => makeHandle(h.shape)))

  for (const key of BINARY_DRIVER_OPS) {
    mock.method(driver, key, (a, b) => makeHandle(a.shape.length >= b.shape.length ? a.shape : b.shape, a.dtypeCode))
  }
  for (const key of UNARY_DRIVER_OPS) {
    mock.method(driver, key, h => makeHandle(h.shape, h.dtypeCode))
  }
  mock.method(driver, 'where', (_c, x, y) => makeHandle(x.shape.length ? x.shape : y.shape, y.dtypeCode))
  mock.method(driver, 'clip', h => makeHandle(h.shape, h.dtypeCode))

  for (const key of ['sum', 'mean', 'min', 'max', 'logsumexp', 'variance', 'std', 'norm']) {
    mock.method(driver, key, (h, ...rest) => {
      const axes = (key === 'norm' ? rest[1] : rest[0])
      const keepDims = Boolean(key === 'variance' || key === 'std' ? rest[1] : rest[rest.length - 1] === true)
      if (!axes) return makeHandle(keepDims ? h.shape.map(() => 1) : [1])
      const axisSet = new Set(Array.from(axes))
      return makeHandle(h.shape.flatMap((d, i) => axisSet.has(i) ? (keepDims ? [1] : []) : [d]))
    })
  }
  for (const key of ['argmax', 'argmin']) {
    mock.method(driver, key, (h, axis) =>
      makeHandle(axis == null ? [] : h.shape.filter((_, i) => i !== (axis < 0 ? axis + h.shape.length : axis)), DTYPE_TO_CODE.uint32)
    )
  }

  // NN, Fast kernels, Quantization & Random
  mock.method(driver, 'matmul', (a, b) => {
    if (a.shape.length === 1 && b.shape.length === 1) return makeHandle([])
    if (a.shape.length === 2 && b.shape.length === 1) return makeHandle([a.shape[0]])
    return makeHandle([a.shape[0], b.shape[b.shape.length - 1]])
  })
  mock.method(driver, 'topK', (_h, k) => ({ values: makeHandle([k]), indices: makeHandle([k], DTYPE_TO_CODE.uint32) }))
  mock.method(driver, 'fastScaledDotProductAttention', q => makeHandle(q.shape))
  mock.method(driver, 'fastMetalKernelNew', () => ({ kernelId: nextId++ }))
  mock.method(driver, 'freeMetalKernel', () => true)
  mock.method(driver, 'fastMetalKernelApply', (_k, _in, outShapes, outDtypes) =>
    outShapes.map((s, i) => makeHandle(Array.from(s), outDtypes[i]))
  )
  mock.method(driver, 'quantize', (_w, _gs, _b, mode) =>
    mode === 'affine'
      ? [makeHandle([2, 8], DTYPE_TO_CODE.uint32), makeHandle([2, 1]), makeHandle([2, 1])]
      : [makeHandle([2, 4], DTYPE_TO_CODE.uint32), makeHandle([2, 1], DTYPE_TO_CODE.uint8)]
  )
  mock.method(driver, 'dequantize', (_w, _s, _b, _gs, _bits, code) =>
    makeHandle([2, 64], code ?? DTYPE_TO_CODE.float16)
  )
  mock.method(driver, 'quantizedMatmul', () => makeHandle([2, 2]))
  mock.method(driver, 'gatherQmm', () => makeHandle([2, 2]))

  mock.method(driver, 'randomSeed', () => {})
  mock.method(driver, 'randomKey', () => makeHandle([2], DTYPE_TO_CODE.uint32))
  mock.method(driver, 'randomSplit', (_k, n) => Array.from({ length: n }, () => makeHandle([2], DTYPE_TO_CODE.uint32)))
  mock.method(driver, 'randomUniform', (s, _l, _h, code) => makeHandle(Array.from(s), code))
  mock.method(driver, 'randomNormal', (s, code) => makeHandle(Array.from(s), code))
  mock.method(driver, 'randomNormalBroadcast', (s, code) => makeHandle(Array.from(s), code))
  mock.method(driver, 'randomBernoulli', (_p, s) => makeHandle(Array.from(s), DTYPE_TO_CODE.bool))
  mock.method(driver, 'randomRandint', (_l, _h, s, code) => makeHandle(Array.from(s), code))
  mock.method(driver, 'randomCategorical', () => makeHandle([2], DTYPE_TO_CODE.uint32))
  mock.method(driver, 'randomCategoricalNumSamples', (_l, _a, n) => makeHandle([2, n], DTYPE_TO_CODE.uint32))
  mock.method(driver, 'randomCategoricalShape', (_l, _a, s) => makeHandle(Array.from(s), DTYPE_TO_CODE.uint32))
  mock.method(driver, 'randomTopPFilter', h => ({
    sortedLogits: makeHandle(h.shape),
    sortedIndices: makeHandle(h.shape, DTYPE_TO_CODE.uint32)
  }))
  mock.method(driver, 'randomTakeSortedTokens', () => makeHandle([2], DTYPE_TO_CODE.uint32))

  // FFT, Convolutions, Linalg, Sorting & Transforms
  mock.method(driver, 'rfft', () => ({ real: makeHandle([3]), imag: makeHandle([3]) }))
  mock.method(driver, 'rfftMagnitude', () => makeHandle([3]))
  mock.method(driver, 'irfft', () => makeHandle([4]))
  mock.method(driver, 'fft2', () => ({ real: makeHandle([4, 4]), imag: makeHandle([4, 4]) }))
  mock.method(driver, 'ifft2', () => ({ real: makeHandle([4, 4]), imag: makeHandle([4, 4]) }))
  mock.method(driver, 'stftPad', (h, axis, l, r) => {
    const out = [...h.shape]
    out[axis] += l + r
    return makeHandle(out)
  })
  mock.method(driver, 'asStrided', (_h, shapeInt32) => makeHandle(Array.from(shapeInt32)))
  mock.method(driver, 'conv1d', () => makeHandle([1, 4, 2]))
  mock.method(driver, 'conv2d', () => makeHandle([1, 4, 4, 2]))
  mock.method(driver, 'convTranspose1d', () => makeHandle([1, 4, 2]))
  mock.method(driver, 'convTranspose2d', () => makeHandle([1, 4, 4, 2]))

  mock.method(driver, 'argsort', h => makeHandle(h.shape, DTYPE_TO_CODE.uint32))
  mock.method(driver, 'argpartition', h => makeHandle(h.shape, DTYPE_TO_CODE.uint32))
  mock.method(driver, 'takeAlongAxis', (_a, idx) => makeHandle(idx.shape))
  mock.method(driver, 'putAlongAxis', a => makeHandle(a.shape, a.dtypeCode))
  mock.method(driver, 'einsum', () => makeHandle([2, 2]))
  mock.method(driver, 'repeat', () => makeHandle([8]))
  mock.method(driver, 'tile', () => makeHandle([8]))
  mock.method(driver, 'pad', h => makeHandle(h.shape, h.dtypeCode))
  mock.method(driver, 'linalgQr', () => ({ q: makeHandle([2, 2]), r: makeHandle([2, 2]) }))
  mock.method(driver, 'linalgSvd', (_h, uv) =>
    uv ? { u: makeHandle([2, 2]), s: makeHandle([2]), vt: makeHandle([2, 2]) } : makeHandle([2])
  )
  mock.method(driver, 'linalgInv', () => makeHandle([2, 2]))
  mock.method(driver, 'linalgCholesky', () => makeHandle([2, 2]))
  mock.method(driver, 'linalgSolve', (_a, b) => makeHandle(b.shape))
  mock.method(driver, 'linalgCross', a => makeHandle(a.shape))

  mock.method(driver, 'vjp', (cb, primals) => {
    const outs = cb(primals.map(p => makeHandle(p.shape, p.dtypeCode)))
    return { outputs: outs, vjps: primals.map(p => makeHandle(p.shape, p.dtypeCode)) }
  })
  mock.method(driver, 'jvp', (cb, primals) => {
    const outs = cb(primals.map(p => makeHandle(p.shape, p.dtypeCode)))
    return { outputs: outs, jvps: outs.map(o => makeHandle(o.shape, o.dtypeCode)) }
  })
  mock.method(driver, 'valueAndGradNew', cb => ({ cb, vagId: nextId++ }))
  mock.method(driver, 'valueAndGradApply', (vag, inputs) => {
    const vals = vag.cb(inputs.map(p => makeHandle(p.shape, p.dtypeCode)))
    return { values: vals, grads: inputs.map(p => makeHandle(p.shape, p.dtypeCode)) }
  })
  mock.method(driver, 'freeValueAndGrad', () => true)
  mock.method(driver, 'checkpointNew', cb => ({ cb, ckptId: nextId++ }))
  mock.method(driver, 'compileNew', cb => ({ cb, compId: nextId++ }))
  mock.method(driver, 'closureApply', (c, inputs) => c.cb(inputs.map(p => makeHandle(p.shape, p.dtypeCode))))
  mock.method(driver, 'freeClosure', () => true)
  mock.method(driver, 'enableCompile', () => {})
  mock.method(driver, 'disableCompile', () => {})
  mock.method(driver, 'setCompileMode', () => {})

  return { freed, makeHandle, allocId: () => nextId++ }
}
