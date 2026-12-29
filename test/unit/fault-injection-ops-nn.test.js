import { describe, it, mock, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import driver from '../../driver.js'
import { DTYPE_TO_CODE } from '../../lib/dtype.js'
import { normalizeAxes, normalizeAxis } from '../../lib/ops.js'
import {
  ERR_CODES,
  MLXArray,
  tidy,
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
  minimum,
  equal,
  notEqual,
  lessEqual,
  neg,
  round,
  where,
  clip,
  sum,
  mean,
  min,
  max,
  logsumexp,
  variance,
  std,
  norm,
  argmax,
  argmin,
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
} from '../../index.js'

function installOpsAndNnMocks () {
  const freed = new Set()
  let nextId = 1
  const makeHandle = (shape = [2, 2], dtypeCode = DTYPE_TO_CODE.float32) => ({
    id: nextId++,
    shape,
    dtypeCode
  })

  mock.method(driver, 'freeArray', h => {
    if (freed.has(h)) return false
    freed.add(h)
    return true
  })
  mock.method(driver, 'arrayShape', h => [...h.shape])
  mock.method(driver, 'arrayDtype', h => h.dtypeCode)
  mock.method(driver, 'arraySize', h => h.shape.reduce((a, b) => a * b, 1))
  mock.method(driver, 'astype', (h, code) => makeHandle(h.shape, code))
  mock.method(driver, 'fromTypedArray', (_v, shapeInt32, _sc, targetCode) =>
    makeHandle(Array.from(shapeInt32), targetCode)
  )
  mock.method(driver, 'fromScalarBool', (_v, code) => makeHandle([], code))
  mock.method(driver, 'fromScalarInt', (_v, code) => makeHandle([], code))
  mock.method(driver, 'fromScalarFloat', (_v, code) => makeHandle([], code))

  // Shape & view ops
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
    return makeHandle(perm.map(i => h.shape[i]))
  })
  mock.method(driver, 'broadcastTo', (_h, shapeInt32) => makeHandle(Array.from(shapeInt32)))
  mock.method(driver, 'contiguous', h => makeHandle(h.shape, h.dtypeCode))
  mock.method(driver, 'slice', (_h, start, stop) =>
    makeHandle(Array.from(start, (s, i) => Math.max(1, Math.abs(stop[i] - s))))
  )
  mock.method(driver, 'take', (_h, idx) => makeHandle(idx.shape))
  mock.method(driver, 'concat', (refs, axis) => makeHandle(axis === null ? [4] : refs[0].shape))
  mock.method(driver, 'stack', refs => makeHandle([refs.length, ...refs[0].shape]))
  mock.method(driver, 'splitEqual', (h, n) => Array.from({ length: n }, () => makeHandle(h.shape)))
  mock.method(driver, 'splitSections', (h, idx) => Array.from({ length: idx.length + 1 }, () => makeHandle(h.shape)))

  // Unary / Binary / Ternary / Reductions
  for (const key of [
    'add', 'sub', 'mul', 'div', 'pow', 'minimum', 'maximum',
    'equal', 'notEqual', 'less', 'lessEqual', 'greater', 'greaterEqual', 'atan2'
  ]) {
    mock.method(driver, key, (a, b) => makeHandle(a.shape.length >= b.shape.length ? a.shape : b.shape, a.dtypeCode))
  }
  for (const key of [
    'neg', 'abs', 'sqrt', 'rsqrt', 'square', 'exp', 'log', 'log1p', 'expm1',
    'sin', 'cos', 'floor', 'ceil', 'sign', 'isnan', 'isinf', 'isfinite', 'round'
  ]) {
    mock.method(driver, key, h => makeHandle(h.shape, h.dtypeCode))
  }
  mock.method(driver, 'where', (_c, x, y) => makeHandle(x.shape.length ? x.shape : y.shape))
  mock.method(driver, 'clip', h => makeHandle(h.shape))
  for (const key of ['sum', 'mean', 'min', 'max', 'logsumexp', 'variance', 'std', 'norm']) {
    mock.method(driver, key, (h, ...rest) => {
      const keepDims = Boolean(rest[rest.length - 1] === true || (key === 'variance' || key === 'std' ? rest[1] : false))
      return makeHandle(keepDims ? h.shape.map(() => 1) : [1])
    })
  }
  mock.method(driver, 'argmax', () => makeHandle([], DTYPE_TO_CODE.uint32))
  mock.method(driver, 'argmin', () => makeHandle([], DTYPE_TO_CODE.uint32))

  // NN primitives
  mock.method(driver, 'matmul', (a, b) => {
    if (a.shape.length === 1 && b.shape.length === 1) return makeHandle([])
    if (a.shape.length === 2 && b.shape.length === 1) return makeHandle([a.shape[0]])
    return makeHandle([a.shape[0], b.shape[b.shape.length - 1]])
  })
  mock.method(driver, 'softmax', h => makeHandle(h.shape))
  mock.method(driver, 'logSoftmax', h => makeHandle(h.shape))
  mock.method(driver, 'topK', (_h, k) => ({
    values: makeHandle([k]),
    indices: makeHandle([k], DTYPE_TO_CODE.uint32)
  }))

  return { freed, makeHandle }
}

describe('v0.6 fault injection & edge cases: lib/ops.js & lib/nn.js prototype methods & validation', () => {
  afterEach(() => {
    mock.restoreAll()
  })

  it('covers every MLXArray.prototype chainable method and .T getter', () => {
    const { makeHandle } = installOpsAndNnMocks()
    tidy(() => {
      const x = new MLXArray(makeHandle([2, 2]))
      const y = new MLXArray(makeHandle([2, 2]))
      const s = new MLXArray(makeHandle([2, 1]))

      assert.deepEqual(x.reshape([4]).shape, [4])
      assert.deepEqual(x.flatten().shape, [4])
      assert.deepEqual(s.squeeze(1).shape, [2])
      assert.deepEqual(x.expandDims(0).shape, [1, 2, 2])
      assert.deepEqual(x.transpose([1, 0]).shape, [2, 2])
      assert.deepEqual(x.T.shape, [2, 2])
      assert.deepEqual(s.broadcastTo([2, 2]).shape, [2, 2])
      assert.deepEqual(x.contiguous().shape, [2, 2])
      assert.deepEqual(x.slice([0, 0], [1, 1]).shape, [1, 1])
      assert.deepEqual(x.take([0], 0).shape, [1])
      assert.equal(x.split(2, 0).length, 2)

      x.add(y); x.sub(y); x.mul(y); x.div(y); x.pow(y)
      minimum(x, y); equal(x, y); notEqual(x, y); lessEqual(x, y)
      x.neg(); x.abs(); x.sqrt(); x.rsqrt(); x.square()
      x.exp(); x.log(); x.log1p(); x.expm1(); x.sin(); x.cos()
      x.floor(); x.ceil(); x.round(1); x.sign()
      x.isnan(); x.isinf(); x.isfinite(); x.clip(0, 1)
      x.sum(); x.mean(); x.min(); x.max(); x.logsumexp()
      x.variance(); x.std(); x.norm(); x.argmax(); x.argmin()
      x.matmul(y); x.softmax(); x.logSoftmax()
    })
  })

  it('covers shape/view edge cases, TypedArray index coercions, and peer scalar dtype inference', () => {
    const { freed, makeHandle } = installOpsAndNnMocks()

    // normalizeAxis & normalizeAxes defaults and 0D scalar behavior
    assert.equal(normalizeAxis(0, 0), 0)
    assert.equal(normalizeAxis(-1, 0), 0)
    assert.throws(() => normalizeAxis(1, 0), err => err.code === ERR_CODES.OUT_OF_BOUNDS)
    assert.deepEqual(Array.from(normalizeAxes(0, 2)), [0])

    tidy(() => {
      const s0 = new MLXArray(makeHandle([]))
      const m = new MLXArray(makeHandle([2, 4]))

      // 0D flatten & startAxis > endAxis
      assert.deepEqual(flatten(s0).shape, [1])
      assert.throws(() => flatten(m, 1, 0), err => err.code === ERR_CODES.OUT_OF_BOUNDS)

      // expandDims validation
      assert.throws(() => expandDims(m, null), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => expandDims(m, []), err => err.code === ERR_CODES.INVALID_ARG)
      const rank64 = new MLXArray(makeHandle(new Array(64).fill(1)))
      assert.throws(() => expandDims(rank64, 0), err => err.code === ERR_CODES.SHAPE_MISMATCH)

      // transpose validation
      assert.throws(() => transpose(m, 123), err => err.code === ERR_CODES.INVALID_ARG)

      // slice validation & negative-stride implicit bounds
      assert.throws(() => slice(m, 'bad', [1]), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => slice(m, [0], 'bad'), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => slice(m, [0], [1], 'bad'), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => slice(m, [0.5], [1]), err => err.code === ERR_CODES.OUT_OF_BOUNDS)
      assert.throws(() => slice(m, [0], [1.5]), err => err.code === ERR_CODES.OUT_OF_BOUNDS)
      slice(m, [], [], [-1, -1])

      // take across all integer TypedArray variants, numeric options, and invalid indices
      take(m, new Int32Array([0]), 0)
      take(m, new Uint32Array([0]), { axis: 1 })
      take(m, new Int16Array([0]))
      take(m, new Uint16Array([0]))
      take(m, new Int8Array([0]))
      take(m, new Uint8Array([0]))
      assert.throws(() => take(m, {}), err => err.code === ERR_CODES.INVALID_ARG)

      // concat / stack / split option variants & validation
      concat([m, m], 0)
      concat([m, m], null)
      concat([m, m], { axis: null })
      const v1 = new MLXArray(makeHandle([2]))
      assert.throws(() => concat([m, v1], 0), err => err.code === ERR_CODES.SHAPE_MISMATCH)

      stack([m, m], 0)
      stack([m, m], null)

      split(m, 2, 1)
      split(m, 2, null)
      split(m, new Int32Array([1, -1]), 1)
      assert.throws(() => split(m, [1.5], 1), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => split(m, 'bad'), err => err.code === ERR_CODES.INVALID_ARG)

      // Peer scalar dtype inference across all integer & float peer dtypes + out-of-range fallback
      for (const code of Object.values(DTYPE_TO_CODE)) {
        const peer = new MLXArray(makeHandle([2], code))
        add(peer, 1)
        add(peer, 1e12) // out-of-range integer peer falls back to float32
      }
      add(m, true)
      add(m, 2n)
      add(1, 2)
      assert.throws(() => add(m, {}), err => err.code === ERR_CODES.INVALID_RESOURCE)
      // First operand temporary scalar cleaned up when second operand fails coercion
      const beforeFail = freed.size
      assert.throws(() => add(1, {}), err => err.code === ERR_CODES.INVALID_RESOURCE)
      assert.equal(freed.size, beforeFail + 1)

      // round / where / clip validation & scalar combinations
      round(m)
      round(m, {})
      round(m, { decimals: 2 })
      assert.throws(() => round(m, 1.5), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => round(m, { decimals: 1.5 }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => round(m, 'bad'), err => err.code === ERR_CODES.INVALID_ARG)

      assert.throws(() => where('bad', m, m), err => err.code === ERR_CODES.INVALID_RESOURCE)
      where(true, 1, m)
      where(true, 1, 2)

      assert.throws(() => clip(m), err => err.code === ERR_CODES.INVALID_ARG)
      clip(m, 0, null)
      clip(m, null, 1)

      // Reductions option forms & validation
      sum(m, [0, 1])
      sum(m, Int32Array.of(0))
      assert.throws(() => argmax(m, [0]), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => sum(m, []), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => sum(m, 'bad'), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => variance(m, { ddof: -1 }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => norm(m, { ord: 'fro' }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => argmax(m, { axis: [0] }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => sum(m, { axis: [] }), err => err.code === ERR_CODES.INVALID_ARG)
    })
  })

  it('covers driver fault injection across every lib/ops.js operation and finally temporary disposal', () => {
    const { freed, makeHandle } = installOpsAndNnMocks()
    const s0 = new MLXArray(makeHandle([]))
    const a = new MLXArray(makeHandle([2, 2]))
    const sq = new MLXArray(makeHandle([2, 1]))

    const fault = (method, fn, expectedCode) => {
      const m = mock.method(driver, method, () => { throw new Error(`${method} fault`) })
      try {
        assert.throws(fn, err => err.code === expectedCode)
      } finally {
        m.mock.restore()
      }
    }

    fault('reshape', () => reshape(a, [4]), ERR_CODES.SHAPE_MISMATCH)
    fault('flatten', () => flatten(s0), ERR_CODES.OUT_OF_BOUNDS)
    fault('flatten', () => flatten(a), ERR_CODES.OUT_OF_BOUNDS)
    fault('squeeze', () => squeeze(sq), ERR_CODES.SHAPE_MISMATCH)
    fault('squeeze', () => squeeze(sq, 1), ERR_CODES.SHAPE_MISMATCH)
    fault('expandDims', () => expandDims(a, 0), ERR_CODES.OUT_OF_BOUNDS)
    fault('transpose', () => transpose(a), ERR_CODES.SHAPE_MISMATCH)
    fault('transpose', () => transpose(a, [1, 0]), ERR_CODES.SHAPE_MISMATCH)
    fault('broadcastTo', () => broadcastTo(sq, [2, 2]), ERR_CODES.SHAPE_MISMATCH)
    fault('contiguous', () => contiguous(a), ERR_CODES.EVAL_FAILED)
    fault('slice', () => slice(a, [0, 0], [1, 1]), ERR_CODES.OUT_OF_BOUNDS)
    fault('concat', () => concat([a, a], { axis: null }), ERR_CODES.SHAPE_MISMATCH)
    fault('concat', () => concat([a, a], null), ERR_CODES.SHAPE_MISMATCH)
    fault('concat', () => concat([a, a], 0), ERR_CODES.SHAPE_MISMATCH)
    fault('stack', () => stack([a, a], 0), ERR_CODES.SHAPE_MISMATCH)
    fault('splitEqual', () => split(a, 2, 0), ERR_CODES.SHAPE_MISMATCH)
    fault('splitSections', () => split(a, [1], 0), ERR_CODES.SHAPE_MISMATCH)
    fault('neg', () => neg(a), ERR_CODES.EVAL_FAILED)
    fault('round', () => round(a, 1), ERR_CODES.EVAL_FAILED)
    fault('sum', () => sum(a), ERR_CODES.OUT_OF_BOUNDS)
    fault('mean', () => mean(a), ERR_CODES.OUT_OF_BOUNDS)
    fault('min', () => min(a), ERR_CODES.OUT_OF_BOUNDS)
    fault('max', () => max(a), ERR_CODES.OUT_OF_BOUNDS)
    fault('logsumexp', () => logsumexp(a), ERR_CODES.OUT_OF_BOUNDS)
    fault('variance', () => variance(a), ERR_CODES.OUT_OF_BOUNDS)
    fault('std', () => std(a), ERR_CODES.OUT_OF_BOUNDS)
    fault('norm', () => norm(a), ERR_CODES.OUT_OF_BOUNDS)
    fault('argmax', () => argmax(a), ERR_CODES.OUT_OF_BOUNDS)
    fault('argmin', () => argmin(a), ERR_CODES.OUT_OF_BOUNDS)

    // Faults with owned temporary handles must dispose every temporary in finally
    let fBefore = freed.size
    fault('take', () => take(a, [0], 0), ERR_CODES.OUT_OF_BOUNDS)
    assert.equal(freed.size, fBefore + 1)

    fBefore = freed.size
    fault('add', () => add(1, 2), ERR_CODES.SHAPE_MISMATCH)
    assert.equal(freed.size, fBefore + 2)

    fBefore = freed.size
    fault('where', () => where(true, 1, 2), ERR_CODES.SHAPE_MISMATCH)
    assert.equal(freed.size, fBefore + 3)

    fBefore = freed.size
    fault('clip', () => clip(a, 0, 1), ERR_CODES.SHAPE_MISMATCH)
    assert.equal(freed.size, fBefore + 2)

    s0.dispose()
    a.dispose()
    sq.dispose()
  })

  it('covers every branch and driver fault in lib/nn.js (softmax, topK, cosineSimilarity, meanPool, clsPool, prepareImageTensor)', () => {
    const { makeHandle } = installOpsAndNnMocks()

    tidy(() => {
      const s0 = new MLXArray(makeHandle([]))
      const v1 = new MLXArray(makeHandle([4]))
      const m2 = new MLXArray(makeHandle([3, 4]))
      const h3 = new MLXArray(makeHandle([2, 3, 4]))

      // dot on 0D scalar vs 2D matrix
      dot(s0, v1)
      dot(m2, new MLXArray(makeHandle([4, 2])))

      // softmax & logSoftmax across 0D, numeric axis, null axis, empty axis array, invalid option
      softmax(s0)
      softmax(s0, 0)
      softmax(m2, 1)
      softmax(s0, { axis: 0 })
      softmax(m2, { axis: null, precise: false })
      softmax(m2, {})
      assert.throws(() => softmax(m2, 'bad'), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => softmax(m2, { axis: [] }), err => err.code === ERR_CODES.INVALID_ARG)

      // topK options & validation
      topK(m2, 2, 1)
      topK(m2, 2, { axis: 1 })
      topK(m2, 2, null)
      assert.throws(() => topK(m2, 1.5), err => err.code === ERR_CODES.OUT_OF_BOUNDS)

      // l2Normalize options & validation
      l2Normalize(m2, 1)
      l2Normalize(m2, null)
      l2Normalize(m2, { axis: null, eps: 1e-6 })
      assert.throws(() => l2Normalize(m2, { eps: 0 }), err => err.code === ERR_CODES.INVALID_ARG)

      // cosineSimilarity [M, D] vs [D], [D] vs [N, D], [D] vs [D], [M, D] vs [N, D], options = null, custom eps
      cosineSimilarity(m2, v1)
      cosineSimilarity(v1, m2, null)
      cosineSimilarity(v1, v1, { normalized: true, eps: 1e-8 })
      cosineSimilarity(m2, m2)

      // meanPool 2D & 3D, unmasked & masked (same dtype MLXArray, int32 MLXArray, JS array), validation
      meanPool(m2)
      meanPool(h3, null, null)
      meanPool(m2, new MLXArray(makeHandle([3], DTYPE_TO_CODE.float32)), { eps: 1e-6 })
      meanPool(h3, new MLXArray(makeHandle([2, 3], DTYPE_TO_CODE.int32)))
      meanPool(m2, [1, 1, 0])
      assert.throws(() => meanPool(v1), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => meanPool(new MLXArray(makeHandle([2, 0, 4]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => meanPool(m2, null, { eps: -1 }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => meanPool(m2, [1, 0]), err => err.code === ERR_CODES.SHAPE_MISMATCH)

      // clsPool 2D & 3D and validation
      clsPool(m2)
      clsPool(h3)
      assert.throws(() => clsPool(v1), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => clsPool(new MLXArray(makeHandle([2, 0, 4]))), err => err.code === ERR_CODES.OUT_OF_BOUNDS)

      // prepareImageTensor across MLXArray, Uint8Array, Uint8ClampedArray, RGBA->RGB, layouts, dtypes, and validation
      const rgbaBuf = new Uint8ClampedArray(2 * 2 * 4)
      prepareImageTensor(rgbaBuf, { width: 2, height: 2, channels: 3, layout: 'NCHW' })
      prepareImageTensor(new Uint8Array(2 * 2 * 3), { width: 2, height: 2, layout: 'CHW', mean: null, std: null, dtype: 'float16' })
      prepareImageTensor(new Uint8Array(2 * 2 * 1), { width: 2, height: 2, channels: 1, mean: [0.5], std: [0.5], layout: 'NHWC' })
      prepareImageTensor(new MLXArray(makeHandle([2, 2, 3], DTYPE_TO_CODE.uint8)), { width: 2, height: 2, layout: 'HWC' })

      assert.throws(() => prepareImageTensor(rgbaBuf, { width: 2, height: 0 }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => prepareImageTensor(rgbaBuf, { width: 2, height: 2, channels: 2 }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => prepareImageTensor(rgbaBuf, { width: 2, height: 2, layout: 'BAD' }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => prepareImageTensor(rgbaBuf, { width: 2, height: 2, mean: [0.5] }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => prepareImageTensor(rgbaBuf, { width: 2, height: 2, std: [1, 0, 1] }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => prepareImageTensor(new MLXArray(makeHandle([3, 2, 3])), { width: 2, height: 2 }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => prepareImageTensor(new Uint8Array(5), { width: 2, height: 2 }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => prepareImageTensor(new Uint8Array(2 * 2 * 2), { width: 2, height: 2 }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => prepareImageTensor('bad', { width: 2, height: 2 }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => prepareImageTensor(new Uint8Array(2 * 2 * 1), { width: 2, height: 2, channels: 3 }), err => err.code === ERR_CODES.SHAPE_MISMATCH)

      // Driver fault injection on matmul, softmax, logSoftmax, topK
      const mMat = mock.method(driver, 'matmul', () => { throw new Error('matmul err') })
      assert.throws(() => matmul(m2, new MLXArray(makeHandle([4, 2]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      mMat.mock.restore()

      const mSoft = mock.method(driver, 'softmax', () => { throw new Error('softmax err') })
      assert.throws(() => softmax(m2), err => err.code === ERR_CODES.OUT_OF_BOUNDS)
      mSoft.mock.restore()

      const mLogSoft = mock.method(driver, 'logSoftmax', () => { throw new Error('logSoftmax err') })
      assert.throws(() => logSoftmax(m2), err => err.code === ERR_CODES.OUT_OF_BOUNDS)
      mLogSoft.mock.restore()

      const mTop = mock.method(driver, 'topK', () => { throw new Error('topK err') })
      assert.throws(() => topK(m2, 1), err => err.code === ERR_CODES.OUT_OF_BOUNDS)
      mTop.mock.restore()
    })
  })
})
