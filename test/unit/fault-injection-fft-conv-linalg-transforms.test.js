import { describe, it, mock, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import driver from '../../driver.js'
import { DTYPE_TO_CODE } from '../../lib/dtype.js'
import {
  ERR_CODES,
  MLXArray,
  tidy,
  rfft,
  rfftMagnitude,
  irfft,
  fft2,
  ifft2,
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
  treeFlatten,
  treeUnflatten
} from '../../index.js'

function installAdvancedDriverMocks () {
  const freed = new Set()
  let nextId = 1
  const makeHandle = (shape = [4, 4], dtypeCode = DTYPE_TO_CODE.float32) => ({
    id: nextId++,
    shape,
    dtypeCode
  })

  mock.method(driver, 'freeArray', h => {
    if (freed.has(h)) return false
    freed.add(h)
    return true
  })
  mock.method(driver, 'cloneArrayRef', h => makeHandle(h.shape, h.dtypeCode))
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

  for (const key of ['add', 'sub', 'mul']) {
    mock.method(driver, key, (a, b) => makeHandle(a.shape.length >= b.shape.length ? a.shape : b.shape, a.dtypeCode))
  }
  mock.method(driver, 'cos', h => makeHandle(h.shape))
  mock.method(driver, 'ones', (shapeInt32, code) => makeHandle(Array.from(shapeInt32), code))
  mock.method(driver, 'arange', (_s, stop, _st, code) => makeHandle([stop], code))
  mock.method(driver, 'reshape', (_h, shapeInt32) => makeHandle(Array.from(shapeInt32)))
  mock.method(driver, 'transpose', (h, axes) => makeHandle(axes.map(i => h.shape[i]), h.dtypeCode))
  mock.method(driver, 'broadcastTo', (_h, shapeInt32) => makeHandle(Array.from(shapeInt32)))
  mock.method(driver, 'contiguous', h => makeHandle(h.shape, h.dtypeCode))

  // FFT & STFT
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

  // Convolutions
  mock.method(driver, 'conv1d', () => makeHandle([1, 4, 2]))
  mock.method(driver, 'conv2d', () => makeHandle([1, 4, 4, 2]))
  mock.method(driver, 'convTranspose1d', () => makeHandle([1, 4, 2]))
  mock.method(driver, 'convTranspose2d', () => makeHandle([1, 4, 4, 2]))

  // Linalg & sorting
  mock.method(driver, 'sort', h => makeHandle(h.shape))
  mock.method(driver, 'argsort', h => makeHandle(h.shape, DTYPE_TO_CODE.uint32))
  mock.method(driver, 'argpartition', h => makeHandle(h.shape, DTYPE_TO_CODE.uint32))
  mock.method(driver, 'takeAlongAxis', (_a, idx) => makeHandle(idx.shape))
  mock.method(driver, 'putAlongAxis', a => makeHandle(a.shape, a.dtypeCode))
  mock.method(driver, 'cumsum', h => makeHandle(h.shape))
  mock.method(driver, 'cumprod', h => makeHandle(h.shape))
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

  // Transforms & compile
  mock.method(driver, 'stopGradient', h => makeHandle(h.shape, h.dtypeCode))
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
  mock.method(driver, 'closureApply', (c, inputs) =>
    c.cb(inputs.map(p => makeHandle(p.shape, p.dtypeCode)))
  )
  mock.method(driver, 'freeClosure', () => true)
  mock.method(driver, 'enableCompile', () => {})
  mock.method(driver, 'disableCompile', () => {})
  mock.method(driver, 'setCompileMode', () => {})

  return { freed, makeHandle }
}

describe('v0.6 fault injection & edge cases: lib/fft.js, lib/conv.js, lib/linalg.js & lib/transforms.js', () => {
  afterEach(() => {
    enableCompile()
    mock.restoreAll()
  })

  it('covers lib/fft.js complex-pair disposal edge cases, validation branches, and driver faults', () => {
    const { freed, makeHandle } = installAdvancedDriverMocks()

    // Partial & repeated complex-pair disposal
    const p1 = rfft(new MLXArray(makeHandle([4])))
    p1.real.dispose()
    assert.equal(p1.dispose(), true)
    assert.equal(p1.dispose(), false)

    const p2 = rfft(new MLXArray(makeHandle([4])))
    p2.imag.dispose()
    assert.equal(p2.dispose(), true)

    // wrapRawComplexPair cleanup when imag handle is invalid
    const fBefore = freed.size
    const mBadRfft = mock.method(driver, 'rfft', () => ({ real: makeHandle([3]), imag: null }))
    const x1 = new MLXArray(makeHandle([4]))
    assert.throws(() => rfft(x1), err => err.code === ERR_CODES.INVALID_RESOURCE)
    mBadRfft.mock.restore()
    assert.equal(freed.size, fBefore + 1)
    x1.dispose()

    tidy(() => {
      const s0 = new MLXArray(makeHandle([]))
      const v4 = new MLXArray(makeHandle([4]))
      const m4 = new MLXArray(makeHandle([4, 4]))

      // rfft / irfft / fft2 validation & overloads
      assert.throws(() => rfft(new MLXArray(makeHandle([0]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => irfft(s0, s0), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => irfft(v4, v4, { n: 0 }), err => err.code === ERR_CODES.INVALID_ARG)

      fft2({ real: m4 })
      fft2(m4, undefined, { axes: Int32Array.of(0, 1), s: Int32Array.of(4, 4) })
      assert.throws(() => fft2({}), err => err.code === ERR_CODES.INVALID_RESOURCE)
      assert.throws(() => fft2({ imag: m4 }), err => err.code === ERR_CODES.INVALID_RESOURCE)
      assert.throws(() => fft2(m4, { axes: 'bad' }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => fft2(new MLXArray(makeHandle([0, 4]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)

      // stftMagnitude validation, nFft=1 center (padWidth=0), string center padMode, float16 customWindow, winLength < nFft
      assert.throws(() => stftMagnitude(new MLXArray(makeHandle([1, 2, 3]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => stftMagnitude(new MLXArray(makeHandle([0, 16]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => stftMagnitude(v4, { nFft: 0 }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => stftMagnitude(v4, { padMode: 'bad' }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => stftMagnitude(v4, { power: 'yes' }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => stftMagnitude(new MLXArray(makeHandle([0])), { center: true }), err => err.code === ERR_CODES.SHAPE_MISMATCH)

      stftMagnitude(v4, { nFft: 1, hopLength: 1, center: true })
      stftMagnitude(v4, { nFft: 4, hopLength: 2, center: 'reflect' })
      const winF16 = new MLXArray(makeHandle([2], DTYPE_TO_CODE.float16))
      stftMagnitude(v4, { nFft: 4, winLength: 2, hopLength: 1, window: winF16 })
      const winF32 = new MLXArray(makeHandle([2], DTYPE_TO_CODE.float32))
      stftMagnitude(v4, { nFft: 4, winLength: 2, hopLength: 1, window: winF32 })

      // Driver fault injection across rfft, rfftMagnitude, irfft, fft2, ifft2, stftPad (signal & window), asStrided
      for (const [method, call] of [
        ['rfft', () => rfft(v4)],
        ['rfftMagnitude', () => rfftMagnitude(v4)],
        ['irfft', () => irfft(v4, v4)],
        ['fft2', () => fft2(m4)],
        ['ifft2', () => ifft2(m4)]
      ]) {
        const m = mock.method(driver, method, () => { throw new Error(`${method} err`) })
        assert.throws(call, err => err.code === ERR_CODES.EVAL_FAILED)
        m.mock.restore()
      }

      const mPad = mock.method(driver, 'stftPad', () => { throw new Error('pad err') })
      assert.throws(() => stftMagnitude(v4, { nFft: 4, hopLength: 2, center: true }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      mPad.mock.restore()

      let padCalls = 0
      const mWinPad = mock.method(driver, 'stftPad', (h, axis, l, r) => {
        if (++padCalls === 2) throw new Error('win pad err')
        const out = [...h.shape]
        out[axis] += l + r
        return makeHandle(out)
      })
      assert.throws(() => stftMagnitude(v4, { nFft: 4, winLength: 2, hopLength: 1, center: true }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      mWinPad.mock.restore()

      const mStride = mock.method(driver, 'asStrided', () => { throw new Error('stride err') })
      assert.throws(() => stftMagnitude(v4, { nFft: 4, hopLength: 1 }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      mStride.mock.restore()
    })
  })

  it('covers lib/conv.js parameter tuples, validation branches, upsample scaleFactor=1, and driver faults', () => {
    const { makeHandle } = installAdvancedDriverMocks()

    tidy(() => {
      const x1 = new MLXArray(makeHandle([1, 4, 2]))
      const w1 = new MLXArray(makeHandle([3, 2, 2]))
      const b1 = new MLXArray(makeHandle([3]))
      const x2 = new MLXArray(makeHandle([1, 4, 4, 2]))
      const w2 = new MLXArray(makeHandle([3, 2, 2, 2]))
      const b2 = new MLXArray(makeHandle([3]))

      // null options, 1-element array/Int32Array single params, 2-element Int32Array pair params, NLC/NHWC with bias
      conv1d(x1, w1, null)
      conv1d(x1, w1, { stride: [1], padding: Int32Array.of(0), bias: b1 })
      conv2d(x2, w2, { stride: Int32Array.of(1, 1), bias: b2 })

      // conv1d / conv2d / convTranspose1d / convTranspose2d / upsampleNearest2d validation branches
      const bad2d = new MLXArray(makeHandle([2, 4]))
      assert.throws(() => conv1d(new MLXArray(makeHandle([1, 4, 0])), new MLXArray(makeHandle([2, 2, 0]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => conv1d(x1, w1, { weightLayout: 'BAD' }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => conv1d(bad2d, w1, { layout: 'NCL' }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => conv1d(x1, bad2d), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => conv1d(x1, bad2d, { weightLayout: 'OIK' }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => conv1d(x1, new MLXArray(makeHandle([3, 0, 2]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)

      assert.throws(() => conv2d(x2, w2, { padding: -1 }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => conv2d(x2, w2, { stride: [1, 0] }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => conv2d(x2, w2, { weightLayout: 'BAD' }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => conv2d(x1, w2, { layout: 'NCHW' }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => conv2d(x2, x1), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => conv2d(x2, x1, { weightLayout: 'OIHW' }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => conv2d(x2, new MLXArray(makeHandle([3, 0, 2, 2]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => conv2d(new MLXArray(makeHandle([1, 1, 1, 2])), w2), err => err.code === ERR_CODES.SHAPE_MISMATCH)

      assert.throws(() => convTranspose1d(bad2d, w1, { layout: 'NCL' }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => convTranspose1d(new MLXArray(makeHandle([1, 0, 2])), w1), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(
        () => convTranspose1d(new MLXArray(makeHandle([1, 4, 3])), new MLXArray(makeHandle([3, 2, 2])), { weightLayout: 'IOK', groups: 2 }),
        err => err.code === ERR_CODES.SHAPE_MISMATCH
      )
      assert.throws(() => convTranspose1d(x1, new MLXArray(makeHandle([3, 0, 2]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)

      assert.throws(() => convTranspose2d(x1, w2, { layout: 'NCHW' }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => convTranspose2d(new MLXArray(makeHandle([1, 0, 4, 2])), w2), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(
        () => convTranspose2d(new MLXArray(makeHandle([1, 4, 4, 3])), new MLXArray(makeHandle([3, 2, 2, 2])), { weightLayout: 'IOHW', groups: 2 }),
        err => err.code === ERR_CODES.SHAPE_MISMATCH
      )
      assert.throws(() => convTranspose2d(x2, new MLXArray(makeHandle([3, 0, 2, 2]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)

      assert.throws(() => upsampleNearest2d(x1, { layout: 'NCHW' }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => upsampleNearest2d(new MLXArray(makeHandle([1, 0, 4, 2]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      upsampleNearest2d(x2, { scaleFactor: 1 })

      // Driver fault injection on both fast-path and tidy-path across all 4 conv ops
      for (const [method, fastCall, tidyCall] of [
        ['conv1d', () => conv1d(x1, w1), () => conv1d(x1, w1, { bias: b1 })],
        ['conv2d', () => conv2d(x2, w2), () => conv2d(x2, w2, { bias: b2 })],
        ['convTranspose1d', () => convTranspose1d(x1, w1), () => convTranspose1d(x1, w1, { bias: b1 })],
        ['convTranspose2d', () => convTranspose2d(x2, w2), () => convTranspose2d(x2, w2, { bias: b2 })]
      ]) {
        const m = mock.method(driver, method, () => { throw new Error(`${method} err`) })
        assert.throws(fastCall, err => err.code === ERR_CODES.SHAPE_MISMATCH)
        assert.throws(tidyCall, err => err.code === ERR_CODES.SHAPE_MISMATCH)
        m.mock.restore()
      }
    })
  })

  it('covers lib/linalg.js TypedArray index coercions, pad/tile/solve/cross validation, and LAPACK temporary cleanup', () => {
    const { freed, makeHandle } = installAdvancedDriverMocks()

    tidy(() => {
      const v4 = new MLXArray(makeHandle([4]))
      const m2 = new MLXArray(makeHandle([2, 2]))
      const m2f16 = new MLXArray(makeHandle([2, 2], DTYPE_TO_CODE.float16))

      // Axis parsing & BigInt index leaves
      assert.throws(() => sort(v4, 1.5), err => err.code === ERR_CODES.OUT_OF_BOUNDS)
      sort(v4, {})
      takeAlongAxis(v4, [0n, 1n])
      for (const T of [Int32Array, Uint32Array, Int16Array, Uint16Array, Int8Array, Uint8Array, BigInt64Array]) {
        const view = T === BigInt64Array ? BigInt64Array.of(0n) : new T([0])
        takeAlongAxis(v4, view)
        putAlongAxis(v4, view, 1)
      }
      assert.throws(() => takeAlongAxis(v4, 123), err => err.code === ERR_CODES.INVALID_ARG)

      // putAlongAxis value coercions & broadcast rank trimming
      putAlongAxis(v4, [0, 1], true)
      putAlongAxis(v4, [0, 1], 5n)
      putAlongAxis(v4, [0, 1], new MLXArray(makeHandle([1, 2])))
      assert.throws(() => putAlongAxis(v4, [0], {}), err => err.code === ERR_CODES.INVALID_RESOURCE)

      // tile & pad validation branches
      assert.throws(() => tile(v4, -1), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => tile(v4, 'bad'), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => tile(new MLXArray(makeHandle([60000])), 60000), err => err.code === ERR_CODES.SHAPE_MISMATCH)

      assert.throws(() => pad(m2, 'bad'), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => pad(m2, Int32Array.of(1, 2, 3)), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => pad(m2, [[1], [1, 1]]), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => pad(m2, ['bad', [1, 1]]), err => err.code === ERR_CODES.INVALID_ARG)
      pad(m2, [Int32Array.of(1, 1), Int32Array.of(1, 1)])
      assert.throws(() => pad(m2, 1, null), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => pad(new MLXArray(makeHandle([0, 2])), 1, { mode: 'edge' }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => pad(new MLXArray(makeHandle([0])), [[0, 1]], { mode: 'edge' }), err => err.code === ERR_CODES.SHAPE_MISMATCH)

      const i64 = new MLXArray(makeHandle([2], DTYPE_TO_CODE.int64))
      pad(i64, 1, { value: 7n })
      pad(new MLXArray(makeHandle([2], DTYPE_TO_CODE.bool)), 1, { value: true })
      pad(m2, 1, { value: new MLXArray(makeHandle([], DTYPE_TO_CODE.float32)) })
      assert.throws(() => pad(i64, 1, { value: 1.5 }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => pad(m2, 1, { value: {} }), err => err.code === ERR_CODES.INVALID_ARG)

      // linalgSvd / linalgCholesky / linalgSolve / linalgCross validation
      assert.throws(() => linalgSvd(m2, null), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => linalgSvd(m2, { computeUv: 'yes' }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => linalgCholesky(m2, null), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => linalgCholesky(m2, { upper: 'yes' }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => linalgSolve(m2, new MLXArray(makeHandle([]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => linalgSolve(m2, new MLXArray(makeHandle([2, 2, 1]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(
        () => linalgSolve(new MLXArray(makeHandle([2, 2, 2])), new MLXArray(makeHandle([3, 2, 1]))),
        err => err.code === ERR_CODES.SHAPE_MISMATCH
      )

      const c3 = new MLXArray(makeHandle([3]))
      const c23 = new MLXArray(makeHandle([2, 3]))
      linalgCross(c23, c3, {})
      linalgCross(c3, c23, { axis: -1 })
      assert.throws(() => linalgCross(c3, c3, 'bad'), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => linalgCross(c23, new MLXArray(makeHandle([4, 3]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)

      // Driver fault injection across every linalg op (verifying owned index/pad/float32-cast handle cleanup!)
      for (const [method, call, code] of [
        ['sort', () => sort(v4), ERR_CODES.OUT_OF_BOUNDS],
        ['argsort', () => argsort(v4), ERR_CODES.OUT_OF_BOUNDS],
        ['argpartition', () => argpartition(v4, 1), ERR_CODES.OUT_OF_BOUNDS],
        ['cumsum', () => cumsum(v4), ERR_CODES.OUT_OF_BOUNDS],
        ['cumprod', () => cumprod(v4, { dtype: 'float32' }), ERR_CODES.OUT_OF_BOUNDS],
        ['einsum', () => einsum('ij->ji', m2), ERR_CODES.INVALID_ARG],
        ['repeat', () => repeat(v4, 2), ERR_CODES.OUT_OF_BOUNDS],
        ['tile', () => tile(v4, 2), ERR_CODES.SHAPE_MISMATCH],
        ['linalgCross', () => linalgCross(c3, c3), ERR_CODES.SHAPE_MISMATCH]
      ]) {
        const m = mock.method(driver, method, () => { throw new Error(`${method} err`) })
        assert.throws(call, err => err.code === code)
        m.mock.restore()
      }

      let fBefore = freed.size
      const mTakeA = mock.method(driver, 'takeAlongAxis', () => { throw new Error('takeA err') })
      assert.throws(() => takeAlongAxis(v4, [0]), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      mTakeA.mock.restore()
      assert.equal(freed.size, fBefore + 1)

      fBefore = freed.size
      const mPutA = mock.method(driver, 'putAlongAxis', () => { throw new Error('putA err') })
      assert.throws(() => putAlongAxis(v4, [0], 1), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      mPutA.mock.restore()
      assert.equal(freed.size, fBefore + 2)

      fBefore = freed.size
      const mPad = mock.method(driver, 'pad', () => { throw new Error('pad err') })
      assert.throws(() => pad(m2, 1, { value: 5 }), err => err.code === ERR_CODES.INVALID_ARG)
      mPad.mock.restore()
      assert.equal(freed.size, fBefore + 1)

      for (const [method, call, expectedTemps] of [
        ['linalgQr', () => linalgQr(m2f16), 1],
        ['linalgSvd', () => linalgSvd(m2f16), 1],
        ['linalgInv', () => linalgInv(m2f16), 1],
        ['linalgCholesky', () => linalgCholesky(m2f16), 1],
        ['linalgSolve', () => linalgSolve(m2f16, m2f16), 2]
      ]) {
        fBefore = freed.size
        const m = mock.method(driver, method, () => { throw new Error(`${method} err`) })
        assert.throws(call, err => err.code === ERR_CODES.EVAL_FAILED)
        m.mock.restore()
        assert.equal(freed.size, fBefore + expectedTemps)
      }
    })
  })

  it('covers lib/transforms.js nested user-throw unwinding, TOCTOU runner disposal, statics serialization, and driver faults', () => {
    const { freed, makeHandle } = installAdvancedDriverMocks()

    tidy(() => {
      const s0 = new MLXArray(makeHandle([]))
      const x = new MLXArray(makeHandle([2]))

      // Null-prototype options object in grad/valueAndGrad, non-array treeUnflatten leaves, & stopGradient method + fault
      assert.throws(() => treeUnflatten(treeFlatten(x).treedef, 'not-an-array'), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      x.stopGradient()
      const mStop = mock.method(driver, 'stopGradient', () => { throw new Error('stop err') })
      assert.throws(() => stopGradient(x), err => err.code === ERR_CODES.EVAL_FAILED)
      mStop.mock.restore()

      // Nested transform user exception hits activeUserThrown.has === true & activeTraceCallDepth > 0
      const userErr = new TypeError('inner user trace failure')
      const outerGrad = grad(a => grad(() => { throw userErr })(a))
      assert.throws(() => outerGrad(s0), err => err === userErr)

      // vjp & jvp validation, multi-output array jvp, and partial handle wrap failure cleanup
      assert.throws(() => vjp(a => a, 'bad', 'bad'), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => jvp(a => a, [], []), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => jvp(a => a, 'bad', 'bad'), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => jvp(() => 'not-tensor', [x], [x]), err => err.code === ERR_CODES.INVALID_RESOURCE)
      jvp(a => [a, a], [x], [x])

      let fBefore = freed.size
      const mVjpBad = mock.method(driver, 'vjp', () => ({ outputs: [makeHandle([2]), null], vjps: [makeHandle([2])] }))
      assert.throws(() => vjp(a => a, x, x), err => err.code === ERR_CODES.INVALID_RESOURCE)
      mVjpBad.mock.restore()
      assert.equal(freed.size, fBefore + 1)

      fBefore = freed.size
      const mVjpBad2 = mock.method(driver, 'vjp', () => ({ outputs: [makeHandle([2])], vjps: [null] }))
      assert.throws(() => vjp(a => a, x, x), err => err.code === ERR_CODES.INVALID_RESOURCE)
      mVjpBad2.mock.restore()
      assert.equal(freed.size, fBefore + 1)

      fBefore = freed.size
      const mJvpBad = mock.method(driver, 'jvp', () => ({ outputs: [makeHandle([2])], jvps: [null] }))
      assert.throws(() => jvp(a => a, x, x), err => err.code === ERR_CODES.INVALID_RESOURCE)
      mJvpBad.mock.restore()
      assert.equal(freed.size, fBefore + 1)

      // parseGradOptions validation branches & null-proto options
      const nullGradOpts = Object.assign(Object.create(null), { argnums: Int32Array.of(0) })
      valueAndGrad(a => a, nullGradOpts)
      assert.throws(() => grad(a => a, [1.5]), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => grad(a => a, 'bad'), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => grad(a => a, { argnums: 1.5 }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => grad(a => a, { argnums: [] }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => grad(a => a, { argnums: [1.5] }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => grad(a => a, { argnums: 'bad' }), err => err.code === ERR_CODES.INVALID_ARG)

      // Non-tensor loss & integer loss inside valueAndGrad
      assert.throws(() => valueAndGrad(() => 123)(s0), err => err.code === ERR_CODES.INVALID_RESOURCE)
      assert.throws(
        () => valueAndGrad(() => new MLXArray(makeHandle([], DTYPE_TO_CODE.int32)))(s0),
        err => err.code === ERR_CODES.INVALID_DTYPE
      )

      // TOCTOU getter disposing valueAndGrad, checkpoint, and compile runners mid-flatten
      const vagRunner = valueAndGrad(p => p.w)
      assert.throws(
        () => vagRunner({ get w () { vagRunner.dispose(); return s0 } }),
        err => err.code === ERR_CODES.DISPOSED
      )

      const ckptRunner = checkpoint(p => p.w)
      assert.throws(
        () => ckptRunner({ get w () { ckptRunner.dispose(); return x } }),
        err => err.code === ERR_CODES.DISPOSED
      )

      const compRunner = compile(p => p.w, null)
      assert.throws(
        () => compRunner({ get w () { compRunner.dispose(); return x } }),
        err => err.code === ERR_CODES.DISPOSED
      )

      // valueAndGrad partial grads wrap failure disposes wrappedValues
      const vagOk = valueAndGrad(a => a)
      fBefore = freed.size
      const mVagBad = mock.method(driver, 'valueAndGradApply', () => ({ values: [makeHandle([])], grads: [null] }))
      assert.throws(() => vagOk(s0), err => err.code === ERR_CODES.INVALID_RESOURCE)
      mVagBad.mock.restore()
      assert.equal(freed.size, fBefore + 1)
      vagOk.dispose()

      // compile statics serialization across null, undefined, true, false, -0, number, bigint, string, Symbol
      const compiledStatics = compile((t, meta) => (meta ? t : t))
      compiledStatics(x, [null, undefined, true, false, -0, 3.5, 9n, 'tag'])
      compiledStatics(x, Symbol('uncacheable'))
      compiledStatics.dispose()

      // compile self-disposal during failing first trace & outDefsBySig fallback on mocked C++ replay
      const selfDisposing = compile(() => {
        selfDisposing.dispose()
        throw new Error('disposed during trace')
      })
      assert.throws(() => selfDisposing(x), /disposed during trace/)

      const replayComp = compile(a => ({ out: a }))
      replayComp(x) // traces shape [2], populates latestOutDef
      const mReplay = mock.method(driver, 'closureApply', () => [makeHandle([3])])
      const replayed = replayComp(new MLXArray(makeHandle([3])))
      assert.deepEqual(replayed.out.shape, [3])
      mReplay.mock.restore()
      replayComp.dispose()

      // compile when disabled throws if fn returns no MLXArray leaves
      disableCompile()
      const disabledBad = compile(() => ({ empty: 1 }))
      assert.throws(() => disabledBad(x), err => err.code === ERR_CODES.INVALID_RESOURCE)
      enableCompile()

      // Driver fault injection on valueAndGradNew, checkpointNew, compileNew, closureApply, enableCompile, disableCompile, setCompileMode
      const prebuiltComp = compile(a => a)
      for (const [method, call, code] of [
        ['valueAndGradNew', () => valueAndGrad(a => a)(s0), ERR_CODES.INVALID_ARG],
        ['checkpointNew', () => checkpoint(a => a)(x), ERR_CODES.INVALID_ARG],
        ['compileNew', () => compile(a => a)(x), ERR_CODES.INVALID_ARG],
        ['closureApply', () => prebuiltComp(x), ERR_CODES.EVAL_FAILED],
        ['enableCompile', () => enableCompile(), ERR_CODES.EVAL_FAILED],
        ['disableCompile', () => disableCompile(), ERR_CODES.EVAL_FAILED],
        ['setCompileMode', () => setCompileMode('no_fuse'), ERR_CODES.INVALID_ARG]
      ]) {
        const m = mock.method(driver, method, () => { throw new Error(`${method} err`) })
        assert.throws(call, err => err.code === code)
        m.mock.restore()
      }
    })
  })
})
