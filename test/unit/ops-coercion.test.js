import { describe, it, mock, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import driver from '../../driver.js'
import { DTYPE_TO_CODE } from '../../lib/dtype.js'
import * as mx from '../../index.js'

const {
  MLXError,
  ERR_CODES,
  zeros,
  add,
  sub,
  mul,
  div,
  greater,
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
  variance,
  std,
  norm,
  argmax,
  argmin
} = mx

function installMathMock () {
  const handles = new Map()
  const calls = []
  let nextId = 1

  const make = (shape, dtypeCode = DTYPE_TO_CODE.float32) => {
    const h = { id: nextId++ }
    handles.set(h, { alive: true, shape: [...shape], dtypeCode })
    return h
  }

  const live = h => {
    const e = handles.get(h)
    if (!e || !e.alive) {
      const err = new Error('Disposed')
      err.code = 'MLX_ERR_DISPOSED'
      throw err
    }
    return e
  }

  mock.method(driver, 'freeArray', h => {
    const e = handles.get(h)
    if (!e || !e.alive) return false
    e.alive = false
    return true
  })
  mock.method(driver, 'arrayShape', h => [...live(h).shape])
  mock.method(driver, 'arrayDtype', h => live(h).dtypeCode)
  mock.method(driver, 'arraySize', h => live(h).shape.reduce((a, b) => a * b, 1))
  mock.method(driver, 'arrayItemsize', () => 4)
  mock.method(driver, 'arrayNbytes', h => live(h).shape.reduce((a, b) => a * b, 1) * 4)

  mock.method(driver, 'zeros', (shapeInt32, code) => make(Array.from(shapeInt32), code))
  mock.method(driver, 'fromScalarFloat', (_v, code) => make([], code))
  mock.method(driver, 'fromScalarInt', (_v, code) => make([], code))
  mock.method(driver, 'fromScalarBool', (_v, code) => make([], code))

  for (const op of ['add', 'sub', 'mul', 'div', 'pow', 'minimum', 'maximum', 'equal', 'notEqual', 'less', 'lessEqual', 'greater', 'greaterEqual', 'atan2']) {
    mock.method(driver, op, (aH, bH) => {
      const aE = live(aH)
      const bE = live(bH)
      calls.push({ op, aDtype: aE.dtypeCode, bDtype: bE.dtypeCode })
      const outShape = aE.shape.length >= bE.shape.length ? aE.shape : bE.shape
      return make(outShape, aE.dtypeCode)
    })
  }

  for (const op of ['log1p', 'expm1', 'floor', 'ceil', 'sign']) {
    mock.method(driver, op, aH => {
      const aE = live(aH)
      calls.push({ op })
      return make(aE.shape, aE.dtypeCode)
    })
  }

  for (const op of ['isnan', 'isinf', 'isfinite']) {
    mock.method(driver, op, aH => {
      const aE = live(aH)
      calls.push({ op })
      return make(aE.shape, DTYPE_TO_CODE.bool)
    })
  }

  mock.method(driver, 'round', (aH, decimals) => {
    const aE = live(aH)
    calls.push({ op: 'round', decimals })
    return make(aE.shape, aE.dtypeCode)
  })

  mock.method(driver, 'where', (cH, xH, yH) => {
    live(cH)
    const xE = live(xH)
    live(yH)
    calls.push({ op: 'where' })
    return make(xE.shape, xE.dtypeCode)
  })

  mock.method(driver, 'clip', (aH, minH, maxH) => {
    const aE = live(aH)
    if (minH !== null) live(minH)
    if (maxH !== null) live(maxH)
    calls.push({ op: 'clip', hasMin: minH !== null, hasMax: maxH !== null })
    return make(aE.shape, aE.dtypeCode)
  })

  for (const op of ['sum', 'mean', 'min', 'max', 'logsumexp']) {
    mock.method(driver, op, (aH, axes, keepDims) => {
      live(aH)
      calls.push({ op, axes: axes ? Array.from(axes) : null, keepDims })
      return make([1])
    })
  }

  for (const op of ['variance', 'std']) {
    mock.method(driver, op, (aH, axes, keepDims, ddof) => {
      live(aH)
      calls.push({ op, axes: axes ? Array.from(axes) : null, keepDims, ddof })
      return make([1])
    })
  }

  mock.method(driver, 'norm', (aH, ord, axes, keepDims) => {
    live(aH)
    calls.push({ op: 'norm', ord, axes: axes ? Array.from(axes) : null, keepDims })
    return make([1])
  })

  for (const op of ['argmax', 'argmin']) {
    mock.method(driver, op, (aH, axis, keepDims) => {
      live(aH)
      calls.push({ op, axis, keepDims })
      return make([1], DTYPE_TO_CODE.uint32)
    })
  }

  return { handles, calls }
}

describe('elementwise scalar coercion, clip routing & reduction option unit tests', () => {
  afterEach(() => {
    mock.restoreAll()
  })

  it('auto-wraps JS scalars matching peer dtype and immediately disposes temporary scalar handles outside tidy()', () => {
    const { handles, calls } = installMathMock()

    using f16 = zeros([4, 4], { dtype: 'float16' })
    const liveBefore = [...handles.values()].filter(e => e.alive).length

    const r1 = add(f16, 5)
    const r2 = mul(0.25, f16)
    const r3 = sub(10, div(f16, 2))
    const r4 = greater(f16, 0)

    // Temporary scalars must already be disposed! Only f16 + 5 returned tensors (including div intermediate) are alive
    r1.dispose()
    r2.dispose()
    r3.dispose()
    r4.dispose()
    // Note: div(f16, 2) inside sub(10, div(f16, 2)) was an explicit MLXArray call outside tidy()
    // Check scalar handles (shape === []): ZERO scalar handles should remain alive!
    const leakedScalars = [...handles.values()].filter(e => e.alive && e.shape.length === 0)
    assert.equal(leakedScalars.length, 0, 'Expected zero temporary scalar handles to leak')

    // Peer float16 scalar should adopt float16 dtypeCode rather than upcasting to float32
    assert.equal(calls[0].bDtype, DTYPE_TO_CODE.float16)
    assert.equal(calls[1].aDtype, DTYPE_TO_CODE.float16)

    // Clean up the remaining un-tidied `div` tensor and verify exact count
    for (const [h, e] of handles.entries()) {
      if (h !== f16.ref && e.alive) driver.freeArray(h)
    }
    assert.equal([...handles.values()].filter(e => e.alive).length, liveBefore)
  })

  it('routes clip(a, min, max), clip(a, min, null), clip(a, null, max) and disposes temporary bounds', () => {
    const { handles, calls } = installMathMock()
    using x = zeros([3, 3])

    using cBoth = clip(x, 0, 1)
    assert.deepEqual(calls[calls.length - 1], { op: 'clip', hasMin: true, hasMax: true })

    using cMinOnly = clip(x, 0, null)
    assert.deepEqual(calls[calls.length - 1], { op: 'clip', hasMin: true, hasMax: false })

    using cMaxOnly = x.clip(null, 1)
    assert.deepEqual(calls[calls.length - 1], { op: 'clip', hasMin: false, hasMax: true })

    assert.ok(cBoth && cMinOnly && cMaxOnly)

    assert.throws(
      () => clip(x, null, null),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )

    using mask = zeros([3, 3], { dtype: 'bool' })
    using masked = where(mask, x, -1e9)
    assert.ok(masked)

    const leakedScalars = [...handles.values()].filter(e => e.alive && e.shape.length === 0)
    assert.equal(leakedScalars.length, 0)
  })

  it('normalizes reduction axes, multi-axis arrays, ddof, ord, and exports var alias', () => {
    const { calls } = installMathMock()
    assert.equal(mx.var, variance)

    using t = zeros([2, 4, 8])

    using sAll = sum(t)
    assert.deepEqual(calls[calls.length - 1], { op: 'sum', axes: null, keepDims: false })

    using sNeg = mean(t, { axis: -1, keepDims: true })
    assert.deepEqual(calls[calls.length - 1], { op: 'mean', axes: [2], keepDims: true })

    using sMulti = sum(t, { axis: [0, -1], keepDims: false })
    assert.deepEqual(calls[calls.length - 1], { op: 'sum', axes: [0, 2], keepDims: false })

    using v = variance(t, { axis: 1, ddof: 1, keepDims: true })
    assert.deepEqual(calls[calls.length - 1], { op: 'variance', axes: [1], keepDims: true, ddof: 1 })

    using sd = std(t, -2)
    assert.deepEqual(calls[calls.length - 1], { op: 'std', axes: [1], keepDims: false, ddof: 0 })

    using nm = norm(t, { ord: 1, axis: -1, keepDims: true })
    assert.deepEqual(calls[calls.length - 1], { op: 'norm', ord: 1, axes: [2], keepDims: true })

    using am = argmax(t, { axis: -1, keepDims: true })
    assert.deepEqual(calls[calls.length - 1], { op: 'argmax', axis: 2, keepDims: true })

    using an = argmin(t)
    assert.deepEqual(calls[calls.length - 1], { op: 'argmin', axis: null, keepDims: false })

    assert.ok(sAll && sNeg && sMulti && v && sd && nm && am && an)

    // Multi-axis argmax must throw MLX_ERR_INVALID_ARG
    assert.throws(
      () => argmax(t, { axis: [0, 1] }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )

    // Empty axis list must throw MLX_ERR_INVALID_ARG
    assert.throws(
      () => sum(t, { axis: [] }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )

    // Out-of-bounds axis throws MLX_ERR_OUT_OF_BOUNDS
    assert.throws(
      () => sum(t, { axis: 5 }),
      err => err instanceof MLXError && err.code === ERR_CODES.OUT_OF_BOUNDS
    )
  })

  it('validates extended v0.3 math ops, IEEE predicates, round overloads, atan2 scalar coercion, and logsumexp', () => {
    const { handles, calls } = installMathMock()
    using x = zeros([2, 3], { dtype: 'float16' })

    // atan2 scalar coercion on either operand with zero scalar leak
    using a1 = atan2(x, 1)
    using a2 = atan2(0, x)
    assert.equal(calls[0].op, 'atan2')
    assert.equal(calls[0].bDtype, DTYPE_TO_CODE.float16)
    assert.equal(calls[1].aDtype, DTYPE_TO_CODE.float16)
    const leakedScalars = [...handles.values()].filter(e => e.alive && e.shape.length === 0)
    assert.equal(leakedScalars.length, 0)

    // Unary math & predicate functions + MLXArray.prototype chainable methods
    using uStandalone = sign(ceil(floor(expm1(log1p(x)))))
    using u1 = x.log1p().expm1().floor().ceil().sign()
    using p1 = isnan(x)
    using p2 = isinf(x)
    using p3 = isfinite(x)
    using p4 = x.isnan()
    using p5 = x.isinf()
    using p6 = x.isfinite()
    assert.equal(p1.dtype, 'bool')
    assert.equal(p2.dtype, 'bool')
    assert.equal(p3.dtype, 'bool')
    assert.ok(a1 && a2 && uStandalone && u1 && p4 && p5 && p6)

    // round(a, decimalsOrOptions) overloads
    using r0 = round(x)
    assert.deepEqual(calls[calls.length - 1], { op: 'round', decimals: 0 })
    using r2 = round(x, 2)
    assert.deepEqual(calls[calls.length - 1], { op: 'round', decimals: 2 })
    using rNeg = round(x, -1)
    assert.deepEqual(calls[calls.length - 1], { op: 'round', decimals: -1 })
    using rObj = x.round({ decimals: 4 })
    assert.deepEqual(calls[calls.length - 1], { op: 'round', decimals: 4 })
    using rEmptyObj = round(x, {})
    assert.deepEqual(calls[calls.length - 1], { op: 'round', decimals: 0 })
    assert.ok(r0 && r2 && rNeg && rObj && rEmptyObj)

    assert.throws(() => round(x, 1.5), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => round(x, { decimals: 2.5 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => round(x, { decimals: '2' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => round(x, null), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => round(x, [2]), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)

    // logsumexp options + empty tensor guard
    using lseAll = logsumexp(x)
    assert.deepEqual(calls[calls.length - 1], { op: 'logsumexp', axes: null, keepDims: false })
    using lseAx = x.logsumexp({ axis: -1, keepDims: true })
    assert.deepEqual(calls[calls.length - 1], { op: 'logsumexp', axes: [1], keepDims: true })
    using lseMulti = logsumexp(x, [0, 1])
    assert.deepEqual(calls[calls.length - 1], { op: 'logsumexp', axes: [0, 1], keepDims: false })
    assert.ok(lseAll && lseAx && lseMulti)

    using empty = zeros([0, 3])
    assert.throws(
      () => logsumexp(empty),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
  })
})
