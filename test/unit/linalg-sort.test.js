import { describe, it, mock, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import driver from '../../driver.js'
import { DTYPE_TO_CODE } from '../../lib/dtype.js'
import {
  MLXError,
  ERR_CODES,
  zeros,
  ones,
  scalar,
  tidy,
  asyncTidy
} from '../../index.js'
import {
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
} from '../../lib/linalg.js'

function installLinalgSortMock () {
  const handles = new Map()
  const calls = []
  let nextId = 1

  const make = (shape, dtypeCode = DTYPE_TO_CODE.float32) => {
    const h = { id: nextId++ }
    handles.set(h, { alive: true, shape: Array.from(shape), dtypeCode })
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

  const countAlive = () => [...handles.values()].filter(e => e.alive).length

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

  mock.method(driver, 'zeros', (shapeInt32, code) => make(shapeInt32, code))
  mock.method(driver, 'ones', (shapeInt32, code) => make(shapeInt32, code))
  mock.method(driver, 'fromTypedArray', (_view, shapeInt32, _srcCode, targetCode) => make(shapeInt32, targetCode))
  mock.method(driver, 'fromScalarFloat', (_v, code) => make([], code))
  mock.method(driver, 'fromScalarInt', (_v, code) => make([], code))
  mock.method(driver, 'fromScalarBool', (_v, code) => make([], code))
  mock.method(driver, 'astype', (h, code) => make(live(h).shape, code))

  mock.method(driver, 'sort', (h, axis) => {
    const src = live(h)
    calls.push({ op: 'sort', axis })
    if (axis === null) {
      return make([src.shape.reduce((a, b) => a * b, 1)], src.dtypeCode)
    }
    return make(src.shape, src.dtypeCode)
  })

  mock.method(driver, 'argsort', (h, axis) => {
    const src = live(h)
    calls.push({ op: 'argsort', axis })
    if (axis === null) {
      return make([src.shape.reduce((a, b) => a * b, 1)], DTYPE_TO_CODE.uint32)
    }
    return make(src.shape, DTYPE_TO_CODE.uint32)
  })

  mock.method(driver, 'argpartition', (h, kth, axis) => {
    const src = live(h)
    calls.push({ op: 'argpartition', kth, axis })
    if (axis === null) {
      return make([src.shape.reduce((a, b) => a * b, 1)], DTYPE_TO_CODE.uint32)
    }
    return make(src.shape, DTYPE_TO_CODE.uint32)
  })

  mock.method(driver, 'takeAlongAxis', (aH, idxH, axis) => {
    const src = live(aH)
    const idx = live(idxH)
    calls.push({ op: 'takeAlongAxis', axis, idxShape: idx.shape, idxDtype: idx.dtypeCode })
    if (axis === null) {
      return make(idx.shape, src.dtypeCode)
    }
    const outShape = src.shape.map((dim, i) => (i === axis ? idx.shape[i] : Math.max(dim, idx.shape[i])))
    return make(outShape, src.dtypeCode)
  })

  mock.method(driver, 'cumsum', (h, axis, reverse, inclusive, dtypeCode = null) => {
    const src = live(h)
    calls.push({ op: 'cumsum', axis, reverse, inclusive, dtypeCode })
    const outCode = dtypeCode ?? (src.dtypeCode === DTYPE_TO_CODE.bool ? DTYPE_TO_CODE.int32 : src.dtypeCode)
    if (axis === null) {
      return make([src.shape.reduce((a, b) => a * b, 1)], outCode)
    }
    return make(src.shape, outCode)
  })

  mock.method(driver, 'cumprod', (h, axis, reverse, inclusive, dtypeCode = null) => {
    const src = live(h)
    calls.push({ op: 'cumprod', axis, reverse, inclusive, dtypeCode })
    const outCode = dtypeCode ?? (src.dtypeCode === DTYPE_TO_CODE.bool ? DTYPE_TO_CODE.int32 : src.dtypeCode)
    if (axis === null) {
      return make([src.shape.reduce((a, b) => a * b, 1)], outCode)
    }
    return make(src.shape, outCode)
  })

  mock.method(driver, 'putAlongAxis', (aH, idxH, valH, axis) => {
    const src = live(aH)
    const idx = live(idxH)
    const val = live(valH)
    calls.push({
      op: 'putAlongAxis',
      axis,
      idxShape: idx.shape,
      idxDtype: idx.dtypeCode,
      valShape: val.shape,
      valDtype: val.dtypeCode
    })
    return make(src.shape, src.dtypeCode)
  })

  mock.method(driver, 'einsum', (subscripts, operandHandles) => {
    const shapes = operandHandles.map(h => live(h).shape)
    const dt = live(operandHandles[0]).dtypeCode
    calls.push({ op: 'einsum', subscripts, count: operandHandles.length, shapes })
    return make([shapes[0][0] ?? 1], dt)
  })

  mock.method(driver, 'repeat', (h, repeats, axis) => {
    const src = live(h)
    calls.push({ op: 'repeat', repeats, axis })
    if (axis === null) {
      return make([src.shape.reduce((a, b) => a * b, 1) * repeats], src.dtypeCode)
    }
    const outShape = [...src.shape]
    outShape[axis] *= repeats
    return make(outShape, src.dtypeCode)
  })

  mock.method(driver, 'tile', (h, repsInt32) => {
    const src = live(h)
    const reps = Array.from(repsInt32)
    calls.push({ op: 'tile', reps })
    const outRank = Math.max(src.shape.length, reps.length)
    const outShape = new Array(outRank)
    for (let i = 0; i < outRank; i++) {
      const d = src.shape[src.shape.length - 1 - i] ?? 1
      const r = reps[reps.length - 1 - i] ?? 1
      outShape[outRank - 1 - i] = d * r
    }
    return make(outShape, src.dtypeCode)
  })

  mock.method(driver, 'pad', (h, axes, lowPad, highPad, padValH, mode) => {
    const src = live(h)
    const pv = live(padValH)
    calls.push({
      op: 'pad',
      axes: Array.from(axes),
      lowPad: Array.from(lowPad),
      highPad: Array.from(highPad),
      valDtype: pv.dtypeCode,
      mode
    })
    const outShape = [...src.shape]
    for (let i = 0; i < axes.length; i++) {
      outShape[axes[i]] += lowPad[i] + highPad[i]
    }
    return make(outShape, src.dtypeCode)
  })

  mock.method(driver, 'linalgQr', h => {
    const src = live(h)
    const m = src.shape[src.shape.length - 2]
    const n = src.shape[src.shape.length - 1]
    const k = Math.min(m, n)
    const batch = src.shape.slice(0, -2)
    calls.push({ op: 'linalgQr', dtype: src.dtypeCode })
    return {
      q: make([...batch, m, k], src.dtypeCode),
      r: make([...batch, k, n], src.dtypeCode)
    }
  })

  mock.method(driver, 'linalgSvd', (h, computeUv) => {
    const src = live(h)
    const m = src.shape[src.shape.length - 2]
    const n = src.shape[src.shape.length - 1]
    const k = Math.min(m, n)
    const batch = src.shape.slice(0, -2)
    calls.push({ op: 'linalgSvd', computeUv, dtype: src.dtypeCode })
    if (!computeUv) {
      return make([...batch, k], src.dtypeCode)
    }
    return {
      u: make([...batch, m, m], src.dtypeCode),
      s: make([...batch, k], src.dtypeCode),
      vt: make([...batch, n, n], src.dtypeCode)
    }
  })

  mock.method(driver, 'linalgInv', h => {
    const src = live(h)
    calls.push({ op: 'linalgInv', dtype: src.dtypeCode })
    return make(src.shape, src.dtypeCode)
  })

  mock.method(driver, 'linalgCholesky', (h, upper) => {
    const src = live(h)
    calls.push({ op: 'linalgCholesky', upper, dtype: src.dtypeCode })
    return make(src.shape, src.dtypeCode)
  })

  mock.method(driver, 'linalgSolve', (aH, bH) => {
    const aSrc = live(aH)
    const bSrc = live(bH)
    calls.push({ op: 'linalgSolve', aDtype: aSrc.dtypeCode, bDtype: bSrc.dtypeCode })
    if (bSrc.shape.length === 1) {
      return make(bSrc.shape, aSrc.dtypeCode)
    }
    const outRank = aSrc.shape.length
    const outShape = [...bSrc.shape]
    for (let i = 0; i < outRank - 2; i++) {
      outShape[i] = Math.max(aSrc.shape[i], bSrc.shape[i])
    }
    return make(outShape, aSrc.dtypeCode)
  })

  mock.method(driver, 'linalgCross', (aH, bH, axis) => {
    const aSrc = live(aH)
    const bSrc = live(bH)
    calls.push({ op: 'linalgCross', axis })
    const outRank = Math.max(aSrc.shape.length, bSrc.shape.length)
    const outShape = new Array(outRank)
    for (let i = 0; i < outRank; i++) {
      const da = aSrc.shape[aSrc.shape.length - 1 - i] ?? 1
      const db = bSrc.shape[bSrc.shape.length - 1 - i] ?? 1
      outShape[outRank - 1 - i] = Math.max(da, db)
    }
    return make(outShape, aSrc.dtypeCode)
  })

  return { handles, calls, countAlive }
}

describe('sorting, indexing, structural & linalg decomposition unit tests (mocked driver)', () => {
  afterEach(() => {
    mock.restoreAll()
  })

  it('normalizes options and axes across sort, argsort, and argpartition', () => {
    const { calls } = installLinalgSortMock()
    using x = zeros([3, 4])

    // Default axis = -1 -> 1
    using s1 = sort(x)
    assert.deepEqual(s1.shape, [3, 4])
    assert.deepEqual(calls[calls.length - 1], { op: 'sort', axis: 1 })

    // Numeric axis shorthand
    using s2 = sort(x, 0)
    assert.deepEqual(s2.shape, [3, 4])
    assert.deepEqual(calls[calls.length - 1], { op: 'sort', axis: 0 })

    // Flattened sort via { axis: null } and null
    using sFlat1 = sort(x, { axis: null })
    assert.deepEqual(sFlat1.shape, [12])
    assert.deepEqual(calls[calls.length - 1], { op: 'sort', axis: null })

    using sFlat2 = sort(x, null)
    assert.deepEqual(sFlat2.shape, [12])

    // argsort options
    using as1 = argsort(x)
    assert.equal(as1.dtype, 'uint32')
    assert.deepEqual(calls[calls.length - 1], { op: 'argsort', axis: 1 })

    using as2 = argsort(x, -2)
    assert.deepEqual(as2.shape, [3, 4])
    assert.deepEqual(calls[calls.length - 1], { op: 'argsort', axis: 0 })

    using asFlat = argsort(x, { axis: null })
    assert.deepEqual(asFlat.shape, [12])

    // argpartition positive and negative kth, axis & flattened
    using ap1 = argpartition(x, 2)
    assert.deepEqual(ap1.shape, [3, 4])
    assert.deepEqual(calls[calls.length - 1], { op: 'argpartition', kth: 2, axis: 1 })

    using apNeg = argpartition(x, -1, 0)
    assert.deepEqual(apNeg.shape, [3, 4])
    assert.deepEqual(calls[calls.length - 1], { op: 'argpartition', kth: 2, axis: 0 })

    using apFlat = argpartition(x, 10, { axis: null })
    assert.deepEqual(apFlat.shape, [12])
    assert.deepEqual(calls[calls.length - 1], { op: 'argpartition', kth: 10, axis: null })

    // Validation errors
    using s0 = scalar(1)
    assert.throws(
      () => sort(s0),
      err => err instanceof MLXError && err.code === ERR_CODES.OUT_OF_BOUNDS
    )
    using s0Flat = sort(s0, { axis: null })
    assert.deepEqual(s0Flat.shape, [1])

    for (const badKth of [4, -5]) {
      assert.throws(
        () => argpartition(x, badKth, { axis: 1 }),
        err => err instanceof MLXError && err.code === ERR_CODES.OUT_OF_BOUNDS
      )
    }
    assert.throws(
      () => argpartition(x, 1.5),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => sort(x, 'bad'),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
  })

  it('coerces JS arrays and TypedArrays in takeAlongAxis without leaking temporary index tensors', () => {
    const { calls, countAlive } = installLinalgSortMock()
    using mat = zeros([2, 4])

    const baseline = countAlive()
    using g1 = takeAlongAxis(mat, [[3, 0], [1, 2]], { axis: -1 })
    assert.deepEqual(g1.shape, [2, 2])
    assert.deepEqual(calls[calls.length - 1], {
      op: 'takeAlongAxis',
      axis: 1,
      idxShape: [2, 2],
      idxDtype: DTYPE_TO_CODE.int32
    })
    // Only g1 (+1) is alive; temporary index tensor was disposed!
    assert.equal(countAlive(), baseline + 1)

    // Flattened axis: null with Int32Array
    using gFlat = takeAlongAxis(mat, new Int32Array([7, 0, 3]), null)
    assert.deepEqual(gFlat.shape, [3])
    assert.equal(countAlive(), baseline + 2)

    // Numeric axis shorthand with MLXArray indices
    using idxTensor = zeros([1, 4], { dtype: 'uint32' })
    using gBroadcast = takeAlongAxis(mat, idxTensor, 0)
    assert.deepEqual(gBroadcast.shape, [1, 4])

    // Error checks: non-integer dtype, rank mismatch, broadcast mismatch
    using floatIdx = ones([2, 2], { dtype: 'float32' })
    assert.throws(
      () => takeAlongAxis(mat, floatIdx, 1),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE
    )
    assert.throws(
      () => takeAlongAxis(mat, [[1.2, 0], [0, 1]], 1),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE
    )
    assert.throws(
      () => takeAlongAxis(mat, [0, 1], 1),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => takeAlongAxis(mat, [[0, 1], [1, 0]], { axis: null }),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => takeAlongAxis(mat, [[0], [1], [2]], 1),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
  })

  it('supports flattened and per-axis cumsum, repeat, tile, and pad with zero temporary scalar leaks', () => {
    const { calls, countAlive } = installLinalgSortMock()
    using x = zeros([2, 3], { dtype: 'float16' })

    // cumsum: default flattened, numeric axis, reverse/exclusive/dtype options
    using csFlat = cumsum(x)
    assert.deepEqual(csFlat.shape, [6])
    assert.deepEqual(calls[calls.length - 1], {
      op: 'cumsum',
      axis: null,
      reverse: false,
      inclusive: true,
      dtypeCode: null
    })

    using csAxis = cumsum(x, 0)
    assert.deepEqual(csAxis.shape, [2, 3])
    assert.deepEqual(calls[calls.length - 1], {
      op: 'cumsum',
      axis: 0,
      reverse: false,
      inclusive: true,
      dtypeCode: null
    })

    using csOpt = cumsum(x, { axis: -1, reverse: true, inclusive: false, dtype: 'float32' })
    assert.equal(csOpt.dtype, 'float32')
    assert.deepEqual(calls[calls.length - 1], {
      op: 'cumsum',
      axis: 1,
      reverse: true,
      inclusive: false,
      dtypeCode: DTYPE_TO_CODE.float32
    })

    assert.throws(
      () => cumsum(x, { reverse: 'yes' }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )

    // repeat: flattened and per-axis
    using repFlat = repeat(x, 2)
    assert.deepEqual(repFlat.shape, [12])
    using repAxis = repeat(x, 3, -1)
    assert.deepEqual(repAxis.shape, [2, 9])
    assert.throws(
      () => repeat(x, -1),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )

    // tile: single int, array, rank-promoting array
    using t1 = tile(x, 2)
    assert.deepEqual(t1.shape, [2, 6])
    using t2 = tile(x, [3, 2])
    assert.deepEqual(t2.shape, [6, 6])
    using t3 = tile(x, new Int32Array([4, 1, 2]))
    assert.deepEqual(t3.shape, [4, 2, 6])
    assert.throws(
      () => tile(x, []),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => tile(x, [2, -1]),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )

    // pad: scalar padWidth, [before, after] pair, per-axis pairs, constant & edge modes, scalar cleanup
    const baseBeforePad = countAlive()
    const p1 = pad(x, 1, { mode: 'constant', value: -5 })
    assert.deepEqual(p1.shape, [4, 5])
    assert.deepEqual(calls[calls.length - 1], {
      op: 'pad',
      axes: [0, 1],
      lowPad: [1, 1],
      highPad: [1, 1],
      valDtype: DTYPE_TO_CODE.float16,
      mode: 'constant'
    })
    // Temporary scalar (-5 cast to float16) must be disposed immediately!
    assert.equal(countAlive(), baseBeforePad + 1)
    p1.dispose()

    const p2 = pad(x, [1, 2], { mode: 'edge' })
    assert.deepEqual(p2.shape, [5, 6])
    assert.equal(calls[calls.length - 1].mode, 'edge')
    assert.equal(countAlive(), baseBeforePad + 1)
    p2.dispose()

    using valScalar32 = scalar(9, { dtype: 'float32' })
    const baseWithVal = countAlive()
    const p3 = pad(x, [[0, 1], [2, 0]], { value: valScalar32 })
    assert.deepEqual(p3.shape, [3, 5])
    // Temporary astype(float16) of valScalar32 must be disposed!
    assert.equal(countAlive(), baseWithVal + 1)
    p3.dispose()

    // Invalid pad inputs
    assert.throws(
      () => pad(x, 1, { mode: 'wrap' }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => pad(x, -1),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => pad(x, [[1, 1]]),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => pad(x, 1, { value: ones([2]) }),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
  })

  it('validates matrix decompositions, disposes temporary float16->float32 upcasts, and tracks outputs in tidy()/asyncTidy()', async () => {
    const { calls, countAlive } = installLinalgSortMock()

    using a = zeros([4, 4], { dtype: 'float32' })
    using rect = zeros([5, 3], { dtype: 'float16' })
    using bVec = zeros([4], { dtype: 'float32' })
    using bMat = zeros([4, 2], { dtype: 'float16' })

    // 1. linalgQr on float16 upcasts temporary input without leaking it
    let baseline = countAlive()
    const qrRes = linalgQr(rect)
    assert.deepEqual(qrRes.q.shape, [5, 3])
    assert.deepEqual(qrRes.r.shape, [3, 3])
    assert.equal(qrRes.q.dtype, 'float32')
    assert.equal(calls[calls.length - 1].dtype, DTYPE_TO_CODE.float32)
    assert.equal(countAlive(), baseline + 2, 'linalgQr must only keep q and r alive')
    qrRes.q.dispose()
    qrRes.r.dispose()

    // 2. linalgSvd with computeUv: true and computeUv: false
    baseline = countAlive()
    const svdFull = linalgSvd(rect)
    assert.deepEqual(svdFull.u.shape, [5, 5])
    assert.deepEqual(svdFull.s.shape, [3])
    assert.deepEqual(svdFull.vt.shape, [3, 3])
    assert.equal(countAlive(), baseline + 3)
    svdFull.u.dispose()
    svdFull.s.dispose()
    svdFull.vt.dispose()

    baseline = countAlive()
    using svdOnlyS = linalgSvd(a, { computeUv: false })
    assert.deepEqual(svdOnlyS.shape, [4])
    assert.equal(countAlive(), baseline + 1)

    // 3. linalgInv & linalgCholesky
    using invA = linalgInv(a)
    assert.deepEqual(invA.shape, [4, 4])

    using cholL = linalgCholesky(a)
    assert.equal(calls[calls.length - 1].upper, false)
    assert.deepEqual(cholL.shape, [4, 4])

    using cholU = linalgCholesky(a, { upper: true })
    assert.equal(calls[calls.length - 1].upper, true)
    assert.deepEqual(cholU.shape, [4, 4])

    // 4. linalgSolve (1D vector and 2D float16 matrix RHS)
    const beforeSolve = countAlive()
    const xVec = linalgSolve(a, bVec)
    assert.deepEqual(xVec.shape, [4])
    const xMat = linalgSolve(a, bMat)
    assert.deepEqual(xMat.shape, [4, 2])
    assert.equal(countAlive(), beforeSolve + 2)
    xVec.dispose()
    xMat.dispose()

    // 5. linalgCross
    using u3 = zeros([2, 3])
    using v3 = zeros([3])
    using cr = linalgCross(u3, v3)
    assert.deepEqual(cr.shape, [2, 3])
    assert.equal(calls[calls.length - 1].axis, -1)

    using uAxis0 = zeros([3, 5])
    using vAxis0 = zeros([3, 5])
    using cr0 = linalgCross(uAxis0, vAxis0, 0)
    assert.deepEqual(cr0.shape, [3, 5])
    assert.equal(calls[calls.length - 1].axis, 0)

    // 6. tidy() and asyncTidy() scope tracking for multi-tensor decomposition outputs
    const beforeTidy = countAlive()
    const escapedQr = tidy(() => {
      const tmp = sort(a)
      const unusedSvd = linalgSvd(tmp)
      assert.ok(unusedSvd.u.available)
      return linalgQr(tmp)
    })
    assert.equal(countAlive(), beforeTidy + 2, 'tidy() must dispose intermediates and keep { q, r }')
    escapedQr.q.dispose()
    escapedQr.r.dispose()

    const escapedAsync = await asyncTidy(async () => {
      const tmp = pad(a, 1)
      await Promise.resolve()
      return linalgSvd(tmp, { computeUv: false })
    })
    assert.deepEqual(escapedAsync.shape, [6])
    assert.equal(countAlive(), beforeTidy + 1)
    escapedAsync.dispose()

    // 7. Validation errors across linalg decompositions
    using intMat = zeros([3, 3], { dtype: 'int32' })
    using vec1d = zeros([3], { dtype: 'float32' })
    using nonSquare = zeros([3, 4], { dtype: 'float32' })
    using vec4 = zeros([4], { dtype: 'float32' })
    using boolVec = zeros([3], { dtype: 'bool' })

    for (const fn of [linalgQr, linalgSvd, linalgInv, linalgCholesky]) {
      assert.throws(
        () => fn(intMat),
        err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE
      )
      assert.throws(
        () => fn(vec1d),
        err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
      )
    }

    for (const fn of [linalgInv, linalgCholesky]) {
      assert.throws(
        () => fn(nonSquare),
        err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
      )
    }

    assert.throws(
      () => linalgSolve(nonSquare, vec4),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => linalgSolve(a, vec1d),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => linalgSolve(intMat, vec1d),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE
    )
    assert.throws(
      () => linalgCross(vec4, vec4),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => linalgCross(boolVec, boolVec),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE
    )
    assert.throws(
      () => sort('not-a-tensor'),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE
    )

    const disposed = zeros([2, 2])
    disposed.dispose()
    assert.throws(
      () => linalgInv(disposed),
      err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
    )
  })

  it('validates einsum, putAlongAxis, and cumprod argument ergonomics and error contracts', () => {
    const { calls, countAlive } = installLinalgSortMock()
    using a = zeros([2, 3, 4])
    using b = zeros([2, 4, 5])
    const base = countAlive()

    // 1. einsum rest-args and array forms
    using e1 = einsum('bij,bjk->bik', a, b)
    assert.deepEqual(calls[calls.length - 1], {
      op: 'einsum',
      subscripts: 'bij,bjk->bik',
      count: 2,
      shapes: [[2, 3, 4], [2, 4, 5]]
    })
    using e2 = einsum('bij,bjk->bik', [a, b])
    assert.equal(calls[calls.length - 1].count, 2)
    assert.ok(e1 && e2)

    assert.throws(() => einsum('', a), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => einsum('   ', a), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => einsum(123, a), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => einsum('ijk->ikj'), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => einsum('ijk->ikj', []), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => einsum('ijk->ikj', 'not-tensor'), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE)

    // 2. putAlongAxis: axis mode, flat mode (axis: null), JS arrays / TypedArrays / scalar values, and temp cleanup
    using mat = zeros([3, 4])
    using idxTensor = zeros([3, 2], { dtype: 'int32' })
    using valTensor = ones([3, 2])
    const putBase = countAlive()

    const p1 = putAlongAxis(mat, idxTensor, valTensor)
    assert.deepEqual(calls[calls.length - 1].axis, 1)
    p1.dispose()

    const p2 = putAlongAxis(mat, [[0], [2], [1]], 99.0, { axis: -1 })
    assert.deepEqual(calls[calls.length - 1], {
      op: 'putAlongAxis',
      axis: 1,
      idxShape: [3, 1],
      idxDtype: DTYPE_TO_CODE.int32,
      valShape: [],
      valDtype: DTYPE_TO_CODE.float32
    })
    p2.dispose()

    const p3 = putAlongAxis(mat, new Int32Array([0, 5, 11]), new Float32Array([1, 2, 3]), null)
    assert.deepEqual(calls[calls.length - 1].axis, null)
    p3.dispose()

    const p4 = putAlongAxis(mat, [1, 2], [7, 8], { axis: null })
    assert.deepEqual(calls[calls.length - 1].axis, null)
    p4.dispose()

    assert.equal(countAlive(), putBase, 'putAlongAxis must dispose temporary coerced index/value handles')

    using floatIdx = zeros([3, 1], { dtype: 'float32' })
    using badRankIdx = zeros([3], { dtype: 'int32' })
    using badDimIdx = zeros([2, 1], { dtype: 'int32' })
    using badVal = ones([3, 3])
    using extraLeadVal = ones([2, 3, 2])

    assert.throws(() => putAlongAxis(mat, floatIdx, 1), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE)
    assert.throws(() => putAlongAxis(mat, new Float32Array([0, 1]), 1, null), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE)
    assert.throws(() => putAlongAxis(mat, [[0.5], [1], [2]], 1), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE)
    assert.throws(() => putAlongAxis(mat, 'bad', 1), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => putAlongAxis(mat, idxTensor, {}), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE)
    assert.throws(() => putAlongAxis(mat, badRankIdx, 1, { axis: 1 }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => putAlongAxis(mat, idxTensor, 1, { axis: null }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => putAlongAxis(mat, badDimIdx, 1, { axis: 1 }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => putAlongAxis(mat, idxTensor, badVal, { axis: 1 }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => putAlongAxis(mat, idxTensor, extraLeadVal, { axis: 1 }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => putAlongAxis(mat, idxTensor, 1, { axis: 5 }), err => err instanceof MLXError && err.code === ERR_CODES.OUT_OF_BOUNDS)

    // 3. cumprod options & errors
    using cpFlat = cumprod(mat)
    assert.deepEqual(calls[calls.length - 1], {
      op: 'cumprod',
      axis: null,
      reverse: false,
      inclusive: true,
      dtypeCode: null
    })
    using cpAxis = cumprod(mat, { axis: -1, reverse: true, inclusive: false, dtype: 'float32' })
    assert.deepEqual(calls[calls.length - 1], {
      op: 'cumprod',
      axis: 1,
      reverse: true,
      inclusive: false,
      dtypeCode: DTYPE_TO_CODE.float32
    })
    using cpNum = cumprod(mat, 0)
    assert.equal(calls[calls.length - 1].axis, 0)
    assert.ok(cpFlat && cpAxis && cpNum)
    assert.ok(countAlive() >= base)

    assert.throws(() => cumprod(mat, { reverse: 'no' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => cumprod(mat, { inclusive: 1 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => cumprod(mat, [0]), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
  })
})
