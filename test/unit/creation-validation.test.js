import { describe, it, mock, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import driver from '../../driver.js'
import { DTYPE_TO_CODE } from '../../lib/dtype.js'
import {
  MLXError,
  ERR_CODES,
  DType,
  array,
  scalar,
  zeros,
  ones,
  full,
  arange,
  linspace,
  eye
} from '../../index.js'

function installCreationStubs () {
  const records = []
  const freed = new Set()
  let id = 1

  mock.method(driver, 'freeArray', h => {
    if (freed.has(h)) return false
    freed.add(h)
    return true
  })
  mock.method(driver, 'arrayShape', h => [...h.shape])
  mock.method(driver, 'arrayDtype', h => h.targetCode)
  mock.method(driver, 'arraySize', h => h.shape.reduce((a, b) => a * b, 1))
  mock.method(driver, 'arrayItemsize', () => 4)
  mock.method(driver, 'arrayNbytes', h => h.shape.reduce((a, b) => a * b, 1) * 4)

  mock.method(driver, 'fromTypedArray', (view, shapeInt32, srcCode, targetCode) => {
    const rec = {
      id: id++,
      op: 'fromTypedArray',
      viewType: view.constructor.name,
      values: Array.from(view),
      shape: Array.from(shapeInt32),
      srcCode,
      targetCode
    }
    records.push(rec)
    return rec
  })

  mock.method(driver, 'fromScalarBool', (val, targetCode) => {
    const rec = { id: id++, op: 'fromScalarBool', val, shape: [], targetCode }
    records.push(rec)
    return rec
  })

  mock.method(driver, 'fromScalarInt', (val, targetCode) => {
    const rec = { id: id++, op: 'fromScalarInt', val, shape: [], targetCode }
    records.push(rec)
    return rec
  })

  mock.method(driver, 'fromScalarFloat', (val, targetCode) => {
    const rec = { id: id++, op: 'fromScalarFloat', val, shape: [], targetCode }
    records.push(rec)
    return rec
  })

  mock.method(driver, 'zeros', (shapeInt32, targetCode) => {
    const rec = { id: id++, op: 'zeros', shape: Array.from(shapeInt32), targetCode }
    records.push(rec)
    return rec
  })

  mock.method(driver, 'ones', (shapeInt32, targetCode) => {
    const rec = { id: id++, op: 'ones', shape: Array.from(shapeInt32), targetCode }
    records.push(rec)
    return rec
  })

  mock.method(driver, 'full', (shapeInt32, valHandle, targetCode) => {
    const rec = { id: id++, op: 'full', shape: Array.from(shapeInt32), valHandle, targetCode }
    records.push(rec)
    return rec
  })

  mock.method(driver, 'arange', (start, stop, step, targetCode) => {
    const rec = { id: id++, op: 'arange', start, stop, step, shape: [Math.max(0, Math.ceil((stop - start) / step))], targetCode }
    records.push(rec)
    return rec
  })

  mock.method(driver, 'linspace', (start, stop, num, targetCode) => {
    const rec = { id: id++, op: 'linspace', start, stop, num, shape: [num], targetCode }
    records.push(rec)
    return rec
  })

  mock.method(driver, 'eye', (n, m, k, targetCode) => {
    const rec = { id: id++, op: 'eye', n, m, k, shape: [n, m], targetCode }
    records.push(rec)
    return rec
  })

  return { records, freed }
}

describe('tensor creation & input validation unit tests (mocked driver)', () => {
  afterEach(() => {
    mock.restoreAll()
  })

  it('infers shapes and dtypes for 0D scalars, 1D, 2D, 3D, 4D, and empty nested JS arrays', () => {
    installCreationStubs()

    using s0 = array(42)
    assert.deepEqual(s0.shape, [])
    assert.equal(s0.dtype, DType.float32)

    using sBool = scalar(true)
    assert.deepEqual(sBool.shape, [])
    assert.equal(sBool.dtype, DType.bool)

    using sBig = scalar(9007199254740993n)
    assert.deepEqual(sBig.shape, [])
    assert.equal(sBig.dtype, DType.int64)

    using v1 = array([1, 2, 3])
    assert.deepEqual(v1.shape, [3])
    assert.equal(v1.dtype, DType.float32)

    using m2 = array([[1, 2], [3, 4]])
    assert.deepEqual(m2.shape, [2, 2])

    using t3 = array([[[true, false], [false, true]]])
    assert.deepEqual(t3.shape, [1, 2, 2])
    assert.equal(t3.dtype, DType.bool)

    using t4 = array([[[[10n, 20n]]]])
    assert.deepEqual(t4.shape, [1, 1, 1, 2])
    assert.equal(t4.dtype, DType.int64)

    using empty1d = array([])
    assert.deepEqual(empty1d.shape, [0])

    using empty2d = array([[], []])
    assert.deepEqual(empty2d.shape, [2, 0])
  })

  it('rejects ragged nested arrays and mismatched explicit shapes with MLX_ERR_SHAPE_MISMATCH', () => {
    installCreationStubs()

    for (const ragged of [
      [[1, 2], [3, 4, 5]],
      [[1], 2],
      [1, [2]],
      [[[1, 2]], [[3]]]
    ]) {
      assert.throws(
        () => array(ragged),
        err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
      )
    }

    assert.throws(
      () => array(new Float32Array(6), [2, 4]),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )

    assert.throws(
      () => array([1, 2, 3], [2, 2]),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )

    assert.throws(
      () => array(7, [2, 2]),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
  })

  it('rejects negative, fractional, or non-array dimensions with MLX_ERR_SHAPE_MISMATCH', () => {
    installCreationStubs()

    for (const badShape of [[2, -3], [-1], [1.5], [NaN], [Infinity], '2x2', 4]) {
      assert.throws(
        () => zeros(badShape),
        err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
      )
      assert.throws(
        () => ones(badShape),
        err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
      )
    }
  })

  it('rejects Float64Array and float64 dtype unless explicit { dtype: "float32" } downcast is specified', () => {
    const { records } = installCreationStubs()

    assert.throws(
      () => array(new Float64Array([1.5, 2.5])),
      err => err instanceof MLXError && err.code === ERR_CODES.FLOAT64_UNSUPPORTED
    )

    assert.throws(
      () => zeros([2, 2], { dtype: 'float64' }),
      err => err instanceof MLXError && err.code === ERR_CODES.FLOAT64_UNSUPPORTED
    )

    assert.throws(
      () => zeros([2, 2], { dtype: 'complex128' }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE
    )

    using downcast = array(new Float64Array([1.25, -2.5]), [2], { dtype: 'float32' })
    assert.deepEqual(downcast.shape, [2])
    assert.equal(downcast.dtype, 'float32')
    const last = records[records.length - 1]
    assert.equal(last.viewType, 'Float32Array')
    assert.deepEqual(last.values, [1.25, -2.5])
  })

  it('auto-disposes temporary scalar handle inside full() and validates arange/linspace/eye bounds', () => {
    const { records, freed } = installCreationStubs()

    using f = full([2, 3], 9, { dtype: 'int32' })
    assert.deepEqual(f.shape, [2, 3])
    const scalarRec = records.find(r => r.op === 'fromScalarInt')
    assert.ok(scalarRec, 'Expected temporary scalar handle to be created')
    assert.equal(freed.has(scalarRec), true, 'Expected temporary scalar handle to be immediately freed')

    assert.throws(
      () => arange(0, 10, 0),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => arange(NaN),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => linspace(0, 1, -1),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => eye(-2),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )

    using r = arange(5)
    assert.deepEqual(r.shape, [5])

    using l = linspace(0, 1, 11, { dtype: 'float16' })
    assert.equal(l.ref.targetCode, DTYPE_TO_CODE.float16)

    using idMat = eye(3, 4, 1, { dtype: 'int32' })
    assert.deepEqual(idMat.shape, [3, 4])
    assert.equal(idMat.dtype, 'int32')
  })
})
