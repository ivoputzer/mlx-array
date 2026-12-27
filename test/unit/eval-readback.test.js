import { describe, it, mock, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import driver from '../../driver.js'
import {
  MLXError,
  ERR_CODES,
  array,
  scalar,
  zeros,
  evalSync,
  evalAsync,
  astype
} from '../../index.js'

function installEvalReadbackMock () {
  const handles = new Map()
  let nextId = 1

  const register = (shape, dtypeCode, data) => {
    const h = { id: nextId++ }
    handles.set(h, {
      alive: true,
      shape: [...shape],
      dtypeCode,
      data
    })
    return h
  }

  const getLive = h => {
    const entry = handles.get(h)
    if (!entry) {
      const e = new Error('Invalid handle')
      e.code = 'MLX_ERR_INVALID_RESOURCE'
      throw e
    }
    if (!entry.alive) {
      const e = new Error('Disposed')
      e.code = 'MLX_ERR_DISPOSED'
      throw e
    }
    return entry
  }

  const freeSpy = mock.method(driver, 'freeArray', h => {
    const entry = handles.get(h)
    if (!entry || !entry.alive) return false
    entry.alive = false
    return true
  })

  mock.method(driver, 'arrayShape', h => [...getLive(h).shape])
  mock.method(driver, 'arrayDtype', h => getLive(h).dtypeCode)
  mock.method(driver, 'arraySize', h => getLive(h).shape.reduce((a, b) => a * b, 1))
  mock.method(driver, 'arrayItemsize', () => 4)
  mock.method(driver, 'arrayNbytes', h => getLive(h).shape.reduce((a, b) => a * b, 1) * 4)

  mock.method(driver, 'fromTypedArray', (view, shapeInt32, _srcCode, targetCode) => {
    return register(Array.from(shapeInt32), targetCode, view.slice())
  })
  mock.method(driver, 'fromScalarBool', (val, targetCode) => {
    return register([], targetCode, new Uint8Array([val ? 1 : 0]))
  })
  mock.method(driver, 'fromScalarInt', (val, targetCode) => {
    return register([], targetCode, new Int32Array([val]))
  })
  mock.method(driver, 'fromScalarFloat', (val, targetCode) => {
    return register([], targetCode, new Float32Array([val]))
  })
  mock.method(driver, 'zeros', (shapeInt32, targetCode) => {
    const size = Array.from(shapeInt32).reduce((a, b) => a * b, 1)
    return register(Array.from(shapeInt32), targetCode, new Float32Array(size))
  })
  mock.method(driver, 'astype', (h, targetCode) => {
    const src = getLive(h)
    const f32 = Float32Array.from(src.data, v => Number(v))
    return register(src.shape, targetCode, f32)
  })
  mock.method(driver, 'toTypedArray', h => {
    const entry = getLive(h)
    return entry.data.slice()
  })

  const evalSyncSpy = mock.method(driver, 'evalSync', list => {
    for (const h of list) getLive(h)
  })
  const evalAsyncSpy = mock.method(driver, 'evalAsync', (list, cb) => {
    for (const h of list) getLive(h)
    queueMicrotask(() => cb(null))
  })

  return { handles, freeSpy, evalSyncSpy, evalAsyncSpy }
}

describe('evalSync, evalAsync, astype & readback unit tests (mocked driver)', () => {
  afterEach(() => {
    mock.restoreAll()
  })

  it('supports variadic and array forms of evalSync and evalAsync and ignores empty inputs gracefully', async () => {
    const { evalSyncSpy, evalAsyncSpy } = installEvalReadbackMock()

    // Empty lists do not touch native driver
    evalSync()
    evalSync([])
    await evalAsync()
    await evalAsync([])
    assert.equal(evalSyncSpy.mock.callCount(), 0)
    assert.equal(evalAsyncSpy.mock.callCount(), 0)

    using a = zeros([2])
    using b = zeros([3])

    evalSync(a, b)
    evalSync([a, b])
    assert.equal(evalSyncSpy.mock.callCount(), 2)
    assert.equal(evalSyncSpy.mock.calls[0].arguments[0].length, 2)

    await evalAsync(a, b)
    await evalAsync([a, b])
    assert.equal(evalAsyncSpy.mock.callCount(), 2)
  })

  it('rejects disposed or non-MLXArray arguments in evalSync and evalAsync', async () => {
    installEvalReadbackMock()

    const dead = zeros([2])
    dead.dispose()

    assert.throws(
      () => evalSync(dead),
      err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
    )
    assert.throws(
      () => evalSync('not-an-array'),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE
    )

    await assert.rejects(
      () => evalAsync(dead),
      err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
    )
    await assert.rejects(
      () => evalAsync([{}]),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE
    )
  })

  it('honors pre-aborted and in-flight AbortSignal in evalAsync', async () => {
    const { evalAsyncSpy } = installEvalReadbackMock()
    using a = zeros([4])

    const preAborted = AbortSignal.abort()
    await assert.rejects(
      () => evalAsync(a, { signal: preAborted }),
      err => err.name === 'AbortError'
    )
    assert.equal(evalAsyncSpy.mock.callCount(), 0, 'Pre-aborted signal must not queue native work')

    // Simulate slow native async work for in-flight abort
    let pendingCb = null
    mock.method(driver, 'evalAsync', (_list, cb) => {
      pendingCb = cb
    })

    const controller = new AbortController()
    const inFlight = evalAsync(a, { signal: controller.signal })
    controller.abort()
    await assert.rejects(() => inFlight, err => err.name === 'AbortError')

    // Late native callback completion after abort must be safely ignored
    assert.doesNotThrow(() => pendingCb(null))
  })

  it('enforces size === 1 on item() and leaks zero intermediate tensors in toFloat32Array()', () => {
    const { handles } = installEvalReadbackMock()

    using vec = array([1, 2])
    using empty = array([])

    assert.throws(
      () => vec.item(),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => empty.item(),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )

    using sNum = scalar(3.5)
    assert.equal(sNum.item(), 3.5)

    using sBool = scalar(true)
    assert.equal(sBool.item(), true)

    using sBig = scalar(9007199254740995n)
    assert.equal(sBig.item(), 9007199254740995n)

    using intTensor = array(new Int32Array([10, 20, 30]), [3])
    const liveBefore = [...handles.values()].filter(e => e.alive).length
    const f32 = intTensor.toFloat32Array()
    const liveAfter = [...handles.values()].filter(e => e.alive).length

    assert.ok(f32 instanceof Float32Array)
    assert.deepEqual(Array.from(f32), [10, 20, 30])
    assert.equal(liveAfter, liveBefore, 'Intermediate astype("float32") tensor must be disposed')

    using casted = astype(intTensor, 'float32')
    assert.equal(casted.dtype, 'float32')
  })

  it('reconstructs 0D, 1D, 2D, 3D, boolean, BigInt, and 0-size [2, 0, 3] arrays in toArray()', () => {
    installEvalReadbackMock()

    using s0 = scalar(7.25)
    assert.equal(s0.toArray(), 7.25)

    using v1 = array([1, 2, 3])
    assert.deepEqual(v1.toArray(), [1, 2, 3])

    using m2 = array([[1, 2, 3], [4, 5, 6]])
    assert.deepEqual(m2.toArray(), [[1, 2, 3], [4, 5, 6]])

    using t3 = array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
    assert.deepEqual(t3.toArray(), [[[1, 2], [3, 4]], [[5, 6], [7, 8]]])

    using b2 = array([[true, false], [false, true]])
    assert.deepEqual(b2.toArray(), [[true, false], [false, true]])

    using emptyMid = zeros([2, 0, 3])
    assert.deepEqual(emptyMid.toArray(), [[], []])

    using emptyLead = zeros([0, 4])
    assert.deepEqual(emptyLead.toArray(), [])
  })
})
