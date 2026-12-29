import { describe, it, mock, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import os from 'node:os'
import path from 'node:path'
import util from 'node:util'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import driver from '../../driver.js'
import {
  DTYPE_TO_CODE,
  dtypeFromCode,
  inspectTypedArray,
  resolveDType,
  resolveDTypeCode
} from '../../lib/dtype.js'
import { wrapNativeError } from '../../lib/errors.js'
import { resolveFilePath } from '../../lib/io.js'
import {
  MLXError,
  ERR_CODES,
  MLXArray,
  astype,
  tidy,
  asyncTidy,
  keep,
  evalSync,
  evalAsync,
  array,
  scalar,
  zeros,
  ones,
  full,
  arange,
  linspace,
  eye,
  createAlignedBuffer,
  createAlignedFloat32Array,
  fromBufferZeroCopy,
  SafetensorsBundle,
  disposeAll,
  saveNpy,
  loadNpy,
  saveSafetensors,
  loadSafetensors,
  deviceInfo,
  memorySnapshot,
  clearCache,
  resetPeakMemory,
  setCacheLimit,
  setMemoryLimit,
  formatBytes,
  formatMemory
} from '../../index.js'

function installBaseDriverMocks () {
  const freed = new Set()
  let nextId = 1
  const makeHandle = (shape = [2], dtypeCode = DTYPE_TO_CODE.float32, data = null) => ({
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
  mock.method(driver, 'arange', (_start, _stop, _step, code) => makeHandle([3], code))
  mock.method(driver, 'linspace', (_start, _stop, num, code) => makeHandle([num], code))
  mock.method(driver, 'eye', (n, m, _k, code) => makeHandle([n, m], code))
  mock.method(driver, 'allocateAlignedBuffer', len => ({ buffer: new ArrayBuffer(len), isPageAligned: true }))
  mock.method(driver, 'fromBufferZeroCopy', (_view, shapeInt32, code) => ({
    handle: makeHandle(Array.from(shapeInt32), code),
    isZeroCopy: true
  }))

  return { freed, makeHandle }
}

describe('v0.6 fault injection & edge cases: core errors, resource, tidy, memory, dtype, array, eval, io & create', () => {
  afterEach(() => {
    mock.restoreAll()
  })

  it('covers wrapNativeError branches across MLXError, coded Error, plain Error, and primitive throws', () => {
    const existing = new MLXError(ERR_CODES.IO, 'already wrapped')
    assert.equal(wrapNativeError(existing), existing)

    const coded = Object.assign(new Error('native boom'), { code: 'MLX_ERR_SHAPE_MISMATCH' })
    const w1 = wrapNativeError(coded)
    assert.equal(w1.code, ERR_CODES.SHAPE_MISMATCH)
    assert.equal(w1.message, 'native boom')

    const nonMlxCoded = Object.assign(new Error('other code'), { code: 'ENOENT' })
    const w2 = wrapNativeError(nonMlxCoded, ERR_CODES.IO)
    assert.equal(w2.code, ERR_CODES.IO)

    const primitiveErr = wrapNativeError('raw string throw')
    assert.equal(primitiveErr.code, ERR_CODES.EVAL_FAILED)
    assert.equal(primitiveErr.message, 'raw string throw')

    const nullErr = wrapNativeError(null, ERR_CODES.INVALID_ARG)
    assert.equal(nullErr.code, ERR_CODES.INVALID_ARG)
    assert.equal(nullErr.message, 'null')
  })

  it('covers MLXResource.dispose fault wrapping and tidy/asyncTidy callback validation & escaping', async () => {
    const { makeHandle } = installBaseDriverMocks()

    assert.throws(() => tidy(123), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    await assert.rejects(() => asyncTidy('not-fn'), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)

    // Escaping via Map, Set, null-proto object, cyclic graph, kept tensor on throw, and SafetensorsBundle
    const keptInFailure = new MLXArray(makeHandle([1]))
    assert.throws(() => {
      tidy(() => {
        keep(keptInFailure)
        const doomed = new MLXArray(makeHandle([1]))
        assert.equal(doomed.available, true)
        throw new Error('boom inside tidy')
      })
    }, /boom inside tidy/)
    assert.equal(keptInFailure.available, true)
    keptInFailure.dispose()

    const escaped = tidy(() => {
      const a = new MLXArray(makeHandle([1]))
      const b = new MLXArray(makeHandle([1]))
      const c = new MLXArray(makeHandle([1]))
      const d = new MLXArray(makeHandle([1]))
      const nullObj = Object.create(null)
      nullObj.c = c
      const map = new Map([['a', a]])
      const set = new Set([b])
      const bundle = new SafetensorsBundle({ d }, {})
      const root = { map, set, nullObj, bundle, date: new Date(), prim: 42 }
      root.self = root
      return root
    })
    assert.equal(escaped.map.get('a').available, true)
    assert.equal([...escaped.set][0].available, true)
    assert.equal(escaped.nullObj.c.available, true)
    assert.equal(escaped.bundle.tensors.d.available, true)
    disposeAll([escaped.map, escaped.set, escaped.nullObj.c, escaped.bundle])

    // Nested tidy escaping into parent scope
    const outer = tidy(() => tidy(() => new MLXArray(makeHandle([1]))))
    assert.equal(outer.available, true)

    mock.method(driver, 'freeArray', () => {
      throw new Error('freeArray fault')
    })
    assert.throws(
      () => outer.dispose(),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE
    )
  })

  it('covers memory telemetry fallbacks, formatMemory defaults, and driver fault paths', () => {
    mock.method(driver, 'memorySnapshot', () => ({}))
    const emptySnap = memorySnapshot()
    assert.deepEqual(emptySnap, {
      active: 0,
      cache: 0,
      peak: 0,
      total: 0,
      memoryLimit: 0,
      cacheLimit: 0,
      usage: 0,
      usagePercent: 0
    })

    // Default parameter snapshot = memorySnapshot()
    const defaultFormatted = formatMemory()
    assert.match(defaultFormatted, /0 B \/ 0 B \(0\.0%\)/)
    assert.match(formatMemory({}), /0 B \/ 0 B \(0\.0%\)/)
    assert.match(formatMemory({ active: 512, cache: 512, memoryLimit: 2048 }), /1 KB \/ 2 KB \(50\.0%\)/)
    assert.equal(formatBytes(-5), '0 B')
    assert.equal(formatBytes(NaN), '0 B')

    mock.method(driver, 'deviceInfo', () => { throw new Error('no gpu') })
    mock.method(driver, 'memorySnapshot', () => { throw new Error('snap err') })
    mock.method(driver, 'clearCache', () => { throw new Error('clear err') })
    mock.method(driver, 'resetPeakMemory', () => { throw new Error('reset err') })
    mock.method(driver, 'setCacheLimit', () => { throw new Error('cache limit err') })
    mock.method(driver, 'setMemoryLimit', () => { throw new Error('mem limit err') })

    assert.throws(() => deviceInfo(), err => err.code === ERR_CODES.NO_METAL_DEVICE)
    assert.throws(() => memorySnapshot(), err => err.code === ERR_CODES.EVAL_FAILED)
    assert.throws(() => clearCache(), err => err.code === ERR_CODES.EVAL_FAILED)
    assert.throws(() => resetPeakMemory(), err => err.code === ERR_CODES.EVAL_FAILED)
    assert.throws(() => setCacheLimit(1024), err => err.code === ERR_CODES.EVAL_FAILED)
    assert.throws(() => setMemoryLimit(1024), err => err.code === ERR_CODES.EVAL_FAILED)
  })

  it('covers dtype helpers, TypedArray inspection (Uint8ClampedArray, Float16Array, BigUint64Array), and MLXArray getters/faults', () => {
    const { makeHandle } = installBaseDriverMocks()

    assert.equal(resolveDType(), 'float32')
    assert.equal(resolveDTypeCode(), DTYPE_TO_CODE.float32)
    assert.throws(() => dtypeFromCode(999), err => err.code === ERR_CODES.INVALID_DTYPE)

    const clamped = inspectTypedArray(new Uint8ClampedArray([1, 250]))
    assert.equal(clamped.dtype, 'uint8')
    assert.ok(clamped.view instanceof Uint8Array)

    const f16 = inspectTypedArray(new Float16Array([1.5, -0.5]))
    assert.equal(f16.dtype, 'float16')
    assert.ok(f16.view instanceof Uint16Array)

    assert.throws(
      () => inspectTypedArray(new BigUint64Array([1n])),
      err => err.code === ERR_CODES.INVALID_DTYPE
    )
    assert.throws(
      () => inspectTypedArray('not-a-view'),
      err => err.code === ERR_CODES.INVALID_ARG
    )

    // MLXArray custom inspect, toString, astype helper, readback dtypes (float32, float16, bfloat16), and getter fault wrapping
    mock.method(driver, 'toTypedArray', h => h.data ?? Float32Array.of(1.5))
    const t = new MLXArray(makeHandle([2], DTYPE_TO_CODE.float32, Float32Array.of(1, 2)))
    assert.deepEqual(Array.from(t.toFloat32Array()), [1, 2])

    const bf16Scalar = new MLXArray(makeHandle([], DTYPE_TO_CODE.bfloat16, Float32Array.of(2.5)))
    assert.equal(bf16Scalar.item(), 2.5)
    assert.equal(bf16Scalar.toArray(), 2.5)
    bf16Scalar.dispose()

    const f16Vec = new MLXArray(makeHandle([2], DTYPE_TO_CODE.float16, Float32Array.of(1, 3)))
    assert.deepEqual(f16Vec.toArray(), [1, 3])
    f16Vec.dispose()

    assert.equal(t.isZeroCopy, false)
    assert.match(util.inspect(t), /MLXArray\(shape=\[2\], dtype=float32\)/)
    const casted = astype(t, 'int32')
    assert.equal(casted.dtype, 'int32')
    casted.dispose()
    assert.equal(util.inspect(casted), 'MLXArray(<disposed>)')
    assert.throws(() => astype('not-array', 'float32'), err => err.code === ERR_CODES.INVALID_RESOURCE)

    // Fault injection on every MLXArray getter and method
    mock.method(driver, 'arrayShape', () => { throw new Error('shape fail') })
    mock.method(driver, 'arrayDtype', () => { throw new Error('dtype fail') })
    mock.method(driver, 'arraySize', () => { throw new Error('size fail') })
    mock.method(driver, 'arrayItemsize', () => { throw new Error('itemsize fail') })
    mock.method(driver, 'arrayNbytes', () => { throw new Error('nbytes fail') })
    mock.method(driver, 'astype', () => { throw new Error('astype fail') })
    mock.method(driver, 'toTypedArray', () => { throw new Error('readback fail') })

    assert.throws(() => t.shape, err => err.code === ERR_CODES.EVAL_FAILED)
    assert.throws(() => t.dtype, err => err.code === ERR_CODES.EVAL_FAILED)
    assert.throws(() => t.size, err => err.code === ERR_CODES.EVAL_FAILED)
    assert.throws(() => t.itemsize, err => err.code === ERR_CODES.EVAL_FAILED)
    assert.throws(() => t.nbytes, err => err.code === ERR_CODES.EVAL_FAILED)
    assert.throws(() => t.astype('int32'), err => err.code === ERR_CODES.EVAL_FAILED)
    assert.throws(() => t.toTypedArray(), err => err.code === ERR_CODES.EVAL_FAILED)
    t.dispose()
  })

  it('covers evalSync & evalAsync option prototypes, AbortSignal reason variants, worker errors, and sync throws', async () => {
    const { makeHandle } = installBaseDriverMocks()
    const t = new MLXArray(makeHandle([2]))

    // evalSync driver fault
    mock.method(driver, 'evalSync', () => { throw new Error('evalSync boom') })
    assert.throws(() => evalSync(t), err => err.code === ERR_CODES.EVAL_FAILED)

    // Custom class instance as last arg is NOT an options object -> rejected as non-MLXArray
    class CustomArg {}
    await assert.rejects(
      () => evalAsync(t, new CustomArg()),
      err => err.code === ERR_CODES.INVALID_RESOURCE
    )

    // Null-prototype options object with pre-aborted Error reason, string reason, and empty reason
    const errReasonCtrl = new AbortController()
    const customAbortErr = new Error('custom abort error')
    errReasonCtrl.abort(customAbortErr)
    const nullProtoOpts = Object.assign(Object.create(null), { signal: errReasonCtrl.signal })
    await assert.rejects(() => evalAsync(t, nullProtoOpts), err => err === customAbortErr)

    const strReasonCtrl = new AbortController()
    strReasonCtrl.abort('cancelled by string')
    await assert.rejects(
      () => evalAsync(t, { signal: strReasonCtrl.signal }),
      err => err.name === 'AbortError' && err.message === 'cancelled by string'
    )

    const fakeEmptySignal = { aborted: true, reason: '' }
    await assert.rejects(
      () => evalAsync(t, { signal: fakeEmptySignal }),
      err => err.name === 'AbortError' && err.message === 'The operation was aborted'
    )

    // In-flight abort followed by late native callback (hits `if (settled) return` inside callback)
    let savedCb = null
    mock.method(driver, 'evalAsync', (_refs, cb) => { savedCb = cb })
    const inflightCtrl = new AbortController()
    const pending = evalAsync(t, { signal: inflightCtrl.signal })
    inflightCtrl.abort(new Error('aborted mid-flight'))
    await assert.rejects(() => pending, /aborted mid-flight/)
    savedCb(null)

    // Worker callback delivering an error
    mock.method(driver, 'evalAsync', (_refs, cb) => cb(new Error('gpu async failure')))
    await assert.rejects(() => evalAsync(t), err => err.code === ERR_CODES.EVAL_FAILED)

    // Synchronous throw from driver.evalAsync with active signal cleans up listener
    const syncThrowCtrl = new AbortController()
    mock.method(driver, 'evalAsync', () => { throw new Error('sync queue fail') })
    await assert.rejects(
      () => evalAsync(t, { signal: syncThrowCtrl.signal }),
      err => err.code === ERR_CODES.EVAL_FAILED
    )
    t.dispose()
  })

  it('covers io.js path expansion (~), disposeAll container types, and sync/async driver errors', async () => {
    const { makeHandle } = installBaseDriverMocks()

    assert.equal(resolveFilePath('~', 'loadNpy'), os.homedir())
    assert.equal(resolveFilePath('~/weights.npy', 'loadNpy'), path.resolve(os.homedir(), 'weights.npy'))
    assert.equal(resolveFilePath('~\\weights.npy', 'loadNpy'), path.resolve(os.homedir(), 'weights.npy'))
    assert.throws(() => resolveFilePath('   ', 'loadNpy'), err => err.code === ERR_CODES.INVALID_ARG)

    assert.equal(disposeAll(null), 0)
    assert.equal(disposeAll(42), 0)

    const a = new MLXArray(makeHandle([1]))
    assert.equal(disposeAll(a), 1)
    assert.equal(disposeAll(a), 0)

    const b1 = new MLXArray(makeHandle([1]))
    const bundle = new SafetensorsBundle({ b1 }, { fmt: 'pt' })
    assert.equal(bundle.available, true)
    assert.equal(disposeAll(bundle), 1)
    assert.equal(bundle.available, false)

    const b2 = new MLXArray(makeHandle([1]))
    const bundle2 = new SafetensorsBundle({ b2 }, {})
    bundle2[Symbol.dispose]()
    assert.equal(b2.available, false)

    const mTensor = new MLXArray(makeHandle([1]))
    const sTensor = new MLXArray(makeHandle([1]))
    const oTensor = new MLXArray(makeHandle([1]))
    assert.equal(
      disposeAll([new Map([['m', mTensor]]), new Set([sTensor]), { nested: oTensor }]),
      3
    )

    const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'mlx-cov-io-'))
    try {
      const live = new MLXArray(makeHandle([2]))
      await assert.rejects(() => saveNpy(path.join(tmpDir, 'x.npy'), 'bad'), err => err.code === ERR_CODES.INVALID_RESOURCE)

      // saveNpy callback error (also exercises tmp unlink catch)
      mock.method(driver, 'saveNpy', (_p, _r, cb) => cb(new Error('disk full')))
      await assert.rejects(() => saveNpy(path.join(tmpDir, 'x.npy'), live), err => err.code === ERR_CODES.IO)

      // saveNpy success via mock creating tmp file
      mock.method(driver, 'saveNpy', async (tmpPath, _r, cb) => {
        await writeFile(tmpPath, 'ok')
        cb(null)
      })
      await saveNpy(path.join(tmpDir, 'ok.npy'), live)

      // loadNpy callback error, sync throw, and success
      mock.method(driver, 'loadNpy', (_p, cb) => cb(new Error('corrupt npy')))
      await assert.rejects(() => loadNpy(path.join(tmpDir, 'ok.npy')), err => err.code === ERR_CODES.IO)

      mock.method(driver, 'loadNpy', () => { throw new Error('sync loadNpy err') })
      await assert.rejects(() => loadNpy(path.join(tmpDir, 'ok.npy')), err => err.code === ERR_CODES.IO)

      mock.method(driver, 'loadNpy', (_p, cb) => cb(null, makeHandle([2])))
      const loadedNpy = await loadNpy(path.join(tmpDir, 'ok.npy'))
      loadedNpy.dispose()

      // saveSafetensors validation & error paths
      await assert.rejects(() => saveSafetensors(path.join(tmpDir, 'a.safetensors'), null), err => err.code === ERR_CODES.INVALID_ARG)
      await assert.rejects(() => saveSafetensors(path.join(tmpDir, 'a.safetensors'), {}), err => err.code === ERR_CODES.INVALID_ARG)
      await assert.rejects(() => saveSafetensors(path.join(tmpDir, 'a.safetensors'), { '': live }), err => err.code === ERR_CODES.INVALID_ARG)
      await assert.rejects(() => saveSafetensors(path.join(tmpDir, 'a.safetensors'), { w: 'bad' }), err => err.code === ERR_CODES.INVALID_RESOURCE)
      await assert.rejects(() => saveSafetensors(path.join(tmpDir, 'a.safetensors'), { w: live }, null), err => err.code === ERR_CODES.INVALID_ARG)
      await assert.rejects(() => saveSafetensors(path.join(tmpDir, 'a.safetensors'), { w: live }, { k: 123 }), err => err.code === ERR_CODES.INVALID_ARG)

      mock.method(driver, 'saveSafetensors', (_p, _tk, _th, _mk, _mv, cb) => cb(new Error('st write fail')))
      await assert.rejects(() => saveSafetensors(path.join(tmpDir, 'a.safetensors'), { w: live }, { author: 'mlx' }), err => err.code === ERR_CODES.IO)

      mock.method(driver, 'saveSafetensors', async (tmpPath, _tk, _th, _mk, _mv, cb) => {
        await writeFile(tmpPath, 'st')
        cb(null)
      })
      await saveSafetensors(path.join(tmpDir, 'ok.safetensors'), { w: live }, { author: 'mlx' })

      // loadSafetensors callback error, sync throw, and success
      mock.method(driver, 'loadSafetensors', (_p, cb) => cb(new Error('bad st')))
      await assert.rejects(() => loadSafetensors(path.join(tmpDir, 'ok.safetensors')), err => err.code === ERR_CODES.IO)

      mock.method(driver, 'loadSafetensors', () => { throw new Error('sync st err') })
      await assert.rejects(() => loadSafetensors(path.join(tmpDir, 'ok.safetensors')), err => err.code === ERR_CODES.IO)

      mock.method(driver, 'loadSafetensors', (_p, cb) =>
        cb(null, { tensors: { w: makeHandle([2]) }, metadata: { author: 'mlx' } })
      )
      const loadedSt = await loadSafetensors(path.join(tmpDir, 'ok.safetensors'))
      loadedSt.dispose()
      live.dispose()
    } finally {
      await rm(tmpDir, { recursive: true, force: true })
    }
  })

  it('covers create.js coercions, TypedArray reinterpretations, zero-copy validation, and driver fault cleanup', () => {
    const { freed } = installBaseDriverMocks()

    // extractDTypeOption branches: string, {} without dtype, invalid numeric option
    zeros([2], 'int32').dispose()
    zeros([2], {}).dispose()
    assert.throws(() => zeros([2], 123), err => err.code === ERR_CODES.INVALID_ARG)

    // Nested array validation & staging dtypes (uint16, int8, int16, int64 from bool/number, float32 from bigint/bool)
    assert.throws(() => array([[1, 2], [3]]), err => err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => array([[1], [[2]]]), err => err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => array(['bad']), err => err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => array([1n, 2]), err => err.code === ERR_CODES.INVALID_DTYPE)
    assert.throws(() => array([1.5], { dtype: 'int64' }), err => err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => array([1, 2], [3]), err => err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => array({ not: 'valid' }), err => err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => array([1, 2], 123), err => err.code === ERR_CODES.SHAPE_MISMATCH)

    array([1, 2], 'uint16').dispose()
    array([1, -2], { dtype: 'int8' }).dispose()
    array([1, -2], { dtype: 'int16' }).dispose()
    array([true, false], { dtype: 'int64' }).dispose()
    array([1, 2], { dtype: 'int64' }).dispose()
    array([true, false], { dtype: 'float32' }).dispose()
    array([1n, 2n], { dtype: 'float32' }).dispose()

    // Scalar creation branches: boolean, bigint, int32, uint32, int64 (valid & invalid), float32, invalid object
    scalar(true).dispose()
    scalar(true, 'int32').dispose()
    scalar(7n).dispose()
    scalar(7n, 'float32').dispose()
    scalar(42, 'int32').dispose()
    scalar(42, 'uint32').dispose()
    scalar(-1, 'uint32').dispose() // falls through to fromScalarFloat
    scalar(42, 'int64').dispose()
    assert.throws(() => scalar(1.5, 'int64'), err => err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => scalar('bad'), err => err.code === ERR_CODES.INVALID_ARG)

    // array(primitiveScalar, explicitShape, options) & array(primitiveScalar, optionsWithoutShape)
    array(5, { dtype: 'int32' }).dispose()
    array(5, [1, 1]).dispose()
    array(true, [1]).dispose()
    array(9n, [1]).dispose()
    array(5, [1], 'int32').dispose()
    assert.throws(() => array(5, [2]), err => err.code === ERR_CODES.SHAPE_MISMATCH)

    // TypedArray branches: DataView, Float64Array -> float32 & int64 & shape mismatch, Uint16Array float16/bfloat16, Uint8Array bool
    assert.throws(() => array(new DataView(new ArrayBuffer(8))), err => err.code === ERR_CODES.INVALID_ARG)
    array(new Float64Array([1.9, -2.1]), { dtype: 'int64' }).dispose()
    assert.throws(() => array(new Float64Array([1, 2]), [3], { dtype: 'float32' }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => array(new Float32Array([1, 2]), [3]), err => err.code === ERR_CODES.SHAPE_MISMATCH)
    array(new Uint16Array([0x3c00, 0x4000]), { dtype: 'float16' }).dispose()
    array(new Uint16Array([0x3f80, 0x4000]), { dtype: 'bfloat16' }).dispose()
    array(new Uint8Array([0, 1]), { dtype: 'bool' }).dispose()

    // full() with MLXArray fillValue, boolean, bigint, and number
    const fillTensor = scalar(3, 'float32')
    full([2, 2], fillTensor).dispose()
    full([2], true).dispose()
    full([2], 5n).dispose()
    full([2], 2.5).dispose()

    // arange / linspace / eye overload & validation branches
    arange(4).dispose()
    arange(4, 'int32').dispose()
    arange(0, 4, { dtype: 'int32' }).dispose()
    arange(0, 4, 2, 'float32').dispose()
    assert.throws(() => arange(NaN), err => err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => arange(0, true), err => err.code === ERR_CODES.INVALID_ARG)

    linspace(0, 1, 'float16').dispose()
    linspace(0, 1, { dtype: 'float32' }).dispose()
    assert.throws(() => linspace(NaN, 1), err => err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => linspace(0, 1, -1), err => err.code === ERR_CODES.INVALID_ARG)

    eye(2, 'float16').dispose()
    eye(2, { dtype: 'int32' }).dispose()
    eye(2, 3, 'float32').dispose()
    eye(2, 3, { dtype: 'float32' }).dispose()
    eye(2, 3, 1, 'float32').dispose()
    assert.throws(() => eye(-1), err => err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => eye(2, -1), err => err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => eye(2, 3, 1.5), err => err.code === ERR_CODES.INVALID_ARG)

    // createAlignedFloat32Array & fromBufferZeroCopy branches
    const alignedView = createAlignedFloat32Array(4)
    assert.equal(alignedView.isPageAligned, true)
    assert.throws(() => createAlignedFloat32Array(-1), err => err.code === ERR_CODES.INVALID_ARG)

    assert.throws(() => fromBufferZeroCopy('bad'), err => err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => fromBufferZeroCopy(new DataView(new ArrayBuffer(4))), err => err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => fromBufferZeroCopy(new Float32Array(4), 123), err => err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => fromBufferZeroCopy(new Float64Array(2)), err => err.code === ERR_CODES.FLOAT64_UNSUPPORTED)
    assert.throws(() => fromBufferZeroCopy(new Float32Array(4), [3]), err => err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => fromBufferZeroCopy(new Float32Array(4), { dtype: 'int32' }), err => err.code === ERR_CODES.INVALID_DTYPE)
    fromBufferZeroCopy(new Float32Array(4), [2, 2]).dispose()
    fromBufferZeroCopy(new Uint16Array(2), { dtype: 'float16' }).dispose()
    fromBufferZeroCopy(new Uint16Array(2), 'bfloat16').dispose()
    fromBufferZeroCopy(new Uint8Array(2), { dtype: 'bool' }).dispose()

    // Driver fault injection across every create.js entry point (verifying tempRef freed in full()!)
    mock.method(driver, 'full', () => { throw new Error('full fail') })
    assert.throws(() => full([2], fillTensor), err => err.code === ERR_CODES.EVAL_FAILED)
    const freedBefore = freed.size
    assert.throws(() => full([2], 99), err => err.code === ERR_CODES.EVAL_FAILED)
    assert.equal(freed.size, freedBefore + 1, 'temporary scalar handle must be freed when driver.full throws')
    fillTensor.dispose()

    mock.method(driver, 'fromScalarFloat', () => { throw new Error('scalar fail') })
    assert.throws(() => scalar(1.0), err => err.code === ERR_CODES.EVAL_FAILED)

    mock.method(driver, 'fromTypedArray', () => { throw new Error('fromTypedArray fail') })
    assert.throws(() => array(1.0, [1]), err => err.code === ERR_CODES.EVAL_FAILED)
    assert.throws(() => array(new Float64Array([1]), { dtype: 'float32' }), err => err.code === ERR_CODES.EVAL_FAILED)
    assert.throws(() => array(new Float32Array([1])), err => err.code === ERR_CODES.EVAL_FAILED)
    assert.throws(() => array([1, 2]), err => err.code === ERR_CODES.EVAL_FAILED)

    mock.method(driver, 'zeros', () => { throw new Error('zeros fail') })
    assert.throws(() => zeros([2]), err => err.code === ERR_CODES.EVAL_FAILED)

    mock.method(driver, 'ones', () => { throw new Error('ones fail') })
    assert.throws(() => ones([2]), err => err.code === ERR_CODES.EVAL_FAILED)

    mock.method(driver, 'arange', () => { throw new Error('arange fail') })
    assert.throws(() => arange(4), err => err.code === ERR_CODES.EVAL_FAILED)

    mock.method(driver, 'linspace', () => { throw new Error('linspace fail') })
    assert.throws(() => linspace(0, 1, 5), err => err.code === ERR_CODES.EVAL_FAILED)

    mock.method(driver, 'eye', () => { throw new Error('eye fail') })
    assert.throws(() => eye(2), err => err.code === ERR_CODES.EVAL_FAILED)

    mock.method(driver, 'allocateAlignedBuffer', () => { throw new Error('alloc fail') })
    assert.throws(() => createAlignedBuffer(64), err => err.code === ERR_CODES.EVAL_FAILED)

    mock.method(driver, 'fromBufferZeroCopy', () => { throw new Error('zc fail') })
    assert.throws(() => fromBufferZeroCopy(new Float32Array(2)), err => err.code === ERR_CODES.EVAL_FAILED)
  })
})
