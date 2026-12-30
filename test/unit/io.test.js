import { describe, it, mock, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import { writeFile } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import driver from '../../driver.js'
import { resolveFilePath } from '../../lib/_internal.js'
import {
  MLXError,
  ERR_CODES,
  zeros,
  SafetensorsBundle,
  disposeAll,
  loadNpy,
  saveNpy,
  loadSafetensors,
  saveSafetensors
} from '../../index.js'

function installIOMock () {
  const handles = new Map()
  const calls = []
  let nextId = 1

  const make = (shape, dtypeCode = 10) => {
    const h = { id: nextId++ }
    handles.set(h, { alive: true, shape: [...shape], dtypeCode })
    return h
  }

  mock.method(driver, 'freeArray', h => {
    const e = handles.get(h)
    if (!e || !e.alive) return false
    e.alive = false
    return true
  })
  mock.method(driver, 'arrayShape', h => [...handles.get(h).shape])
  mock.method(driver, 'arrayDtype', h => handles.get(h).dtypeCode)
  mock.method(driver, 'arraySize', h => handles.get(h).shape.reduce((a, b) => a * b, 1))
  mock.method(driver, 'arrayItemsize', () => 4)
  mock.method(driver, 'arrayNbytes', h => handles.get(h).shape.reduce((a, b) => a * b, 1) * 4)
  mock.method(driver, 'zeros', (s, c) => make(Array.from(s), c))

  const saveNpySpy = mock.method(driver, 'saveNpy', (filePath, _h, cb) => {
    calls.push({ op: 'saveNpy', filePath })
    writeFile(filePath, 'stub').then(() => cb(null), cb)
  })

  const loadNpySpy = mock.method(driver, 'loadNpy', (filePath, cb) => {
    calls.push({ op: 'loadNpy', filePath })
    queueMicrotask(() => cb(null, make([2, 2])))
  })

  const saveStSpy = mock.method(driver, 'saveSafetensors', (filePath, tKeys, _handles, mKeys, mVals, cb) => {
    calls.push({ op: 'saveSafetensors', filePath, tKeys, mKeys, mVals })
    writeFile(filePath, 'stub').then(() => cb(null), cb)
  })

  const loadStSpy = mock.method(driver, 'loadSafetensors', (filePath, cb) => {
    calls.push({ op: 'loadSafetensors', filePath })
    queueMicrotask(() =>
      cb(null, {
        tensors: { k: make([4, 8]), v: make([4, 8]) },
        metadata: { model: 'Qwen3.5' }
      })
    )
  })

  return { handles, calls, saveNpySpy, loadNpySpy, saveStSpy, loadStSpy }
}

describe('disk I/O validation, tilde expansion & disposable bundle unit tests (mocked driver)', () => {
  afterEach(() => {
    mock.restoreAll()
  })

  it('expands ~/ paths against os.homedir() and rejects empty or non-string paths', () => {
    assert.equal(resolveFilePath('~', 'loadNpy'), os.homedir())
    assert.equal(
      resolveFilePath('~/models/cache.safetensors', 'loadSafetensors'),
      path.join(os.homedir(), 'models/cache.safetensors')
    )

    for (const badPath of ['', '   ', null, undefined, 123, {}]) {
      assert.throws(
        () => resolveFilePath(badPath, 'loadNpy'),
        err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
      )
    }
  })

  it('rejects empty tensor maps, non-string metadata, non-MLXArray entries, and disposed tensors before touching disk', async () => {
    const { saveNpySpy, saveStSpy } = installIOMock()

    using live = zeros([2, 2])
    const disposed = zeros([2, 2])
    disposed.dispose()

    // Empty tensor map
    await assert.rejects(
      () => saveSafetensors('/tmp/out.safetensors', {}),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )

    // Non-object tensor map
    await assert.rejects(
      () => saveSafetensors('/tmp/out.safetensors', [live]),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )

    // Non-MLXArray entry
    await assert.rejects(
      () => saveSafetensors('/tmp/out.safetensors', { weight: [1, 2, 3] }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE
    )

    // Disposed tensor in saveSafetensors and saveNpy
    await assert.rejects(
      () => saveSafetensors('/tmp/out.safetensors', { live, disposed }),
      err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
    )
    await assert.rejects(
      () => saveNpy('/tmp/out.npy', disposed),
      err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
    )

    // Non-string metadata value
    await assert.rejects(
      () => saveSafetensors('/tmp/out.safetensors', { live }, { tokens: 128 }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )

    assert.equal(saveNpySpy.mock.callCount(), 0)
    assert.equal(saveStSpy.mock.callCount(), 0)
  })

  it('expands ~/ in loadNpy / loadSafetensors and disposes all loaded tensors on using scope exit', async () => {
    const { calls } = installIOMock()

    using npy = await loadNpy('~/test-vec.npy')
    assert.equal(calls[0].filePath, path.join(os.homedir(), 'test-vec.npy'))
    assert.deepEqual(npy.shape, [2, 2])

    let kTensor, vTensor
    {
      using bundle = await loadSafetensors('~/kv.safetensors')
      assert.ok(bundle instanceof SafetensorsBundle)
      assert.equal(bundle.available, true)
      assert.equal(bundle.metadata.model, 'Qwen3.5')
      kTensor = bundle.tensors.k
      vTensor = bundle.tensors.v
      assert.equal(kTensor.available, true)
      assert.equal(vTensor.available, true)
    }

    assert.equal(kTensor.available, false)
    assert.equal(vTensor.available, false)

    // disposeAll utility also handles arbitrary nested containers
    const t1 = zeros([2])
    const t2 = zeros([2])
    assert.equal(disposeAll({ a: t1, list: [t2] }), 2)
    assert.equal(t1.available, false)
    assert.equal(t2.available, false)
  })
})
