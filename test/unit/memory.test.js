import { describe, it, mock, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import driver from '../../driver.js'
import {
  MLXError,
  ERR_CODES,
  isMetalAvailable,
  deviceInfo,
  memorySnapshot,
  clearCache,
  resetPeakMemory,
  setCacheLimit,
  setMemoryLimit,
  formatBytes,
  formatMemory
} from '../../index.js'

describe('memory & headless safety unit tests (mocked driver)', () => {
  afterEach(() => {
    mock.restoreAll()
  })

  it('computes total, usage, and usagePercent safely when memoryLimit > 0', () => {
    mock.method(driver, 'memorySnapshot', () => ({
      active: 256,
      cache: 768,
      peak: 2048,
      memoryLimit: 4096,
      cacheLimit: 1024
    }))

    const snap = memorySnapshot()
    assert.deepEqual(snap, {
      active: 256,
      cache: 768,
      peak: 2048,
      total: 1024,
      memoryLimit: 4096,
      cacheLimit: 1024,
      usage: 0.25,
      usagePercent: 25
    })
  })

  it('returns 0 (never NaN or Infinity) for usage and usagePercent when memoryLimit === 0', () => {
    mock.method(driver, 'memorySnapshot', () => ({
      active: 512,
      cache: 512,
      peak: 1024,
      memoryLimit: 0,
      cacheLimit: 0
    }))

    const snap = memorySnapshot()
    assert.equal(snap.total, 1024)
    assert.equal(snap.usage, 0)
    assert.equal(snap.usagePercent, 0)
    assert.equal(Number.isNaN(snap.usagePercent), false)
  })

  it('rejects negative, NaN, float, Infinity, and non-numeric byte limits synchronously with MLX_ERR_INVALID_ARG', () => {
    const spyCache = mock.method(driver, 'setCacheLimit', () => 0)
    const spyMem = mock.method(driver, 'setMemoryLimit', () => 0)

    const badValues = [-100, -1, NaN, Infinity, -Infinity, 12.5, 'abc', null, undefined, {}]

    for (const bad of badValues) {
      assert.throws(
        () => setCacheLimit(bad),
        err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
      )
      assert.throws(
        () => setMemoryLimit(bad),
        err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
      )
    }

    assert.equal(spyCache.mock.callCount(), 0)
    assert.equal(spyMem.mock.callCount(), 0)
  })

  it('forwards valid non-negative integer limits to driver', () => {
    const spyCache = mock.method(driver, 'setCacheLimit', () => 1048576)
    const spyMem = mock.method(driver, 'setMemoryLimit', () => 2097152)

    assert.equal(setCacheLimit(0), 1048576)
    assert.equal(setCacheLimit(64 * 1024 * 1024), 1048576)
    assert.equal(setMemoryLimit(128 * 1024 * 1024), 2097152)

    assert.equal(spyCache.mock.callCount(), 2)
    assert.equal(spyMem.mock.callCount(), 1)
  })

  it('simulates headless runner without GPU cleanly and wraps native MLX_ERR_NO_METAL_DEVICE into MLXError', () => {
    mock.method(driver, 'isMetalAvailable', () => false)
    const throwNoGpu = () => {
      const e = new Error('No Apple Silicon Metal GPU device is accessible')
      e.code = 'MLX_ERR_NO_METAL_DEVICE'
      throw e
    }
    mock.method(driver, 'deviceInfo', throwNoGpu)
    mock.method(driver, 'memorySnapshot', throwNoGpu)
    mock.method(driver, 'clearCache', throwNoGpu)
    mock.method(driver, 'resetPeakMemory', throwNoGpu)

    assert.equal(isMetalAvailable(), false)

    for (const fn of [deviceInfo, memorySnapshot, clearCache, resetPeakMemory]) {
      assert.throws(
        () => fn(),
        err => err instanceof MLXError && err.code === ERR_CODES.NO_METAL_DEVICE
      )
    }

    // Pure formatting helpers still work in headless environments
    assert.equal(formatBytes(0), '0 B')
    assert.equal(formatBytes(1024), '1 KB')
    assert.equal(formatBytes(1536 * 1024), '1.5 MB')
    const formatted = formatMemory({ active: 0, cache: 0, peak: 0, memoryLimit: 0 })
    assert.match(formatted, /MLX Unified Memory:/)
    assert.match(formatted, /0\.0%/)
  })
})
