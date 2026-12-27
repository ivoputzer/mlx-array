import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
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
  formatMemory
} from '../../index.js'

describe('native headless Metal guard (when GPU is inaccessible)', { skip: isMetalAvailable() }, () => {
  it('throws deterministic MLX_ERR_NO_METAL_DEVICE from C EnsureMetalReady without crashing', () => {
    for (const fn of [deviceInfo, memorySnapshot, clearCache, resetPeakMemory]) {
      assert.throws(
        () => fn(),
        err => err instanceof MLXError && err.code === ERR_CODES.NO_METAL_DEVICE
      )
    }
  })
})

describe('native Metal device & Unified Memory metrics', { skip: !isMetalAvailable() }, () => {
  it('detects Apple Silicon Metal GPU availability', () => {
    assert.equal(isMetalAvailable(), true)
  })

  it('queries deviceInfo() with architecture string and positive memory bounds', () => {
    const info = deviceInfo()
    assert.equal(typeof info.deviceName, 'string')
    assert.ok(info.deviceName.length > 0)
    assert.equal(typeof info.architecture, 'string')
    assert.ok(info.architecture.length > 0)
    assert.ok(info.memorySize > 0)
    assert.ok(info.maxBufferLength > 0)
    assert.ok(info.maxRecommendedWorkingSetSize > 0)
  })

  it('reads memorySnapshot() and formats telemetry string', () => {
    const snap = memorySnapshot()
    assert.ok(snap.active >= 0)
    assert.ok(snap.cache >= 0)
    assert.ok(snap.peak >= 0)
    assert.equal(snap.total, snap.active + snap.cache)
    assert.ok(snap.memoryLimit > 0)
    assert.ok(snap.cacheLimit > 0)

    const text = formatMemory(snap)
    assert.match(text, /Active:/)
    assert.match(text, /Peak:/)
  })

  it('updates and restores cacheLimit and memoryLimit, and executes clearCache / resetPeakMemory', () => {
    const targetCache = 64 * 1024 * 1024
    const prevCache = setCacheLimit(targetCache)
    try {
      assert.ok(prevCache >= 0)
      assert.equal(memorySnapshot().cacheLimit, targetCache)
    } finally {
      setCacheLimit(prevCache)
    }
    assert.equal(memorySnapshot().cacheLimit, prevCache)

    const beforeMem = memorySnapshot().memoryLimit
    const targetMem = 512 * 1024 * 1024
    const prevMem = setMemoryLimit(targetMem)
    try {
      assert.equal(prevMem, beforeMem)
      assert.equal(memorySnapshot().memoryLimit, targetMem)
    } finally {
      setMemoryLimit(prevMem)
    }
    assert.equal(memorySnapshot().memoryLimit, beforeMem)

    clearCache()
    resetPeakMemory()
  })
})
