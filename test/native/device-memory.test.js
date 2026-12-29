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
  formatMemory,
  ones,
  matmul,
  sum,
  tidy,
  evalSync,
  evalAsync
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

  it('synchronizes in-flight Metal command buffer completion handlers in clearCache() before reading memorySnapshot().active', async () => {
    // Warm up ones/matmul/sum Metal pipelines so lazy PSO compilation does not perturb active memory
    tidy(() => {
      const w = ones([64, 64])
      evalSync(sum(matmul(w, w)))
    })
    clearCache()
    const baseMem = memorySnapshot().active

    // Build a 4-byte 0D sum() reduction backed by 2048x2048 (16 MiB each) tidy()-disposed intermediates.
    // Once mlx_async_eval commits the MTLCommandBuffer onto g_gpu_stream, those intermediate buffers
    // are retained solely by MTLCommandBuffer's addCompletedHandler closure.
    const out = tidy(() => {
      const b = ones([2048, 2048])
      let x = matmul(b, b)
      for (let i = 0; i < 16; i++) {
        x = matmul(x, b)
      }
      return sum(x)
    })

    try {
      const pending = evalAsync(out)
      const deadline = performance.now() + 2000
      while (memorySnapshot().active <= baseMem + out.nbytes && performance.now() < deadline) {
        await new Promise(resolve => setTimeout(resolve, 0))
      }

      // clearCache() must synchronize g_gpu_stream (waiting for MTLCommandBuffer + addCompletedHandler)
      // before clearing the allocator cache, leaving strictly out.nbytes (4 B) active.
      clearCache()
      assert.equal(memorySnapshot().active - baseMem, out.nbytes)
      await pending
    } finally {
      out.dispose()
      clearCache()
    }
    assert.equal(memorySnapshot().active - baseMem, 0)
  })
})
