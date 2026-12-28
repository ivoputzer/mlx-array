import assert from 'node:assert/strict'
import { performance } from 'node:perf_hooks'
import {
  isMetalAvailable,
  deviceInfo,
  memorySnapshot,
  clearCache,
  formatBytes,
  tidy,
  evalSync,
  randomKey,
  randomSplit,
  randomNormal,
  silu,
  mul,
  add,
  fastMetalKernel
} from '../index.js'

const TOKENS = 512
const FFN_DIM = 14336 // Llama-3 / Qwen-style SwiGLU intermediate width (7,340,032 elements)
const TOTAL_ELEMS = TOKENS * FFN_DIM
const WARMUP_ITERS = 5
const BENCH_ITERS = 30

function median (values) {
  const sorted = [...values].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 === 0
    ? 0.5 * (sorted[mid - 1] + sorted[mid])
    : sorted[mid]
}

function runCustomMetalKernelExample () {
  if (!isMetalAvailable()) {
    console.log('Skipping example: no Apple Silicon Metal GPU device accessible.')
    return
  }

  const info = deviceInfo()
  console.log('mlx-array Example 05: Inline Custom Apple Metal Shading Language (MSL) Kernel')
  console.log(`Device: ${info.deviceName} (${info.architecture}), Unified RAM: ${formatBytes(info.memorySize)}`)

  clearCache()
  const baselineActive = memorySnapshot().active

  {
    using rootKey = randomKey(202603)
    const keys = randomSplit(rootKey, 3)

    let gate
    let up
    let residual
    try {
      gate = randomNormal([TOKENS, FFN_DIM], { scale: 0.8, dtype: 'float16', key: keys[0] })
      up = randomNormal([TOKENS, FFN_DIM], { scale: 0.8, dtype: 'float16', key: keys[1] })
      residual = randomNormal([TOKENS, FFN_DIM], { scale: 0.5, dtype: 'float16', key: keys[2] })
      evalSync(gate, up, residual)
    } finally {
      for (const k of keys) k.dispose()
    }
    using gateT = gate
    using upT = up
    using resT = residual

    // Compile a reusable custom MSL compute kernel: out = silu(gate) * up + residual
    // Reads 3 FP16 buffers + writes 1 FP16 buffer in a single fused Metal dispatch!
    using fusedSwigluRes = fastMetalKernel({
      name: 'fused_swiglu_residual_v03',
      inputNames: ['gate', 'up', 'residual'],
      outputNames: ['out'],
      header: `
        inline float fast_silu_f32(float x) {
          return x / (1.0f + metal::exp(-x));
        }
      `,
      source: `
        uint base = thread_position_in_grid.x * VEC;
        #pragma clang loop unroll(full)
        for (int k = 0; k < VEC; k++) {
          uint idx = base + k;
          if (idx < TOTAL) {
            float g = static_cast<float>(gate[idx]);
            float u = static_cast<float>(up[idx]);
            float r = static_cast<float>(residual[idx]);
            float acc = USE_SILU ? (fast_silu_f32(g) * u + r) : (g * u + r);
            out[idx] = static_cast<T>(acc);
          }
        }
      `
    })

    const vecWidth = 4
    const launchCfg = {
      outputShapes: [[TOKENS, FFN_DIM]],
      outputDtypes: ['float16'],
      grid: [Math.ceil(TOTAL_ELEMS / vecWidth), 1, 1],
      threadgroup: [256, 1, 1],
      templateArgs: {
        T: 'float16',
        TOTAL: TOTAL_ELEMS,
        VEC: vecWidth,
        USE_SILU: true
      }
    }

    const runComposed = () => tidy(() => add(mul(silu(gateT), upT), resT))
    const runFusedCustom = () => tidy(() => fusedSwigluRes.execute([gateT, upT, resT], launchCfg)[0])

    // 1. Verify numerical parity between composed MLX ops and fused custom Metal kernel
    {
      using refOut = runComposed()
      using customOut = runFusedCustom()
      const refVals = refOut.toFloat32Array()
      const customVals = customOut.toFloat32Array()

      let maxDiff = 0
      for (let i = 0; i < refVals.length; i += 64) {
        const d = Math.abs(refVals[i] - customVals[i])
        if (d > maxDiff) maxDiff = d
      }
      console.log(`\nParity check ([${TOKENS}, ${FFN_DIM}] float16): max |composed - custom| = ${maxDiff.toExponential(3)}`)
      assert.ok(maxDiff < 5e-3, `Expected float16 parity < 5e-3, got ${maxDiff}`)
    }

    // 2. Warmup & benchmark both implementations
    for (let i = 0; i < WARMUP_ITERS; i++) {
      tidy(() => {
        const a = runComposed()
        const b = runFusedCustom()
        evalSync(a, b)
      })
    }

    const composedTimes = []
    for (let i = 0; i < BENCH_ITERS; i++) {
      const t0 = performance.now()
      tidy(() => {
        const out = runComposed()
        evalSync(out)
      })
      composedTimes.push(performance.now() - t0)
    }

    const customTimes = []
    for (let i = 0; i < BENCH_ITERS; i++) {
      const t0 = performance.now()
      tidy(() => {
        const out = runFusedCustom()
        evalSync(out)
      })
      customTimes.push(performance.now() - t0)
    }

    // Minimum memory traffic: 3 FP16 reads + 1 FP16 write = 4 * TOTAL_ELEMS * 2 bytes
    const minTrafficBytes = 4 * TOTAL_ELEMS * 2
    const composedMs = median(composedTimes)
    const customMs = median(customTimes)
    const composedBw = (minTrafficBytes / 1e9) / (composedMs / 1e3)
    const customBw = (minTrafficBytes / 1e9) / (customMs / 1e3)
    const speedup = composedMs / customMs

    console.log(`Composed MLX (silu -> mul -> add): ${composedMs.toFixed(3)} ms (${composedBw.toFixed(1)} GB/s effective)`)
    console.log(`Fused Custom MSL (fastMetalKernel): ${customMs.toFixed(3)} ms (${customBw.toFixed(1)} GB/s effective, ${speedup.toFixed(2)}x)`)
  }

  clearCache()
  const leakedBytes = memorySnapshot().active - baselineActive
  console.log(`Active Unified Memory delta after disposal: ${leakedBytes} B`)
  assert.equal(leakedBytes, 0, `Expected 0 B active Unified Memory delta, got ${leakedBytes} B`)
}

runCustomMetalKernelExample()
