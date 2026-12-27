import assert from 'node:assert/strict'
import { performance } from 'node:perf_hooks'
import {
  isMetalAvailable,
  deviceInfo,
  memorySnapshot,
  clearCache,
  formatBytes,
  tidy,
  array,
  evalSync,
  matmul,
  l2Normalize,
  cosineSimilarity,
  topK
} from '../../index.js'

function median (samples) {
  const sorted = [...samples].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 !== 0 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

function runBenchmarks () {
  if (!isMetalAvailable()) {
    console.log('Skipping benchmark suite: no Apple Silicon Metal GPU device accessible.')
    return
  }

  const info = deviceInfo()
  console.log('========================================================================')
  console.log('mlx-array Apple Silicon Metal GPU Benchmark & Memory Stability Suite')
  console.log(`Device:       ${info.deviceName} (${info.architecture})`)
  console.log(`Unified RAM:  ${formatBytes(info.memorySize)}`)
  console.log(`Node.js:      ${process.version} (${process.platform}-${process.arch})`)
  console.log('========================================================================\n')

  // ----------------------------------------------------------------------------
  // Benchmark 1: RAG Semantic Retrieval (1 Query x 100,000 Embeddings, dim = 768)
  // ----------------------------------------------------------------------------
  {
    const numDocs = 100_000
    const dim = 768
    const k = 5
    const corpusBytesF32 = numDocs * dim * 4
    const corpusBytesF16 = numDocs * dim * 2

    console.log(`1. RAG Semantic Retrieval (1 query x ${numDocs.toLocaleString()} docs, dim=${dim}, topK=${k})`)

    const queryBuf = new Float32Array(dim)
    const corpusBuf = new Float32Array(numDocs * dim)

    // Deterministic LCG PRNG normalized embeddings (distinct across all 100,000 docs)
    let seed = 0x12345678
    const nextRand = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
      return (seed / 0x100000000) * 2 - 1
    }

    let qNormSq = 0
    for (let d = 0; d < dim; d++) {
      const v = nextRand()
      queryBuf[d] = v
      qNormSq += v * v
    }
    const qInv = 1 / Math.sqrt(qNormSq)
    for (let d = 0; d < dim; d++) queryBuf[d] *= qInv

    for (let i = 0; i < numDocs; i++) {
      const offset = i * dim
      let normSq = 0
      for (let d = 0; d < dim; d++) {
        const v = nextRand()
        corpusBuf[offset + d] = v
        normSq += v * v
      }
      const inv = 1 / Math.sqrt(normSq)
      for (let d = 0; d < dim; d++) corpusBuf[offset + d] *= inv
    }

    // Pure V8 Float32Array baseline (pre-normalized dot product + top-5 insertion)
    function v8RagTopK () {
      const topScores = new Float32Array(k).fill(-Infinity)
      const topIds = new Int32Array(k).fill(-1)

      for (let i = 0; i < numDocs; i++) {
        const base = i * dim
        let dot = 0
        for (let d = 0; d < dim; d++) {
          dot += corpusBuf[base + d] * queryBuf[d]
        }
        if (dot > topScores[k - 1]) {
          let pos = k - 1
          while (pos > 0 && dot > topScores[pos - 1]) {
            topScores[pos] = topScores[pos - 1]
            topIds[pos] = topIds[pos - 1]
            pos--
          }
          topScores[pos] = dot
          topIds[pos] = i
        }
      }
      return { topIds, topScores }
    }

    // Warmup V8 JIT
    const v8Ref = v8RagTopK()
    const v8Times = []
    for (let r = 0; r < 5; r++) {
      const t0 = performance.now()
      v8RagTopK()
      v8Times.push(performance.now() - t0)
    }
    const v8Ms = median(v8Times)
    const v8Gbs = (corpusBytesF32 / 1e9) / (v8Ms / 1000)

    // MLX Metal GPU float32 (pre-normalized corpus in Unified Memory)
    using qF32 = l2Normalize(array(queryBuf, [dim]))
    using cF32 = l2Normalize(array(corpusBuf, [numDocs, dim]))
    evalSync(qF32, cF32)

    function gpuRagF32 () {
      return tidy(() => {
        const scores = cosineSimilarity(qF32, cF32, { normalized: true })
        const { values, indices } = topK(scores, k)
        return {
          ids: indices.toTypedArray(),
          scores: values.toTypedArray()
        }
      })
    }

    // Warmup Metal pipeline & verify exact top-5 ID and score parity against V8 reference
    const gpuF32Out = gpuRagF32()
    assert.deepEqual(Array.from(gpuF32Out.ids), Array.from(v8Ref.topIds))
    for (let j = 0; j < k; j++) {
      assert.ok(Math.abs(gpuF32Out.scores[j] - v8Ref.topScores[j]) < 1e-4)
    }

    const f32Times = []
    for (let r = 0; r < 15; r++) {
      const t0 = performance.now()
      gpuRagF32()
      f32Times.push(performance.now() - t0)
    }
    const f32Ms = median(f32Times)
    const f32Gbs = (corpusBytesF32 / 1e9) / (f32Ms / 1000)

    // MLX Metal GPU float16 (half-bandwidth corpus)
    using qF16 = qF32.astype('float16')
    using cF16 = cF32.astype('float16')
    evalSync(qF16, cF16)

    function gpuRagF16 () {
      return tidy(() => {
        const scores = cosineSimilarity(qF16, cF16, { normalized: true })
        const { values, indices } = topK(scores, k)
        return {
          ids: indices.toTypedArray(),
          scores: values.toFloat32Array()
        }
      })
    }

    gpuRagF16()
    const f16Times = []
    for (let r = 0; r < 15; r++) {
      const t0 = performance.now()
      gpuRagF16()
      f16Times.push(performance.now() - t0)
    }
    const f16Ms = median(f16Times)
    const f16Gbs = (corpusBytesF16 / 1e9) / (f16Ms / 1000)

    console.log(`   V8 Float32Array loop:   ${v8Ms.toFixed(2).padStart(7)} ms  |  ${v8Gbs.toFixed(1).padStart(6)} GB/s  |  1.0x (baseline)`)
    console.log(`   MLX Metal GPU float32:  ${f32Ms.toFixed(2).padStart(7)} ms  |  ${f32Gbs.toFixed(1).padStart(6)} GB/s  |  ${(v8Ms / f32Ms).toFixed(1)}x faster`)
    console.log(`   MLX Metal GPU float16:  ${f16Ms.toFixed(2).padStart(7)} ms  |  ${f16Gbs.toFixed(1).padStart(6)} GB/s  |  ${(v8Ms / f16Ms).toFixed(1)}x faster\n`)
  }

  // ----------------------------------------------------------------------------
  // Benchmark 2: Matrix Multiply ([2048, 2048] @ [2048, 2048])
  // ----------------------------------------------------------------------------
  {
    const N = 2048
    const flops = 2 * (N ** 3) // 2 * N^3 FLOPs for square GEMM
    console.log(`2. Matrix Multiplication ([${N}, ${N}] @ [${N}, ${N}])`)

    const rawA = new Float32Array(N * N)
    const rawB = new Float32Array(N * N)
    for (let i = 0; i < rawA.length; i++) {
      rawA[i] = ((i % 31) - 15) * 0.01
      rawB[i] = ((i % 29) - 14) * 0.01
    }

    using a32 = array(rawA, [N, N])
    using b32 = array(rawB, [N, N])
    evalSync(a32, b32)

    // Warmup
    tidy(() => {
      const c = matmul(a32, b32)
      evalSync(c)
    })

    const gemm32Times = []
    for (let r = 0; r < 15; r++) {
      const t0 = performance.now()
      tidy(() => {
        const c = matmul(a32, b32)
        evalSync(c)
      })
      gemm32Times.push(performance.now() - t0)
    }
    const gemm32Ms = median(gemm32Times)
    const tflops32 = (flops / (gemm32Ms / 1000)) / 1e12

    using a16 = a32.astype('float16')
    using b16 = b32.astype('float16')
    evalSync(a16, b16)

    tidy(() => {
      const c = matmul(a16, b16)
      evalSync(c)
    })

    const gemm16Times = []
    for (let r = 0; r < 15; r++) {
      const t0 = performance.now()
      tidy(() => {
        const c = matmul(a16, b16)
        evalSync(c)
      })
      gemm16Times.push(performance.now() - t0)
    }
    const gemm16Ms = median(gemm16Times)
    const tflops16 = (flops / (gemm16Ms / 1000)) / 1e12

    console.log(`   MLX Metal GEMM float32: ${gemm32Ms.toFixed(2).padStart(7)} ms  |  ${tflops32.toFixed(2).padStart(6)} TFLOPS`)
    console.log(`   MLX Metal GEMM float16: ${gemm16Ms.toFixed(2).padStart(7)} ms  |  ${tflops16.toFixed(2).padStart(6)} TFLOPS\n`)
  }

  // ----------------------------------------------------------------------------
  // Benchmark 3: Memory Stability Stress Test (10,000 consecutive tidy() batches)
  // ----------------------------------------------------------------------------
  {
    const iterations = 10_000
    console.log(`3. Unified Memory Stability Stress Test (${iterations.toLocaleString()} tidy() RAG batches)`)

    clearCache()
    using corpus = l2Normalize(array(new Float32Array(1024 * 256).fill(0.1), [1024, 256]))
    using query = l2Normalize(array(new Float32Array(256).fill(0.2), [256]))
    evalSync(corpus, query)

    // Single warmup pass so allocator baseline is steady
    tidy(() => {
      const sims = cosineSimilarity(query, corpus, { normalized: true })
      const { values, indices } = topK(sims, 5)
      evalSync(values, indices)
    })

    const baselineActive = memorySnapshot().active
    const rssStart = process.memoryUsage().rss
    const t0 = performance.now()

    for (let i = 0; i < iterations; i++) {
      tidy(() => {
        const sims = cosineSimilarity(query, corpus, { normalized: true })
        const { values, indices } = topK(sims, 5)
        evalSync(values, indices)
      })
    }

    const elapsedMs = performance.now() - t0
    const finalActive = memorySnapshot().active
    const activeDelta = finalActive - baselineActive
    const rssEnd = process.memoryUsage().rss

    console.log(`   Completed:              ${iterations.toLocaleString()} iterations in ${(elapsedMs / 1000).toFixed(2)} s (${((elapsedMs * 1000) / iterations).toFixed(1)} us/batch)`)
    console.log(`   Active Unified Memory:  baseline=${formatBytes(baselineActive)} -> after=${formatBytes(finalActive)} (delta=${activeDelta} B)`)
    console.log(`   Process RSS:            ${formatBytes(rssStart)} -> ${formatBytes(rssEnd)}`)

    assert.equal(activeDelta, 0, `Expected 0 B active Unified Memory leak across 10,000 iterations, got ${activeDelta} B`)
    console.log('   Result:                 PASS (0 bytes leaked)\n')
  }
}

runBenchmarks()
