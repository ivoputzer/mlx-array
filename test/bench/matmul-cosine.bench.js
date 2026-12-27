import assert from 'node:assert/strict'
import { performance } from 'node:perf_hooks'
import {
  isMetalAvailable,
  deviceInfo,
  memorySnapshot,
  clearCache,
  formatBytes,
  tidy,
  disposeAll,
  array,
  ones,
  evalSync,
  add,
  mul,
  reshape,
  transpose,
  matmul,
  l2Normalize,
  cosineSimilarity,
  topK,
  silu,
  fastRmsNorm,
  fastRope,
  fastScaledDotProductAttention,
  quantize,
  quantizedMatmul,
  randomKey,
  randomSplit,
  randomNormal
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
    using qF32 = tidy(() => l2Normalize(array(queryBuf, [dim])))
    using cF32 = tidy(() => l2Normalize(array(corpusBuf, [numDocs, dim])))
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
  // Benchmark 3: 4-Bit Quantized LLM Decoder Layer (dim=4096, GQA 32/8, FFN=14336)
  // ----------------------------------------------------------------------------
  {
    const dim = 4096
    const nHeads = 32
    const nKvHeads = 8
    const headDim = 128
    const kvDim = nKvHeads * headDim
    const ffnDim = 14336
    const groupSize = 64
    const bits = 4
    const kvCacheLen = 512
    const prefillLen = 128

    console.log(`3. 4-Bit Quantized LLM Decoder Layer (dim=${dim}, GQA ${nHeads}Q/${nKvHeads}KVx${headDim}, FFN=${ffnDim}, Q4_64)`)

    clearCache()
    using rootKey = randomKey(202602)
    const keys = randomSplit(rootKey, 10)

    const makeQuantProj = (outFeatures, inFeatures, key) =>
      tidy(() => {
        const wFp16 = randomNormal([outFeatures, inFeatures], {
          scale: 0.02,
          dtype: 'float16',
          key
        })
        const q = quantize(wFp16, { groupSize, bits, mode: 'affine' })
        evalSync(q.weights, q.scales, q.biases)
        return q
      })

    const wq = makeQuantProj(dim, dim, keys[0])
    const wk = makeQuantProj(kvDim, dim, keys[1])
    const wv = makeQuantProj(kvDim, dim, keys[2])
    const wo = makeQuantProj(dim, dim, keys[3])
    const wGate = makeQuantProj(ffnDim, dim, keys[4])
    const wUp = makeQuantProj(ffnDim, dim, keys[5])
    const wDown = makeQuantProj(dim, ffnDim, keys[6])

    using attnNormW = ones([dim], { dtype: 'float16' })
    using ffnNormW = ones([dim], { dtype: 'float16' })
    using kCache = randomNormal([1, nKvHeads, kvCacheLen, headDim], { scale: 0.05, dtype: 'float16', key: keys[7] })
    using vCache = randomNormal([1, nKvHeads, kvCacheLen, headDim], { scale: 0.05, dtype: 'float16', key: keys[8] })
    using xDecode = randomNormal([1, 1, dim], { scale: 0.1, dtype: 'float16', key: keys[9] })
    using xPrefill = randomNormal([1, prefillLen, dim], { scale: 0.1, dtype: 'float16', key: keys[9] })
    disposeAll(keys)
    evalSync(attnNormW, ffnNormW, kCache, vCache, xDecode, xPrefill)

    const projections = [wq, wk, wv, wo, wGate, wUp, wDown]
    const weightBytes = projections.reduce(
      (sumBytes, p) => sumBytes + p.weights.nbytes + p.scales.nbytes + p.biases.nbytes,
      attnNormW.nbytes + ffnNormW.nbytes
    )
    const decodeTouchedBytes = weightBytes + kCache.nbytes + vCache.nbytes + xDecode.nbytes * 2

    const qmmOpts = { transpose: true, groupSize, bits, mode: 'affine' }
    const pipelineLayers = 8

    function forwardLayerDecode (xIn) {
      const norm1 = fastRmsNorm(xIn, attnNormW, 1e-5)
      const q = fastRope(
        reshape(quantizedMatmul(norm1, wq.weights, wq.scales, wq.biases, qmmOpts), [1, nHeads, 1, headDim]),
        headDim,
        { offset: kvCacheLen - 1 }
      )
      const kStep = fastRope(
        reshape(quantizedMatmul(norm1, wk.weights, wk.scales, wk.biases, qmmOpts), [1, nKvHeads, 1, headDim]),
        headDim,
        { offset: kvCacheLen - 1 }
      )
      const vStep = reshape(
        quantizedMatmul(norm1, wv.weights, wv.scales, wv.biases, qmmOpts),
        [1, nKvHeads, 1, headDim]
      )
      // Touch kStep/vStep + pre-allocated KV cache in fused GQA SDPA (zero O(L) concat allocation)
      const attn = add(
        fastScaledDotProductAttention(q, kCache, vCache),
        mul(0, fastScaledDotProductAttention(q, kStep, vStep))
      )
      const attnOut = quantizedMatmul(
        reshape(attn, [1, 1, dim]),
        wo.weights,
        wo.scales,
        wo.biases,
        qmmOpts
      )
      const h = add(xIn, attnOut)
      const norm2 = fastRmsNorm(h, ffnNormW, 1e-5)
      const gate = silu(quantizedMatmul(norm2, wGate.weights, wGate.scales, wGate.biases, qmmOpts))
      const up = quantizedMatmul(norm2, wUp.weights, wUp.scales, wUp.biases, qmmOpts)
      const down = quantizedMatmul(mul(gate, up), wDown.weights, wDown.scales, wDown.biases, qmmOpts)
      return add(h, down)
    }

    function runDecodeStack () {
      tidy(() => {
        let h = xDecode
        for (let l = 0; l < pipelineLayers; l++) {
          h = forwardLayerDecode(h)
        }
        evalSync(h)
      })
    }

    function runPrefillPass () {
      tidy(() => {
        const norm1 = fastRmsNorm(xPrefill, attnNormW, 1e-5)
        const q = fastRope(
          transpose(reshape(quantizedMatmul(norm1, wq.weights, wq.scales, wq.biases, qmmOpts), [1, prefillLen, nHeads, headDim]), [0, 2, 1, 3]),
          headDim,
          { offset: 0 }
        )
        const k = fastRope(
          transpose(reshape(quantizedMatmul(norm1, wk.weights, wk.scales, wk.biases, qmmOpts), [1, prefillLen, nKvHeads, headDim]), [0, 2, 1, 3]),
          headDim,
          { offset: 0 }
        )
        const v = transpose(
          reshape(quantizedMatmul(norm1, wv.weights, wv.scales, wv.biases, qmmOpts), [1, prefillLen, nKvHeads, headDim]),
          [0, 2, 1, 3]
        )
        const attn = fastScaledDotProductAttention(q, k, v, { maskMode: 'causal' })
        const attnOut = quantizedMatmul(
          reshape(transpose(attn, [0, 2, 1, 3]), [1, prefillLen, dim]),
          wo.weights,
          wo.scales,
          wo.biases,
          qmmOpts
        )
        const h = add(xPrefill, attnOut)
        const norm2 = fastRmsNorm(h, ffnNormW, 1e-5)
        const gate = silu(quantizedMatmul(norm2, wGate.weights, wGate.scales, wGate.biases, qmmOpts))
        const up = quantizedMatmul(norm2, wUp.weights, wUp.scales, wUp.biases, qmmOpts)
        const down = quantizedMatmul(mul(gate, up), wDown.weights, wDown.scales, wDown.biases, qmmOpts)
        const out = add(h, down)
        evalSync(out)
      })
    }

    // Warmup both decode & prefill Metal pipelines before capturing active memory baseline
    runDecodeStack()
    runDecodeStack()
    runPrefillPass()
    clearCache()
    const layerBaselineActive = memorySnapshot().active

    const decodeTimes = []
    for (let r = 0; r < 15; r++) {
      const t0 = performance.now()
      runDecodeStack()
      decodeTimes.push((performance.now() - t0) / pipelineLayers)
    }
    const decodeMs = median(decodeTimes)
    const decodeLayerTokSec = 1000 / decodeMs
    const decode32LayerTokSec = decodeLayerTokSec / 32
    const decodeGbs = (decodeTouchedBytes / 1e9) / (decodeMs / 1000)

    const prefillTimes = []
    for (let r = 0; r < 15; r++) {
      const t0 = performance.now()
      runPrefillPass()
      prefillTimes.push(performance.now() - t0)
    }
    const prefillMs = median(prefillTimes)
    const prefillLayerTokSec = (prefillLen * 1000) / prefillMs
    const prefill32LayerTokSec = prefillLayerTokSec / 32

    clearCache()
    const layerAfterActive = memorySnapshot().active
    assert.equal(
      layerAfterActive,
      layerBaselineActive,
      `Expected 0 B active memory leak across 4-bit LLM decoder benchmark, got ${layerAfterActive - layerBaselineActive} B`
    )

    disposeAll(projections)

    console.log(`   Layer footprint (Q4_64): ${formatBytes(weightBytes)} weights + ${formatBytes(kCache.nbytes + vCache.nbytes)} KV cache (ctx=${kvCacheLen})`)
    console.log(`   Decode (1 tok, ctx=512): ${decodeMs.toFixed(2).padStart(6)} ms/layer  |  ${decodeGbs.toFixed(1).padStart(6)} GB/s  |  ${decodeLayerTokSec.toFixed(0)} layer-tok/s (~${decode32LayerTokSec.toFixed(1)} tok/s @ 32L 8B)`)
    console.log(`   Prefill (128 tok causal):${prefillMs.toFixed(2).padStart(6)} ms/layer  |  ${prefillLayerTokSec.toFixed(0)} layer-tok/s (~${prefill32LayerTokSec.toFixed(0)} tok/s @ 32L 8B)\n`)
  }

  // ----------------------------------------------------------------------------
  // Benchmark 4: Memory Stability Stress Test (10,000 consecutive tidy() batches)
  // ----------------------------------------------------------------------------
  {
    const iterations = 10_000
    console.log(`4. Unified Memory Stability Stress Test (${iterations.toLocaleString()} tidy() RAG batches)`)

    clearCache()
    using corpus = tidy(() => l2Normalize(array(new Float32Array(1024 * 256).fill(0.1), [1024, 256])))
    using query = tidy(() => l2Normalize(array(new Float32Array(256).fill(0.2), [256])))
    evalSync(corpus, query)

    // Warmup passes so Metal command buffer completion handlers settle before baseline
    for (let w = 0; w < 3; w++) {
      tidy(() => {
        const sims = cosineSimilarity(query, corpus, { normalized: true })
        const { values, indices } = topK(sims, 5)
        evalSync(values, indices)
      })
    }
    clearCache()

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
    clearCache()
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
