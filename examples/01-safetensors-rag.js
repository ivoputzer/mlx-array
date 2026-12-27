import assert from 'node:assert/strict'
import { mkdtemp, rm, stat } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { monitorEventLoopDelay, performance } from 'node:perf_hooks'
import {
  isMetalAvailable,
  deviceInfo,
  memorySnapshot,
  clearCache,
  formatBytes,
  tidy,
  asyncTidy,
  evalSync,
  evalAsync,
  randomKey,
  randomSplit,
  randomNormal,
  l2Normalize,
  cosineSimilarity,
  topK,
  saveSafetensors,
  loadSafetensors
} from '../index.js'

const NUM_DOCS = 50_000
const DIM = 768
const TOP_K = 5
const WARMUP_QUERIES = 10
const TIMED_QUERIES = 100
const RESOLUTION_MS = 1
const HEARTBEAT_MS = 2

function float16ToFloat32 (bits) {
  const sign = (bits & 0x8000) ? -1 : 1
  const exp = (bits >> 10) & 0x1f
  const frac = bits & 0x03ff
  if (exp === 0) return sign * Math.pow(2, -14) * (frac / 1024)
  if (exp === 31) return frac ? NaN : sign * Infinity
  return sign * Math.pow(2, exp - 15) * (1 + frac / 1024)
}

function percentile (values, p) {
  if (values.length === 0) return 0
  const sorted = [...values].sort((a, b) => a - b)
  const idx = Math.min(sorted.length - 1, Math.ceil((p / 100) * sorted.length) - 1)
  return sorted[Math.max(0, idx)]
}

async function runRagExample () {
  if (!isMetalAvailable()) {
    console.log('Skipping example: no Apple Silicon Metal GPU device accessible.')
    return
  }

  const info = deviceInfo()
  console.log('mlx-array Example 01: Safetensors Mmap RAG & Non-Blocking Event Loop')
  console.log(`Device: ${info.deviceName} (${info.architecture}), Unified RAM: ${formatBytes(info.memorySize)}`)

  let tempDir
  try {
    tempDir = await mkdtemp(path.join(os.tmpdir(), 'mlx-rag-'))
    const corpusPath = path.join(tempDir, 'corpus.safetensors')

    // Generate 50,000 x 768 float16 L2-normalized embeddings on Metal GPU
    const tGenStart = performance.now()
    using rootKey = randomKey(202601)
    const keys = randomSplit(rootKey, 2)
    using corpusKey = keys[0]
    using queryKey = keys[1]

    const metadata = {
      model: 'synthetic-bge-base-en-v1.5',
      num_docs: String(NUM_DOCS),
      dim: String(DIM),
      dtype: 'float16',
      normalized: 'true'
    }

    let genBytes = 0
    await asyncTidy(async () => {
      const corpus = l2Normalize(
        randomNormal([NUM_DOCS, DIM], { dtype: 'float32', key: corpusKey })
      ).astype('float16')
      evalSync(corpus)
      genBytes = corpus.nbytes
      await saveSafetensors(corpusPath, { embeddings: corpus }, metadata)
    })
    const genMs = performance.now() - tGenStart
    const fileStats = await stat(corpusPath)

    // Mmap-load the corpus from disk with deterministic disposal via `using`
    const tLoadStart = performance.now()
    using bundle = await loadSafetensors(corpusPath)
    const loadMs = performance.now() - tLoadStart
    const corpus = bundle.tensors.embeddings

    assert.deepEqual(corpus.shape, [NUM_DOCS, DIM])
    assert.equal(corpus.dtype, 'float16')
    assert.equal(bundle.metadata.normalized, 'true')

    // Prepare distinct normalized float16 query vectors on GPU
    const queryKeys = randomSplit(queryKey, WARMUP_QUERIES + TIMED_QUERIES)
    const queryTensors = []
    try {
      tidy(() => {
        for (let i = 0; i < queryKeys.length; i++) {
          const q = l2Normalize(
            randomNormal([DIM], { dtype: 'float32', key: queryKeys[i] })
          ).astype('float16')
          queryTensors.push(q)
        }
        evalSync(queryTensors)
        return queryTensors
      })
    } finally {
      for (const k of queryKeys) k.dispose()
    }

    async function runQuery (queryTensor) {
      return asyncTidy(async () => {
        const scores = cosineSimilarity(queryTensor, corpus, { normalized: true })
        const { values, indices } = topK(scores, TOP_K)
        await evalAsync(values, indices)
        return {
          ids: Array.from(indices.toTypedArray()),
          scores: Array.from(values.toTypedArray(), float16ToFloat32)
        }
      })
    }

    let sampleHits = null
    const queryLatencies = []
    const heartbeatDrifts = []
    let elMeanMs = 0
    let elP50Ms = 0
    let elP99Ms = 0
    let elMaxMs = 0
    let baselineActive = 0
    let afterActive = 0
    let activeDelta = 0

    try {
      // Warm up Metal kernels and establish active memory baseline
      for (let i = 0; i < WARMUP_QUERIES; i++) {
        await runQuery(queryTensors[i])
      }
      clearCache()
      baselineActive = memorySnapshot().active

      // Measure event-loop delay and 2 ms heartbeat jitter during non-blocking async queries
      const loopDelay = monitorEventLoopDelay({ resolution: RESOLUTION_MS })
      let lastTick = performance.now()
      const heartbeat = setInterval(() => {
        const now = performance.now()
        const drift = Math.max(0, now - lastTick - HEARTBEAT_MS)
        heartbeatDrifts.push(drift)
        lastTick = now
      }, HEARTBEAT_MS)

      loopDelay.enable()
      try {
        for (let i = 0; i < TIMED_QUERIES; i++) {
          const t0 = performance.now()
          const hits = await runQuery(queryTensors[WARMUP_QUERIES + i])
          queryLatencies.push(performance.now() - t0)
          sampleHits = hits
        }
      } finally {
        loopDelay.disable()
        clearInterval(heartbeat)
      }

      elMeanMs = loopDelay.mean / 1e6
      elP50Ms = loopDelay.percentile(50) / 1e6
      elP99Ms = loopDelay.percentile(99) / 1e6
      elMaxMs = loopDelay.max / 1e6

      // Verify 0 B active Unified Memory leak after cache cleanup
      clearCache()
      afterActive = memorySnapshot().active
      activeDelta = afterActive - baselineActive
    } finally {
      for (const q of queryTensors) q.dispose()
    }

    const p50Latency = percentile(queryLatencies, 50)
    const p99Latency = percentile(queryLatencies, 99)
    const elJitterMeanMs = Math.max(0, elMeanMs - RESOLUTION_MS)
    const elJitterP50Ms = Math.max(0, elP50Ms - RESOLUTION_MS)
    const elJitterP99Ms = Math.max(0, elP99Ms - RESOLUTION_MS)
    const elJitterMaxMs = Math.max(0, elMaxMs - RESOLUTION_MS)
    const hbP50Ms = percentile(heartbeatDrifts, 50)
    const hbP99Ms = percentile(heartbeatDrifts, 99)
    const hbMaxMs = heartbeatDrifts.length > 0 ? Math.max(...heartbeatDrifts) : 0

    console.log('\nCorpus:')
    console.log(`  Shape / Dtype:        [${corpus.shape.join(', ')}] (${corpus.dtype})`)
    console.log(`  Tensor / File Size:   ${formatBytes(genBytes)} / ${formatBytes(fileStats.size)}`)
    console.log(`  Generate + Save:      ${genMs.toFixed(1)} ms`)
    console.log(`  Mmap Load Time:       ${loadMs.toFixed(2)} ms`)
    console.log(`  Metadata:             ${JSON.stringify(bundle.metadata)}`)

    console.log(`\nRetrieval Benchmark (${TIMED_QUERIES} async queries, top-${TOP_K}):`)
    console.log(`  Query Latency p50:    ${p50Latency.toFixed(2)} ms`)
    console.log(`  Query Latency p99:    ${p99Latency.toFixed(2)} ms`)
    console.log(`  Event-Loop Jitter:    mean=${elJitterMeanMs.toFixed(3)} ms, p50=${elJitterP50Ms.toFixed(3)} ms, p99=${elJitterP99Ms.toFixed(3)} ms, max=${elJitterMaxMs.toFixed(3)} ms (raw p99=${elP99Ms.toFixed(3)} ms @ ${RESOLUTION_MS}ms res)`)
    console.log(`  2ms Heartbeat Drift:  p50=${hbP50Ms.toFixed(3)} ms, p99=${hbP99Ms.toFixed(3)} ms, max=${hbMaxMs.toFixed(3)} ms (n=${heartbeatDrifts.length})`)

    console.log('\nSample Top-5 Hits:')
    for (let i = 0; i < TOP_K; i++) {
      console.log(`  #${i + 1} doc=${String(sampleHits.ids[i]).padStart(5, ' ')}  score=${sampleHits.scores[i].toFixed(4)}`)
    }

    console.log('\nUnified Memory Leak Check:')
    console.log(`  Active Baseline:      ${formatBytes(baselineActive)}`)
    console.log(`  Active After:         ${formatBytes(afterActive)}`)
    console.log(`  Active Delta:         ${activeDelta} B`)

    assert.equal(activeDelta, 0, `Expected 0 B active Unified Memory leak, got ${activeDelta} B`)
    assert.ok(heartbeatDrifts.length > 0, 'Expected 2ms heartbeat timer to fire during async GPU queries')
    assert.ok(elJitterMeanMs < 1.0, `Expected <1 ms mean event-loop jitter, got ${elJitterMeanMs.toFixed(3)} ms`)
    assert.ok(elJitterP50Ms < 1.0, `Expected <1 ms p50 event-loop jitter, got ${elJitterP50Ms.toFixed(3)} ms`)
    assert.ok(hbP50Ms < 1.0, `Expected <1 ms p50 2ms heartbeat drift, got ${hbP50Ms.toFixed(3)} ms`)
  } finally {
    if (tempDir) {
      await rm(tempDir, { recursive: true, force: true })
    }
  }
}

runRagExample().catch(err => {
  console.error(err)
  process.exitCode = 1
})
