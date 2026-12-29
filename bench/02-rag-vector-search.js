import assert from 'node:assert/strict'
import {
  tidy,
  array,
  createAlignedFloat32Array,
  fromBufferZeroCopy,
  evalSync,
  l2Normalize,
  cosineSimilarity,
  topK
} from '../index.js'
import {
  isMainModule,
  measureSync,
  withZeroLeakScope,
  printSectionHeader,
  printRow,
  runStandalone
} from './_harness.js'

export const meta = {
  id: '02-rag-vector-search',
  tags: ['02', 'rag', 'vector', 'cosine', 'zerocopy'],
  title: '02. RAG Vector Search (100k x 768) & 16 KB Zero-Copy Ingest'
}

export async function run () {
  const rows = []
  const numDocs = 100_000
  const dim = 768
  const k = 5
  const corpusBytesF32 = numDocs * dim * 4
  const corpusBytesF16 = numDocs * dim * 2

  printSectionHeader(meta.title, `${numDocs.toLocaleString()} x ${dim} topK=${k} + 48 MiB zero-copy ingest`)

  const { leakedBytes } = await withZeroLeakScope(meta.id, async () => {
    const queryBuf = new Float32Array(dim)
    const corpusBuf = new Float32Array(numDocs * dim)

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
      const base = i * dim
      let normSq = 0
      for (let d = 0; d < dim; d++) {
        const v = nextRand()
        corpusBuf[base + d] = v
        normSq += v * v
      }
      const inv = 1 / Math.sqrt(normSq)
      for (let d = 0; d < dim; d++) corpusBuf[base + d] *= inv
    }

    const v8RagTopK = () => {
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

    const v8Ref = v8RagTopK()
    const v8Stats = measureSync({ warmups: 2, runs: 6, fn: v8RagTopK })
    const v8Gbs = (corpusBytesF32 / 1e9) / (v8Stats.p50Ms / 1000)
    rows.push(
      printRow({
        caseName: 'V8 Float32Array CPU loop (100k x 768)',
        p50Ms: v8Stats.p50Ms,
        p95Ms: v8Stats.p95Ms,
        metric: `${v8Gbs.toFixed(1)} GB/s (1.0x)`,
        peakBytes: v8Stats.peakBytes,
        warmups: v8Stats.warmups,
        runs: v8Stats.runs
      })
    )

    using qF32 = tidy(() => l2Normalize(array(queryBuf, [dim])))
    using cF32 = tidy(() => l2Normalize(array(corpusBuf, [numDocs, dim])))
    evalSync(qF32, cF32)

    const gpuRagF32 = () =>
      tidy(() => {
        const scores = cosineSimilarity(qF32, cF32, { normalized: true })
        const { values, indices } = topK(scores, k)
        return { ids: indices.toTypedArray(), scores: values.toTypedArray() }
      })

    const gpuF32Verify = gpuRagF32()
    assert.deepEqual(Array.from(gpuF32Verify.ids), Array.from(v8Ref.topIds))
    for (let j = 0; j < k; j++) {
      assert.ok(Math.abs(gpuF32Verify.scores[j] - v8Ref.topScores[j]) < 1e-4)
    }

    const f32Stats = measureSync({ warmups: 5, runs: 20, fn: gpuRagF32 })
    const f32Gbs = (corpusBytesF32 / 1e9) / (f32Stats.p50Ms / 1000)
    const f32Speedup = v8Stats.p50Ms / f32Stats.p50Ms
    rows.push(
      printRow({
        caseName: 'MLX Metal GPU float32 (100k x 768)',
        p50Ms: f32Stats.p50Ms,
        p95Ms: f32Stats.p95Ms,
        metric: `${f32Gbs.toFixed(1)} GB/s (${f32Speedup.toFixed(1)}x)`,
        peakBytes: f32Stats.peakBytes,
        warmups: f32Stats.warmups,
        runs: f32Stats.runs
      })
    )

    using qF16 = qF32.astype('float16')
    using cF16 = cF32.astype('float16')
    evalSync(qF16, cF16)

    const gpuRagF16 = () =>
      tidy(() => {
        const scores = cosineSimilarity(qF16, cF16, { normalized: true })
        const { values, indices } = topK(scores, k)
        return { ids: indices.toTypedArray(), scores: values.toFloat32Array() }
      })

    const f16Stats = measureSync({ warmups: 5, runs: 20, fn: gpuRagF16 })
    const f16Gbs = (corpusBytesF16 / 1e9) / (f16Stats.p50Ms / 1000)
    const f16Speedup = v8Stats.p50Ms / f16Stats.p50Ms
    rows.push(
      printRow({
        caseName: 'MLX Metal GPU float16 (100k x 768)',
        p50Ms: f16Stats.p50Ms,
        p95Ms: f16Stats.p95Ms,
        metric: `${f16Gbs.toFixed(1)} GB/s (${f16Speedup.toFixed(1)}x)`,
        peakBytes: f16Stats.peakBytes,
        warmups: f16Stats.warmups,
        runs: f16Stats.runs
      })
    )

    // 16 KB page-aligned zero-copy ingest vs standard copying array() on 16,384 x 768 (50.33 MB)
    const ingestRows = 16_384
    const ingestElems = ingestRows * dim
    const ingestBytes = ingestElems * 4
    const alignedView = createAlignedFloat32Array(ingestElems)
    assert.equal(alignedView.isPageAligned, true)
    alignedView.set(corpusBuf.subarray(0, ingestElems))

    const copyStats = measureSync({
      warmups: 4,
      runs: 16,
      fn () {
        using t = array(alignedView, [ingestRows, dim])
        evalSync(t)
      }
    })
    const copyGbs = (ingestBytes / 1e9) / (copyStats.p50Ms / 1000)
    rows.push(
      printRow({
        caseName: 'Standard copy ingest (16384 x 768 f32)',
        p50Ms: copyStats.p50Ms,
        p95Ms: copyStats.p95Ms,
        metric: `${copyGbs.toFixed(1)} GB/s (1.0x)`,
        peakBytes: copyStats.peakBytes,
        warmups: copyStats.warmups,
        runs: copyStats.runs
      })
    )

    const zcStats = measureSync({
      warmups: 4,
      runs: 16,
      fn () {
        using t = fromBufferZeroCopy(alignedView, [ingestRows, dim])
        evalSync(t)
      }
    })
    const zcSpeedup = copyStats.p50Ms / Math.max(zcStats.p50Ms, 1e-4)
    rows.push(
      printRow({
        caseName: '16 KB zero-copy ingest (16384 x 768 f32)',
        p50Ms: zcStats.p50Ms,
        p95Ms: zcStats.p95Ms,
        metric: `${zcSpeedup.toFixed(1)}x faster`,
        peakBytes: zcStats.peakBytes,
        warmups: zcStats.warmups,
        runs: zcStats.runs
      })
    )
  })

  console.log(`  Verified active Unified Memory delta: ${leakedBytes} B\n`)
  return rows
}

if (isMainModule(import.meta.url)) {
  await runStandalone(meta.id, run)
}
