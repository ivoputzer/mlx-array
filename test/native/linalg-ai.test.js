import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  MLXError,
  ERR_CODES,
  isMetalAvailable,
  array,
  ones,
  arange,
  log,
  sum,
  norm,
  matmul,
  dot,
  softmax,
  logSoftmax,
  topK,
  l2Normalize,
  cosineSimilarity,
  meanPool,
  clsPool,
  prepareImageTensor,
  createAlignedFloat32Array,
  fromBufferZeroCopy
} from '../../index.js'

function assertAllClose (actual, expected, atol = 1e-5) {
  assert.equal(actual.length, expected.length)
  for (let i = 0; i < actual.length; i++) {
    assert.equal(Number.isNaN(actual[i]), false, `Unexpected NaN at index ${i}`)
    assert.ok(
      Math.abs(actual[i] - expected[i]) <= atol,
      `Mismatch at index ${i}: actual=${actual[i]} vs expected=${expected[i]} (atol=${atol})`
    )
  }
}

describe('native Metal linear algebra, RAG/VLM AI primitives & 16KB zero-copy buffers', { skip: !isMetalAvailable() }, () => {
  it('executes 2D, batched 4D multi-head attention, and float16 matmul accurately and traps mismatched inner dims', () => {
    using a = array([[1, 2, 3], [4, 5, 6]])
    using b = array([[7, 8], [9, 1], [2, 3]])
    using c = matmul(a, b)
    assert.deepEqual(c.shape, [2, 2])
    assert.deepEqual(c.toArray(), [
      [31, 19],
      [85, 55]
    ])

    // 1D dot product
    using v1 = array([1, 2, 3])
    using v2 = array([4, 5, 6])
    assert.equal(dot(v1, v2).item(), 32)

    // Batched 4D multi-head attention shape: [4, 8, 16, 64] @ [4, 8, 64, 16] -> [4, 8, 16, 16]
    using q = ones([4, 8, 16, 64], { dtype: 'float32' })
    using kT = ones([4, 8, 64, 16], { dtype: 'float32' })
    using attnScores = matmul(q, kT)
    assert.deepEqual(attnScores.shape, [4, 8, 16, 16])
    assert.equal(attnScores.toTypedArray()[0], 64)

    // Float16 matmul
    using a16 = a.astype('float16')
    using b16 = b.astype('float16')
    using c16 = matmul(a16, b16)
    assert.equal(c16.dtype, 'float16')
    assertAllClose(Array.from(c16.toFloat32Array()), [31, 19, 85, 55], 1e-2)

    // Incompatible inner dimensions [2, 3] @ [4, 2]
    using badB = ones([4, 2])
    assert.throws(
      () => matmul(a, badB),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
  })

  it('computes numerically stable softmax and logSoftmax even on extreme logits', () => {
    using logits = array([
      [1000.0, 1001.0, 999.0],
      [-1000.0, -1000.0, -1000.0]
    ])

    using probs = softmax(logits, { axis: -1 })
    using logProbs = logSoftmax(logits, { axis: -1 })
    using rowSums = sum(probs, { axis: -1 })

    assertAllClose(Array.from(rowSums.toTypedArray()), [1.0, 1.0], 1e-5)
    assertAllClose(Array.from(probs.toTypedArray()).slice(3), [1 / 3, 1 / 3, 1 / 3], 1e-5)
    assertAllClose(
      Array.from(logProbs.toTypedArray()),
      Array.from(log(probs).toTypedArray()),
      1e-5
    )
  })

  it('normalizes vectors to unit L2 length and returns exact 0s (zero NaNs) for an all-zero vector', () => {
    using x = array([
      [3.0, 4.0, 0.0],
      [0.0, 0.0, 0.0],
      [-1.0, 2.0, -2.0]
    ])
    using normed = l2Normalize(x, { axis: -1 })
    const rows = normed.toArray()

    assertAllClose(rows[0], [0.6, 0.8, 0.0], 1e-6)
    assertAllClose(rows[1], [0.0, 0.0, 0.0], 0)
    assertAllClose(rows[2], [-1 / 3, 2 / 3, -2 / 3], 1e-6)

    // Confirm row norms are [1, 0, 1]
    using lengths = norm(normed, { axis: -1 })
    assertAllClose(Array.from(lengths.toTypedArray()), [1.0, 0.0, 1.0], 1e-6)
  })

  it('computes cosineSimilarity across 1Dx1D, [768] vs [10_000, 768] RAG corpus, 2Dx2D, and { normalized: true }', () => {
    using u = array([1, 2, 3])
    using same = array([2, 4, 6])
    using opp = array([-1, -2, -3])
    using orth = array([3, 0, -1])

    assertAllClose([cosineSimilarity(u, same).item()], [1.0], 1e-6)
    assertAllClose([cosineSimilarity(u, opp).item()], [-1.0], 1e-6)
    assertAllClose([cosineSimilarity(u, orth).item()], [0.0], 1e-6)

    // Realistic RAG retrieval test: 1 query [768] against 10,000 corpus embeddings [10_000, 768]
    const dim = 768
    const numDocs = 10_000
    const queryRaw = new Float32Array(dim)
    const corpusRaw = new Float32Array(numDocs * dim)

    for (let d = 0; d < dim; d++) {
      queryRaw[d] = Math.sin(d * 0.13)
    }
    for (let i = 0; i < numDocs; i++) {
      const base = i * dim
      const phase = (i % 97) * 0.07
      for (let d = 0; d < dim; d++) {
        corpusRaw[base + d] = Math.cos(d * 0.11 + phase)
      }
    }

    // Pure-JS reference on sample rows [0, 42, 999, 9999]
    function jsCosine (rowIdx) {
      let dotProd = 0
      let nA = 0
      let nB = 0
      const offset = rowIdx * dim
      for (let d = 0; d < dim; d++) {
        const qa = queryRaw[d]
        const cb = corpusRaw[offset + d]
        dotProd += qa * cb
        nA += qa * qa
        nB += cb * cb
      }
      return dotProd / (Math.sqrt(nA) * Math.sqrt(nB))
    }

    using qTensor = array(queryRaw, [dim])
    using cTensor = array(corpusRaw, [numDocs, dim])
    using scores = cosineSimilarity(qTensor, cTensor)
    assert.deepEqual(scores.shape, [numDocs])

    const gpuScores = scores.toTypedArray()
    for (const sampleIdx of [0, 42, 999, 9999]) {
      assertAllClose([gpuScores[sampleIdx]], [jsCosine(sampleIdx)], 1e-5)
    }

    // Pre-normalized fast path parity
    using qNorm = l2Normalize(qTensor)
    using cNorm = l2Normalize(cTensor)
    using fastScores = cosineSimilarity(qNorm, cNorm, { normalized: true })
    assertAllClose(
      Array.from(fastScores.toTypedArray()).slice(0, 128),
      Array.from(gpuScores).slice(0, 128),
      1e-5
    )
  })

  it('returns topK { values, indices } in strictly descending order across k=1, k<N, k=N, negatives, and uint8', () => {
    const raw = [-3.5, 12.0, 0.5, 42.0, -100.0, 12.0, 7.25]
    using arr = array(raw)

    // General 1 < k < N
    {
      const { values, indices } = topK(arr, 4)
      using v = values
      using idx = indices
      const vOut = Array.from(v.toTypedArray())
      const iOut = Array.from(idx.toTypedArray())
      assertAllClose(vOut, [42.0, 12.0, 12.0, 7.25])
      for (let j = 0; j < 4; j++) {
        assert.equal(raw[iOut[j]], vOut[j])
        if (j > 0) assert.ok(vOut[j - 1] >= vOut[j])
      }
    }

    // k === 1
    {
      const { values, indices } = topK(arr, 1)
      using v = values
      using idx = indices
      assert.deepEqual(v.toArray(), [42.0])
      assert.deepEqual(idx.toArray(), [3])
    }

    // k === length
    {
      const { values, indices } = topK(arr, raw.length)
      using v = values
      using idx = indices
      assertAllClose(Array.from(v.toTypedArray()), [42.0, 12.0, 12.0, 7.25, 0.5, -3.5, -100.0])
      assert.equal(idx.shape[0], raw.length)
    }

    // Unsigned uint8 (verifying no unsigned negation wraparound!)
    {
      using u8 = array(new Uint8Array([10, 250, 0, 128, 255]), [5])
      const { values, indices } = topK(u8, 3)
      using v = values
      using idx = indices
      assert.deepEqual(Array.from(v.toTypedArray()), [255, 250, 128])
      assert.deepEqual(Array.from(idx.toTypedArray()), [4, 1, 3])
    }

    // Batched 2D topK along axis -1
    {
      using batch = array([
        [1.0, 9.0, 3.0, 5.0],
        [-8.0, -2.0, -5.0, -1.0]
      ])
      const { values, indices } = topK(batch, 2, { axis: -1 })
      using v = values
      using idx = indices
      assert.deepEqual(v.toArray(), [
        [9.0, 5.0],
        [-1.0, -2.0]
      ])
      assert.deepEqual(idx.toArray(), [
        [1, 3],
        [3, 1]
      ])
    }
  })

  it('ignores padded garbage (99999.0 and NaN) in meanPool with jagged attention masks and slices clsPool', () => {
    const mask = [
      [1, 1, 1, 0, 0],
      [1, 1, 0, 0, 0]
    ]

    using cleanHidden = array([
      [[1, 2], [3, 4], [5, 6], [0, 0], [0, 0]],
      [[10, 20], [30, 40], [0, 0], [0, 0], [0, 0]]
    ])
    using dirtyHidden = array([
      [[1, 2], [3, 4], [5, 6], [99999.0, -99999.0], [NaN, Infinity]],
      [[10, 20], [30, 40], [99999.0, 99999.0], [-Infinity, NaN], [424242.0, 12345.0]]
    ])

    using pooledClean = meanPool(cleanHidden, mask)
    using pooledDirty = meanPool(dirtyHidden, mask)

    assert.deepEqual(pooledClean.shape, [2, 2])
    assert.deepEqual(pooledDirty.shape, [2, 2])
    assertAllClose(Array.from(pooledClean.toTypedArray()), [3, 4, 20, 30])
    assertAllClose(Array.from(pooledDirty.toTypedArray()), [3, 4, 20, 30])

    using cls = clsPool(dirtyHidden)
    assert.deepEqual(cls.shape, [2, 2])
    assertAllClose(Array.from(cls.toTypedArray()), [1, 2, 10, 20])
  })

  it('preprocesses RGBA Uint8Array pixels into normalized NCHW and NHWC VLM image tensors on GPU', () => {
    // 2x2 RGBA image: [R, G, B, A] — alpha channel 123/77 must be stripped!
    const rgba = new Uint8Array([
      255, 0, 0, 123,
      0, 255, 0, 77,
      0, 0, 255, 255,
      255, 255, 255, 0
    ])
    const mean = [0.5, 0.5, 0.5]
    const std = [0.5, 0.5, 0.5] // maps 0 -> -1.0, 255 -> +1.0

    using nchw = prepareImageTensor(rgba, { width: 2, height: 2, mean, std, layout: 'NCHW' })
    assert.deepEqual(nchw.shape, [1, 3, 2, 2])
    // Channel 0 (Red): [[1, -1], [-1, 1]], Channel 1 (Green): [[-1, 1], [-1, 1]], Channel 2 (Blue): [[-1, -1], [1, 1]]
    assertAllClose(
      Array.from(nchw.toTypedArray()),
      [1, -1, -1, 1, -1, 1, -1, 1, -1, -1, 1, 1],
      1e-5
    )

    using nhwc = prepareImageTensor(rgba, { width: 2, height: 2, mean, std, layout: 'NHWC' })
    assert.deepEqual(nhwc.shape, [1, 2, 2, 3])
    assertAllClose(
      Array.from(nhwc.toTypedArray()),
      [1, -1, -1, -1, 1, -1, -1, -1, 1, 1, 1, 1],
      1e-5
    )
  })

  it('allocates 16KB page-aligned Float32Array for zero-copy Metal sharing and falls back safely when unaligned', () => {
    const aligned = createAlignedFloat32Array(4096) // 4096 * 4 = 16,384 bytes (1 Apple Silicon page)
    for (let i = 0; i < 4096; i++) aligned[i] = (i % 64 === Math.floor(i / 64)) ? 2.0 : 0.0

    using zcMat = fromBufferZeroCopy(aligned, [64, 64])
    if (aligned.isPageAligned) {
      assert.equal(zcMat.isZeroCopy, true, 'Expected 16KB page-aligned buffer to bind zero-copy to Metal')
    }
    using vec = arange(0, 64, 1, { dtype: 'float32' })
    using prod = matmul(zcMat, vec)
    assertAllClose(Array.from(prod.toTypedArray()), Array.from({ length: 64 }, (_, i) => i * 2.0))

    // Unaligned 100-float buffer (400 bytes, not multiple of 16,384) falls back cleanly to safe copy
    const unaligned = new Float32Array(100).fill(3.5)
    using fallback = fromBufferZeroCopy(unaligned, [10, 10])
    assert.equal(fallback.isZeroCopy, false)
    assert.equal(fallback.toTypedArray()[0], 3.5)
  })
})
