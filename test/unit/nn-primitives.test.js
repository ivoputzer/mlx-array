import { describe, it, mock, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import driver from '../../driver.js'
import { DTYPE_TO_CODE } from '../../lib/dtype.js'
import {
  MLXError,
  ERR_CODES,
  zeros,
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

function installNNMock () {
  const handles = new Map()
  const calls = []
  let nextId = 1

  const make = (shape, dtypeCode = DTYPE_TO_CODE.float32) => {
    const h = { id: nextId++ }
    handles.set(h, { alive: true, shape: [...shape], dtypeCode })
    return h
  }

  const live = h => {
    const e = handles.get(h)
    if (!e || !e.alive) {
      const err = new Error('Disposed')
      err.code = 'MLX_ERR_DISPOSED'
      throw err
    }
    return e
  }

  const countAlive = () => [...handles.values()].filter(e => e.alive).length

  mock.method(driver, 'freeArray', h => {
    const e = handles.get(h)
    if (!e || !e.alive) return false
    e.alive = false
    return true
  })
  mock.method(driver, 'arrayShape', h => [...live(h).shape])
  mock.method(driver, 'arrayDtype', h => live(h).dtypeCode)
  mock.method(driver, 'arraySize', h => live(h).shape.reduce((a, b) => a * b, 1))
  mock.method(driver, 'arrayItemsize', () => 4)
  mock.method(driver, 'arrayNbytes', h => live(h).shape.reduce((a, b) => a * b, 1) * 4)

  mock.method(driver, 'zeros', (s, c) => make(Array.from(s), c))
  mock.method(driver, 'fromTypedArray', (_v, s, _sc, tc) => make(Array.from(s), tc))
  mock.method(driver, 'fromScalarFloat', (_v, c) => make([], c))
  mock.method(driver, 'fromScalarInt', (_v, c) => make([], c))
  mock.method(driver, 'fromScalarBool', (_v, c) => make([], c))
  mock.method(driver, 'astype', (h, tc) => make(live(h).shape, tc))

  mock.method(driver, 'square', h => make(live(h).shape, live(h).dtypeCode))
  mock.method(driver, 'rsqrt', h => make(live(h).shape, live(h).dtypeCode))
  mock.method(driver, 'sum', (h, axes, keepDims) => {
    const s = [...live(h).shape]
    if (!axes) return make(keepDims ? s.map(() => 1) : [], live(h).dtypeCode)
    const axSet = new Set(Array.from(axes))
    const out = []
    for (let i = 0; i < s.length; i++) {
      if (axSet.has(i)) {
        if (keepDims) out.push(1)
      } else {
        out.push(s[i])
      }
    }
    return make(out, live(h).dtypeCode)
  })
  for (const binOp of ['mul', 'div', 'sub', 'add', 'maximum', 'greater']) {
    mock.method(driver, binOp, (aH, bH) => {
      const aS = live(aH).shape
      const bS = live(bH).shape
      const outRank = Math.max(aS.length, bS.length)
      const out = []
      for (let i = 0; i < outRank; i++) {
        const da = aS[aS.length - 1 - i] ?? 1
        const db = bS[bS.length - 1 - i] ?? 1
        out.unshift(Math.max(da, db))
      }
      return make(out, binOp === 'greater' ? DTYPE_TO_CODE.bool : live(aH).dtypeCode)
    })
  }
  mock.method(driver, 'where', (_c, xH, yH) => {
    const xS = live(xH).shape
    const yS = live(yH).shape
    return make(xS.length >= yS.length ? xS : yS, live(xH).dtypeCode)
  })
  mock.method(driver, 'transpose', (h, axes) => {
    const s = live(h).shape
    return make(axes ? Array.from(axes).map(i => s[i]) : [...s].reverse(), live(h).dtypeCode)
  })
  mock.method(driver, 'expandDims', (h, axes) => {
    const s = [...live(h).shape]
    for (const ax of Array.from(axes).sort((a, b) => a - b)) s.splice(ax, 0, 1)
    return make(s, live(h).dtypeCode)
  })
  mock.method(driver, 'squeeze', (h, axes) => {
    const s = live(h).shape
    const axList = axes ? Array.from(axes) : null
    return make(axList ? s.filter((_, i) => !axList.includes(i)) : s.filter(d => d !== 1), live(h).dtypeCode)
  })
  mock.method(driver, 'slice', (h, start, stop) => {
    const out = Array.from(stop).map((e, i) => e - start[i])
    return make(out, live(h).dtypeCode)
  })
  mock.method(driver, 'matmul', (aH, bH) => {
    const aS = live(aH).shape
    const bS = live(bH).shape
    calls.push({ op: 'matmul', aS, bS })
    if (aS.length === 1 && bS.length === 1) return make([])
    if (aS.length === 2 && bS.length === 1) return make([aS[0]])
    if (aS.length === 1 && bS.length === 2) return make([bS[0]])
    return make([...aS.slice(0, -1), bS[bS.length - 1]])
  })
  mock.method(driver, 'softmax', (h, axes, precise) => {
    calls.push({ op: 'softmax', axes: axes ? Array.from(axes) : null, precise })
    return make(live(h).shape)
  })
  mock.method(driver, 'logSoftmax', (h, axes) => {
    calls.push({ op: 'logSoftmax', axes: axes ? Array.from(axes) : null })
    return make(live(h).shape)
  })
  mock.method(driver, 'topK', (h, k, axis) => {
    const s = [...live(h).shape]
    s[axis] = k
    return { values: make(s), indices: make(s, DTYPE_TO_CODE.int32) }
  })
  mock.method(driver, 'allocateAlignedBuffer', byteLen => ({
    buffer: new ArrayBuffer(Math.max(16384, byteLen)),
    isPageAligned: true,
    byteLength: byteLen,
    alignedByteLength: Math.max(16384, byteLen)
  }))
  mock.method(driver, 'fromBufferZeroCopy', (_ta, shapeInt32, code) => ({
    handle: make(Array.from(shapeInt32), code),
    isZeroCopy: true
  }))

  return { handles, calls, countAlive }
}

describe('AI / RAG / VLM primitives & zero-copy buffer unit tests (mocked driver)', () => {
  afterEach(() => {
    mock.restoreAll()
  })

  it('runs l2Normalize, cosineSimilarity, meanPool, clsPool, and prepareImageTensor inside tidy() with zero leaked intermediates', () => {
    const { countAlive } = installNNMock()

    // 1. l2Normalize creates 4+ intermediates internally; only 1 output may survive!
    using emb = zeros([8, 768])
    let baseline = countAlive()
    const normed = l2Normalize(emb)
    assert.deepEqual(normed.shape, [8, 768])
    assert.equal(countAlive(), baseline + 1, 'l2Normalize leaked intermediate handles')
    normed.dispose()

    // 2. cosineSimilarity (1D query vs 2D corpus -> [N])
    using query = zeros([768])
    using corpus = zeros([100, 768])
    baseline = countAlive()
    const sims = cosineSimilarity(query, corpus)
    assert.deepEqual(sims.shape, [100])
    assert.equal(countAlive(), baseline + 1, 'cosineSimilarity leaked intermediate handles')
    sims.dispose()

    // 3. cosineSimilarity ({ normalized: true } fast path on 2D x 2D -> [M, N])
    using queries = zeros([4, 768])
    baseline = countAlive()
    const simMat = cosineSimilarity(queries, corpus, { normalized: true })
    assert.deepEqual(simMat.shape, [4, 100])
    assert.equal(countAlive(), baseline + 1, 'cosineSimilarity (2Dx2D) leaked intermediate handles')
    simMat.dispose()

    // 4. meanPool with attention mask [Batch, SeqLen]
    using hidden = zeros([2, 16, 768])
    baseline = countAlive()
    const pooled = meanPool(hidden, [
      new Array(16).fill(1),
      [1, 1, 1, ...new Array(13).fill(0)]
    ])
    assert.deepEqual(pooled.shape, [2, 768])
    assert.equal(countAlive(), baseline + 1, 'meanPool leaked intermediate handles')
    pooled.dispose()

    // 5. clsPool
    baseline = countAlive()
    const cls = clsPool(hidden)
    assert.deepEqual(cls.shape, [2, 768])
    assert.equal(countAlive(), baseline + 1, 'clsPool leaked intermediate handles')
    cls.dispose()

    // 6. prepareImageTensor (RGBA Uint8Array -> [1, 3, 224, 224] float16)
    const rgba = new Uint8Array(224 * 224 * 4)
    baseline = countAlive()
    const imgTensor = prepareImageTensor(rgba, {
      width: 224,
      height: 224,
      layout: 'NCHW',
      dtype: 'float16'
    })
    assert.deepEqual(imgTensor.shape, [1, 3, 224, 224])
    assert.equal(imgTensor.dtype, 'float16')
    assert.equal(countAlive(), baseline + 1, 'prepareImageTensor leaked intermediate handles')
    imgTensor.dispose()
  })

  it('validates dimension mismatches and out-of-bounds parameters across AI primitives', () => {
    installNNMock()

    using v768 = zeros([768])
    using v1024 = zeros([1024])
    using t3d = zeros([2, 4, 768])
    using s0 = zeros([])

    assert.throws(
      () => cosineSimilarity(v768, v1024),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => cosineSimilarity(t3d, v768),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => matmul(s0, v768),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )

    // dot on 0D scalar routes to elementwise mul
    using d = dot(s0, v768)
    assert.deepEqual(d.shape, [768])

    // topK bounds validation
    assert.throws(
      () => topK(v768, 0),
      err => err instanceof MLXError && err.code === ERR_CODES.OUT_OF_BOUNDS
    )
    assert.throws(
      () => topK(v768, 769),
      err => err instanceof MLXError && err.code === ERR_CODES.OUT_OF_BOUNDS
    )
    assert.throws(
      () => topK(s0, 1),
      err => err instanceof MLXError && err.code === ERR_CODES.OUT_OF_BOUNDS
    )

    const { values, indices } = topK(v768, 5)
    assert.deepEqual(values.shape, [5])
    assert.deepEqual(indices.shape, [5])
    values.dispose()
    indices.dispose()

    // meanPool mask mismatch
    assert.throws(
      () => meanPool(t3d, [[1, 1]]),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )

    // softmax & logSoftmax default axis normalization
    using sm = softmax(t3d)
    using lsm = logSoftmax(t3d, { axis: 1 })
    assert.deepEqual(sm.shape, [2, 4, 768])
    assert.deepEqual(lsm.shape, [2, 4, 768])
  })

  it('validates createAlignedFloat32Array and fromBufferZeroCopy inputs', () => {
    installNNMock()

    const aligned = createAlignedFloat32Array(4096)
    assert.ok(aligned instanceof Float32Array)
    assert.equal(aligned.length, 4096)
    assert.equal(aligned.isPageAligned, true)

    using zc = fromBufferZeroCopy(aligned, [64, 64])
    assert.equal(zc.isZeroCopy, true)
    assert.deepEqual(zc.shape, [64, 64])

    assert.throws(
      () => fromBufferZeroCopy(new Float64Array(16), [4, 4]),
      err => err instanceof MLXError && err.code === ERR_CODES.FLOAT64_UNSUPPORTED
    )
    assert.throws(
      () => fromBufferZeroCopy(new Int32Array(16), [4, 4], { dtype: 'float32' }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE
    )
  })
})
