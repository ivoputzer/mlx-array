import { describe, it, mock, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import driver from '../../driver.js'
import { DTYPE_TO_CODE } from '../../lib/dtype.js'
import {
  randomSeed,
  randomKey,
  randomSplit,
  randomUniform,
  randomNormal,
  randomBernoulli,
  randomRandint,
  randomCategorical,
  sampleLogits
} from '../../lib/random.js'
import {
  MLXError,
  ERR_CODES,
  tidy,
  asyncTidy,
  zeros
} from '../../index.js'

function broadcastShapes (a, b) {
  const rank = Math.max(a.length, b.length)
  const out = new Array(rank)
  for (let i = 0; i < rank; i++) {
    const da = a[a.length - 1 - i] ?? 1
    const db = b[b.length - 1 - i] ?? 1
    if (da !== db && da !== 1 && db !== 1) {
      const err = new Error('Broadcast shape mismatch')
      err.code = 'MLX_ERR_SHAPE_MISMATCH'
      throw err
    }
    out[rank - 1 - i] = Math.max(da, db)
  }
  return out
}

function installRandomMock () {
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
  mock.method(driver, 'astype', (h, tc) => {
    calls.push({ op: 'astype', targetCode: tc })
    return make(live(h).shape, tc)
  })

  for (const binOp of ['mul', 'less', 'greaterEqual']) {
    mock.method(driver, binOp, (aH, bH) => {
      const aE = live(aH)
      const bE = live(bH)
      const outShape = broadcastShapes(aE.shape, bE.shape)
      const outCode = (binOp === 'less' || binOp === 'greaterEqual') ? DTYPE_TO_CODE.bool : aE.dtypeCode
      return make(outShape, outCode)
    })
  }

  mock.method(driver, 'where', (cH, xH, yH) => {
    const cE = live(cH)
    const xE = live(xH)
    const yE = live(yH)
    const outShape = broadcastShapes(cE.shape, broadcastShapes(xE.shape, yE.shape))
    return make(outShape, xE.dtypeCode)
  })

  mock.method(driver, 'max', (h, axes, keepDims) => {
    const e = live(h)
    if (!axes) return make(keepDims ? e.shape.map(() => 1) : [], e.dtypeCode)
    const axSet = new Set(Array.from(axes))
    const out = []
    for (let i = 0; i < e.shape.length; i++) {
      if (axSet.has(i)) {
        if (keepDims) out.push(1)
      } else {
        out.push(e.shape[i])
      }
    }
    return make(out, e.dtypeCode)
  })

  mock.method(driver, 'softmax', (h, axes, precise) => {
    const e = live(h)
    calls.push({ op: 'softmax', axes: axes ? Array.from(axes) : null, precise })
    return make(e.shape, e.dtypeCode)
  })

  mock.method(driver, 'argmax', (h, axis, keepDims) => {
    const e = live(h)
    calls.push({ op: 'argmax', axis, keepDims })
    if (axis === null) return make(keepDims ? e.shape.map(() => 1) : [], DTYPE_TO_CODE.uint32)
    const out = e.shape.filter((_, i) => i !== axis)
    if (keepDims) out.splice(axis, 0, 1)
    return make(out, DTYPE_TO_CODE.uint32)
  })

  // Random C exports on driver (define via direct assignment if addon wasn't rebuilt yet, then mock.method)
  const defineAndMock = (name, fn) => {
    if (typeof driver[name] !== 'function') {
      driver[name] = () => {}
    }
    mock.method(driver, name, fn)
  }

  defineAndMock('randomSeed', seed => {
    calls.push({ op: 'randomSeed', seed })
  })

  defineAndMock('randomKey', seed => {
    calls.push({ op: 'randomKey', seed })
    return make([2], DTYPE_TO_CODE.uint32)
  })

  defineAndMock('randomSplit', (keyH, num) => {
    live(keyH)
    calls.push({ op: 'randomSplit', num })
    return Array.from({ length: num }, () => make([2], DTYPE_TO_CODE.uint32))
  })

  defineAndMock('randomUniform', (shapeInt32, lowH, highH, dtypeCode, keyH) => {
    const lowE = live(lowH)
    const highE = live(highH)
    if (keyH !== null) live(keyH)
    calls.push({
      op: 'randomUniform',
      shape: Array.from(shapeInt32),
      lowDtype: lowE.dtypeCode,
      highDtype: highE.dtypeCode,
      dtypeCode,
      hasKey: keyH !== null
    })
    return make(Array.from(shapeInt32), dtypeCode)
  })

  defineAndMock('randomNormal', (shapeInt32, dtypeCode, loc, scale, keyH) => {
    if (keyH !== null) live(keyH)
    calls.push({
      op: 'randomNormal',
      shape: Array.from(shapeInt32),
      dtypeCode,
      loc,
      scale,
      hasKey: keyH !== null
    })
    return make(Array.from(shapeInt32), dtypeCode)
  })

  defineAndMock('randomNormalBroadcast', (shapeInt32, dtypeCode, locH, scaleH, keyH) => {
    if (locH !== null) live(locH)
    if (scaleH !== null) live(scaleH)
    if (keyH !== null) live(keyH)
    calls.push({
      op: 'randomNormalBroadcast',
      shape: Array.from(shapeInt32),
      dtypeCode,
      hasKey: keyH !== null
    })
    return make(Array.from(shapeInt32), dtypeCode)
  })

  defineAndMock('randomBernoulli', (pH, shapeInt32, keyH) => {
    const pE = live(pH)
    if (keyH !== null) live(keyH)
    calls.push({
      op: 'randomBernoulli',
      pShape: [...pE.shape],
      shape: Array.from(shapeInt32),
      hasKey: keyH !== null
    })
    return make(Array.from(shapeInt32), DTYPE_TO_CODE.bool)
  })

  defineAndMock('randomRandint', (lowH, highH, shapeInt32, dtypeCode, keyH) => {
    const lowE = live(lowH)
    const highE = live(highH)
    if (keyH !== null) live(keyH)
    calls.push({
      op: 'randomRandint',
      lowDtype: lowE.dtypeCode,
      highDtype: highE.dtypeCode,
      shape: Array.from(shapeInt32),
      dtypeCode,
      hasKey: keyH !== null
    })
    return make(Array.from(shapeInt32), dtypeCode)
  })

  defineAndMock('randomCategorical', (logitsH, axis, keyH) => {
    const lE = live(logitsH)
    if (keyH !== null) live(keyH)
    calls.push({ op: 'randomCategorical', axis, hasKey: keyH !== null })
    const out = lE.shape.filter((_, i) => i !== axis)
    return make(out, DTYPE_TO_CODE.uint32)
  })

  defineAndMock('randomCategoricalNumSamples', (logitsH, axis, numSamples, keyH) => {
    const lE = live(logitsH)
    if (keyH !== null) live(keyH)
    calls.push({ op: 'randomCategoricalNumSamples', axis, numSamples, hasKey: keyH !== null })
    const out = lE.shape.filter((_, i) => i !== axis)
    out.push(numSamples)
    return make(out, DTYPE_TO_CODE.uint32)
  })

  defineAndMock('randomCategoricalShape', (logitsH, axis, shapeInt32, keyH) => {
    live(logitsH)
    if (keyH !== null) live(keyH)
    calls.push({ op: 'randomCategoricalShape', axis, shape: Array.from(shapeInt32), hasKey: keyH !== null })
    return make(Array.from(shapeInt32), DTYPE_TO_CODE.uint32)
  })

  defineAndMock('randomTopKMask', (logitsH, k) => {
    const lE = live(logitsH)
    calls.push({ op: 'randomTopKMask', k })
    return make(lE.shape, lE.dtypeCode)
  })

  defineAndMock('randomTopPFilter', (logitsH, topP) => {
    const lE = live(logitsH)
    calls.push({ op: 'randomTopPFilter', topP })
    return {
      sortedLogits: make(lE.shape, lE.dtypeCode),
      sortedIndices: make(lE.shape, DTYPE_TO_CODE.uint32)
    }
  })

  defineAndMock('randomTakeSortedTokens', (sortedIdxH, sampledIdxH) => {
    live(sortedIdxH)
    const sE = live(sampledIdxH)
    calls.push({ op: 'randomTakeSortedTokens' })
    return make(sE.shape, DTYPE_TO_CODE.uint32)
  })

  return { handles, calls, countAlive }
}

describe('PRNG & On-GPU token sampler unit tests (mocked driver)', () => {
  afterEach(() => {
    mock.restoreAll()
  })

  it('validates randomSeed and randomKey BigInt/number seeds and rejects invalid seeds', () => {
    const { calls, countAlive } = installRandomMock()

    randomSeed(0)
    randomSeed(42)
    randomSeed(Number.MAX_SAFE_INTEGER)
    randomSeed(0n)
    randomSeed(0xffffffffffffffffn)

    assert.equal(calls.filter(c => c.op === 'randomSeed').length, 5)
    assert.equal(calls[4].seed, 0xffffffffffffffffn)

    using k1 = randomKey(123)
    using k2 = randomKey(0xdeadbeefcafebaben)
    assert.deepEqual(k1.shape, [2])
    assert.equal(k1.dtype, 'uint32')
    assert.deepEqual(k2.shape, [2])
    assert.equal(k2.dtype, 'uint32')

    const badSeeds = [
      NaN,
      Infinity,
      -Infinity,
      -1,
      3.14,
      Number.MAX_SAFE_INTEGER + 1,
      -1n,
      0x10000000000000000n,
      '42',
      null,
      undefined,
      {}
    ]

    for (const bad of badSeeds) {
      assert.throws(
        () => randomSeed(bad),
        err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG,
        `Expected randomSeed(${String(bad)}) to throw MLX_ERR_INVALID_ARG`
      )
      assert.throws(
        () => randomKey(bad),
        err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG,
        `Expected randomKey(${String(bad)}) to throw MLX_ERR_INVALID_ARG`
      )
    }

    assert.equal(countAlive(), 2)
  })

  it('splits PRNG keys into [2] uint32 arrays with zero leaked intermediates and validates key/num', () => {
    const { countAlive } = installRandomMock()

    using baseKey = randomKey(7)
    const baseline = countAlive()

    const [a, b] = randomSplit(baseKey)
    assert.deepEqual(a.shape, [2])
    assert.deepEqual(b.shape, [2])
    assert.equal(a.dtype, 'uint32')
    assert.equal(b.dtype, 'uint32')
    assert.equal(countAlive(), baseline + 2)
    a.dispose()
    b.dispose()

    const [only] = randomSplit(baseKey, 1)
    assert.deepEqual(only.shape, [2])
    assert.equal(countAlive(), baseline + 1)
    only.dispose()

    const many = randomSplit(baseKey, 4)
    assert.equal(many.length, 4)
    assert.equal(countAlive(), baseline + 4)
    for (const k of many) {
      assert.deepEqual(k.shape, [2])
      assert.equal(k.dtype, 'uint32')
      k.dispose()
    }
    assert.equal(countAlive(), baseline)

    // Key validation: wrong dtype, wrong shape, disposed, non-MLXArray, bad num
    using floatKey = zeros([2], { dtype: 'float32' })
    using badShapeKey = zeros([3], { dtype: 'uint32' })
    const disposedKey = randomKey(99)
    disposedKey.dispose()

    assert.throws(
      () => randomSplit(floatKey),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE
    )
    assert.throws(
      () => randomSplit(badShapeKey),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => randomSplit(disposedKey),
      err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
    )
    assert.throws(
      () => randomSplit('not-a-key'),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE
    )
    assert.throws(
      () => randomSplit(baseKey, 0),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => randomSplit(baseKey, 2.5),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
  })

  it('dispatches distributions, coerces & disposes temporary JS scalars, and validates options', () => {
    const { calls, countAlive } = installRandomMock()
    using key = randomKey(101)
    const baseline = countAlive()

    // 1. randomUniform: scalar & MLXArray bounds, zero leaked scalar handles
    {
      using u0 = randomUniform()
      assert.deepEqual(u0.shape, [])
      assert.equal(u0.dtype, 'float32')

      using u16 = randomUniform([4, 8], { low: -2, high: 3, dtype: 'float16', key })
      assert.deepEqual(u16.shape, [4, 8])
      assert.equal(u16.dtype, 'float16')
      assert.equal(countAlive(), baseline + 2, 'randomUniform leaked temporary scalar handles')

      using loArr = zeros([1, 8], { dtype: 'float32' })
      using uArr = randomUniform([4, 8], { low: loArr, high: 5 })
      assert.deepEqual(uArr.shape, [4, 8])
      assert.equal(countAlive(), baseline + 4)

      assert.throws(
        () => randomUniform([2], { dtype: 'float64' }),
        err => err instanceof MLXError && err.code === ERR_CODES.FLOAT64_UNSUPPORTED
      )
      assert.throws(
        () => randomUniform([2], { dtype: 'int32' }),
        err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE
      )
      assert.throws(
        () => randomUniform([2], { low: NaN }),
        err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
      )
    }
    assert.equal(countAlive(), baseline)

    // 2. randomNormal: scalar vs broadcast dispatch
    {
      using nScalar = randomNormal([2, 3], { loc: 1.5, scale: 0.5, dtype: 'bfloat16', key })
      assert.deepEqual(nScalar.shape, [2, 3])
      assert.equal(nScalar.dtype, 'bfloat16')
      assert.equal(calls[calls.length - 1].op, 'randomNormal')

      using locTensor = zeros([3], { dtype: 'float32' })
      using nBcast = randomNormal([2, 3], { loc: locTensor, scale: 2.0 })
      assert.deepEqual(nBcast.shape, [2, 3])
      assert.equal(calls[calls.length - 1].op, 'randomNormalBroadcast')
      // Only key + nScalar + locTensor + nBcast should be alive (temporary scale scalar disposed!)
      assert.equal(countAlive(), baseline + 3, 'randomNormalBroadcast leaked temporary scalar handle')

      assert.throws(
        () => randomNormal([2], { scale: -1 }),
        err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
      )
    }
    assert.equal(countAlive(), baseline)

    // 3. randomBernoulli: default p.shape vs explicit shape
    {
      using bDefault = randomBernoulli()
      assert.deepEqual(bDefault.shape, [])
      assert.equal(bDefault.dtype, 'bool')

      using pMat = zeros([3, 5], { dtype: 'float32' })
      using bFromP = randomBernoulli(pMat, { key })
      assert.deepEqual(bFromP.shape, [3, 5])
      assert.equal(bFromP.dtype, 'bool')

      using bExplicit = randomBernoulli(0.25, { shape: [2, 3, 5] })
      assert.deepEqual(bExplicit.shape, [2, 3, 5])
      assert.equal(countAlive(), baseline + 4, 'randomBernoulli leaked temporary scalar p')

      using badIntP = zeros([3], { dtype: 'int32' })
      assert.throws(
        () => randomBernoulli(badIntP),
        err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE
      )
    }
    assert.equal(countAlive(), baseline)

    // 4. randomRandint: integer bounds (including uint8 high=256 preserved in int32), BigInt, validation
    {
      using ri = randomRandint(0, 256, [16], { dtype: 'uint8', key })
      assert.deepEqual(ri.shape, [16])
      assert.equal(ri.dtype, 'uint8')
      const lastCall = calls[calls.length - 1]
      assert.equal(lastCall.op, 'randomRandint')
      assert.equal(lastCall.highDtype, DTYPE_TO_CODE.int32)
      assert.equal(countAlive(), baseline + 1, 'randomRandint leaked temporary scalar bounds')

      using ri64 = randomRandint(-10000000000n, 10000000000n, [4], { dtype: 'int64' })
      assert.equal(ri64.dtype, 'int64')
      assert.equal(countAlive(), baseline + 2)

      assert.throws(
        () => randomRandint(5, 5, [4]),
        err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
      )
      assert.throws(
        () => randomRandint(0, 1.5, [4]),
        err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
      )
      assert.throws(
        () => randomRandint(0, 10, [4], { dtype: 'float32' }),
        err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE
      )
      assert.throws(
        () => randomRandint(0, 2, [4], { dtype: 'bool' }),
        err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE
      )
    }
    assert.equal(countAlive(), baseline)

    // 5. randomCategorical: 3 dispatch modes + validation
    {
      using logits = zeros([4, 32], { dtype: 'float32' })
      using c1 = randomCategorical(logits, { key })
      assert.deepEqual(c1.shape, [4])
      assert.equal(c1.dtype, 'uint32')
      assert.equal(calls[calls.length - 1].op, 'randomCategorical')

      using cNum = randomCategorical(logits, { axis: -1, numSamples: 5, key })
      assert.deepEqual(cNum.shape, [4, 5])
      assert.equal(calls[calls.length - 1].op, 'randomCategoricalNumSamples')

      using cShape = randomCategorical(logits, { shape: [2, 4], key })
      assert.deepEqual(cShape.shape, [2, 4])
      assert.equal(calls[calls.length - 1].op, 'randomCategoricalShape')

      assert.throws(
        () => randomCategorical(logits, { numSamples: 2, shape: [2, 4] }),
        err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
      )
      using scalarLogits = zeros([])
      assert.throws(
        () => randomCategorical(scalarLogits),
        err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
      )
    }
    assert.equal(countAlive(), baseline)
  })

  it('validates sampleLogits fast-paths, full filter composition, and zero leaked intermediates', () => {
    const { calls, countAlive } = installRandomMock()
    using key = randomKey(2026)
    using logits1d = zeros([1000], { dtype: 'float32' })
    using logits2d = zeros([4, 32000], { dtype: 'float16' })
    const baseline = countAlive()

    // 1. Greedy fast-path (temperature: 0) -> direct argmax, matching uint32 output shape & dtype
    calls.length = 0
    const greedy1d = sampleLogits(logits1d, { temperature: 0 })
    assert.deepEqual(greedy1d.shape, [])
    assert.equal(greedy1d.dtype, 'uint32')
    assert.deepEqual(calls.map(c => c.op), ['argmax'])
    assert.equal(countAlive(), baseline + 1)
    greedy1d.dispose()

    // 2. Full composed pipeline: float16 -> float32 cast + temperature + topK + minP + topP
    calls.length = 0
    const sampled = sampleLogits(logits2d, {
      temperature: 0.7,
      topK: 50,
      minP: 0.05,
      topP: 0.9,
      key
    })
    assert.deepEqual(sampled.shape, [4])
    assert.equal(sampled.dtype, 'uint32')
    assert.equal(countAlive(), baseline + 1, 'sampleLogits leaked intermediate tensors outside tidy()')
    assert.ok(calls.some(c => c.op === 'astype' && c.targetCode === DTYPE_TO_CODE.float32))
    assert.ok(calls.some(c => c.op === 'randomTopKMask' && c.k === 50))
    assert.ok(calls.some(c => c.op === 'softmax'))
    assert.ok(calls.some(c => c.op === 'randomTopPFilter' && c.topP === 0.9))
    assert.ok(calls.some(c => c.op === 'randomCategorical' && c.hasKey === true))
    assert.ok(calls.some(c => c.op === 'randomTakeSortedTokens'))
    sampled.dispose()

    // 3. Validation errors
    assert.throws(
      () => sampleLogits(logits2d, { temperature: -0.1 }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => sampleLogits(logits2d, { topK: -1 }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => sampleLogits(logits2d, { topK: 1.5 }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => sampleLogits(logits2d, { topP: 0 }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => sampleLogits(logits2d, { topP: 1.1 }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => sampleLogits(logits2d, { minP: -0.01 }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => sampleLogits(logits2d, { minP: 1.01 }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    using badKey = zeros([2], { dtype: 'int32' })
    assert.throws(
      () => sampleLogits(logits2d, { temperature: 0, key: badKey }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE
    )
  })

  it('tracks random keys, split arrays, distributions, and sampleLogits inside tidy() and asyncTidy()', async () => {
    const { countAlive } = installRandomMock()
    assert.equal(countAlive(), 0)

    const kept = tidy(() => {
      const root = randomKey(1)
      const [k1, k2, k3] = randomSplit(root, 3)
      const logits = randomNormal([2, 16], { key: k1 })
      const _unused = randomUniform([2, 16], { key: k2 })
      assert.ok(_unused)
      return sampleLogits(logits, { temperature: 0.8, topK: 4, topP: 0.85, key: k3 })
    })

    assert.equal(countAlive(), 1, 'tidy() should dispose all PRNG intermediates except returned token tensor')
    kept.dispose()
    assert.equal(countAlive(), 0)

    const asyncKept = await asyncTidy(async () => {
      const root = randomKey(2)
      const [k1, k2] = randomSplit(root)
      await Promise.resolve()
      const probs = randomUniform([4], { key: k1 })
      return randomBernoulli(probs, { key: k2 })
    })

    assert.equal(countAlive(), 1, 'asyncTidy() should dispose all PRNG intermediates across await')
    asyncKept.dispose()
    assert.equal(countAlive(), 0)

    let blockScopedRef = null
    {
      using scopedKey = randomKey(999)
      blockScopedRef = scopedKey
      assert.equal(scopedKey.available, true)
      assert.equal(countAlive(), 1)
    }
    assert.equal(blockScopedRef.available, false, 'Expected using [Symbol.dispose] to dispose PRNG key on block exit')
    assert.equal(countAlive(), 0)
  })
})
