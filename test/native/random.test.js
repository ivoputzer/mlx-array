import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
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
  isMetalAvailable,
  memorySnapshot,
  clearCache,
  evalSync,
  tidy,
  asyncTidy,
  array
} from '../../index.js'

describe('native Metal GPU deterministic PRNG & on-GPU token samplers', { skip: !isMetalAvailable() }, () => {
  it('verifies real Apple Silicon Metal GPU execution is active (not skipped)', () => {
    assert.equal(isMetalAvailable(), true, 'Expected Apple Silicon Metal GPU to be available')
  })

  it('produces bit-identical outputs for identical PRNG keys and repeatable global randomSeed sequences', () => {
    // 1. Explicit 64-bit BigInt key determinism across two independent evaluations
    const seed64 = 0xfedcba9876543210n
    using keyA = randomKey(seed64)
    using keyB = randomKey(seed64)
    assert.deepEqual(keyA.shape, [2])
    assert.equal(keyA.dtype, 'uint32')
    assert.deepEqual(Array.from(keyA.toTypedArray()), Array.from(keyB.toTypedArray()))

    using uA = randomUniform([64], { low: -5, high: 5, key: keyA })
    using uB = randomUniform([64], { low: -5, high: 5, key: keyB })
    assert.deepEqual(Array.from(uA.toTypedArray()), Array.from(uB.toTypedArray()))

    using nA = randomNormal([64], { loc: 2.0, scale: 3.0, key: keyA })
    using nB = randomNormal([64], { loc: 2.0, scale: 3.0, key: keyB })
    assert.deepEqual(Array.from(nA.toTypedArray()), Array.from(nB.toTypedArray()))

    // 2. Global default PRNG stream repeatability via randomSeed()
    randomSeed(424242)
    using g1 = randomUniform([32])
    using g2 = randomRandint(10, 1000, [32])
    const seq1U = Array.from(g1.toTypedArray())
    const seq1I = Array.from(g2.toTypedArray())

    randomSeed(424242)
    using h1 = randomUniform([32])
    using h2 = randomRandint(10, 1000, [32])
    assert.deepEqual(Array.from(h1.toTypedArray()), seq1U)
    assert.deepEqual(Array.from(h2.toTypedArray()), seq1I)
  })

  it('produces distinct, statistically valid samples across split keys and distribution options', () => {
    using root = randomKey(20261227)
    const keys = randomSplit(root, 6)
    try {
      assert.equal(keys.length, 6)
      // Verify all 6 split keys are pairwise distinct [2] uint32 tensors
      const serializedKeys = new Set(keys.map(k => Array.from(k.toTypedArray()).join(',')))
      assert.equal(serializedKeys.size, 6, 'Expected all split PRNG keys to be distinct')

      // 1. randomUniform bounds & empirical mean in float32 and float16
      using u = randomUniform([4096], { low: -2.0, high: 6.0, key: keys[0] })
      const uVals = u.toTypedArray()
      let uSum = 0
      for (let i = 0; i < uVals.length; i++) {
        assert.ok(uVals[i] >= -2.0 && uVals[i] < 6.0, `Uniform sample out of [-2, 6): ${uVals[i]}`)
        uSum += uVals[i]
      }
      const uMean = uSum / uVals.length
      assert.ok(Math.abs(uMean - 2.0) < 0.2, `Expected uniform mean ~2.0, got ${uMean}`)

      // 2. randomNormal scalar & broadcast loc/scale empirical mean & std
      using n = randomNormal([8192], { loc: 10.0, scale: 2.5, key: keys[1] })
      const nVals = n.toTypedArray()
      let nSum = 0
      for (let i = 0; i < nVals.length; i++) nSum += nVals[i]
      const nMean = nSum / nVals.length
      let nVar = 0
      for (let i = 0; i < nVals.length; i++) nVar += (nVals[i] - nMean) ** 2
      const nStd = Math.sqrt(nVar / nVals.length)
      assert.ok(Math.abs(nMean - 10.0) < 0.15, `Expected normal mean ~10.0, got ${nMean}`)
      assert.ok(Math.abs(nStd - 2.5) < 0.15, `Expected normal std ~2.5, got ${nStd}`)

      using locVec = array([-10.0, 10.0])
      using scaleVec = array([0.1, 0.1])
      using nBcast = randomNormal([512, 2], { loc: locVec, scale: scaleVec, key: keys[2] })
      const nb = nBcast.toTypedArray()
      assert.ok(nb[0] < 0 && nb[1] > 0, 'Expected broadcasted normal columns around -10 and +10')

      // 3. randomBernoulli empirical rate & default shape = p.shape
      using pTensor = array([0.0, 0.25, 0.75, 1.0])
      using bDefaultShape = randomBernoulli(pTensor, { key: keys[3] })
      assert.deepEqual(bDefaultShape.shape, [4])
      assert.equal(bDefaultShape.dtype, 'bool')
      const bRow = bDefaultShape.toArray()
      assert.equal(bRow[0], false)
      assert.equal(bRow[3], true)

      using bMany = randomBernoulli(0.7, { shape: [4096], key: keys[3] })
      const bBytes = bMany.toTypedArray()
      let onesCount = 0
      for (let i = 0; i < bBytes.length; i++) onesCount += bBytes[i]
      const pHat = onesCount / bBytes.length
      assert.ok(Math.abs(pHat - 0.7) < 0.04, `Expected Bernoulli mean ~0.7, got ${pHat}`)

      // 4. randomRandint bounds (including uint8 [0, 256) hitting upper range without uint8 overflow!)
      using rU8 = randomRandint(250, 256, [2048], { dtype: 'uint8', key: keys[4] })
      assert.equal(rU8.dtype, 'uint8')
      const u8Vals = rU8.toTypedArray()
      let saw255 = false
      for (let i = 0; i < u8Vals.length; i++) {
        assert.ok(u8Vals[i] >= 250 && u8Vals[i] < 256, `uint8 randint out of [250, 256): ${u8Vals[i]}`)
        if (u8Vals[i] === 255) saw255 = true
      }
      assert.equal(saw255, true, 'Expected randomRandint(250, 256, { dtype: "uint8" }) to sample 255')

      // 5. randomCategorical modes (default, numSamples, shape)
      using catLogits = array([[-100.0, 10.0, -100.0], [10.0, -100.0, -100.0]])
      using cat1 = randomCategorical(catLogits, { key: keys[5] })
      assert.deepEqual(cat1.shape, [2])
      assert.equal(cat1.dtype, 'uint32')
      assert.deepEqual(Array.from(cat1.toTypedArray()), [1, 0])

      using catMulti = randomCategorical(catLogits, { numSamples: 8, key: keys[5] })
      assert.deepEqual(catMulti.shape, [2, 8])
      assert.deepEqual(catMulti.toArray(), [
        [1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0]
      ])

      using catShaped = randomCategorical(catLogits, { shape: [3, 2], key: keys[5] })
      assert.deepEqual(catShaped.shape, [3, 2])
      assert.deepEqual(catShaped.toArray(), [
        [1, 0],
        [1, 0],
        [1, 0]
      ])
    } finally {
      for (const k of keys) k.dispose()
    }
  })

  it('verifies sampleLogits greedy, topK, minP, and topP on [4, 32000] batched vocab over 100 trials', () => {
    const batchSize = 4
    const vocabSize = 32000
    const raw = new Float32Array(batchSize * vocabSize).fill(-20.0)

    // Construct 4 distinct 32,000-vocab rows with known probability distributions:
    // Row 0: top-3 tokens at [101, 5432, 31999] have logits [5.0, 4.8, 4.6]; token 777 has 2.0; rest -20.0
    raw[0 * vocabSize + 101] = 5.0
    raw[0 * vocabSize + 5432] = 4.8
    raw[0 * vocabSize + 31999] = 4.6
    raw[0 * vocabSize + 777] = 2.0

    // Row 1: dominant peak at token 12345 (logit 12.0 => maxProb > 0.999) + runners-up at [200, 300] (logit 4.0)
    raw[1 * vocabSize + 12345] = 12.0
    raw[1 * vocabSize + 200] = 4.0
    raw[1 * vocabSize + 300] = 4.0

    // Row 2: nucleus of 2 equal-prob tokens at [8888, 19999] (logit 10.0 each => ~0.4999 each),
    //        plus tail token 4444 (logit 2.0) and 31,997 background tokens (-20.0)
    raw[2 * vocabSize + 8888] = 10.0
    raw[2 * vocabSize + 19999] = 10.0
    raw[2 * vocabSize + 4444] = 2.0

    // Row 3: 4 tokens at [10, 20, 30, 40] with logits [8.0, 7.6, 5.0, 4.0]
    //        exp([0, -0.4, -3.0, -4.0]) = [1.0, 0.6703, 0.0498, 0.0183]
    //        For minP = 0.5: only tokens 10 (1.0) and 20 (0.6703 >= 0.5 * 1.0) survive!
    raw[3 * vocabSize + 10] = 8.0
    raw[3 * vocabSize + 20] = 7.6
    raw[3 * vocabSize + 30] = 5.0
    raw[3 * vocabSize + 40] = 4.0

    using logits = array(raw, [batchSize, vocabSize])

    // 1. Greedy fast-path (temperature: 0)
    {
      using greedy = sampleLogits(logits, { temperature: 0 })
      assert.deepEqual(greedy.shape, [4])
      assert.equal(greedy.dtype, 'uint32')
      const ids = Array.from(greedy.toTypedArray())
      assert.equal(ids[0], 101)
      assert.equal(ids[1], 12345)
      assert.ok(ids[2] === 8888 || ids[2] === 19999)
      assert.equal(ids[3], 10)
    }

    // Generate 100 deterministic trial keys
    using masterKey = randomKey(987654321n)
    const trialKeys = randomSplit(masterKey, 100)

    try {
      // 2. topK = 3 over 100 trials on [4, 32000]: token 777 & background tokens in Row 0 must NEVER appear!
      const row0AllowedTopK = new Set([101, 5432, 31999])
      const row0SeenTopK = new Set()
      for (let t = 0; t < 100; t++) {
        using out = sampleLogits(logits, { temperature: 1.0, topK: 3, key: trialKeys[t] })
        const ids = out.toTypedArray()
        assert.ok(
          row0AllowedTopK.has(ids[0]),
          `topK=3 sampled masked low-prob token ${ids[0]} on trial ${t}`
        )
        row0SeenTopK.add(ids[0])
      }
      assert.equal(row0SeenTopK.size, 3, 'Expected all 3 topK candidates in Row 0 to be sampled across 100 trials')

      // 3. minP = 0.5 over 100 trials on [4, 32000]: in Row 3, ONLY tokens {10, 20} have prob >= 0.5 * maxProb!
      const row3AllowedMinP = new Set([10, 20])
      const row3SeenMinP = new Set()
      for (let t = 0; t < 100; t++) {
        using out = sampleLogits(logits, { temperature: 1.0, minP: 0.5, key: trialKeys[t] })
        const ids = out.toTypedArray()
        assert.equal(ids[1], 12345, `Row 1 dominant token must always survive minP=0.5 (got ${ids[1]})`)
        assert.ok(
          row3AllowedMinP.has(ids[3]),
          `minP=0.5 sampled masked low-prob token ${ids[3]} in Row 3 on trial ${t}`
        )
        row3SeenMinP.add(ids[3])
      }
      assert.equal(row3SeenMinP.size, 2, 'Expected both minP-surviving tokens {10, 20} to be sampled')

      // 4. topP = 0.80 AND topP = 0.01 (topP < maxProb!) over 100 trials on [4, 32000]:
      // - For topP = 0.80: Row 2's two tied tokens {8888, 19999} carry > 0.9996 mass (~0.4998 each);
      //   shifted cumsum is [0.0, ~0.4998, ~0.9996, ...], so BOTH {8888, 19999} are kept and tail 4444 is NEVER sampled!
      // - For topP = 0.01 (topP < maxProb!): Row 1 has maxProb > 0.999 > topP (0.01), so at least 1 token
      //   (token 12345) MUST always be kept and sampled 100% of the time!
      const row2AllowedTopP = new Set([8888, 19999])
      const row2SeenTopP = new Set()
      for (let t = 0; t < 100; t++) {
        using out80 = sampleLogits(logits, { temperature: 1.0, topP: 0.8, key: trialKeys[t] })
        const ids80 = out80.toTypedArray()
        assert.equal(ids80[1], 12345)
        assert.ok(
          row2AllowedTopP.has(ids80[2]),
          `topP=0.8 sampled masked tail token ${ids80[2]} in Row 2 on trial ${t}`
        )
        row2SeenTopP.add(ids80[2])

        using outTinyP = sampleLogits(logits, { temperature: 1.0, topP: 0.01, key: trialKeys[t] })
        const idsTiny = outTinyP.toTypedArray()
        assert.equal(idsTiny[0], 101, 'topP < maxProb must keep single highest-prob token in Row 0')
        assert.equal(idsTiny[1], 12345, 'topP < maxProb must keep single highest-prob token in Row 1')
        assert.equal(idsTiny[3], 10, 'topP < maxProb must keep single highest-prob token in Row 3')
      }
      assert.equal(row2SeenTopP.size, 2, 'Expected both tied topP tokens {8888, 19999} to be sampled without tie bugs')

      // 5. Float16 [4, 32000] combined temperature + topK + minP + topP stability check
      using logitsF16 = logits.astype('float16')
      using combined = sampleLogits(logitsF16, {
        temperature: 0.8,
        topK: 10,
        minP: 0.2,
        topP: 0.9,
        key: trialKeys[0]
      })
      assert.deepEqual(combined.shape, [4])
      assert.equal(combined.dtype, 'uint32')
      const cIds = combined.toTypedArray()
      assert.ok(row0AllowedTopK.has(cIds[0]))
      assert.equal(cIds[1], 12345)
      assert.ok(row2AllowedTopP.has(cIds[2]))
      assert.ok(row3AllowedMinP.has(cIds[3]))

      // 6. 1D [32000] (-> 0D scalar uint32) and 3D [2, 3, 128] (-> [2, 3] uint32) sampleLogits shapes
      using logits1d = array(raw.subarray(0, vocabSize), [vocabSize])
      using tok1dGreedy = sampleLogits(logits1d, { temperature: 0 })
      using tok1dTopP = sampleLogits(logits1d, { temperature: 0.7, topK: 3, topP: 0.9, minP: 0.05, key: trialKeys[1] })
      assert.deepEqual(tok1dGreedy.shape, [])
      assert.equal(tok1dGreedy.dtype, 'uint32')
      assert.equal(tok1dGreedy.item(), 101)
      assert.deepEqual(tok1dTopP.shape, [])
      assert.equal(tok1dTopP.dtype, 'uint32')
      assert.ok(row0AllowedTopK.has(tok1dTopP.item()))

      const raw3d = new Float32Array(2 * 3 * 128).fill(-15.0)
      for (let b = 0; b < 2; b++) {
        for (let s = 0; s < 3; s++) {
          const targetId = b * 50 + s * 11 + 7
          raw3d[(b * 3 + s) * 128 + targetId] = 10.0
        }
      }
      using logits3d = array(raw3d, [2, 3, 128])
      using tok3d = sampleLogits(logits3d, { temperature: 0.5, topK: 5, topP: 0.5, minP: 0.2, key: trialKeys[2] })
      assert.deepEqual(tok3d.shape, [2, 3])
      assert.equal(tok3d.dtype, 'uint32')
      assert.deepEqual(tok3d.toArray(), [
        [7, 18, 29],
        [57, 68, 79]
      ])
    } finally {
      for (const k of trialKeys) k.dispose()
    }
  })

  it('leaks 0 B of active Metal GPU memory across 200 tidy() iterations of PRNG & [4, 32000] sampleLogits', async () => {
    using baseKey = randomKey(555)
    using vocabLogits = randomNormal([4, 32000], { dtype: 'float16', key: baseKey })
    evalSync(vocabLogits)
    clearCache()

    // Warm-up 1 iteration so pipelines are compiled before baseline snapshot
    tidy(() => {
      const [k1, k2] = randomSplit(baseKey)
      const noise = randomUniform([4, 16], { key: k1 })
      const tok = sampleLogits(vocabLogits, {
        temperature: 0.7,
        topK: 40,
        minP: 0.05,
        topP: 0.9,
        key: k2
      })
      evalSync(noise, tok)
    })
    clearCache()

    const baselineActive = memorySnapshot().active

    let curKey = randomKey(1000)
    for (let i = 0; i < 200; i++) {
      const nextKey = tidy(() => {
        const [stepKey, kU, kN, kB, kI, kS] = randomSplit(curKey, 6)
        const u = randomUniform([64, 64], { low: -1, high: 1, key: kU })
        const n = randomNormal([64, 64], { loc: 0, scale: 1, key: kN })
        const b = randomBernoulli(0.5, { shape: [64, 64], key: kB })
        const ri = randomRandint(0, 100, [64, 64], { key: kI })
        const tokens = sampleLogits(vocabLogits, {
          temperature: 0.8,
          topK: 32,
          minP: 0.05,
          topP: 0.92,
          key: kS
        })
        evalSync(u, n, b, ri, tokens, stepKey)
        return stepKey
      })
      curKey.dispose()
      curKey = nextKey
    }
    curKey.dispose()

    // Also verify asyncTidy() leaves 0 B leaked
    await asyncTidy(async () => {
      const [k1, k2] = randomSplit(baseKey)
      await Promise.resolve()
      const tok = sampleLogits(vocabLogits, { temperature: 0.9, topK: 16, topP: 0.85, key: k1 })
      const cat = randomCategorical(vocabLogits, { numSamples: 4, key: k2 })
      evalSync(tok, cat)
    })

    clearCache()
    const finalActive = memorySnapshot().active
    assert.equal(
      finalActive,
      baselineActive,
      `Expected 0 B active Metal memory leak after 200 iterations (baseline=${baselineActive}, final=${finalActive})`
    )
  })
})
