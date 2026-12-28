import assert from 'node:assert/strict'
import { fuzz, skip, test } from 'yieldx'
import {
  DType,
  MLXError,
  add,
  array,
  atan2,
  ceil,
  clearCache,
  clip,
  conv1d,
  conv2d,
  convTranspose1d,
  convTranspose2d,
  dequantize,
  div,
  expm1,
  fft2,
  floor,
  groupNorm,
  ifft2,
  irfft,
  isfinite,
  isinf,
  isMetalAvailable,
  isnan,
  log1p,
  logSoftmax,
  logsumexp,
  memorySnapshot,
  mul,
  quantize,
  quantizedMatmul,
  randomKey,
  rfft,
  round,
  sampleLogits,
  sign,
  softmax,
  sub,
  tidy,
  topK,
  upsampleNearest2d,
  where
} from '../../index.js'
import {
  FUZZ_BUDGETS,
  MASTER_FUZZ_SEED,
  assertMLXError,
  deriveSuitePrng,
  printFuzzBannerOnce,
  shapeProduct
} from './_prng.js'

const ALL_DTYPES = Object.values(DType)
const FLOAT_EDGE_POOL = [
  0,
  -0,
  1,
  -1,
  0.5,
  -0.5,
  1e-7,
  -1e-7,
  1e-40,
  -1e-40,
  5e-324,
  65504,
  -65504,
  1e20,
  -1e20,
  NaN,
  Infinity,
  -Infinity
]
const INT_EDGE_POOL = [0, 1, -1, 127, -128, 255, 32767, -32768, 65535, 2147483647, -2147483648]

function makeFuzzTensor (rng, shape, dtype) {
  const size = shapeProduct(shape)
  if (dtype === 'bool') {
    const buf = new Uint8Array(size)
    for (let i = 0; i < size; i++) buf[i] = rng.bool() ? 1 : 0
    return array(buf, shape, { dtype: 'bool' })
  }
  if (dtype === 'int64') {
    const buf = new BigInt64Array(size)
    for (let i = 0; i < size; i++) {
      buf[i] = rng.bool(0.35)
        ? BigInt(rng.pick(INT_EDGE_POOL))
        : BigInt(rng.int(-100000, 100000))
    }
    return array(buf, shape, { dtype: 'int64' })
  }
  if (dtype === 'float32' || dtype === 'float16' || dtype === 'bfloat16') {
    const buf = new Float32Array(size)
    for (let i = 0; i < size; i++) {
      buf[i] = rng.bool(0.35)
        ? rng.pick(FLOAT_EDGE_POOL)
        : (rng.nextFloat() * 20 - 10)
    }
    return array(buf, shape, { dtype })
  }
  const buf = new Float32Array(size)
  for (let i = 0; i < size; i++) {
    buf[i] = rng.bool(0.3) ? rng.pick(INT_EDGE_POOL) : rng.int(-500, 500)
  }
  return array(buf, shape, { dtype })
}

function makeFiniteFloatTensor (rng, shape, dtype = 'float32', scale = 1.0) {
  const size = shapeProduct(shape)
  const buf = new Float32Array(size)
  for (let i = 0; i < size; i++) {
    buf[i] = (rng.nextFloat() * 2 - 1) * scale
  }
  return array(buf, shape, { dtype })
}

function runDtypeNanMathCase (rng) {
  const dtype = rng.pick(ALL_DTYPES)
  const rank = rng.int(0, 3)
  const shape = Array.from({ length: rank }, () => rng.int(1, 4))

  tidy(() => {
    const a = makeFuzzTensor(rng, shape, dtype)
    const b = makeFuzzTensor(rng, shape, dtype)

    const s = add(a, b)
    const p = mul(a, b)
    assert.equal(s.toTypedArray().length, a.size)
    assert.equal(p.toTypedArray().length, a.size)

    const maskNaN = isnan(a).toTypedArray()
    const maskInf = isinf(a).toTypedArray()
    const maskFin = isfinite(a).toTypedArray()
    assert.equal(maskNaN.length, a.size)
    for (let i = 0; i < a.size; i++) {
      // Every IEEE/integer element is either finite OR (NaN | ±Inf), never both
      const isSpecial = maskNaN[i] === 1 || maskInf[i] === 1
      const isFin = maskFin[i] === 1
      assert.equal(isFin, !isSpecial)
    }

    if (dtype === 'float32' || dtype === 'float16' || dtype === 'bfloat16') {
      const d = div(a, b)
      const at = atan2(a, b)
      const fl = floor(a)
      const cl = ceil(a)
      const rd = round(a, rng.int(-1, 2))
      const sg = sign(a)
      const l1 = log1p(a)
      const e1 = expm1(clip(a, -10, 10))
      const wh = where(isnan(a), 0, a)
      const diff = sub(fl, cl)

      for (const t of [d, at, rd, sg, l1, e1, wh, diff]) {
        assert.equal(t.toTypedArray().length, a.size)
      }
    }
  })
}

function runAffineQuantCase (rng) {
  const bits = rng.pick([2, 3, 4, 5, 6, 8])
  const groupSize = rng.pick([32, 64, 128])
  const dtype = rng.pick(['float32', 'float16', 'bfloat16'])

  tidy(() => {
    if (rng.bool(0.15)) {
      // Indivisible last dim must deterministically throw MLXError
      const badW = makeFiniteFloatTensor(rng, [2, groupSize + 7], dtype)
      assertMLXError(() => quantize(badW, { groupSize, bits }))
      return
    }

    const nOut = rng.int(1, 4) * 2
    const kDim = groupSize * rng.int(1, 2)
    const batch = rng.int(1, 3)

    const w = makeFiniteFloatTensor(rng, [nOut, kDim], dtype, 0.5)
    const { weights, scales, biases } = quantize(w, { groupSize, bits, mode: 'affine' })
    const dq = dequantize(weights, scales, biases, { groupSize, bits, dtype })
    assert.deepEqual(dq.shape, [nOut, kDim])
    const dqVals = dq.toFloat32Array()
    assert.equal(dqVals.length, nOut * kDim)
    for (let i = 0; i < dqVals.length; i++) {
      assert.ok(Number.isFinite(dqVals[i]))
    }

    const x = makeFiniteFloatTensor(rng, [batch, kDim], dtype, 0.5)
    const y = quantizedMatmul(x, weights, scales, biases, { groupSize, bits, transpose: true })
    assert.deepEqual(y.shape, [batch, nOut])
    const yVals = y.toFloat32Array()
    for (let i = 0; i < yVals.length; i++) {
      assert.ok(Number.isFinite(yVals[i]))
    }
  })
}

function runLogitsReductionSamplerCase (rng) {
  const batch = rng.int(1, 3)
  const vocab = rng.int(2, 17)
  const dtype = rng.pick(['float32', 'float16', 'bfloat16'])

  tidy(() => {
    const raw = new Float32Array(batch * vocab)
    const mode = rng.int(0, 3)
    for (let i = 0; i < raw.length; i++) {
      if (mode === 0) raw[i] = 1000 + rng.int(0, 5) // overflow-prone large logits
      else if (mode === 1) raw[i] = -Infinity // all -Inf masked row
      else if (mode === 2 && i === 0) raw[i] = NaN // NaN injection
      else raw[i] = (rng.nextFloat() * 12) - 6
    }

    const logits = array(raw, [batch, vocab], { dtype })
    const lse = logsumexp(logits, { axis: -1, keepDims: rng.bool() })
    const sm = softmax(logits, { axis: -1 })
    const lsm = logSoftmax(logits, { axis: -1 })
    assert.equal(lse.toFloat32Array().length, lse.size)
    assert.equal(sm.toFloat32Array().length, batch * vocab)
    assert.equal(lsm.toFloat32Array().length, batch * vocab)

    const k = rng.int(1, vocab)
    const tk = topK(logits, k, { axis: -1 })
    assert.deepEqual(tk.values.shape, [batch, k])
    assert.deepEqual(tk.indices.shape, [batch, k])

    if (mode !== 1 && mode !== 2) {
      const key = randomKey(rng.nextU32())
      const temperature = rng.pick([0, 0.25, 1.0, 1.5])
      const topKOpt = rng.bool(0.5) ? rng.int(1, vocab) : 0
      const topPOpt = rng.bool(0.5) ? 0.85 : 1.0
      const minPOpt = rng.bool(0.4) ? 0.05 : 0.0
      const tokens = sampleLogits(logits, {
        temperature,
        topK: topKOpt,
        topP: topPOpt,
        minP: minPOpt,
        key
      })
      assert.deepEqual(tokens.shape, [batch])
      const ids = tokens.toTypedArray()
      for (let b = 0; b < batch; b++) {
        assert.ok(ids[b] >= 0 && ids[b] < vocab)
      }
    }
  })
}

function runSpectralFftCase (rng) {
  const norm = rng.pick(['backward', 'ortho', 'forward'])
  tidy(() => {
    if (rng.bool(0.5)) {
      const b = rng.int(1, 3)
      const n = rng.int(2, 19)
      const x = makeFiniteFloatTensor(rng, [b, n], 'float32', 2.0)
      const freq = rfft(x, { n, axis: -1, norm })
      const rec = irfft(freq, { n, axis: -1, norm })
      assert.deepEqual(rec.shape, [b, n])
      const orig = x.toFloat32Array()
      const got = rec.toFloat32Array()
      for (let i = 0; i < orig.length; i++) {
        assert.ok(Math.abs(orig[i] - got[i]) < 1e-3)
      }
    } else {
      const h = rng.int(2, 9)
      const w = rng.int(2, 9)
      const img = makeFiniteFloatTensor(rng, [h, w], 'float32', 2.0)
      const freq2 = fft2(img, { s: [h, w], norm })
      const rec2 = ifft2(freq2, { s: [h, w], norm })
      assert.deepEqual(rec2.real.shape, [h, w])
      const orig = img.toFloat32Array()
      const got = rec2.real.toFloat32Array()
      for (let i = 0; i < orig.length; i++) {
        assert.ok(Math.abs(orig[i] - got[i]) < 1e-3)
      }
    }
  })
}

function runConvSpatialCase (rng) {
  tidy(() => {
    const groups = rng.pick([1, 2])
    const cIn = groups * rng.int(1, 2)
    const cOut = groups * rng.int(1, 2)
    const stride = rng.int(1, 2)
    const padding = rng.int(0, 1)
    const dilation = rng.int(1, 2)

    if (rng.bool(0.15)) {
      // Invalid outputPadding >= max(stride, dilation) must throw MLXError
      const x = makeFiniteFloatTensor(rng, [1, 4, cIn])
      const w = makeFiniteFloatTensor(rng, [cOut, 2, cIn / groups])
      const badOutPad = Math.max(stride, dilation)
      assertMLXError(() => convTranspose1d(x, w, { stride, dilation, outputPadding: badOutPad, groups }))
      return
    }

    if (rng.bool(0.45)) {
      const layout = rng.pick(['NLC', 'NCL'])
      const weightLayout = rng.pick(['OKI', 'OIK', 'IOK'])
      const l = rng.int(4, 8)
      const k = rng.int(1, 3)
      const xShape = layout === 'NLC' ? [1, l, cIn] : [1, cIn, l]
      const x = makeFiniteFloatTensor(rng, xShape)

      if (weightLayout !== 'IOK') {
        const wShape = weightLayout === 'OKI' ? [cOut, k, cIn / groups] : [cOut, cIn / groups, k]
        const w = makeFiniteFloatTensor(rng, wShape)
        const y = conv1d(x, w, { stride, padding: 1, dilation: 1, groups, layout, weightLayout })
        assert.equal(y.toFloat32Array().length, y.size)
      }

      const wtShape = weightLayout === 'OKI'
        ? [cOut, k, cIn / groups]
        : (weightLayout === 'OIK' ? [cOut, cIn / groups, k] : [cIn, cOut / groups, k])
      const wt = makeFiniteFloatTensor(rng, wtShape)
      const yt = convTranspose1d(x, wt, { stride, padding, dilation, groups, layout, weightLayout })
      assert.equal(yt.toFloat32Array().length, yt.size)
    } else {
      const layout = rng.pick(['NHWC', 'NCHW'])
      const h = rng.int(3, 5)
      const wDim = rng.int(3, 5)
      const xShape = layout === 'NHWC' ? [1, h, wDim, cIn] : [1, cIn, h, wDim]
      const x = makeFiniteFloatTensor(rng, xShape)

      const gn = groupNorm(x, null, null, { numGroups: groups, layout })
      assert.deepEqual(gn.shape, xShape)
      const up = upsampleNearest2d(gn, { scaleFactor: [1, 2], layout })
      assert.equal(up.size, x.size * 2)

      const weightLayout = rng.pick(['OHWI', 'OIHW', 'IOHW'])
      const kh = rng.int(1, 2)
      const kw = rng.int(1, 2)
      const wtShape = weightLayout === 'OHWI'
        ? [cOut, kh, kw, cIn / groups]
        : (weightLayout === 'OIHW' ? [cOut, cIn / groups, kh, kw] : [cIn, cOut / groups, kh, kw])
      const wt = makeFiniteFloatTensor(rng, wtShape)
      const yt = convTranspose2d(x, wt, { stride, padding, groups, layout, weightLayout })
      assert.equal(yt.toFloat32Array().length, yt.size)

      if (weightLayout !== 'IOHW') {
        const y = conv2d(x, wt, { stride: 1, padding: 1, groups, layout, weightLayout })
        assert.equal(y.toFloat32Array().length, y.size)
      }
    }
  })
}

function * generateDtypeMathCases (rng, total) {
  const kinds = ['dtype-nan-math', 'affine-quant', 'logits-sampler', 'spectral-fft', 'conv-spatial']
  for (let i = 0; i < total; i++) {
    const kind = kinds[i % kinds.length]
    const caseSeed = rng.nextU32()
    yield { index: i, kind, caseSeed }
  }
}

export default async function * () {
  printFuzzBannerOnce()

  if (!isMetalAvailable()) {
    yield skip`02-dtypes-nan-quant-math (Metal GPU unavailable)`(() => {})
    return
  }

  const suiteRng = deriveSuitePrng(0xd749e002)
  clearCache()
  const baselineActive = memorySnapshot().active

  yield test`02-dtypes-nan-quant-math (seed=0x${MASTER_FUZZ_SEED.toString(16)}, n=${FUZZ_BUDGETS.dtypes})`(async function * () {
    yield * fuzz(
      generateDtypeMathCases(suiteRng, FUZZ_BUDGETS.dtypes),
      c => `#${c.index} ${c.kind} [0x${c.caseSeed.toString(16)}]`,
      c => {
        const rng = deriveSuitePrng(c.caseSeed)
        try {
          if (c.kind === 'dtype-nan-math') runDtypeNanMathCase(rng)
          else if (c.kind === 'affine-quant') runAffineQuantCase(rng)
          else if (c.kind === 'logits-sampler') runLogitsReductionSamplerCase(rng)
          else if (c.kind === 'spectral-fft') runSpectralFftCase(rng)
          else runConvSpatialCase(rng)
        } catch (err) {
          if (err instanceof assert.AssertionError) throw err
          assert.ok(err instanceof MLXError, `Unexpected non-MLXError thrown: ${err?.stack ?? err}`)
          throw err
        }
      }
    )

    yield test`maintains 0 B active Unified Memory drift after dtype/quant/math fuzzing`(() => {
      clearCache()
      assert.equal(memorySnapshot().active, baselineActive)
    })
  })
}
