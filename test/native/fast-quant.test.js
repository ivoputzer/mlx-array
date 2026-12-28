import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  MLXError,
  ERR_CODES,
  isMetalAvailable,
  memorySnapshot,
  clearCache,
  tidy,
  evalSync,
  array,
  scalar,
  ones,
  arange,
  reshape,
  transpose,
  broadcastTo,
  stack,
  take,
  sum,
  add,
  sub,
  mul,
  mean,
  square,
  rsqrt,
  norm,
  where,
  matmul,
  softmax
} from '../../index.js'
import {
  silu,
  gelu,
  relu,
  sigmoid,
  tanh,
  erf,
  tril,
  triu,
  fastRmsNorm,
  fastLayerNorm,
  fastRope,
  fastScaledDotProductAttention,
  groupNorm,
  fastMetalKernel
} from '../../lib/fast.js'
import {
  quantize,
  dequantize,
  quantizedMatmul,
  gatherQmm
} from '../../lib/quant.js'

function assertAllClose (actual, expected, atol = 1e-5, label = '') {
  assert.equal(actual.length, expected.length, `${label} length mismatch`)
  for (let i = 0; i < actual.length; i++) {
    assert.equal(Number.isNaN(actual[i]), false, `${label} unexpected NaN at index ${i}`)
    const diff = Math.abs(actual[i] - expected[i])
    assert.ok(
      diff <= atol,
      `${label} mismatch at index ${i}: actual=${actual[i]} vs expected=${expected[i]} (diff=${diff}, atol=${atol})`
    )
  }
}

// High-precision Abramowitz & Stegun 7.1.26 erf reference (~1.5e-7 max error)
function jsErf (x) {
  const sign = x < 0 ? -1 : 1
  const ax = Math.abs(x)
  const t = 1 / (1 + 0.3275911 * ax)
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax)
  return sign * y
}

function makeDeterministicWeights (rows, cols, seedOffset = 0) {
  const buf = new Float32Array(rows * cols)
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c
      buf[idx] = 0.08 * Math.sin((idx + 1 + seedOffset) * 0.173) + 0.04 * Math.cos((r * 7 + c * 13 + seedOffset) * 0.097)
    }
  }
  return array(buf, [rows, cols], { dtype: 'float32' })
}

describe('native Metal fused Transformer kernels, activations & affine quantization', { skip: !isMetalAvailable() }, () => {
  it('confirms Apple Silicon Metal GPU is active (never skipped)', () => {
    assert.equal(isMetalAvailable(), true, 'Expected real Apple Silicon Metal GPU to be available')
  })

  it('computes sigmoid, tanh, erf, relu, silu, and gelu (exact & tanh) accurately on Metal GPU', () => {
    const xs = [-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0]
    using x = array(xs, { dtype: 'float32' })

    using sigOut = sigmoid(x)
    using tanhOut = tanh(x)
    using erfOut = erf(x)
    using reluOut = relu(x)
    using siluOut = silu(x)
    using geluExactOut = gelu(x)
    using geluTanhOut = gelu(x, { approximate: 'tanh' })
    using geluBoolOut = gelu(x, true)

    const expSig = xs.map(v => 1 / (1 + Math.exp(-v)))
    const expTanh = xs.map(v => Math.tanh(v))
    const expErf = xs.map(v => jsErf(v))
    const expRelu = xs.map(v => Math.max(v, 0))
    const expSilu = xs.map((v, i) => v * expSig[i])
    const expGeluExact = xs.map(v => 0.5 * v * (1 + jsErf(v / Math.SQRT2)))
    const expGeluTanh = xs.map(v => 0.5 * v * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (v + 0.044715 * v * v * v))))

    assertAllClose(Array.from(sigOut.toTypedArray()), expSig, 1e-6, 'sigmoid')
    assertAllClose(Array.from(tanhOut.toTypedArray()), expTanh, 1e-6, 'tanh')
    assertAllClose(Array.from(erfOut.toTypedArray()), expErf, 1e-6, 'erf')
    assertAllClose(Array.from(reluOut.toTypedArray()), expRelu, 1e-7, 'relu')
    assertAllClose(Array.from(siluOut.toTypedArray()), expSilu, 1e-6, 'silu')
    assertAllClose(Array.from(geluExactOut.toTypedArray()), expGeluExact, 1e-6, 'gelu(exact)')
    assertAllClose(Array.from(geluTanhOut.toTypedArray()), expGeluTanh, 1e-6, 'gelu(tanh)')
    assertAllClose(Array.from(geluBoolOut.toTypedArray()), expGeluTanh, 1e-6, 'gelu(true)')

    // Scalar auto-coercion on GPU
    using sSilu = silu(2.0)
    assertAllClose([sSilu.item()], [2.0 / (1 + Math.exp(-2.0))], 1e-6, 'silu(scalar)')
    using sRelu = relu(-4.5)
    assert.equal(sRelu.item(), 0)
  })

  it('extracts lower and upper triangular matrices via tril and triu across diagonal offsets', () => {
    using mat = reshape(arange(1, 10, 1, { dtype: 'float32' }), [3, 3])

    using l0 = tril(mat)
    assert.deepEqual(l0.toArray(), [
      [1, 0, 0],
      [4, 5, 0],
      [7, 8, 9]
    ])

    using lSub = tril(mat, { k: -1 })
    assert.deepEqual(lSub.toArray(), [
      [0, 0, 0],
      [4, 0, 0],
      [7, 8, 0]
    ])

    using u0 = triu(mat)
    assert.deepEqual(u0.toArray(), [
      [1, 2, 3],
      [0, 5, 6],
      [0, 0, 9]
    ])

    using uSuper = triu(mat, 1)
    assert.deepEqual(uSuper.toArray(), [
      [0, 2, 3],
      [0, 0, 6],
      [0, 0, 0]
    ])
  })

  it('matches float32 reference math for fastRmsNorm (with & without weight) and fastLayerNorm', () => {
    using x = makeDeterministicWeights(6, 64, 11)
    using w = array(Array.from({ length: 64 }, (_, i) => 0.75 + 0.5 * Math.sin(i * 0.2)), { dtype: 'float32' })
    using b = array(Array.from({ length: 64 }, (_, i) => -0.1 + 0.05 * Math.cos(i * 0.3)), { dtype: 'float32' })
    const eps = 1e-5

    // 1. fastRmsNorm with weight
    using rmsWeighted = fastRmsNorm(x, w, eps)
    using refRmsNoW = tidy(() => mul(x, rsqrt(add(mean(square(x), { axis: -1, keepDims: true }), eps))))
    using refRmsW = tidy(() => mul(refRmsNoW, w))
    assertAllClose(Array.from(rmsWeighted.toTypedArray()), Array.from(refRmsW.toTypedArray()), 1e-5, 'fastRmsNorm(weight)')

    // 2. fastRmsNorm without weight (weight = null)
    using rmsUnweighted = fastRmsNorm(x, null, { eps })
    assertAllClose(Array.from(rmsUnweighted.toTypedArray()), Array.from(refRmsNoW.toTypedArray()), 1e-5, 'fastRmsNorm(null)')

    // 3. fastLayerNorm with weight & bias, and without weight & bias
    using lnAffine = fastLayerNorm(x, w, b, eps)
    using lnBare = fastLayerNorm(x, null, null, { eps })
    using refLnBare = tidy(() => {
      const mu = mean(x, { axis: -1, keepDims: true })
      const xc = sub(x, mu)
      const v = mean(square(xc), { axis: -1, keepDims: true })
      return mul(xc, rsqrt(add(v, eps)))
    })
    using refLnAffine = tidy(() => add(mul(refLnBare, w), b))

    assertAllClose(Array.from(lnBare.toTypedArray()), Array.from(refLnBare.toTypedArray()), 1e-5, 'fastLayerNorm(null,null)')
    assertAllClose(Array.from(lnAffine.toTypedArray()), Array.from(refLnAffine.toTypedArray()), 1e-5, 'fastLayerNorm(w,b)')
  })

  it('executes fastRope across non-traditional, traditional, integer offset, dynamic MLXArray offset, and custom freqs', () => {
    // [B=2, H=1, L=4, D=4]
    const raw = Array.from({ length: 32 }, (_, i) => (i + 1) * 0.125)
    using x = array(raw, [2, 1, 4, 4], { dtype: 'float32' })

    // RoPE is an orthogonal rotation: L2 norm along head_dim must be strictly preserved!
    using ropeStd = fastRope(x, 4, { base: 10000, offset: 3 })
    using ropeTrad = fastRope(x, 4, { traditional: true, base: 10000, offset: 3 })
    using origNorms = norm(x, { axis: -1 })
    using stdNorms = norm(ropeStd, { axis: -1 })
    using tradNorms = norm(ropeTrad, { axis: -1 })

    assertAllClose(Array.from(stdNorms.toTypedArray()), Array.from(origNorms.toTypedArray()), 1e-5, 'RoPE norm preservation')
    assertAllClose(Array.from(tradNorms.toTypedArray()), Array.from(origNorms.toTypedArray()), 1e-5, 'RoPE traditional norm preservation')

    // Verify exact non-traditional rotation formula on batch 0, pos t, offset=3:
    // half_dims = 2; inv_freqs = [1, 10000^(-1/2) = 0.01]; theta = (t + 3) * inv_freqs
    const expectedStd = []
    for (let b = 0; b < 2; b++) {
      for (let t = 0; t < 4; t++) {
        const baseIdx = (b * 4 + t) * 4
        const x0 = raw[baseIdx]
        const x1 = raw[baseIdx + 1]
        const x2 = raw[baseIdx + 2]
        const x3 = raw[baseIdx + 3]
        const pos = t + 3
        const th0 = pos * 1.0
        const th1 = pos * 0.01
        expectedStd.push(
          x0 * Math.cos(th0) - x2 * Math.sin(th0),
          x1 * Math.cos(th1) - x3 * Math.sin(th1),
          x0 * Math.sin(th0) + x2 * Math.cos(th0),
          x1 * Math.sin(th1) + x3 * Math.cos(th1)
        )
      }
    }
    assertAllClose(Array.from(ropeStd.toTypedArray()), expectedStd, 1e-5, 'fastRope exact values')

    // Dynamic MLXArray 0D scalar offset and 1D [1] offset must both match integer offset 3 across all batches
    using dyn0dOff = scalar(3, { dtype: 'int32' })
    using ropeDyn0d = fastRope(x, 4, { base: 10000, offset: dyn0dOff })
    assertAllClose(Array.from(ropeDyn0d.toTypedArray()), expectedStd, 1e-5, 'fastRope dynamic 0D scalar offset')

    using dyn1dSingleOff = array(new Int32Array([3]), [1])
    using ropeDyn1dSingle = fastRope(x, 4, { base: 10000, offset: dyn1dSingleOff })
    assertAllClose(Array.from(ropeDyn1dSingle.toTypedArray()), expectedStd, 1e-5, 'fastRope dynamic 1D [1] offset')

    // Dynamic per-batch heterogeneous vector offset [3, 7]
    using dynBatchOff = array(new Int32Array([3, 7]), [2])
    using ropeDynBatch = fastRope(x, 4, { base: 10000, offset: dynBatchOff })
    const expectedHeteroBatch = [...expectedStd.slice(0, 16)]
    for (let t = 0; t < 4; t++) {
      const baseIdx = (1 * 4 + t) * 4
      const pos = t + 7
      const th0 = pos * 1.0
      const th1 = pos * 0.01
      expectedHeteroBatch.push(
        raw[baseIdx] * Math.cos(th0) - raw[baseIdx + 2] * Math.sin(th0),
        raw[baseIdx + 1] * Math.cos(th1) - raw[baseIdx + 3] * Math.sin(th1),
        raw[baseIdx] * Math.sin(th0) + raw[baseIdx + 2] * Math.cos(th0),
        raw[baseIdx + 1] * Math.sin(th1) + raw[baseIdx + 3] * Math.cos(th1)
      )
    }
    assertAllClose(Array.from(ropeDynBatch.toTypedArray()), expectedHeteroBatch, 1e-5, 'fastRope dynamic per-batch [3, 7] offset')

    // Custom freqs = [1.0, 100.0] (note MLX uses inv_freqs = 1 / freqs -> [1.0, 0.01] === base 10000 for dims=4!)
    using customFreqs = array([1.0, 100.0], { dtype: 'float32' })
    using ropeCustomFreqs = fastRope(x, 4, { offset: 3, freqs: customFreqs })
    assertAllClose(Array.from(ropeCustomFreqs.toTypedArray()), expectedStd, 1e-5, 'fastRope custom freqs')
  })

  it('executes fastScaledDotProductAttention across unmasked, causal, additive array mask, and boolean mask (with GQA)', () => {
    const B = 2
    const H = 4
    const HKV = 2
    const L = 8
    const D = 32
    const scale = 1 / Math.sqrt(D)

    using q = reshape(makeDeterministicWeights(B * H * L, D, 1), [B, H, L, D])
    using k = reshape(makeDeterministicWeights(B * HKV * L, D, 2), [B, HKV, L, D])
    using v = reshape(makeDeterministicWeights(B * HKV * L, D, 3), [B, HKV, L, D])

    // Expand KV heads [B, 2, L, D] -> [B, 4, L, D] (each KV head repeated twice in GQA order: [kv0, kv0, kv1, kv1])
    function expandKvHeads (kv) {
      return tidy(() => {
        const exp = reshape(kv, [B, HKV, 1, L, D])
        const broad = broadcastTo(exp, [B, HKV, H / HKV, L, D])
        return reshape(broad, [B, H, L, D])
      })
    }

    using kExp = expandKvHeads(k)
    using vExp = expandKvHeads(v)

    // 1. Unmasked SDPA
    using outUnmasked = fastScaledDotProductAttention(q, k, v)
    using refUnmasked = tidy(() => {
      const scores = mul(matmul(q, transpose(kExp, [0, 1, 3, 2])), scale)
      return matmul(softmax(scores, { axis: -1 }), vExp)
    })
    assertAllClose(Array.from(outUnmasked.toTypedArray()), Array.from(refUnmasked.toTypedArray()), 1e-5, 'SDPA unmasked')

    // 2. Causal SDPA
    using outCausal = fastScaledDotProductAttention(q, k, v, { maskMode: 'causal' })
    using causalBool2d = tril(ones([L, L], { dtype: 'bool' }))
    using causalBool4d = reshape(causalBool2d, [1, 1, L, L])
    using refCausal = tidy(() => {
      const scores = mul(matmul(q, transpose(kExp, [0, 1, 3, 2])), scale)
      const masked = where(causalBool4d, scores, -1e9)
      return matmul(softmax(masked, { axis: -1 }), vExp)
    })
    assertAllClose(Array.from(outCausal.toTypedArray()), Array.from(refCausal.toTypedArray()), 1e-5, 'SDPA causal')

    // 3. Boolean array mask SDPA (must match causal when passed causalBool4d!)
    using outBoolMask = fastScaledDotProductAttention(q, k, v, { mask: causalBool4d })
    assertAllClose(Array.from(outBoolMask.toTypedArray()), Array.from(refCausal.toTypedArray()), 1e-5, 'SDPA bool array mask')

    // 4. Additive float32 array mask SDPA
    using additiveMask = tidy(() => where(causalBool4d, 0.0, -1e4))
    using outAdditiveMask = fastScaledDotProductAttention(q, k, v, { maskMode: 'array', mask: additiveMask })
    using refAdditive = tidy(() => {
      const scores = add(mul(matmul(q, transpose(kExp, [0, 1, 3, 2])), scale), additiveMask)
      return matmul(softmax(scores, { axis: -1 }), vExp)
    })
    assertAllClose(Array.from(outAdditiveMask.toTypedArray()), Array.from(refAdditive.toTypedArray()), 1e-5, 'SDPA additive array mask')
  })

  it('round-trips quantize, dequantize, and quantizedMatmul accurately across 4-bit, 8-bit, transpose=false, and mxfp4', () => {
    using x = makeDeterministicWeights(5, 128, 100)
    using w = makeDeterministicWeights(96, 128, 200)

    // 1. 4-bit affine quantization & quantizedMatmul vs dequantize + matmul
    const q4 = quantize(w, { groupSize: 64, bits: 4, mode: 'affine' })
    using w4 = q4.weights
    using s4 = q4.scales
    using b4 = q4.biases
    assert.deepEqual(w4.shape, [96, 16])
    assert.equal(w4.dtype, 'uint32')
    assert.deepEqual(s4.shape, [96, 2])
    assert.deepEqual(b4.shape, [96, 2])

    using dq4F16 = dequantize(w4, s4, b4)
    assert.equal(dq4F16.dtype, 'float16')
    using dq4F32 = dequantize(w4, s4, b4, { dtype: 'float32' })
    assert.equal(dq4F32.dtype, 'float32')

    using qmm4 = quantizedMatmul(x, w4, s4, b4)
    using ref4 = tidy(() => matmul(x, transpose(dq4F32)))
    assertAllClose(Array.from(qmm4.toTypedArray()), Array.from(ref4.toTypedArray()), 1e-4, '4-bit quantizedMatmul parity')

    // transpose: false path ([5, 96] @ dequant([96, 128]) -> [5, 128])
    using xLeft = makeDeterministicWeights(5, 96, 300)
    using qmmNoTrans = quantizedMatmul(xLeft, w4, s4, b4, { transpose: false })
    using refNoTrans = tidy(() => matmul(xLeft, dq4F32))
    assertAllClose(Array.from(qmmNoTrans.toTypedArray()), Array.from(refNoTrans.toTypedArray()), 1e-4, '4-bit quantizedMatmul(transpose=false)')

    // 2. 8-bit affine quantization reconstructs original float32 weights within ~1e-3
    const q8 = quantize(w, { groupSize: 32, bits: 8, mode: 'affine' })
    using w8 = q8.weights
    using s8 = q8.scales
    using b8 = q8.biases
    using dq8 = dequantize(w8, s8, b8, { groupSize: 32, bits: 8, dtype: 'float32' })
    assertAllClose(Array.from(dq8.toTypedArray()), Array.from(w.toTypedArray()), 2e-3, '8-bit affine reconstruction')

    // 3. Non-affine mxfp4 (2-tensor output -> biases: null, 3-arg dequantize, 4-arg quantizedMatmul)
    const qMx = quantize(w, { mode: 'mxfp4' })
    using wMx = qMx.weights
    using sMx = qMx.scales
    assert.equal(qMx.biases, null)
    using dqMx = dequantize(wMx, sMx, { mode: 'mxfp4', dtype: 'float32' })
    using qmmMx = quantizedMatmul(x, wMx, sMx, { mode: 'mxfp4' })
    using refMx = tidy(() => matmul(x, transpose(dqMx)))
    assertAllClose(Array.from(qmmMx.toTypedArray()), Array.from(refMx.toTypedArray()), 1e-4, 'mxfp4 quantizedMatmul parity')
  })

  it('executes a full 1-layer 4-bit quantized GQA (H=8, HKV=2, D=64) + fastRope + causal SDPA + SwiGLU block with float32 parity and 0 B memory leak over 200 tidy() steps', () => {
    const B = 2
    const L = 12
    const H = 8
    const HKV = 2
    const D = 64
    const hiddenDim = H * D // 512
    const kvDim = HKV * D // 128
    const ffnDim = 1024
    const eps = 1e-5

    // Allocate persistent block inputs & weights outside the 200-step loop
    const resources = []
    const track = t => {
      resources.push(t)
      return t
    }
    const trackQuant = q => {
      resources.push(q.weights, q.scales, q.biases)
      return q
    }

    try {
      const x = track(reshape(makeDeterministicWeights(B * L, hiddenDim, 10), [B, L, hiddenDim]))
      const attnNormW = track(array(Array.from({ length: hiddenDim }, (_, i) => 0.9 + 0.2 * Math.sin(i * 0.11)), { dtype: 'float32' }))
      const ffnNormW = track(array(Array.from({ length: hiddenDim }, (_, i) => 0.85 + 0.25 * Math.cos(i * 0.07)), { dtype: 'float32' }))

      const wqRaw = track(makeDeterministicWeights(hiddenDim, hiddenDim, 20))
      const wkRaw = track(makeDeterministicWeights(kvDim, hiddenDim, 30))
      const wvRaw = track(makeDeterministicWeights(kvDim, hiddenDim, 40))
      const woRaw = track(makeDeterministicWeights(hiddenDim, hiddenDim, 50))
      const wGateRaw = track(makeDeterministicWeights(ffnDim, hiddenDim, 60))
      const wUpRaw = track(makeDeterministicWeights(ffnDim, hiddenDim, 70))
      const wDownRaw = track(makeDeterministicWeights(hiddenDim, ffnDim, 80))

      const qWq = trackQuant(quantize(wqRaw, { groupSize: 64, bits: 4 }))
      const qWk = trackQuant(quantize(wkRaw, { groupSize: 64, bits: 4 }))
      const qWv = trackQuant(quantize(wvRaw, { groupSize: 64, bits: 4 }))
      const qWo = trackQuant(quantize(woRaw, { groupSize: 64, bits: 4 }))
      const qWGate = trackQuant(quantize(wGateRaw, { groupSize: 64, bits: 4 }))
      const qWUp = trackQuant(quantize(wUpRaw, { groupSize: 64, bits: 4 }))
      const qWDown = trackQuant(quantize(wDownRaw, { groupSize: 64, bits: 4 }))

      // Materialize all persistent quantized weights before capturing baseline memory
      evalSync(...resources)

      function forwardQuantizedBlock (inp) {
        return tidy(() => {
          const h = fastRmsNorm(inp, attnNormW, eps)
          const q = transpose(reshape(quantizedMatmul(h, qWq.weights, qWq.scales, qWq.biases), [B, L, H, D]), [0, 2, 1, 3])
          const k = transpose(reshape(quantizedMatmul(h, qWk.weights, qWk.scales, qWk.biases), [B, L, HKV, D]), [0, 2, 1, 3])
          const v = transpose(reshape(quantizedMatmul(h, qWv.weights, qWv.scales, qWv.biases), [B, L, HKV, D]), [0, 2, 1, 3])

          const qRope = fastRope(q, D, { base: 10000 })
          const kRope = fastRope(k, D, { base: 10000 })

          const attn = fastScaledDotProductAttention(qRope, kRope, v, { maskMode: 'causal' })
          const attnFlat = reshape(transpose(attn, [0, 2, 1, 3]), [B, L, hiddenDim])
          const x1 = add(inp, quantizedMatmul(attnFlat, qWo.weights, qWo.scales, qWo.biases))

          const h2 = fastRmsNorm(x1, ffnNormW, eps)
          const gate = silu(quantizedMatmul(h2, qWGate.weights, qWGate.scales, qWGate.biases))
          const up = quantizedMatmul(h2, qWUp.weights, qWUp.scales, qWUp.biases)
          const ffn = quantizedMatmul(mul(gate, up), qWDown.weights, qWDown.scales, qWDown.biases)
          return add(x1, ffn)
        })
      }

      function forwardDequantFloat32Ref (inp) {
        return tidy(() => {
          const refRms = (t, w) => mul(mul(t, rsqrt(add(mean(square(t), { axis: -1, keepDims: true }), eps))), w)
          const dqLinear = (t, qw) => {
            const dq = dequantize(qw.weights, qw.scales, qw.biases, { dtype: 'float32' })
            return matmul(t, transpose(dq))
          }

          const h = refRms(inp, attnNormW)
          const q = transpose(reshape(dqLinear(h, qWq), [B, L, H, D]), [0, 2, 1, 3])
          const k = transpose(reshape(dqLinear(h, qWk), [B, L, HKV, D]), [0, 2, 1, 3])
          const v = transpose(reshape(dqLinear(h, qWv), [B, L, HKV, D]), [0, 2, 1, 3])

          const qRope = fastRope(q, D, { base: 10000 })
          const kRope = fastRope(k, D, { base: 10000 })

          // Manual GQA head repeat [B, 2, L, 64] -> [B, 8, L, 64] + manual causal tril mask + softmax
          const kExp = reshape(broadcastTo(reshape(kRope, [B, HKV, 1, L, D]), [B, HKV, H / HKV, L, D]), [B, H, L, D])
          const vExp = reshape(broadcastTo(reshape(v, [B, HKV, 1, L, D]), [B, HKV, H / HKV, L, D]), [B, H, L, D])
          const scores = mul(matmul(qRope, transpose(kExp, [0, 1, 3, 2])), 1 / Math.sqrt(D))
          const causalMask = reshape(tril(ones([L, L], { dtype: 'bool' })), [1, 1, L, L])
          const probs = softmax(where(causalMask, scores, -1e9), { axis: -1 })
          const attn = matmul(probs, vExp)

          const attnFlat = reshape(transpose(attn, [0, 2, 1, 3]), [B, L, hiddenDim])
          const x1 = add(inp, dqLinear(attnFlat, qWo))

          const h2 = refRms(x1, ffnNormW)
          const gatePre = dqLinear(h2, qWGate)
          const gate = mul(gatePre, sigmoid(gatePre))
          const up = dqLinear(h2, qWUp)
          const ffn = dqLinear(mul(gate, up), qWDown)
          return add(x1, ffn)
        })
      }

      // 1. Verify numerical parity between fused quantized block and float32 dequantize + matmul reference
      {
        using fusedOut = forwardQuantizedBlock(x)
        using refOut = forwardDequantFloat32Ref(x)
        assert.deepEqual(fusedOut.shape, [B, L, hiddenDim])
        assertAllClose(
          Array.from(fusedOut.toTypedArray()),
          Array.from(refOut.toTypedArray()),
          1e-4,
          '1-layer 4-bit GQA + RoPE + Causal SDPA + SwiGLU Transformer block'
        )
      }

      // 2. Warm up allocator once, clear cache, then assert 0 B active memory delta across 200 tidy() steps!
      tidy(() => {
        const warm = forwardQuantizedBlock(x)
        evalSync(warm)
      })
      clearCache()
      const baselineActive = memorySnapshot().active

      for (let step = 0; step < 200; step++) {
        tidy(() => {
          const out = forwardQuantizedBlock(x)
          evalSync(out)
        })
      }

      clearCache()
      const afterActive = memorySnapshot().active
      assert.equal(
        afterActive - baselineActive,
        0,
        `Expected 0 B active Unified Memory delta over 200 tidy() Transformer steps, baseline=${baselineActive} B, after=${afterActive} B`
      )
    } finally {
      for (const r of resources) {
        if (r && r.available) r.dispose()
      }
      clearCache()
    }
  })

  it('matches NCHW and transpose([0, 2, 3, 1]) NHWC groupNorm within 1e-5 (and float16/bfloat16 tolerances) plus 3D NCL/NLC parity', () => {
    const N = 2
    const C = 16
    const H = 6
    const W = 5
    const numGroups = 4
    const eps = 1e-5

    const rawNchw = Float32Array.from({ length: N * C * H * W }, (_, i) => Math.sin(i * 0.17) * 2.5 + (i % 7) * 0.15)
    const rawW = Float32Array.from({ length: C }, (_, i) => 0.75 + i * 0.05)
    const rawB = Float32Array.from({ length: C }, (_, i) => -0.3 + i * 0.04)

    // Analytical float32 NCHW GroupNorm reference
    const refNchw = new Float32Array(N * C * H * W)
    const cPerG = C / numGroups
    const groupElems = cPerG * H * W
    for (let n = 0; n < N; n++) {
      for (let g = 0; g < numGroups; g++) {
        let sumVal = 0
        for (let cg = 0; cg < cPerG; cg++) {
          const c = g * cPerG + cg
          for (let hw = 0; hw < H * W; hw++) {
            sumVal += rawNchw[((n * C + c) * H * W) + hw]
          }
        }
        const meanVal = sumVal / groupElems
        let varSum = 0
        for (let cg = 0; cg < cPerG; cg++) {
          const c = g * cPerG + cg
          for (let hw = 0; hw < H * W; hw++) {
            const d = rawNchw[((n * C + c) * H * W) + hw] - meanVal
            varSum += d * d
          }
        }
        const invStd = 1 / Math.sqrt(varSum / groupElems + eps)
        for (let cg = 0; cg < cPerG; cg++) {
          const c = g * cPerG + cg
          for (let hw = 0; hw < H * W; hw++) {
            const idx = ((n * C + c) * H * W) + hw
            refNchw[idx] = (rawNchw[idx] - meanVal) * invStd * rawW[c] + rawB[c]
          }
        }
      }
    }

    // 1. float32 NCHW vs NHWC (transpose([0, 2, 3, 1])) within 1e-5
    {
      using xNchw = array(rawNchw, [N, C, H, W], { dtype: 'float32' })
      using xNhwc = transpose(xNchw, [0, 2, 3, 1])
      using w = array(rawW, [C], { dtype: 'float32' })
      using b = array(rawB, [C], { dtype: 'float32' })

      using yNchw = groupNorm(xNchw, w, b, { numGroups, eps, layout: 'NCHW' })
      using yNhwc = groupNorm(xNhwc, w, b, { numGroups, eps, layout: 'NHWC' })
      using yNhwcAsNchw = transpose(yNhwc, [0, 3, 1, 2])

      assertAllClose(Array.from(yNchw.toTypedArray()), Array.from(refNchw), 1e-5, 'groupNorm float32 vs analytical')
      assertAllClose(
        Array.from(yNchw.toTypedArray()),
        Array.from(yNhwcAsNchw.toTypedArray()),
        1e-5,
        'groupNorm float32 NCHW vs NHWC'
      )
    }

    // 2. float16 & bfloat16 NCHW vs NHWC parity
    for (const [dtype, tol] of [['float16', 5e-3], ['bfloat16', 3e-2]]) {
      using xNchw = array(rawNchw, [N, C, H, W], { dtype })
      using xNhwc = transpose(xNchw, [0, 2, 3, 1])
      using w = array(rawW, [C], { dtype })
      using b = array(rawB, [C], { dtype })

      using yNchw = groupNorm(xNchw, w, b, { numGroups, eps, layout: 'NCHW' })
      using yNhwc = groupNorm(xNhwc, w, b, { numGroups, eps, layout: 'NHWC' })
      assert.equal(yNchw.dtype, dtype)
      assert.equal(yNhwc.dtype, dtype)
      using yNhwcAsNchw = transpose(yNhwc, [0, 3, 1, 2])

      assertAllClose(
        Array.from(yNchw.toFloat32Array()),
        Array.from(yNhwcAsNchw.toFloat32Array()),
        tol,
        `groupNorm ${dtype} NCHW vs NHWC`
      )
    }

    // 3. 3D audio vocoder NCL vs NLC parity
    {
      using xNcl = array(rawNchw.slice(0, N * C * 15), [N, C, 15], { dtype: 'float32' })
      using xNlc = transpose(xNcl, [0, 2, 1])
      using w = array(rawW, [C])
      using b = array(rawB, [C])
      using yNcl = groupNorm(xNcl, w, b, { numGroups, eps, layout: 'NCL' })
      using yNlc = groupNorm(xNlc, w, b, { numGroups, eps, layout: 'NLC' })
      using yNlcAsNcl = transpose(yNlc, [0, 2, 1])
      assertAllClose(Array.from(yNcl.toTypedArray()), Array.from(yNlcAsNcl.toTypedArray()), 1e-5, 'groupNorm 3D NCL vs NLC')
    }
  })

  it('round-trips 6-bit affine quantization (quantize, dequantize, and quantizedMatmul) accurately on Metal GPU', () => {
    const M = 4
    const K = 128
    const N = 32
    const xRaw = Float32Array.from({ length: M * K }, (_, i) => Math.sin(i * 0.09) * 0.5)
    const wRaw = Float32Array.from({ length: N * K }, (_, i) => Math.cos(i * 0.05) * 0.4)

    using x = array(xRaw, [M, K], { dtype: 'float32' })
    using w = array(wRaw, [N, K], { dtype: 'float32' })

    const q6 = quantize(w, { groupSize: 64, bits: 6, mode: 'affine' })
    try {
      // 128 * 6 / 32 = 24 uint32 words per row
      assert.deepEqual(q6.weights.shape, [N, 24])
      assert.deepEqual(q6.scales.shape, [N, 2])
      assert.deepEqual(q6.biases.shape, [N, 2])

      using dq = dequantize(q6.weights, q6.scales, q6.biases, { groupSize: 64, bits: 6, dtype: 'float32' })
      assertAllClose(Array.from(dq.toTypedArray()), Array.from(wRaw), 2e-2, '6-bit affine dequantize accuracy')

      using qmmOut = quantizedMatmul(x, q6.weights, q6.scales, q6.biases, {
        transpose: true,
        groupSize: 64,
        bits: 6
      })
      using refOut = matmul(x, transpose(dq))
      assert.deepEqual(qmmOut.shape, [M, N])
      assertAllClose(Array.from(qmmOut.toTypedArray()), Array.from(refOut.toTypedArray()), 1e-3, '6-bit quantizedMatmul parity')
    } finally {
      q6.weights.dispose()
      q6.scales.dispose()
      q6.biases.dispose()
    }
  })

  it('executes top-2 token-routed 4-bit MoE gatherQmm (unsorted & sortedIndices: true) matching per-expert quantizedMatmul with 0 B leak', () => {
    const numExperts = 4
    const numTokens = 6
    const topK = 2
    const inDim = 128
    const outDim = 64

    // Quantize 4 distinct expert matrices [outDim, inDim] into stacked [numExperts, outDim, packedIn]
    const qExperts = []
    for (let e = 0; e < numExperts; e++) {
      using wFloat = makeDeterministicWeights(outDim, inDim, e * 997)
      qExperts.push(quantize(wFloat, { groupSize: 64, bits: 4, mode: 'affine' }))
    }

    try {
      using stackedW = stack(qExperts.map(q => q.weights), { axis: 0 })
      using stackedS = stack(qExperts.map(q => q.scales), { axis: 0 })
      using stackedB = stack(qExperts.map(q => q.biases), { axis: 0 })

      const xRaw = Float32Array.from({ length: numTokens * inDim }, (_, i) => Math.sin(i * 0.071) * 0.6)
      using x2d = array(xRaw, [numTokens, inDim], { dtype: 'float32' })
      // Shape [numTokens, 1, 1, inDim] broadcasts against rhsIndices [numTokens, topK] -> [numTokens, topK, 1, outDim]
      using xRoutedInput = reshape(x2d, [numTokens, 1, 1, inDim])

      const routingTable = [
        [2, 0],
        [3, 1],
        [0, 3],
        [1, 2],
        [3, 0],
        [2, 1]
      ]
      using rhsIndices = array(routingTable, { dtype: 'uint32' })
      using gateScores = softmax(
        array([
          [1.2, 0.4],
          [0.9, 0.8],
          [2.0, 0.1],
          [0.5, 0.5],
          [1.5, -0.3],
          [0.7, 0.2]
        ], { dtype: 'float32' }),
        { axis: -1 }
      )

      // 1. Unsorted top-2 routed MoE forward pass via gatherQmm
      using moeExpertOuts = gatherQmm(xRoutedInput, stackedW, stackedS, stackedB, {
        rhsIndices,
        groupSize: 64,
        bits: 4
      })
      assert.deepEqual(moeExpertOuts.shape, [numTokens, topK, 1, outDim])

      using moeCombined = tidy(() => {
        const squeezed = reshape(moeExpertOuts, [numTokens, topK, outDim])
        const gates = reshape(gateScores, [numTokens, topK, 1])
        return sum(mul(squeezed, gates), { axis: 1 })
      })
      assert.deepEqual(moeCombined.shape, [numTokens, outDim])

      // Reference: run per-(token, slot) quantizedMatmul against the individual expert
      const gateFlat = gateScores.toTypedArray()
      const refCombined = new Float32Array(numTokens * outDim)
      for (let t = 0; t < numTokens; t++) {
        using xTok = take(x2d, [t], { axis: 0 }) // [1, inDim]
        for (let k = 0; k < topK; k++) {
          const expId = routingTable[t][k]
          const qExp = qExperts[expId]
          using refSlot = quantizedMatmul(xTok, qExp.weights, qExp.scales, qExp.biases, {
            groupSize: 64,
            bits: 4
          })
          const slotVals = refSlot.toTypedArray()
          const g = gateFlat[t * topK + k]
          for (let d = 0; d < outDim; d++) {
            refCombined[t * outDim + d] += g * slotVals[d]
          }
        }
      }
      assertAllClose(Array.from(moeCombined.toTypedArray()), Array.from(refCombined), 1e-4, 'top-2 MoE gatherQmm parity')

      // 2. Pre-sorted expert batch mode (sortedIndices: true) parity
      const pairs = []
      for (let t = 0; t < numTokens; t++) {
        for (let k = 0; k < topK; k++) {
          pairs.push({ token: t, slot: k, expert: routingTable[t][k] })
        }
      }
      pairs.sort((a, b) => a.expert - b.expert || a.token - b.token)

      using sortedTokenIds = array(pairs.map(p => p.token), { dtype: 'int32' })
      using sortedExpertIds = array(pairs.map(p => p.expert), { dtype: 'uint32' })
      using xSorted = reshape(take(x2d, sortedTokenIds, { axis: 0 }), [pairs.length, 1, inDim])

      using sortedOut = gatherQmm(xSorted, stackedW, stackedS, stackedB, {
        rhsIndices: sortedExpertIds,
        groupSize: 64,
        bits: 4,
        sortedIndices: true
      })
      using unsortedSameOrder = gatherQmm(xSorted, stackedW, stackedS, stackedB, {
        rhsIndices: sortedExpertIds,
        groupSize: 64,
        bits: 4,
        sortedIndices: false
      })
      assert.deepEqual(sortedOut.shape, [pairs.length, 1, outDim])
      assertAllClose(
        Array.from(sortedOut.toTypedArray()),
        Array.from(unsortedSameOrder.toTypedArray()),
        1e-4,
        'gatherQmm sortedIndices: true vs unsorted parity'
      )

      // 3. 0 B Unified Memory leak across 100 tidy() MoE steps
      evalSync(xRoutedInput, stackedW, stackedS, stackedB, rhsIndices, gateScores)
      clearCache()
      const baseActive = memorySnapshot().active
      for (let step = 0; step < 100; step++) {
        tidy(() => {
          const routed = gatherQmm(xRoutedInput, stackedW, stackedS, stackedB, {
            rhsIndices,
            groupSize: 64,
            bits: 4
          })
          const out = sum(
            mul(reshape(routed, [numTokens, topK, outDim]), reshape(gateScores, [numTokens, topK, 1])),
            { axis: 1 }
          )
          evalSync(out)
        })
      }
      clearCache()
      assert.equal(memorySnapshot().active - baseActive, 0, 'Expected 0 B active memory delta over 100 MoE steps')
    } finally {
      for (const q of qExperts) {
        q.weights.dispose()
        q.scales.dispose()
        q.biases.dispose()
      }
    }
  })

  it('compiles & executes custom Apple Metal Shading Language kernels (templated, atomicOutputs, bad-MSL trap, and 0 B leak)', () => {
    const N = 256
    using gate = array(Float32Array.from({ length: N }, (_, i) => Math.sin(i * 0.05) * 2.0), [N])
    using up = array(Float32Array.from({ length: N }, (_, i) => Math.cos(i * 0.03) * 1.5), [N])
    using res = array(Float32Array.from({ length: N }, (_, i) => (i - 128) * 0.01), [N])

    // 1. Reusable templated fused SwiGLU + residual kernel (`silu(gate) * up + res`) in float32 & float16
    using swigluResKernel = fastMetalKernel({
      name: 'fused_swiglu_residual',
      inputNames: ['gate', 'up', 'res'],
      outputNames: ['out'],
      header: `
        inline float fast_silu_f32(float x) {
          return x / (1.0f + metal::exp(-x));
        }
      `,
      source: `
        uint idx = thread_position_in_grid.x;
        if (idx < N_ELEMS) {
          float g = static_cast<float>(gate[idx]);
          float u = static_cast<float>(up[idx]);
          float r = static_cast<float>(res[idx]);
          float val = USE_SILU ? (fast_silu_f32(g) * u + r) : (g * u + r);
          out[idx] = static_cast<T>(val);
        }
      `
    })

    using refF32 = tidy(() => add(mul(silu(gate), up), res))
    const [customF32] = swigluResKernel.execute([gate, up, res], {
      outputShapes: [[N]],
      outputDtypes: ['float32'],
      grid: [N, 1, 1],
      threadgroup: [64, 1, 1],
      templateArgs: { T: 'float32', N_ELEMS: N, USE_SILU: true }
    })
    try {
      assertAllClose(Array.from(customF32.toTypedArray()), Array.from(refF32.toTypedArray()), 1e-5, 'custom MSL float32 parity')
    } finally {
      customF32.dispose()
    }

    using gate16 = gate.astype('float16')
    using up16 = up.astype('float16')
    using res16 = res.astype('float16')
    const [customF16] = swigluResKernel.execute([gate16, up16, res16], {
      outputShapes: [[N]],
      outputDtypes: ['float16'],
      grid: N,
      threadgroup: 64,
      templateArgs: [['T', 'float16'], ['N_ELEMS', N], ['USE_SILU', true]]
    })
    try {
      assert.equal(customF16.dtype, 'float16')
      assertAllClose(Array.from(customF16.toFloat32Array()), Array.from(refF32.toTypedArray()), 5e-3, 'custom MSL float16 parity')
    } finally {
      customF16.dispose()
    }

    // 2. atomicOutputs: true + initValue: 0 parallel histogram kernel
    const numBins = 8
    const binsRaw = Uint32Array.from({ length: 128 }, (_, i) => (i * 3 + 1) % numBins)
    const expectedHist = new Uint32Array(numBins)
    for (const b of binsRaw) expectedHist[b]++

    using binsTensor = array(binsRaw, [binsRaw.length])
    using histKernel = fastMetalKernel({
      name: 'atomic_histogram_u32',
      inputNames: ['bins'],
      outputNames: ['counts'],
      atomicOutputs: true,
      source: `
        uint idx = thread_position_in_grid.x;
        if (idx < N_ITEMS) {
          uint b = bins[idx];
          atomic_fetch_add_explicit(&counts[b], 1u, memory_order_relaxed);
        }
      `
    })

    const [histOut] = histKernel.execute([binsTensor], {
      outputShapes: [[numBins]],
      outputDtypes: ['uint32'],
      grid: [128, 1, 1],
      threadgroup: [32, 1, 1],
      templateArgs: { N_ITEMS: 128 },
      initValue: 0
    })
    try {
      assert.deepEqual(Array.from(histOut.toTypedArray()), Array.from(expectedHist))
    } finally {
      histOut.dispose()
    }

    // 3. Invalid MSL shader string must trap cleanly via Bridge_OnMLXError into MLXError without crashing Node!
    using brokenKernel = fastMetalKernel({
      name: 'intentionally_broken_msl',
      inputNames: ['x'],
      outputNames: ['y'],
      source: 'uint idx = thread_position_in_grid.x; y[idx] = unknown_msl_intrinsic(@@@);'
    })
    assert.throws(
      () => {
        tidy(() => {
          const [badOut] = brokenKernel.execute([gate], {
            outputShapes: [[N]],
            outputDtypes: ['float32'],
            grid: [N, 1, 1],
            threadgroup: [64, 1, 1]
          })
          evalSync(badOut)
        })
      },
      err => err instanceof MLXError && err.code === ERR_CODES.EVAL_FAILED
    )

    // Subsequent GPU operations must continue cleanly after a trapped JIT compile error, with 0 B memory leak!
    evalSync(gate, up, res)
    clearCache()
    const baselineActive = memorySnapshot().active
    for (let step = 0; step < 100; step++) {
      tidy(() => {
        const [out] = swigluResKernel.execute([gate, up, res], {
          outputShapes: [[N]],
          outputDtypes: ['float32'],
          grid: [N, 1, 1],
          threadgroup: [64, 1, 1],
          templateArgs: { T: 'float32', N_ELEMS: N, USE_SILU: true }
        })
        evalSync(out)
      })
    }
    assert.equal(swigluResKernel.available, true, 'reusable kernel must stay alive across 100 tidy() calls')
    clearCache()
    assert.equal(memorySnapshot().active - baselineActive, 0, 'Expected 0 B active memory delta over 100 custom kernel steps')
  })
})
