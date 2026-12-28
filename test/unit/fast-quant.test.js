import { describe, it, mock, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import driver from '../../driver.js'
import { DTYPE_TO_CODE } from '../../lib/dtype.js'
import {
  MLXError,
  ERR_CODES,
  zeros,
  ones,
  tidy,
  asyncTidy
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
  MLXMetalKernel,
  fastMetalKernel
} from '../../lib/fast.js'
import {
  quantize,
  dequantize,
  quantizedMatmul,
  gatherQmm
} from '../../lib/quant.js'

function installFastQuantMock () {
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
  const countAliveScalars = () => [...handles.values()].filter(e => e.alive && e.shape.length === 0).length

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
  mock.method(driver, 'ones', (s, c) => make(Array.from(s), c))
  mock.method(driver, 'fromTypedArray', (_v, s, _sc, tc) => make(Array.from(s), tc))
  mock.method(driver, 'fromScalarFloat', (_v, c) => make([], c))
  mock.method(driver, 'fromScalarInt', (_v, c) => make([], c))
  mock.method(driver, 'fromScalarBool', (_v, c) => make([], c))
  mock.method(driver, 'astype', (h, tc) => make(live(h).shape, tc))
  mock.method(driver, 'reshape', (h, s) => make(Array.from(s), live(h).dtypeCode))
  mock.method(driver, 'contiguous', h => make([...live(h).shape], live(h).dtypeCode))
  mock.method(driver, 'transpose', (h, axes) => {
    const e = live(h)
    const outShape = axes ? Array.from(axes).map(i => e.shape[i]) : [...e.shape].reverse()
    return make(outShape, e.dtypeCode)
  })

  mock.method(driver, 'square', h => make(live(h).shape, live(h).dtypeCode))
  for (const op of ['sigmoid', 'tanh', 'erf']) {
    mock.method(driver, op, h => {
      const e = live(h)
      const outDtype = [DTYPE_TO_CODE.float16, DTYPE_TO_CODE.bfloat16, DTYPE_TO_CODE.float32].includes(e.dtypeCode)
        ? e.dtypeCode
        : DTYPE_TO_CODE.float32
      calls.push({ op, shape: [...e.shape], dtypeCode: e.dtypeCode })
      return make(e.shape, outDtype)
    })
  }

  for (const binOp of ['add', 'sub', 'mul', 'div', 'maximum']) {
    mock.method(driver, binOp, (aH, bH) => {
      const aE = live(aH)
      const bE = live(bH)
      const outRank = Math.max(aE.shape.length, bE.shape.length)
      const outShape = []
      for (let i = 0; i < outRank; i++) {
        const da = aE.shape[aE.shape.length - 1 - i] ?? 1
        const db = bE.shape[bE.shape.length - 1 - i] ?? 1
        outShape.unshift(Math.max(da, db))
      }
      return make(outShape, aE.dtypeCode)
    })
  }

  for (const triOp of ['tril', 'triu']) {
    mock.method(driver, triOp, (h, k) => {
      const e = live(h)
      calls.push({ op: triOp, k })
      return make(e.shape, e.dtypeCode)
    })
  }

  mock.method(driver, 'fastRmsNorm', (xH, wH, eps) => {
    const xE = live(xH)
    if (wH !== null) live(wH)
    calls.push({ op: 'fastRmsNorm', hasWeight: wH !== null, eps })
    return make(xE.shape, xE.dtypeCode)
  })

  mock.method(driver, 'fastLayerNorm', (xH, wH, bH, eps) => {
    const xE = live(xH)
    if (wH !== null) live(wH)
    if (bH !== null) live(bH)
    calls.push({ op: 'fastLayerNorm', hasWeight: wH !== null, hasBias: bH !== null, eps })
    return make(xE.shape, xE.dtypeCode)
  })

  mock.method(driver, 'fastRope', (xH, dims, traditional, base, scale, offset, freqsH) => {
    const xE = live(xH)
    const offsetIsHandle = typeof offset === 'object' && offset !== null
    if (offsetIsHandle) live(offset)
    if (freqsH !== null) live(freqsH)
    calls.push({
      op: 'fastRope',
      dims,
      traditional,
      base,
      scale,
      offset: offsetIsHandle ? 'tensor' : offset,
      hasFreqs: freqsH !== null
    })
    return make(xE.shape, xE.dtypeCode)
  })

  mock.method(driver, 'fastScaledDotProductAttention', (qH, kH, vH, scale, maskMode, maskH) => {
    const qE = live(qH)
    live(kH)
    const vE = live(vH)
    if (maskH !== null) live(maskH)
    calls.push({
      op: 'fastScaledDotProductAttention',
      scale,
      maskMode,
      hasMask: maskH !== null
    })
    return make([qE.shape[0], qE.shape[1], qE.shape[2], vE.shape[3]], qE.dtypeCode)
  })

  mock.method(driver, 'quantize', (wH, groupSize, bits, mode) => {
    const wE = live(wH)
    calls.push({ op: 'quantize', groupSize, bits, mode })
    const wqShape = [...wE.shape]
    wqShape[wqShape.length - 1] = (wE.shape[wE.shape.length - 1] * bits) / 32
    const sShape = [...wE.shape]
    sShape[sShape.length - 1] = wE.shape[wE.shape.length - 1] / groupSize
    if (mode === 'affine') {
      return [
        make(wqShape, DTYPE_TO_CODE.uint32),
        make(sShape, wE.dtypeCode),
        make(sShape, wE.dtypeCode)
      ]
    }
    return [
      make(wqShape, DTYPE_TO_CODE.uint32),
      make(sShape, DTYPE_TO_CODE.uint8)
    ]
  })

  mock.method(driver, 'dequantize', (wH, sH, bH, groupSize, bits, dtypeCode, mode) => {
    const wE = live(wH)
    const sE = live(sH)
    if (bH !== null) live(bH)
    calls.push({
      op: 'dequantize',
      hasBiases: bH !== null,
      groupSize,
      bits,
      dtypeCode,
      mode
    })
    const outShape = [...wE.shape]
    outShape[outShape.length - 1] = (wE.shape[wE.shape.length - 1] * 32) / bits
    const outCode = dtypeCode ?? (mode === 'affine' ? sE.dtypeCode : DTYPE_TO_CODE.bfloat16)
    return make(outShape, outCode)
  })

  mock.method(driver, 'quantizedMatmul', (xH, wH, sH, bH, transpose, groupSize, bits, mode) => {
    const xE = live(xH)
    const wE = live(wH)
    live(sH)
    if (bH !== null) live(bH)
    calls.push({
      op: 'quantizedMatmul',
      hasBiases: bH !== null,
      transpose,
      groupSize,
      bits,
      mode
    })
    const outCols = transpose
      ? wE.shape[wE.shape.length - 2]
      : (wE.shape[wE.shape.length - 1] * 32) / bits
    const outShape = [...xE.shape]
    outShape[outShape.length - 1] = outCols
    return make(outShape, xE.dtypeCode)
  })

  mock.method(driver, 'gatherQmm', (
    xH, wH, sH, bH, lhsH, rhsH, transpose, groupSize, bits, mode, globalScaleH, sortedIndices
  ) => {
    const xE = live(xH)
    const wE = live(wH)
    live(sH)
    if (bH !== null) live(bH)
    const lhsE = lhsH !== null ? live(lhsH) : null
    const rhsE = rhsH !== null ? live(rhsH) : null
    if (globalScaleH !== null) live(globalScaleH)

    calls.push({
      op: 'gatherQmm',
      hasBiases: bH !== null,
      hasLhs: lhsH !== null,
      hasRhs: rhsH !== null,
      hasGlobalScale: globalScaleH !== null,
      transpose,
      groupSize,
      bits,
      mode,
      sortedIndices
    })

    const outCols = transpose
      ? wE.shape[wE.shape.length - 2]
      : (wE.shape[wE.shape.length - 1] * 32) / bits

    if (!lhsE && !rhsE) {
      const outShape = [...xE.shape]
      outShape[outShape.length - 1] = outCols
      return make(outShape, xE.dtypeCode)
    }

    const batchShape = rhsE ? [...rhsE.shape] : [...lhsE.shape]
    const outShape = [...batchShape, xE.shape[xE.shape.length - 2], outCols]
    return make(outShape, xE.dtypeCode)
  })

  const kernels = new Map()
  const countAliveKernels = () => [...kernels.values()].filter(k => k.alive).length

  mock.method(driver, 'fastMetalKernelNew', (
    name, inputNames, outputNames, source, header, ensureRowContiguous, atomicOutputs
  ) => {
    const kh = { kernelId: nextId++ }
    kernels.set(kh, {
      alive: true,
      name,
      inputNames: [...inputNames],
      outputNames: [...outputNames]
    })
    calls.push({
      op: 'fastMetalKernelNew',
      name,
      inputNames: [...inputNames],
      outputNames: [...outputNames],
      header,
      ensureRowContiguous,
      atomicOutputs
    })
    return kh
  })

  mock.method(driver, 'freeMetalKernel', kh => {
    const k = kernels.get(kh)
    if (!k || !k.alive) return false
    k.alive = false
    calls.push({ op: 'freeMetalKernel', name: k.name })
    return true
  })

  mock.method(driver, 'fastMetalKernelApply', (
    kh, inputHandles, outputShapes, outputDtypeCodes, grid, threadgroup, templateArgs, initValue, verbose
  ) => {
    const k = kernels.get(kh)
    if (!k || !k.alive) {
      const err = new Error('Disposed kernel')
      err.code = 'MLX_ERR_DISPOSED'
      throw err
    }
    for (const h of inputHandles) live(h)
    calls.push({
      op: 'fastMetalKernelApply',
      name: k.name,
      inCount: inputHandles.length,
      outputShapes: outputShapes.map(s => Array.from(s)),
      outputDtypeCodes: Array.from(outputDtypeCodes),
      grid: Array.from(grid),
      threadgroup: Array.from(threadgroup),
      templateArgs,
      initValue,
      verbose
    })
    return outputShapes.map((s, idx) => make(Array.from(s), outputDtypeCodes[idx]))
  })

  return { handles, kernels, calls, countAlive, countAliveScalars, countAliveKernels }
}

describe('fast kernels, activations & affine quantization unit tests (mocked driver)', () => {
  afterEach(() => {
    mock.restoreAll()
  })

  it('runs activations with scalar auto-coercion and zero leaked intermediates outside tidy()', () => {
    const { calls, countAlive, countAliveScalars } = installFastQuantMock()

    using x = zeros([4, 8], { dtype: 'float16' })
    const baseline = countAlive()

    // Tensor activations: even multi-op silu/gelu/relu must leave ONLY 1 output alive!
    const rSig = sigmoid(x)
    assert.equal(countAlive(), baseline + 1)
    rSig.dispose()

    const rTanh = tanh(x)
    assert.equal(countAlive(), baseline + 1)
    rTanh.dispose()

    const rErf = erf(x)
    assert.equal(countAlive(), baseline + 1)
    rErf.dispose()

    const rRelu = relu(x)
    assert.equal(rRelu.dtype, 'float16')
    assert.equal(countAlive(), baseline + 1, 'relu leaked temporary scalar 0')
    rRelu.dispose()

    const rSilu = silu(x)
    assert.equal(rSilu.dtype, 'float16')
    assert.equal(countAlive(), baseline + 1, 'silu leaked intermediate sigmoid tensor')
    rSilu.dispose()

    const rGeluExact = gelu(x)
    assert.equal(rGeluExact.dtype, 'float16')
    assert.equal(countAlive(), baseline + 1, 'exact gelu leaked intermediates')
    rGeluExact.dispose()

    const rGeluTanh1 = gelu(x, true)
    assert.equal(countAlive(), baseline + 1, 'tanh gelu (boolean arg) leaked intermediates')
    rGeluTanh1.dispose()

    const rGeluTanh2 = gelu(x, { approximate: 'tanh' })
    assert.equal(countAlive(), baseline + 1, 'tanh gelu (options arg) leaked intermediates')
    rGeluTanh2.dispose()

    const rGeluNone = gelu(x, { approximate: 'none' })
    assert.equal(countAlive(), baseline + 1)
    rGeluNone.dispose()

    const rGeluStr = gelu(x, 'tanh')
    assert.equal(countAlive(), baseline + 1)
    rGeluStr.dispose()

    // JS primitive scalar auto-coercion: temporary input scalars must be disposed in finally!
    for (const fn of [
      () => sigmoid(0.5),
      () => tanh(-1.0),
      () => erf(0.25),
      () => relu(-3),
      () => silu(2.0),
      () => gelu(1.0),
      () => gelu(1.0, true),
      () => sigmoid(true),
      () => silu(2n)
    ]) {
      const out = fn()
      assert.deepEqual(out.shape, [])
      assert.equal(countAlive(), baseline + 1, 'Scalar auto-coercion leaked temporary scalar')
      out.dispose()
    }

    assert.equal(countAliveScalars(), 0)
    assert.ok(calls.some(c => c.op === 'erf'))
    assert.ok(calls.some(c => c.op === 'tanh'))
    assert.ok(calls.some(c => c.op === 'sigmoid'))
  })

  it('routes tril and triu with numeric k and { k } options and validates rank >= 2', () => {
    const { calls } = installFastQuantMock()

    using m = zeros([4, 4])
    using l0 = tril(m)
    assert.deepEqual(calls.at(-1), { op: 'tril', k: 0 })
    using lNeg = tril(m, -1)
    assert.deepEqual(calls.at(-1), { op: 'tril', k: -1 })
    using lOpt = tril(m, { k: 2 })
    assert.deepEqual(calls.at(-1), { op: 'tril', k: 2 })

    using u0 = triu(m)
    assert.deepEqual(calls.at(-1), { op: 'triu', k: 0 })
    using uPos = triu(m, 1)
    assert.deepEqual(calls.at(-1), { op: 'triu', k: 1 })
    using uOpt = triu(m, { k: -2 })
    assert.deepEqual(calls.at(-1), { op: 'triu', k: -2 })

    assert.ok(l0 && lNeg && lOpt && u0 && uPos && uOpt)

    using v1d = zeros([4])
    assert.throws(
      () => tril(v1d),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => triu(v1d),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => tril(m, 1.5),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
  })

  it('routes fastRmsNorm, fastLayerNorm, fastRope, and fastScaledDotProductAttention with all option variants', () => {
    const { calls } = installFastQuantMock()

    using x = zeros([2, 8, 64])
    using w = zeros([64])
    using b = zeros([64])

    // fastRmsNorm
    using rn1 = fastRmsNorm(x)
    assert.deepEqual(calls.at(-1), { op: 'fastRmsNorm', hasWeight: false, eps: 1e-5 })
    using rn2 = fastRmsNorm(x, w, 1e-6)
    assert.deepEqual(calls.at(-1), { op: 'fastRmsNorm', hasWeight: true, eps: 1e-6 })
    using rn3 = fastRmsNorm(x, null, { eps: 1e-4 })
    assert.deepEqual(calls.at(-1), { op: 'fastRmsNorm', hasWeight: false, eps: 1e-4 })
    using rn4 = fastRmsNorm(x, { eps: 2e-5 })
    assert.deepEqual(calls.at(-1), { op: 'fastRmsNorm', hasWeight: false, eps: 2e-5 })
    assert.ok(rn1 && rn2 && rn3 && rn4)

    // fastLayerNorm
    using ln1 = fastLayerNorm(x)
    assert.deepEqual(calls.at(-1), { op: 'fastLayerNorm', hasWeight: false, hasBias: false, eps: 1e-5 })
    using ln2 = fastLayerNorm(x, w, b, { eps: 1e-6 })
    assert.deepEqual(calls.at(-1), { op: 'fastLayerNorm', hasWeight: true, hasBias: true, eps: 1e-6 })
    assert.ok(ln1 && ln2)

    // fastRope: default, dynamic tensor offset, custom freqs (base omitted -> null)
    using q = zeros([2, 8, 16, 64])
    using rp1 = fastRope(q, 64)
    assert.deepEqual(calls.at(-1), {
      op: 'fastRope',
      dims: 64,
      traditional: false,
      base: 10000,
      scale: 1.0,
      offset: 0,
      hasFreqs: false
    })

    using dynOff = zeros([2], { dtype: 'int32' })
    using rp2 = fastRope(q, 32, { traditional: true, base: 500000, scale: 0.5, offset: dynOff })
    assert.deepEqual(calls.at(-1), {
      op: 'fastRope',
      dims: 32,
      traditional: true,
      base: 500000,
      scale: 0.5,
      offset: 'tensor',
      hasFreqs: false
    })

    using freqs = zeros([32])
    using rp3 = fastRope(q, 64, { freqs })
    assert.deepEqual(calls.at(-1), {
      op: 'fastRope',
      dims: 64,
      traditional: false,
      base: null,
      scale: 1.0,
      offset: 0,
      hasFreqs: true
    })
    assert.ok(rp1 && rp2 && rp3)

    // fastScaledDotProductAttention: unmasked, causal, and array mask (GQA H=8, HKV=2)
    using k = zeros([2, 2, 16, 64])
    using v = zeros([2, 2, 16, 64])

    using sdpa1 = fastScaledDotProductAttention(q, k, v)
    assert.deepEqual(sdpa1.shape, [2, 8, 16, 64])
    assert.deepEqual(calls.at(-1), {
      op: 'fastScaledDotProductAttention',
      scale: 0.125,
      maskMode: '',
      hasMask: false
    })

    using sdpa2 = fastScaledDotProductAttention(q, k, v, { maskMode: 'causal' })
    assert.deepEqual(calls.at(-1), {
      op: 'fastScaledDotProductAttention',
      scale: 0.125,
      maskMode: 'causal',
      hasMask: false
    })

    using maskArr = zeros([1, 1, 16, 16], { dtype: 'bool' })
    using sdpa3 = fastScaledDotProductAttention(q, k, v, { mask: maskArr, scale: 0.25 })
    assert.deepEqual(calls.at(-1), {
      op: 'fastScaledDotProductAttention',
      scale: 0.25,
      maskMode: 'array',
      hasMask: true
    })
    assert.ok(sdpa2 && sdpa3)
  })

  it('routes quantize, dequantize (3-arg & 4-arg), and quantizedMatmul (4-arg & 5-arg)', () => {
    const { calls } = installFastQuantMock()

    using w = zeros([128, 64], { dtype: 'float32' })
    using x = zeros([4, 64], { dtype: 'float16' })

    // Default affine 4-bit groupSize=64
    const qAffine = quantize(w)
    assert.deepEqual(calls.at(-1), { op: 'quantize', groupSize: 64, bits: 4, mode: 'affine' })
    assert.deepEqual(qAffine.weights.shape, [128, 8])
    assert.equal(qAffine.weights.dtype, 'uint32')
    assert.deepEqual(qAffine.scales.shape, [128, 1])
    assert.ok(qAffine.biases !== null)

    // Default dequantize -> float16
    using dqDefault = dequantize(qAffine.weights, qAffine.scales, qAffine.biases)
    assert.equal(dqDefault.dtype, 'float16')
    assert.deepEqual(dqDefault.shape, [128, 64])
    assert.deepEqual(calls.at(-1), {
      op: 'dequantize',
      hasBiases: true,
      groupSize: 64,
      bits: 4,
      dtypeCode: DTYPE_TO_CODE.float16,
      mode: 'affine'
    })

    // 4-arg dequantize -> float32
    using dqF32 = dequantize(qAffine.weights, qAffine.scales, qAffine.biases, { dtype: 'float32' })
    assert.equal(dqF32.dtype, 'float32')

    // 4-arg & 5-arg quantizedMatmul
    using qmm1 = quantizedMatmul(x, qAffine.weights, qAffine.scales, qAffine.biases)
    assert.deepEqual(qmm1.shape, [4, 128])
    assert.deepEqual(calls.at(-1), {
      op: 'quantizedMatmul',
      hasBiases: true,
      transpose: true,
      groupSize: 64,
      bits: 4,
      mode: 'affine'
    })

    using xNoTrans = zeros([4, 128], { dtype: 'float16' })
    using qmm2 = quantizedMatmul(xNoTrans, qAffine.weights, qAffine.scales, qAffine.biases, { transpose: false })
    assert.deepEqual(qmm2.shape, [4, 64])
    assert.equal(calls.at(-1).transpose, false)

    qAffine.weights.dispose()
    qAffine.scales.dispose()
    qAffine.biases.dispose()

    // Non-affine mode ('mxfp4') returning 2 tensors -> biases: null, plus 3-arg dequantize & 4-arg quantizedMatmul
    const qMx = quantize(w, { mode: 'mxfp4' })
    assert.equal(qMx.biases, null)
    assert.deepEqual(calls.at(-1), { op: 'quantize', groupSize: 32, bits: 4, mode: 'mxfp4' })

    using dqMx3Arg = dequantize(qMx.weights, qMx.scales, { mode: 'mxfp4', dtype: 'bfloat16' })
    assert.equal(dqMx3Arg.dtype, 'bfloat16')
    assert.deepEqual(calls.at(-1), {
      op: 'dequantize',
      hasBiases: false,
      groupSize: 32,
      bits: 4,
      dtypeCode: DTYPE_TO_CODE.bfloat16,
      mode: 'mxfp4'
    })

    using qmmMx4Arg = quantizedMatmul(x, qMx.weights, qMx.scales, { mode: 'mxfp4' })
    assert.deepEqual(qmmMx4Arg.shape, [4, 128])
    assert.deepEqual(calls.at(-1), {
      op: 'quantizedMatmul',
      hasBiases: false,
      transpose: true,
      groupSize: 32,
      bits: 4,
      mode: 'mxfp4'
    })

    qMx.weights.dispose()
    qMx.scales.dispose()
  })

  it('tracks all fast and quant tensors cleanly inside tidy(), asyncTidy(), and using', async () => {
    const { countAlive } = installFastQuantMock()

    using x = zeros([2, 64], { dtype: 'float32' })
    using w = zeros([64, 64], { dtype: 'float32' })
    const baseline = countAlive()

    const escaped = tidy(() => {
      const q = quantize(w)
      const h = fastRmsNorm(x)
      const proj = quantizedMatmul(h, q.weights, q.scales, q.biases)
      return gelu(silu(proj), true)
    })
    assert.equal(countAlive(), baseline + 1, 'tidy() failed to dispose intermediate quant/fast tensors')
    escaped.dispose()
    assert.equal(countAlive(), baseline)

    const asyncOut = await asyncTidy(async () => {
      const q = quantize(w)
      await Promise.resolve()
      const dq = dequantize(q.weights, q.scales, q.biases, { dtype: 'float32' })
      return relu(silu(dq))
    })
    assert.equal(countAlive(), baseline + 1, 'asyncTidy() failed to dispose intermediate quant/fast tensors')
    asyncOut.dispose()
    assert.equal(countAlive(), baseline)
  })

  it('enforces strict MLXError + ERR_CODES argument, dtype, shape, and disposed validation', () => {
    installFastQuantMock()

    const disposed = zeros([4, 64])
    disposed.dispose()

    using x3d = zeros([2, 4, 64])
    using x2d = zeros([4, 64])
    using x0d = zeros([])
    using i32 = zeros([4, 64], { dtype: 'int32' })
    using badW = zeros([32])
    using q4d = zeros([2, 8, 16, 64])
    using k4d = zeros([2, 2, 16, 64])
    using v4d = zeros([2, 2, 16, 64])

    // Disposed & invalid resource checks
    assert.throws(() => silu(disposed), err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED)
    assert.throws(() => silu('invalid'), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE)
    assert.throws(() => relu({}), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE)
    assert.throws(() => gelu(x2d, { approximate: 'bad' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)

    // Norm checks
    assert.throws(() => fastRmsNorm(x0d), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => fastRmsNorm(i32), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE)
    assert.throws(() => fastRmsNorm(x2d, badW), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => fastRmsNorm(x2d, null, -1), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => fastLayerNorm(x2d, null, badW), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)

    // RoPE checks
    assert.throws(() => fastRope(x2d, 64), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => fastRope(x3d, 63), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => fastRope(x3d, 128), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    using freqs = zeros([32])
    assert.throws(
      () => fastRope(x3d, 64, { base: 10000, freqs }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    using floatOffset = zeros([2], { dtype: 'float32' })
    assert.throws(
      () => fastRope(x3d, 64, { offset: floatOffset }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE
    )

    // SDPA checks
    assert.throws(
      () => fastScaledDotProductAttention(x3d, k4d, v4d),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    using badKHeads = zeros([2, 3, 16, 64])
    using badVHeads = zeros([2, 3, 16, 64])
    assert.throws(
      () => fastScaledDotProductAttention(q4d, badKHeads, badVHeads),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => fastScaledDotProductAttention(q4d, k4d, v4d, { maskMode: 'invalid' }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => fastScaledDotProductAttention(q4d, k4d, v4d, { maskMode: 'array' }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    using validMask = zeros([1, 1, 16, 16])
    assert.throws(
      () => fastScaledDotProductAttention(q4d, k4d, v4d, { maskMode: 'causal', mask: validMask }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )

    // Quantization checks
    assert.throws(() => quantize(i32), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE)
    using wBadCols = zeros([16, 50])
    assert.throws(() => quantize(wBadCols), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => quantize(x2d, { groupSize: 48 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => quantize(x2d, { bits: 7 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => quantize(x2d, { mode: 'unknown' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)

    const q = quantize(x2d)
    assert.throws(
      () => dequantize(q.weights, q.scales, null),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => dequantize(q.weights, q.scales, q.biases, { dtype: 'float64' }),
      err => err instanceof MLXError && err.code === ERR_CODES.FLOAT64_UNSUPPORTED
    )
    assert.throws(
      () => dequantize(q.weights, q.scales, q.biases, { dtype: 'int32' }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE
    )
    using badX = zeros([2, 32])
    assert.throws(
      () => quantizedMatmul(badX, q.weights, q.scales, q.biases),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    q.weights.dispose()
    q.scales.dispose()
    q.biases.dispose()
  })

  it('routes groupNorm across 4D (NHWC/NCHW), 3D (NLC/NCL), and 2D (NC) with zero leaked intermediates and strict validation', () => {
    const { calls, countAlive } = installFastQuantMock()

    using xNhwc = zeros([2, 8, 8, 32])
    using xNchw = zeros([2, 32, 8, 8])
    using xNlc = zeros([2, 16, 32])
    using xNcl = zeros([2, 32, 16])
    using xNc = zeros([2, 32])
    using w = ones([32])
    using b = zeros([32])

    const base = countAlive()
    using yNhwc = groupNorm(xNhwc, w, b, { numGroups: 8, eps: 1e-6, layout: 'NHWC' })
    assert.deepEqual(yNhwc.shape, [2, 8, 8, 32])
    assert.equal(countAlive(), base + 1, 'groupNorm NHWC leaked intermediates')

    using yNchw = groupNorm(xNchw, w, b, { numGroups: 8, layout: 'NCHW' })
    assert.deepEqual(yNchw.shape, [2, 32, 8, 8])
    assert.equal(countAlive(), base + 2, 'groupNorm NCHW leaked intermediates')

    // 2-arg options shorthand (null weight/bias)
    using yShorthand = groupNorm(xNhwc, { numGroups: 4, eps: 1e-5 })
    assert.deepEqual(yShorthand.shape, [2, 8, 8, 32])
    assert.equal(countAlive(), base + 3)

    // 3D NLC + NCL and 2D NC
    using yNlc = groupNorm(xNlc, w, b, { numGroups: 8 })
    assert.deepEqual(yNlc.shape, [2, 16, 32])
    using yNcl = groupNorm(xNcl, w, b, { numGroups: 8, layout: 'NCL' })
    assert.deepEqual(yNcl.shape, [2, 32, 16])
    using yNc = groupNorm(xNc, w, b, { numGroups: 8 })
    assert.deepEqual(yNc.shape, [2, 32])
    assert.equal(countAlive(), base + 6)
    assert.ok(calls.some(c => c.op === 'fastLayerNorm' && c.hasWeight === false && c.hasBias === false))

    // Validation checks
    using x1d = zeros([32])
    using x5d = zeros([1, 2, 2, 2, 32])
    using i32 = zeros([1, 4, 4, 32], { dtype: 'int32' })
    using badW = ones([16])

    assert.throws(() => groupNorm(x1d), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => groupNorm(x5d), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => groupNorm(i32), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE)
    assert.throws(() => groupNorm(xNhwc, null, null, { numGroups: 0 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => groupNorm(xNhwc, null, null, { numGroups: 7 }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => groupNorm(xNhwc, null, null, { layout: 'NLC' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => groupNorm(xNlc, null, null, { layout: 'NHWC' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => groupNorm(xNc, null, null, { layout: 'NHWC' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => groupNorm(xNhwc, badW, null, { numGroups: 8 }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => groupNorm(xNhwc, null, badW, { numGroups: 8 }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => groupNorm(xNhwc, null, null, { numGroups: 8, eps: 0 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => groupNorm(xNhwc, null, null, []), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
  })

  it('routes gatherQmm across 4-arg/5-arg forms, index coercions, sortedIndices, and nvfp4 globalScale with full validation', () => {
    const { calls, countAlive } = installFastQuantMock()

    // 4 experts, outDim = 32, inDim = 64 -> packed Q4_64 weights [4, 32, 8], scales/biases [4, 32, 1]
    using xTokens = zeros([6, 1, 1, 64], { dtype: 'float16' })
    using wExp = zeros([4, 32, 8], { dtype: 'uint32' })
    using sExp = ones([4, 32, 1], { dtype: 'float16' })
    using bExp = zeros([4, 32, 1], { dtype: 'float16' })
    using rhsIdxTensor = zeros([6, 2], { dtype: 'uint32' })

    const base = countAlive()

    // 5-arg form with MLXArray rhsIndices
    using out5 = gatherQmm(xTokens, wExp, sExp, bExp, { rhsIndices: rhsIdxTensor })
    assert.deepEqual(out5.shape, [6, 2, 1, 32])
    assert.deepEqual(calls[calls.length - 1], {
      op: 'gatherQmm',
      hasBiases: true,
      hasLhs: false,
      hasRhs: true,
      hasGlobalScale: false,
      transpose: true,
      groupSize: 64,
      bits: 4,
      mode: 'affine',
      sortedIndices: false
    })

    // 4-arg options form with JS array rhsIndices + TypedArray lhsIndices (temp handles must be cleaned up!)
    const preTemp = countAlive()
    const out4 = gatherQmm(zeros([3, 1, 64], { dtype: 'float16' }), wExp, sExp, {
      biases: bExp,
      lhsIndices: new Uint32Array([0, 1, 2]),
      rhsIndices: [2, 0, 3],
      sortedIndices: true
    })
    assert.deepEqual(out4.shape, [3, 1, 32])
    assert.equal(calls[calls.length - 1].hasLhs, true)
    assert.equal(calls[calls.length - 1].hasRhs, true)
    assert.equal(calls[calls.length - 1].sortedIndices, true)
    out4.dispose()
    // Only the anonymous zeros([3, 1, 64]) was created outside tidy; verify inside tidy leaves 0 extras:
    tidy(() => {
      const xTmp = zeros([4, 1, 64], { dtype: 'float16' })
      const yTmp = gatherQmm(xTmp, wExp, sExp, bExp, { rhsIndices: [0, 1, 2, 3], sortedIndices: true })
      assert.deepEqual(yTmp.shape, [4, 1, 32])
    })
    assert.equal(countAlive(), preTemp + 1, 'coerced index tensors must not leak')

    // Fallback without indices + nvfp4 with globalScale
    using outNoIdx = gatherQmm(zeros([2, 64], { dtype: 'float16' }), zeros([32, 8], { dtype: 'uint32' }), ones([32, 1], { dtype: 'float16' }), zeros([32, 1], { dtype: 'float16' }))
    assert.deepEqual(outNoIdx.shape, [2, 32])

    using nvW = zeros([4, 32, 8], { dtype: 'uint32' }) // 8 * 32 / 4 = 64 cols
    using nvS = ones([4, 32, 4], { dtype: 'uint8' }) // 64 / 16 = 4 groups
    using gScale = ones([4], { dtype: 'float32' })
    using outNv = gatherQmm(zeros([2, 1, 64], { dtype: 'float16' }), nvW, nvS, {
      mode: 'nvfp4',
      rhsIndices: [0, 1],
      globalScale: gScale
    })
    assert.deepEqual(outNv.shape, [2, 1, 32])
    assert.equal(calls[calls.length - 1].hasGlobalScale, true)
    assert.ok(base > 0)

    // Validation error checks
    using xInt = zeros([2, 1, 64], { dtype: 'int32' })
    using x1d = zeros([64], { dtype: 'float16' })
    using xBadDim = zeros([2, 1, 32], { dtype: 'float16' })
    using floatIdx = zeros([2], { dtype: 'float32' })
    using badGScale = ones([4], { dtype: 'float16' })

    assert.throws(() => gatherQmm(xInt, wExp, sExp, bExp, { rhsIndices: [0, 1] }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE)
    assert.throws(() => gatherQmm(x1d, wExp, sExp, bExp, { rhsIndices: [0] }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => gatherQmm(xBadDim, wExp, sExp, bExp, { rhsIndices: [0, 1] }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => gatherQmm(xTokens, wExp, sExp, bExp, { rhsIndices: floatIdx }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE)
    assert.throws(() => gatherQmm(xTokens, wExp, sExp, bExp, { rhsIndices: new Float32Array([0, 1]) }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE)
    assert.throws(() => gatherQmm(xTokens, wExp, sExp, bExp, { rhsIndices: [-1, 0] }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE)
    assert.throws(() => gatherQmm(xTokens, wExp, sExp, bExp, { rhsIndices: 'bad' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => gatherQmm(xTokens, wExp, sExp, bExp, { transpose: 'yes' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => gatherQmm(xTokens, wExp, sExp, bExp, { sortedIndices: 'yes' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => gatherQmm(xTokens, wExp, sExp, bExp, { rhsIndices: rhsIdxTensor, globalScale: gScale }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => gatherQmm(zeros([2, 1, 64], { dtype: 'float16' }), nvW, nvS, { mode: 'nvfp4', rhsIndices: [0, 1], globalScale: badGScale }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE)
    assert.throws(() => gatherQmm(zeros([2, 1, 64], { dtype: 'float16' }), nvW, nvS, { mode: 'nvfp4', globalScale: gScale }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
  })

  it('manages MLXMetalKernel lifecycle (exempt from tidy, tracks outputs, supports object & pair templateArgs) and validates inputs', () => {
    const { calls, countAlive, countAliveKernels } = installFastQuantMock()

    using x = zeros([32], { dtype: 'float32' })
    const baseArrays = countAlive()

    const kernel = fastMetalKernel({
      name: 'fused_scale_shift',
      inputNames: ['inp'],
      outputNames: ['out'],
      source: 'uint idx = thread_position_in_grid.x; out[idx] = inp[idx] * SCALE;'
    })
    assert.equal(kernel.name, 'fused_scale_shift')
    assert.deepEqual(kernel.inputNames, ['inp'])
    assert.deepEqual(kernel.outputNames, ['out'])
    assert.equal(kernel.available, true)
    assert.equal(countAliveKernels(), 1)
    assert.equal(calls[calls.length - 1].header, '')
    assert.equal(calls[calls.length - 1].ensureRowContiguous, true)
    assert.equal(calls[calls.length - 1].atomicOutputs, false)

    // Executing inside tidy() keeps the compiled kernel alive while auto-disposing intermediate output tensors!
    using escapedOut = tidy(() => {
      const [tmpOut] = kernel.execute([x], {
        outputShapes: [[32]],
        outputDtypes: ['float32'],
        grid: 32,
        threadgroup: [32],
        templateArgs: { T: 'float32', SCALE: 2, FAST: true },
        initValue: 0.0,
        verbose: false
      })
      assert.deepEqual(tmpOut.shape, [32])

      // Single-input shorthand + array-of-pairs templateArgs
      const [finalOut] = kernel.execute(x, {
        outputShapes: [[32]],
        outputDtypes: ['float16'],
        grid: [32, 1, 1],
        threadgroup: [16, 1, 1],
        templateArgs: [['T', 'float16'], ['SCALE', 4], ['FAST', false]]
      })
      return finalOut
    })

    assert.equal(kernel.available, true, 'tidy() must NEVER auto-dispose a reusable MLXMetalKernel')
    assert.equal(countAliveKernels(), 1)
    assert.equal(escapedOut.dtype, 'float16')
    assert.equal(countAlive(), baseArrays + 1, 'tidy() must dispose intermediate kernel output and keep escaped output')

    // Validation errors on execute()
    assert.throws(() => kernel.execute([], { outputShapes: [[32]], outputDtypes: ['float32'], grid: 32, threadgroup: 32 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => kernel.execute([x], { outputShapes: [], outputDtypes: ['float32'], grid: 32, threadgroup: 32 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => kernel.execute([x], { outputShapes: [[32]], outputDtypes: [], grid: 32, threadgroup: 32 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => kernel.execute([x], { outputShapes: [[32]], outputDtypes: ['float64'], grid: 32, threadgroup: 32 }), err => err instanceof MLXError && err.code === ERR_CODES.FLOAT64_UNSUPPORTED)
    assert.throws(() => kernel.execute([x], { outputShapes: [[32]], outputDtypes: ['float32'], grid: [0, 1, 1], threadgroup: 32 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => kernel.execute([x], { outputShapes: [[32]], outputDtypes: ['float32'], grid: 32, threadgroup: [32, 0] }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => kernel.execute([x], { outputShapes: [[32]], outputDtypes: ['float32'], grid: [1, 2, 3, 4], threadgroup: 32 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => kernel.execute([x], { outputShapes: [[32]], outputDtypes: ['float32'], grid: 32, threadgroup: 32, templateArgs: { BAD: 1.5 } }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => kernel.execute([x], { outputShapes: [[32]], outputDtypes: ['float32'], grid: 32, threadgroup: 32, templateArgs: [['onlyOne']] }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => kernel.execute([x], { outputShapes: [[32]], outputDtypes: ['float32'], grid: 32, threadgroup: 32, initValue: NaN }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => kernel.execute([x], { outputShapes: [[32]], outputDtypes: ['float32'], grid: 32, threadgroup: 32, verbose: 1 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)

    // Explicit disposal + using disposal + MLX_ERR_DISPOSED guard
    assert.equal(kernel.dispose(), true)
    assert.equal(kernel.dispose(), false)
    assert.equal(kernel.available, false)
    assert.equal(countAliveKernels(), 0)
    assert.throws(
      () => kernel.execute([x], { outputShapes: [[32]], outputDtypes: ['float32'], grid: 32, threadgroup: 32 }),
      err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
    )

    {
      using scopedKernel = fastMetalKernel({
        name: 'scoped_k',
        inputNames: [],
        outputNames: ['out'],
        source: 'out[thread_position_in_grid.x] = 1.0f;',
        header: '// header',
        ensureRowContiguous: false,
        atomicOutputs: true
      })
      assert.equal(countAliveKernels(), 1)
      assert.ok(scopedKernel instanceof MLXMetalKernel)
    }
    assert.equal(countAliveKernels(), 0, 'using exit must dispose MLXMetalKernel')

    // Spec validation errors on fastMetalKernel()
    assert.throws(() => fastMetalKernel(null), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => fastMetalKernel({ name: '123bad', inputNames: ['x'], outputNames: ['y'], source: 'y[0]=x[0];' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => fastMetalKernel({ name: 'k', inputNames: ['x', 'x'], outputNames: ['y'], source: 'y[0]=x[0];' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => fastMetalKernel({ name: 'k', inputNames: ['x'], outputNames: [], source: 'y[0]=x[0];' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => fastMetalKernel({ name: 'k', inputNames: ['dup'], outputNames: ['dup'], source: 'dup[0]=0;' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => fastMetalKernel({ name: 'k', inputNames: ['x'], outputNames: ['y'], source: '   ' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => fastMetalKernel({ name: 'k', inputNames: ['x'], outputNames: ['y'], source: 'y[0]=x[0];', header: 123 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => fastMetalKernel({ name: 'k', inputNames: ['x'], outputNames: ['y'], source: 'y[0]=x[0];', ensureRowContiguous: 'yes' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => fastMetalKernel({ name: 'k', inputNames: ['x'], outputNames: ['y'], source: 'y[0]=x[0];', atomicOutputs: 'no' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => new MLXMetalKernel(null, { name: 'k', inputNames: [], outputNames: ['y'] }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE)
  })
})
