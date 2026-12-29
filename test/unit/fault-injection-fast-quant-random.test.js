import { describe, it, mock, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import driver from '../../driver.js'
import { DTYPE_TO_CODE } from '../../lib/dtype.js'
import {
  ERR_CODES,
  MLXArray,
  MLXMetalKernel,
  tidy,
  sigmoid,
  gelu,
  tril,
  triu,
  fastRmsNorm,
  fastLayerNorm,
  fastRope,
  fastScaledDotProductAttention,
  groupNorm,
  fastMetalKernel,
  quantize,
  dequantize,
  quantizedMatmul,
  gatherQmm,
  randomSeed,
  randomKey,
  randomSplit,
  randomUniform,
  randomNormal,
  randomBernoulli,
  randomRandint,
  randomCategorical,
  sampleLogits
} from '../../index.js'

function installFastQuantRandomMocks () {
  const freed = new Set()
  let nextId = 1
  const makeHandle = (shape = [2, 4], dtypeCode = DTYPE_TO_CODE.float32) => ({
    id: nextId++,
    shape,
    dtypeCode
  })

  mock.method(driver, 'freeArray', h => {
    if (freed.has(h)) return false
    freed.add(h)
    return true
  })
  mock.method(driver, 'arrayShape', h => [...h.shape])
  mock.method(driver, 'arrayDtype', h => h.dtypeCode)
  mock.method(driver, 'arraySize', h => h.shape.reduce((a, b) => a * b, 1))
  mock.method(driver, 'astype', (h, code) => makeHandle(h.shape, code))
  mock.method(driver, 'fromTypedArray', (_v, shapeInt32, _sc, targetCode) =>
    makeHandle(Array.from(shapeInt32), targetCode)
  )
  mock.method(driver, 'fromScalarBool', (_v, code) => makeHandle([], code))
  mock.method(driver, 'fromScalarInt', (_v, code) => makeHandle([], code))
  mock.method(driver, 'fromScalarFloat', (_v, code) => makeHandle([], code))

  for (const key of ['add', 'mul', 'div', 'maximum', 'less', 'greaterEqual']) {
    mock.method(driver, key, (a, b) => makeHandle(a.shape.length >= b.shape.length ? a.shape : b.shape, a.dtypeCode))
  }
  for (const key of ['square', 'sigmoid', 'tanh', 'erf', 'contiguous']) {
    mock.method(driver, key, h => makeHandle(h.shape, h.dtypeCode))
  }
  mock.method(driver, 'where', (_c, _x, y) => makeHandle(y.shape, y.dtypeCode))
  mock.method(driver, 'reshape', (_h, shapeInt32) => makeHandle(Array.from(shapeInt32)))
  mock.method(driver, 'transpose', (h, axes) => makeHandle(axes.map(i => h.shape[i]), h.dtypeCode))
  mock.method(driver, 'softmax', h => makeHandle(h.shape))
  mock.method(driver, 'max', h => makeHandle(h.shape))
  mock.method(driver, 'argmax', h => makeHandle(h.shape.slice(0, -1), DTYPE_TO_CODE.uint32))

  // Fast kernels
  mock.method(driver, 'tril', h => makeHandle(h.shape))
  mock.method(driver, 'triu', h => makeHandle(h.shape))
  mock.method(driver, 'fastRmsNorm', h => makeHandle(h.shape))
  mock.method(driver, 'fastLayerNorm', h => makeHandle(h.shape))
  mock.method(driver, 'fastRope', h => makeHandle(h.shape))
  mock.method(driver, 'fastScaledDotProductAttention', q => makeHandle(q.shape))
  mock.method(driver, 'fastMetalKernelNew', () => ({ kernelId: nextId++ }))
  mock.method(driver, 'freeMetalKernel', () => true)
  mock.method(driver, 'fastMetalKernelApply', (_k, _in, outShapes, outDtypes) =>
    outShapes.map((s, i) => makeHandle(Array.from(s), outDtypes[i]))
  )

  // Quantization
  mock.method(driver, 'quantize', (_w, _gs, _b, mode) =>
    mode === 'affine'
      ? [makeHandle([2, 8], DTYPE_TO_CODE.uint32), makeHandle([2, 1]), makeHandle([2, 1])]
      : [makeHandle([2, 4], DTYPE_TO_CODE.uint32), makeHandle([2, 1], DTYPE_TO_CODE.uint8)]
  )
  mock.method(driver, 'dequantize', (_w, _s, _b, _gs, _bits, code) =>
    makeHandle([2, 64], code ?? DTYPE_TO_CODE.float16)
  )
  mock.method(driver, 'quantizedMatmul', () => makeHandle([2, 2]))
  mock.method(driver, 'gatherQmm', () => makeHandle([2, 2]))

  // Random
  mock.method(driver, 'randomSeed', () => {})
  mock.method(driver, 'randomKey', () => makeHandle([2], DTYPE_TO_CODE.uint32))
  mock.method(driver, 'randomSplit', (_k, n) =>
    Array.from({ length: n }, () => makeHandle([2], DTYPE_TO_CODE.uint32))
  )
  mock.method(driver, 'randomUniform', (s, _l, _h, code) => makeHandle(Array.from(s), code))
  mock.method(driver, 'randomNormal', (s, code) => makeHandle(Array.from(s), code))
  mock.method(driver, 'randomNormalBroadcast', (s, code) => makeHandle(Array.from(s), code))
  mock.method(driver, 'randomBernoulli', (_p, s) => makeHandle(Array.from(s), DTYPE_TO_CODE.bool))
  mock.method(driver, 'randomRandint', (_l, _h, s, code) => makeHandle(Array.from(s), code))
  mock.method(driver, 'randomCategorical', () => makeHandle([2], DTYPE_TO_CODE.uint32))
  mock.method(driver, 'randomCategoricalNumSamples', (_l, _a, n) => makeHandle([2, n], DTYPE_TO_CODE.uint32))
  mock.method(driver, 'randomCategoricalShape', (_l, _a, s) => makeHandle(Array.from(s), DTYPE_TO_CODE.uint32))
  mock.method(driver, 'randomTopKMask', h => makeHandle(h.shape))
  mock.method(driver, 'randomTopPFilter', h => ({
    sortedLogits: makeHandle(h.shape),
    sortedIndices: makeHandle(h.shape, DTYPE_TO_CODE.uint32)
  }))
  mock.method(driver, 'randomTakeSortedTokens', () => makeHandle([2], DTYPE_TO_CODE.uint32))

  return { freed, makeHandle }
}

describe('v0.6 fault injection & edge cases: lib/fast.js, lib/quant.js & lib/random.js', () => {
  afterEach(() => {
    mock.restoreAll()
  })

  it('covers lib/fast.js validation branches, option overloads, MLXMetalKernel edge cases, and driver faults', () => {
    const { freed, makeHandle } = installFastQuantRandomMocks()

    tidy(() => {
      const m2 = new MLXArray(makeHandle([2, 4]))
      const s0 = new MLXArray(makeHandle([]))

      // gelu option permutations & errors
      gelu(m2, 'none')
      gelu(m2, 'tanh')
      gelu(m2, {})
      assert.throws(() => gelu(m2, 'bad'), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => gelu(m2, { approximate: 'bad' }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => gelu(m2, 123), err => err.code === ERR_CODES.INVALID_ARG)

      // tril / triu options & driver faults
      tril(m2, null)
      tril(m2, {})
      triu(m2, { k: 1 })

      // fastRmsNorm & fastLayerNorm edge cases
      fastRmsNorm(m2, null, null)
      fastRmsNorm(m2, null, {})
      assert.throws(() => fastRmsNorm(m2, null, 'bad'), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => fastRmsNorm(s0), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => fastLayerNorm(s0), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => fastLayerNorm(m2, new MLXArray(makeHandle([3]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => fastLayerNorm(m2, null, new MLXArray(makeHandle([3]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)

      // fastRope validation branches
      const r3 = new MLXArray(makeHandle([2, 3, 4]))
      assert.throws(() => fastRope(r3, 4, null), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => fastRope(r3, 4, { traditional: 'yes' }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => fastRope(r3, 4, { scale: 0 }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => fastRope(r3, 4, { freqs: new MLXArray(makeHandle([1])) }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => fastRope(r3, 4, { base: null }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => fastRope(r3, 4, { base: -10 }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(
        () => fastRope(r3, 4, { offset: new MLXArray(makeHandle([5], DTYPE_TO_CODE.int32)) }),
        err => err.code === ERR_CODES.SHAPE_MISMATCH
      )
      assert.throws(() => fastRope(r3, 4, { offset: 'bad' }), err => err.code === ERR_CODES.INVALID_ARG)

      // fastScaledDotProductAttention validation branches
      const q = new MLXArray(makeHandle([2, 4, 3, 8]))
      const k = new MLXArray(makeHandle([2, 4, 3, 8]))
      const v = new MLXArray(makeHandle([2, 4, 3, 8]))
      assert.throws(() => fastScaledDotProductAttention(q, new MLXArray(makeHandle([1, 4, 3, 8])), v), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => fastScaledDotProductAttention(q, k, new MLXArray(makeHandle([2, 4, 5, 8]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => fastScaledDotProductAttention(q, new MLXArray(makeHandle([2, 4, 3, 4])), v), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => fastScaledDotProductAttention(q, k, v, null), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => fastScaledDotProductAttention(q, k, v, { scale: Infinity }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => fastScaledDotProductAttention(q, k, v, { maskMode: 'array', mask: 'causal' }), err => err.code === ERR_CODES.INVALID_ARG)
      fastScaledDotProductAttention(q, k, v, { mask: 'causal' })
      assert.throws(() => fastScaledDotProductAttention(q, k, v, { mask: new MLXArray(makeHandle([3, 3], DTYPE_TO_CODE.int32)) }), err => err.code === ERR_CODES.INVALID_DTYPE)
      assert.throws(() => fastScaledDotProductAttention(q, k, v, { mask: new MLXArray(makeHandle([1, 1, 1, 3, 3])) }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => fastScaledDotProductAttention(q, k, v, { mask: new MLXArray(makeHandle([2, 4, 2, 2])) }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      // Trigger srcShape.length > targetShape.length inside isBroadcastableTo if needed, and s !== t && s !== 1

      // groupNorm null options, 0-size spatial dims, 2D NC weight & bias, and driver faults across layouts
      const x4 = new MLXArray(makeHandle([1, 2, 2, 4]))
      groupNorm(x4, null, null, { numGroups: 2 })
      const x2 = new MLXArray(makeHandle([2, 4]))
      const w4 = new MLXArray(makeHandle([4]))
      groupNorm(x2, w4, w4, { numGroups: 2 })
      const x32 = new MLXArray(makeHandle([1, 32]))
      groupNorm(x32, null, null, null)
      assert.throws(() => groupNorm(new MLXArray(makeHandle([1, 0, 2, 4])), null, null, { numGroups: 2 }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => groupNorm(new MLXArray(makeHandle([1, 0, 4])), null, null, { numGroups: 2 }), err => err.code === ERR_CODES.SHAPE_MISMATCH)

      // fastMetalKernel & MLXMetalKernel edge cases
      assert.throws(() => new MLXMetalKernel(null, { name: 'k', inputNames: [], outputNames: ['o'] }), err => err.code === ERR_CODES.INVALID_RESOURCE)
      assert.throws(() => fastMetalKernel({ name: 'k', inputNames: 'bad', outputNames: ['o'], source: 'o[0]=1;' }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => fastMetalKernel({ name: 'k', inputNames: ['1bad'], outputNames: ['o'], source: 'o[0]=1;' }), err => err.code === ERR_CODES.INVALID_ARG)

      const nullProtoSpec = Object.assign(Object.create(null), {
        name: 'gen_const',
        inputNames: [],
        outputNames: ['out0', 'out1'],
        source: 'out0[0] = 1.0f; out1[0] = 2.0f;'
      })
      const kernel = fastMetalKernel(nullProtoSpec)
      assert.equal(kernel.name, 'gen_const')
      assert.deepEqual(kernel.inputNames, [])
      assert.deepEqual(kernel.outputNames, ['out0', 'out1'])
      assert.ok(kernel.ref)

      const nullProtoCfg = Object.assign(Object.create(null), {
        outputShapes: [[2], [2]],
        outputDtypes: ['float32', 'float32'],
        grid: Int32Array.of(2, 1),
        threadgroup: Int32Array.of(2)
      })
      kernel.execute([], nullProtoCfg)
      assert.throws(() => kernel.execute('not-an-array', nullProtoCfg), err => err.code === ERR_CODES.INVALID_ARG)

      class BadCfg {}
      assert.throws(() => kernel.execute([], new BadCfg()), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(
        () => kernel.execute([], { outputShapes: [[2], [2]], outputDtypes: ['float32', 'float32'], grid: [2], threadgroup: [2], templateArgs: [['1bad', 1]] }),
        err => err.code === ERR_CODES.INVALID_ARG
      )
      assert.throws(
        () => kernel.execute([], { outputShapes: [[2], [2]], outputDtypes: ['float32', 'float32'], grid: [2], threadgroup: [2], templateArgs: [['T', 1.5]] }),
        err => err.code === ERR_CODES.INVALID_ARG
      )
      assert.throws(
        () => kernel.execute([], { outputShapes: [[2], [2]], outputDtypes: ['float32', 'float32'], grid: [2], threadgroup: [2], templateArgs: 'bad' }),
        err => err.code === ERR_CODES.INVALID_ARG
      )

      // Fault injection across fast.js (including temporary scalar disposal & partial kernel output cleanup)
      const fBefore = freed.size
      const mSig = mock.method(driver, 'sigmoid', () => { throw new Error('sig err') })
      assert.throws(() => sigmoid(1.0), err => err.code === ERR_CODES.EVAL_FAILED)
      mSig.mock.restore()
      assert.equal(freed.size, fBefore + 1)

      for (const [method, call, code] of [
        ['tril', () => tril(m2), ERR_CODES.SHAPE_MISMATCH],
        ['triu', () => triu(m2), ERR_CODES.SHAPE_MISMATCH],
        ['fastRmsNorm', () => fastRmsNorm(m2), ERR_CODES.SHAPE_MISMATCH],
        ['fastLayerNorm', () => fastLayerNorm(m2), ERR_CODES.SHAPE_MISMATCH],
        ['fastLayerNorm', () => groupNorm(x4, null, null, { numGroups: 2, layout: 'NCHW' }), ERR_CODES.SHAPE_MISMATCH],
        ['fastLayerNorm', () => groupNorm(x4, null, null, { numGroups: 2, layout: 'NHWC' }), ERR_CODES.SHAPE_MISMATCH],
        ['fastLayerNorm', () => groupNorm(r3, null, null, { numGroups: 2, layout: 'NLC' }), ERR_CODES.SHAPE_MISMATCH],
        ['fastRope', () => fastRope(r3, 4), ERR_CODES.SHAPE_MISMATCH],
        ['fastScaledDotProductAttention', () => fastScaledDotProductAttention(q, k, v), ERR_CODES.SHAPE_MISMATCH],
        ['fastMetalKernelNew', () => fastMetalKernel(nullProtoSpec), ERR_CODES.INVALID_ARG],
        ['fastMetalKernelApply', () => kernel.execute([], nullProtoCfg), ERR_CODES.EVAL_FAILED]
      ]) {
        const m = mock.method(driver, method, () => { throw new Error(`${method} err`) })
        try {
          assert.throws(call, err => err.code === code)
        } finally {
          m.mock.restore()
        }
      }

      // Partial output handle failure in MLXMetalKernel.execute frees already-wrapped outputs
      const fPartial = freed.size
      const mApply = mock.method(driver, 'fastMetalKernelApply', () => [makeHandle([2]), null])
      assert.throws(() => kernel.execute([], nullProtoCfg), err => err.code === ERR_CODES.INVALID_RESOURCE)
      mApply.mock.restore()
      assert.equal(freed.size, fPartial + 1)
      kernel.dispose()
    })
  })

  it('covers lib/quant.js validation branches, mxfp8/nvfp4 modes, BigInt index leaves, and driver faults', () => {
    const { freed, makeHandle } = installFastQuantRandomMocks()

    tidy(() => {
      const wFloat = new MLXArray(makeHandle([2, 64]))
      const wPacked = new MLXArray(makeHandle([2, 8], DTYPE_TO_CODE.uint32))
      const scales = new MLXArray(makeHandle([2, 1]))
      const biases = new MLXArray(makeHandle([2, 1]))
      const x = new MLXArray(makeHandle([2, 64]))

      // Plain object / null-proto options & invalid options
      const nullOpts = Object.assign(Object.create(null), { groupSize: 64, bits: 4 })
      quantize(wFloat, nullOpts)
      quantize(wFloat, { mode: 'mxfp8' })

      class BadOpts {}
      assert.throws(() => quantize(wFloat, new BadOpts()), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => quantize(wFloat, { groupSize: 0 }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => quantize(wFloat, { bits: -1 }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => quantize(wFloat, { mode: 'mxfp4', groupSize: 64 }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => quantize(new MLXArray(makeHandle([64]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)

      const u8Scales = new MLXArray(makeHandle([2, 2], DTYPE_TO_CODE.uint8))
      assert.throws(() => dequantize(wPacked, u8Scales, biases, { mode: 'mxfp4' }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => dequantize(wPacked, scales, null, { mode: 'mxfp4' }), err => err.code === ERR_CODES.INVALID_DTYPE)

      // splitBiasesAndOptions & validateQuantizedTensors edge cases
      assert.throws(() => dequantize(wPacked, scales, 123), err => err.code === ERR_CODES.INVALID_RESOURCE)
      assert.throws(() => dequantize(wPacked, scales, { badKey: 1 }), err => err.code === ERR_CODES.INVALID_RESOURCE)
      assert.throws(() => dequantize(new MLXArray(makeHandle([2, 8], DTYPE_TO_CODE.int32)), scales, biases), err => err.code === ERR_CODES.INVALID_DTYPE)
      assert.throws(() => dequantize(new MLXArray(makeHandle([8], DTYPE_TO_CODE.uint32)), scales, biases), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => dequantize(wPacked, new MLXArray(makeHandle([2])), biases), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => dequantize(wPacked, new MLXArray(makeHandle([3, 1])), new MLXArray(makeHandle([3, 1]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => dequantize(wPacked, new MLXArray(makeHandle([2, 1], DTYPE_TO_CODE.int32)), biases), err => err.code === ERR_CODES.INVALID_DTYPE)
      assert.throws(() => dequantize(wPacked, scales, new MLXArray(makeHandle([2, 2]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => dequantize(wPacked, new MLXArray(makeHandle([2, 2])), new MLXArray(makeHandle([2, 2]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)

      // dequantize { dtype: null } and non-float dtype error
      dequantize(wPacked, scales, biases, { dtype: null })
      assert.throws(() => dequantize(wPacked, scales, biases, { dtype: 'int32' }), err => err.code === ERR_CODES.INVALID_DTYPE)

      // quantizedMatmul & gatherQmm validation + transpose: false + BigInt index leaves
      const xNoT = new MLXArray(makeHandle([2, 2]))
      assert.throws(() => quantizedMatmul(new MLXArray(makeHandle([2, 64], DTYPE_TO_CODE.int32)), wPacked, scales, biases), err => err.code === ERR_CODES.INVALID_DTYPE)
      assert.throws(() => quantizedMatmul(new MLXArray(makeHandle([])), wPacked, scales, biases), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => quantizedMatmul(x, wPacked, scales, biases, { transpose: 'no' }), err => err.code === ERR_CODES.INVALID_ARG)
      quantizedMatmul(xNoT, wPacked, scales, biases, { transpose: false })

      assert.throws(() => gatherQmm(new MLXArray(makeHandle([])), wPacked, scales, biases), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      gatherQmm(xNoT, wPacked, scales, biases, { transpose: false, lhsIndices: [0n], rhsIndices: [0n] })

      // Fault injection across quantize, dequantize, quantizedMatmul, and gatherQmm (verifying temporary index disposal)
      for (const [method, call] of [
        ['quantize', () => quantize(wFloat)],
        ['dequantize', () => dequantize(wPacked, scales, biases)],
        ['quantizedMatmul', () => quantizedMatmul(x, wPacked, scales, biases)]
      ]) {
        const m = mock.method(driver, method, () => { throw new Error(`${method} err`) })
        assert.throws(call, err => err.code === ERR_CODES.SHAPE_MISMATCH)
        m.mock.restore()
      }

      const fBefore = freed.size
      const mGather = mock.method(driver, 'gatherQmm', () => { throw new Error('gatherQmm err') })
      assert.throws(
        () => gatherQmm(x, wPacked, scales, biases, { lhsIndices: [0], rhsIndices: [0] }),
        err => err.code === ERR_CODES.SHAPE_MISMATCH
      )
      mGather.mock.restore()
      assert.equal(freed.size, fBefore + 2)
    })
  })

  it('covers lib/random.js option & bound coercions, key forwarding, and driver fault cleanup', () => {
    const { freed, makeHandle } = installFastQuantRandomMocks()

    tidy(() => {
      const key = new MLXArray(makeHandle([2], DTYPE_TO_CODE.uint32))
      const logits = new MLXArray(makeHandle([2, 8]))

      // ensureOptionsObject null vs invalid primitive
      randomUniform([2], null)
      assert.throws(() => randomUniform([2], 'bad'), err => err.code === ERR_CODES.INVALID_ARG)

      // randomNormal scalar & broadcast branches (including key forwarding & validation)
      randomNormal([2], { loc: 0, scale: 1, key })
      assert.throws(() => randomNormal([2], { loc: NaN }), err => err.code === ERR_CODES.INVALID_ARG)
      const locTensor = new MLXArray(makeHandle([2]))
      randomNormal([2], { loc: locTensor, scale: 1, key })
      randomNormal([2], { loc: 0, scale: locTensor, key })
      assert.throws(() => randomNormal([2], { loc: 'bad', scale: locTensor }), err => err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => randomNormal([2], { loc: locTensor, scale: -1 }), err => err.code === ERR_CODES.INVALID_ARG)

      // randomBernoulli validation & key
      randomBernoulli(0.5, { shape: [2], key })
      assert.throws(() => randomBernoulli('bad'), err => err.code === ERR_CODES.INVALID_ARG)

      // randomRandint integer MLXArray bounds, invalid float MLXArray bound, > INT32_MAX JS int, BigInt, key
      const intLow = new MLXArray(makeHandle([], DTYPE_TO_CODE.int32))
      const intHigh = new MLXArray(makeHandle([], DTYPE_TO_CODE.int32))
      randomRandint(intLow, intHigh, [2], { key })
      randomRandint(0n, 10n, [2], { dtype: 'int64' })
      randomRandint(0, 5_000_000_000, [2], { dtype: 'int64' })
      assert.throws(
        () => randomRandint(new MLXArray(makeHandle([])), intHigh, [2]),
        err => err.code === ERR_CODES.INVALID_DTYPE
      )
      assert.throws(() => randomRandint('bad', 5, [2]), err => err.code === ERR_CODES.INVALID_ARG)

      // randomCategorical & sampleLogits validation + key branches
      assert.throws(() => randomCategorical(new MLXArray(makeHandle([4], DTYPE_TO_CODE.int32))), err => err.code === ERR_CODES.INVALID_DTYPE)
      assert.throws(() => randomCategorical(new MLXArray(makeHandle([2, 0]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => randomCategorical(logits, { numSamples: -1 }), err => err.code === ERR_CODES.INVALID_ARG)
      randomCategorical(logits, { numSamples: 2, key })
      randomCategorical(logits, { shape: [2, 3], key })
      randomCategorical(logits, { key })

      assert.throws(() => sampleLogits(new MLXArray(makeHandle([4], DTYPE_TO_CODE.int32))), err => err.code === ERR_CODES.INVALID_DTYPE)
      assert.throws(() => sampleLogits(new MLXArray(makeHandle([]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      assert.throws(() => sampleLogits(new MLXArray(makeHandle([2, 0]))), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      sampleLogits(logits, { temperature: 0.8, minP: 0.1, key })

      // Driver fault injection across every random operation (verifying temporary bound disposal!)
      for (const [method, call, code] of [
        ['randomSeed', () => randomSeed(42), ERR_CODES.EVAL_FAILED],
        ['randomKey', () => randomKey(42), ERR_CODES.EVAL_FAILED],
        ['randomSplit', () => randomSplit(key, 2), ERR_CODES.EVAL_FAILED],
        ['randomNormal', () => randomNormal([2]), ERR_CODES.SHAPE_MISMATCH],
        ['randomCategoricalNumSamples', () => randomCategorical(logits, { numSamples: 2 }), ERR_CODES.OUT_OF_BOUNDS],
        ['randomCategoricalShape', () => randomCategorical(logits, { shape: [2, 2] }), ERR_CODES.SHAPE_MISMATCH],
        ['randomCategorical', () => randomCategorical(logits), ERR_CODES.OUT_OF_BOUNDS],
        ['randomTopKMask', () => sampleLogits(logits, { topK: 2 }), ERR_CODES.EVAL_FAILED],
        ['randomTopPFilter', () => sampleLogits(logits, { topP: 0.9 }), ERR_CODES.EVAL_FAILED],
        ['randomTakeSortedTokens', () => sampleLogits(logits, { topP: 0.9 }), ERR_CODES.EVAL_FAILED]
      ]) {
        const m = mock.method(driver, method, () => { throw new Error(`${method} err`) })
        assert.throws(call, err => err.code === code)
        m.mock.restore()
      }

      let fBefore = freed.size
      const mUni = mock.method(driver, 'randomUniform', () => { throw new Error('uni err') })
      assert.throws(() => randomUniform([2], { low: 0, high: 1 }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      mUni.mock.restore()
      assert.equal(freed.size, fBefore + 2)

      fBefore = freed.size
      const mNormB = mock.method(driver, 'randomNormalBroadcast', () => { throw new Error('normB err') })
      assert.throws(() => randomNormal([2], { loc: locTensor, scale: 2 }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      mNormB.mock.restore()
      assert.equal(freed.size, fBefore + 1)

      fBefore = freed.size
      const mBern = mock.method(driver, 'randomBernoulli', () => { throw new Error('bern err') })
      assert.throws(() => randomBernoulli(0.5, { shape: [2] }), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      mBern.mock.restore()
      assert.equal(freed.size, fBefore + 1)

      fBefore = freed.size
      const mRandInt = mock.method(driver, 'randomRandint', () => { throw new Error('randint err') })
      assert.throws(() => randomRandint(0, 10, [2]), err => err.code === ERR_CODES.SHAPE_MISMATCH)
      mRandInt.mock.restore()
      assert.equal(freed.size, fBefore + 2)
    })
  })
})
