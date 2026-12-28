import { describe, it, mock, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import driver from '../../driver.js'
import { DTYPE_TO_CODE } from '../../lib/dtype.js'
import {
  rfft,
  rfftMagnitude,
  irfft,
  fft2,
  ifft2,
  hannWindow,
  stftMagnitude
} from '../../lib/fft.js'
import {
  conv1d,
  conv2d,
  convTranspose1d,
  convTranspose2d,
  upsampleNearest2d
} from '../../lib/conv.js'
import {
  MLXError,
  ERR_CODES,
  zeros,
  ones,
  tidy,
  asyncTidy
} from '../../index.js'

function installFftConvMock () {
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
  mock.method(driver, 'ones', (s, c) => make(Array.from(s), c))
  mock.method(driver, 'arange', (start, stop, step, c) => {
    const len = Math.max(0, Math.ceil((stop - start) / step))
    return make([len], c)
  })
  mock.method(driver, 'fromTypedArray', (_v, s, _sc, tc) => make(Array.from(s), tc))
  mock.method(driver, 'fromScalarFloat', (_v, c) => make([], c))
  mock.method(driver, 'fromScalarInt', (_v, c) => make([], c))
  mock.method(driver, 'fromScalarBool', (_v, c) => make([], c))
  mock.method(driver, 'astype', (h, tc) => make(live(h).shape, tc))
  mock.method(driver, 'cos', h => make(live(h).shape, live(h).dtypeCode))

  for (const binOp of ['add', 'sub', 'mul', 'div']) {
    mock.method(driver, binOp, (aH, bH) => {
      const aE = live(aH)
      const bE = live(bH)
      const aS = aE.shape
      const bS = bE.shape
      const outRank = Math.max(aS.length, bS.length)
      const out = []
      for (let i = 0; i < outRank; i++) {
        const da = aS[aS.length - 1 - i] ?? 1
        const db = bS[bS.length - 1 - i] ?? 1
        out.unshift(Math.max(da, db))
      }
      return make(out, aE.dtypeCode)
    })
  }

  mock.method(driver, 'transpose', (h, axes) => {
    const e = live(h)
    const s = e.shape
    const outShape = axes ? Array.from(axes).map(i => s[i]) : [...s].reverse()
    calls.push({ op: 'transpose', inShape: [...s], axes: axes ? Array.from(axes) : null, outShape })
    return make(outShape, e.dtypeCode)
  })

  mock.method(driver, 'reshape', (h, shapeArr) => {
    const e = live(h)
    const outShape = Array.from(shapeArr)
    calls.push({ op: 'reshape', inShape: [...e.shape], outShape })
    return make(outShape, e.dtypeCode)
  })

  mock.method(driver, 'contiguous', h => {
    const e = live(h)
    calls.push({ op: 'contiguous', shape: [...e.shape] })
    return make([...e.shape], e.dtypeCode)
  })

  mock.method(driver, 'broadcastTo', (h, shapeArr) => {
    const e = live(h)
    const outShape = Array.from(shapeArr)
    calls.push({ op: 'broadcastTo', inShape: [...e.shape], outShape })
    return make(outShape, e.dtypeCode)
  })

  mock.method(driver, 'rfft', (aH, n, axis, normCode) => {
    const s = [...live(aH).shape]
    s[axis] = Math.floor(n / 2) + 1
    calls.push({ op: 'rfft', n, axis, normCode, outShape: [...s] })
    return {
      real: make(s, DTYPE_TO_CODE.float32),
      imag: make(s, DTYPE_TO_CODE.float32)
    }
  })

  mock.method(driver, 'rfftMagnitude', (aH, n, axis, normCode, power) => {
    const s = [...live(aH).shape]
    s[axis] = Math.floor(n / 2) + 1
    calls.push({ op: 'rfftMagnitude', n, axis, normCode, power, outShape: [...s] })
    return make(s, DTYPE_TO_CODE.float32)
  })

  mock.method(driver, 'irfft', (rH, iH, n, axis, normCode) => {
    const rS = [...live(rH).shape]
    live(iH)
    rS[axis] = n
    calls.push({ op: 'irfft', n, axis, normCode, outShape: [...rS] })
    return make(rS, DTYPE_TO_CODE.float32)
  })

  for (const op of ['fft2', 'ifft2']) {
    mock.method(driver, op, (rH, iH, nArr, axesArr, normCode) => {
      const rS = [...live(rH).shape]
      if (iH !== null) live(iH)
      const n = Array.from(nArr)
      const axes = Array.from(axesArr)
      rS[axes[0]] = n[0]
      rS[axes[1]] = n[1]
      calls.push({ op, hasImag: iH !== null, n, axes, normCode, outShape: [...rS] })
      return {
        real: make(rS, DTYPE_TO_CODE.float32),
        imag: make(rS, DTYPE_TO_CODE.float32)
      }
    })
  }

  mock.method(driver, 'asStrided', (aH, shapeInt32, stridesArr, offset) => {
    const e = live(aH)
    const outShape = Array.from(shapeInt32)
    const strides = Array.from(stridesArr, Number)
    calls.push({ op: 'asStrided', inShape: [...e.shape], outShape, strides, offset })
    return make(outShape, e.dtypeCode)
  })

  mock.method(driver, 'stftPad', (aH, axis, padLeft, padRight, mode) => {
    const e = live(aH)
    const s = [...e.shape]
    s[axis] += padLeft + padRight
    calls.push({ op: 'stftPad', axis, padLeft, padRight, mode, outShape: [...s] })
    return make(s, e.dtypeCode)
  })

  mock.method(driver, 'conv1d', (inH, wtH, stride, padding, dilation, groups) => {
    const inE = live(inH)
    const wtE = live(wtH)
    const [N, L, cIn] = inE.shape
    const [cOut, K] = wtE.shape
    const effK = 1 + dilation * (K - 1)
    const outL = Math.floor((L + 2 * padding - effK) / stride) + 1
    const outShape = [N, outL, cOut]
    calls.push({
      op: 'conv1d',
      inShape: [...inE.shape],
      wtShape: [...wtE.shape],
      cIn,
      stride,
      padding,
      dilation,
      groups,
      outShape
    })
    return make(outShape, inE.dtypeCode)
  })

  mock.method(driver, 'conv2d', (inH, wtH, sH, sW, pH, pW, dH, dW, groups) => {
    const inE = live(inH)
    const wtE = live(wtH)
    const [N, H, W] = inE.shape
    const [cOut, kH, kW] = wtE.shape
    const effKh = 1 + dH * (kH - 1)
    const effKw = 1 + dW * (kW - 1)
    const outH = Math.floor((H + 2 * pH - effKh) / sH) + 1
    const outW = Math.floor((W + 2 * pW - effKw) / sW) + 1
    const outShape = [N, outH, outW, cOut]
    calls.push({
      op: 'conv2d',
      inShape: [...inE.shape],
      wtShape: [...wtE.shape],
      stride: [sH, sW],
      padding: [pH, pW],
      dilation: [dH, dW],
      groups,
      outShape
    })
    return make(outShape, inE.dtypeCode)
  })

  mock.method(driver, 'convTranspose1d', (inH, wtH, stride, padding, dilation, outputPadding, groups) => {
    const inE = live(inH)
    const wtE = live(wtH)
    const [N, L, cIn] = inE.shape
    const [cOut, K] = wtE.shape
    const outL = (L - 1) * stride - 2 * padding + dilation * (K - 1) + outputPadding + 1
    const outShape = [N, outL, cOut]
    calls.push({
      op: 'convTranspose1d',
      inShape: [...inE.shape],
      wtShape: [...wtE.shape],
      cIn,
      stride,
      padding,
      dilation,
      outputPadding,
      groups,
      outShape
    })
    return make(outShape, inE.dtypeCode)
  })

  mock.method(driver, 'convTranspose2d', (inH, wtH, sH, sW, pH, pW, dH, dW, opH, opW, groups) => {
    const inE = live(inH)
    const wtE = live(wtH)
    const [N, H, W] = inE.shape
    const [cOut, kH, kW] = wtE.shape
    const outH = (H - 1) * sH - 2 * pH + dH * (kH - 1) + opH + 1
    const outW = (W - 1) * sW - 2 * pW + dW * (kW - 1) + opW + 1
    const outShape = [N, outH, outW, cOut]
    calls.push({
      op: 'convTranspose2d',
      inShape: [...inE.shape],
      wtShape: [...wtE.shape],
      stride: [sH, sW],
      padding: [pH, pW],
      dilation: [dH, dW],
      outputPadding: [opH, opW],
      groups,
      outShape
    })
    return make(outShape, inE.dtypeCode)
  })

  return { handles, calls, countAlive }
}

describe('Phase 1 Lane C: FFT, STFT & Convolution unit tests (mocked driver)', () => {
  afterEach(() => {
    mock.restoreAll()
  })

  it('executes rfft, rfftMagnitude, and irfft (both pair-arg and { real, imag } forms) with float32 outputs', () => {
    const { calls, countAlive } = installFftConvMock()

    using x = zeros([4, 256])
    const baseAlive = countAlive()

    // 1. Default rfft -> { real, imag } float32 [4, 129]
    const spec = rfft(x)
    assert.deepEqual(spec.real.shape, [4, 129])
    assert.deepEqual(spec.imag.shape, [4, 129])
    assert.equal(spec.real.dtype, 'float32')
    assert.equal(spec.imag.dtype, 'float32')
    assert.deepEqual(calls[calls.length - 1], {
      op: 'rfft',
      n: 256,
      axis: 1,
      normCode: 0,
      outShape: [4, 129]
    })

    // 2. irfft({ real, imag }) ergonomic round-trip -> [4, 256]
    using rec1 = irfft(spec)
    assert.deepEqual(rec1.shape, [4, 256])
    assert.equal(rec1.dtype, 'float32')
    assert.deepEqual(calls[calls.length - 1], {
      op: 'irfft',
      n: 256,
      axis: 1,
      normCode: 0,
      outShape: [4, 256]
    })

    // 3. irfft(real, imag, { n, axis, norm }) explicit 2-tensor form with odd n
    using rec2 = irfft(spec.real, spec.imag, { n: 255, axis: -1, norm: 'ortho' })
    assert.deepEqual(rec2.shape, [4, 255])
    assert.deepEqual(calls[calls.length - 1], {
      op: 'irfft',
      n: 255,
      axis: 1,
      normCode: 1,
      outShape: [4, 255]
    })

    spec.real.dispose()
    spec.imag.dispose()

    // 4. rfft along axis 0 with custom n and norm: 'forward'
    const specAx0 = rfft(x, { n: 8, axis: 0, norm: 'forward' })
    assert.deepEqual(specAx0.real.shape, [5, 256])
    assert.deepEqual(calls[calls.length - 1], {
      op: 'rfft',
      n: 8,
      axis: 0,
      normCode: 2,
      outShape: [5, 256]
    })
    specAx0.real.dispose()
    specAx0.imag.dispose()

    // 5. rfftMagnitude (amplitude and power)
    using mag = rfftMagnitude(x)
    assert.deepEqual(mag.shape, [4, 129])
    assert.equal(mag.dtype, 'float32')
    assert.deepEqual(calls[calls.length - 1], {
      op: 'rfftMagnitude',
      n: 256,
      axis: 1,
      normCode: 0,
      power: false,
      outShape: [4, 129]
    })

    using pwr = rfftMagnitude(x, { n: 512, axis: -1, norm: 'ortho', power: true })
    assert.deepEqual(pwr.shape, [4, 257])
    assert.deepEqual(calls[calls.length - 1], {
      op: 'rfftMagnitude',
      n: 512,
      axis: 1,
      normCode: 1,
      power: true,
      outShape: [4, 257]
    })

    rec1.dispose()
    rec2.dispose()
    mag.dispose()
    pwr.dispose()
    assert.equal(countAlive(), baseAlive)
  })

  it('builds pure-GPU hannWindow and stftMagnitude inside tidy() with zero leaked intermediates', () => {
    const { calls, countAlive } = installFftConvMock()

    let base = countAlive()

    // 1. hannWindow(400) periodic & symmetric & length=1 & float16
    const w400 = hannWindow(400)
    assert.deepEqual(w400.shape, [400])
    assert.equal(w400.dtype, 'float32')
    assert.equal(countAlive(), base + 1, 'hannWindow leaked intermediate tensors')
    w400.dispose()

    const wSym = hannWindow(256, { periodic: false, dtype: 'float16' })
    assert.deepEqual(wSym.shape, [256])
    assert.equal(wSym.dtype, 'float16')
    assert.equal(countAlive(), base + 1, 'hannWindow float16 leaked intermediate tensors')
    wSym.dispose()

    const wOne = hannWindow(1, { periodic: false })
    assert.deepEqual(wOne.shape, [1])
    assert.equal(countAlive(), base + 1)
    wOne.dispose()

    // 2. stftMagnitude 1D Whisper 16 kHz default (nFft=400, hopLength=160, center=false)
    using pcm = zeros([16000])
    base = countAlive()
    const spec1d = stftMagnitude(pcm)
    // numFrames = floor((16000 - 400) / 160) + 1 = 97 + 1 = 98; freqBins = 201
    assert.deepEqual(spec1d.shape, [98, 201])
    assert.equal(spec1d.dtype, 'float32')
    assert.equal(countAlive(), base + 1, 'stftMagnitude 1D leaked intermediate tensors')
    spec1d.dispose()

    // 3. stftMagnitude batched 2D [2, 16000] with center: true & power: true
    using batchPcm = zeros([2, 16000], { dtype: 'float16' })
    base = countAlive()
    const spec2d = stftMagnitude(batchPcm, {
      nFft: 400,
      hopLength: 160,
      winLength: 320,
      center: true,
      padMode: 'reflect',
      power: true
    })
    // Padded length = 16000 + 400 = 16400; numFrames = floor((16400 - 400) / 160) + 1 = 101
    assert.deepEqual(spec2d.shape, [2, 101, 201])
    assert.equal(countAlive(), base + 1, 'stftMagnitude 2D center=true leaked intermediate tensors')
    const padCalls = calls.filter(c => c.op === 'stftPad')
    assert.equal(padCalls.length, 2) // signal reflect pad + centered window constant pad
    assert.equal(padCalls[0].mode, 'reflect')
    assert.equal(padCalls[1].mode, 'constant')
    spec2d.dispose()

    // 4. stftMagnitude from raw Float32Array and custom window
    using customWin = ones([256])
    base = countAlive()
    const rawBuf = new Float32Array(1024)
    const specRaw = stftMagnitude(rawBuf, {
      nFft: 512,
      winLength: 256,
      hopLength: 128,
      window: customWin,
      center: false
    })
    // numFrames = floor((1024 - 256) / 128) + 1 = 7; freqBins = 257
    assert.deepEqual(specRaw.shape, [7, 257])
    assert.equal(countAlive(), base + 1, 'stftMagnitude Float32Array leaked staging tensor')
    specRaw.dispose()
  })

  it('executes conv1d (NLC & NCL) and conv2d (NHWC & NCHW, scalar & tuple params) with zero leaked intermediates', () => {
    const { calls, countAlive } = installFftConvMock()

    // 1. conv1d NLC direct path
    using x1 = zeros([2, 32, 16])
    using w1 = zeros([32, 3, 16])
    let base = countAlive()
    const y1 = conv1d(x1, w1, { stride: 2, padding: 1, dilation: 1, groups: 1 })
    assert.deepEqual(y1.shape, [2, 16, 32])
    assert.equal(countAlive(), base + 1)
    y1.dispose()

    // 2. conv1d NCL + weightLayout OIK + bias + groups
    using x1Ncl = zeros([2, 16, 32])
    using w1Oik = zeros([24, 4, 3]) // groups = 4 -> cIn/groups = 4, K = 3
    using b1 = zeros([24])
    base = countAlive()
    const y1Ncl = conv1d(x1Ncl, w1Oik, {
      stride: 1,
      padding: 2,
      dilation: 2,
      groups: 4,
      bias: b1,
      layout: 'NCL',
      weightLayout: 'OIK'
    })
    // effK = 1 + 2*(3-1) = 5; outL = (32 + 4 - 5)/1 + 1 = 32
    assert.deepEqual(y1Ncl.shape, [2, 24, 32])
    assert.equal(countAlive(), base + 1, 'conv1d NCL + OIK + bias leaked intermediates')
    y1Ncl.dispose()

    // 3. conv2d NHWC with scalar stride/padding/dilation
    using x2 = zeros([2, 28, 28, 8])
    using w2 = zeros([16, 3, 3, 8])
    base = countAlive()
    const y2 = conv2d(x2, w2, { stride: 2, padding: 1, dilation: 1 })
    assert.deepEqual(y2.shape, [2, 14, 14, 16])
    const lastConv2d = calls[calls.length - 1]
    assert.deepEqual(lastConv2d.stride, [2, 2])
    assert.deepEqual(lastConv2d.padding, [1, 1])
    assert.deepEqual(lastConv2d.dilation, [1, 1])
    assert.equal(countAlive(), base + 1)
    y2.dispose()

    // 4. conv2d NCHW + weightLayout OIHW + tuple params + groups + bias
    using x2Nchw = zeros([2, 6, 15, 20], { dtype: 'float16' })
    using w2Oihw = zeros([9, 2, 3, 5], { dtype: 'float16' }) // groups = 3 -> cIn/groups = 2, Kh=3, Kw=5
    using b2 = zeros([9], { dtype: 'float16' })
    base = countAlive()
    const y2Nchw = conv2d(x2Nchw, w2Oihw, {
      stride: [2, 3],
      padding: [1, 2],
      dilation: [2, 1],
      groups: 3,
      bias: b2,
      layout: 'NCHW',
      weightLayout: 'OIHW'
    })
    // effKh = 1 + 2*(3-1) = 5 -> outH = floor((15 + 2 - 5)/2) + 1 = 7
    // effKw = 1 + 1*(5-1) = 5 -> outW = floor((20 + 4 - 5)/3) + 1 = 7
    assert.deepEqual(y2Nchw.shape, [2, 9, 7, 7])
    assert.equal(y2Nchw.dtype, 'float16')
    assert.equal(countAlive(), base + 1, 'conv2d NCHW + OIHW + bias leaked intermediates')
    y2Nchw.dispose()
  })

  it('integrates cleanly with tidy() and asyncTidy() scopes', async () => {
    const { countAlive } = installFftConvMock()

    using signal = zeros([512])
    const base = countAlive()

    // Returning only real from tidy() must automatically dispose imag!
    const escapedReal = tidy(() => {
      const { real } = rfft(signal)
      return real
    })
    assert.deepEqual(escapedReal.shape, [257])
    assert.equal(countAlive(), base + 1, 'tidy() failed to dispose unreturned rfft imag handle')
    escapedReal.dispose()

    // asyncTidy() round-trip with rfft -> irfft and conv1d
    const asyncOut = await asyncTidy(async () => {
      const pair = rfft(signal)
      await Promise.resolve()
      const reconstructed = irfft(pair)
      return reconstructed
    })
    assert.deepEqual(asyncOut.shape, [512])
    assert.equal(countAlive(), base + 1, 'asyncTidy() leaked intermediate FFT tensors')
    asyncOut.dispose()
  })

  it('validates all arguments and throws descriptive MLXError codes across FFT, STFT, and Conv ops', () => {
    installFftConvMock()

    using s0 = zeros([])
    using v16 = zeros([16])
    using v17 = zeros([17])
    using len1 = zeros([1])
    using intTensor = zeros([1, 8, 4], { dtype: 'int32' })
    const disposed = zeros([16])
    disposed.dispose()

    // FFT validation
    assert.throws(() => rfft('bad'), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE)
    assert.throws(() => rfft(disposed), err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED)
    assert.throws(() => rfft(s0), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => rfft(v16, { axis: 2 }), err => err instanceof MLXError && err.code === ERR_CODES.OUT_OF_BOUNDS)
    assert.throws(() => rfft(v16, { n: 0 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => rfft(v16, { norm: 'invalid' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => rfft(v16, 16), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => rfftMagnitude(v16, { power: 'yes' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)

    // irfft validation
    assert.throws(() => irfft(v16, v17), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => irfft({ real: v16, imag: v17 }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => irfft(len1, len1), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => irfft({}), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE)

    // hannWindow validation
    assert.throws(() => hannWindow(0), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => hannWindow(-4), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => hannWindow(3.5), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => hannWindow(8, { dtype: 'float64' }), err => err instanceof MLXError && err.code === ERR_CODES.FLOAT64_UNSUPPORTED)
    assert.throws(() => hannWindow(8, { periodic: 1 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)

    // stftMagnitude validation
    assert.throws(() => stftMagnitude(null), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE)
    assert.throws(() => stftMagnitude(v16, { nFft: 400, center: false }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => stftMagnitude(v16, { nFft: 16, winLength: 32 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => stftMagnitude(v16, { nFft: 16, hopLength: 0 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => stftMagnitude(v16, { nFft: 16, window: v17 }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => stftMagnitude(v16, { nFft: 16, center: 'badmode' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)

    // conv1d & conv2d validation
    using x1 = zeros([1, 8, 4])
    using w1 = zeros([6, 3, 4])
    using w1BadIn = zeros([6, 3, 5])
    using w1TooWide = zeros([6, 12, 4])
    using badBias = zeros([5])

    assert.throws(() => conv1d(intTensor, w1), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE)
    assert.throws(() => conv1d(v16, w1), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => conv1d(x1, w1BadIn), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => conv1d(x1, w1, { groups: 3 }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => conv1d(x1, w1TooWide), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => conv1d(x1, w1, { bias: badBias }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => conv1d(x1, w1, { stride: 0 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => conv1d(x1, w1, { padding: -1 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => conv1d(x1, w1, { layout: 'NHWC' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)

    using x2 = zeros([1, 8, 8, 4])
    using w2 = zeros([6, 3, 3, 4])
    assert.throws(() => conv2d(x1, w2), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => conv2d(x2, w2, { stride: [1, 2, 3] }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => conv2d(x2, w2, { padding: [1, -1] }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => conv2d(x2, w2, { dilation: 0 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => conv2d(x2, w2, { groups: 4 }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH) // cOut=6 not div by 4
    assert.throws(() => conv2d(x2, w2, { layout: 'NLC' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
  })

  it('executes convTranspose1d, convTranspose2d, and upsampleNearest2d with zero leaked intermediates and full validation', () => {
    const { calls, countAlive } = installFftConvMock()

    // 1. convTranspose1d: NLC fast-path, NCL + OIK, and PyTorch IOK (groups=1 & groups=2)
    using x1Nlc = zeros([2, 10, 4])
    using w1Oki = zeros([6, 4, 4])
    using w1Oik = zeros([6, 4, 4])
    using w1Iok1 = zeros([4, 6, 4])
    using w1IokG2 = zeros([4, 3, 4]) // C_in=4, C_out/2=3 -> C_out=6
    using b6 = zeros([6])
    using x1Ncl = zeros([2, 4, 10])

    const base1 = countAlive()
    using ct1Fast = convTranspose1d(x1Nlc, w1Oki, { stride: 2, padding: 1, outputPadding: 0 })
    assert.deepEqual(ct1Fast.shape, [2, 20, 6])
    assert.equal(countAlive(), base1 + 1)

    using ct1Oik = convTranspose1d(x1Ncl, w1Oik, {
      stride: 2,
      padding: 1,
      dilation: 2,
      outputPadding: 1,
      bias: b6,
      layout: 'NCL',
      weightLayout: 'OIK'
    })
    assert.deepEqual(ct1Oik.shape, [2, 6, 24])
    assert.equal(countAlive(), base1 + 2)

    using ct1Iok1 = convTranspose1d(x1Nlc, w1Iok1, { stride: 2, weightLayout: 'IOK' })
    assert.deepEqual(ct1Iok1.shape, [2, 22, 6])
    using ct1IokG2 = convTranspose1d(x1Nlc, w1IokG2, { stride: 2, groups: 2, bias: b6, weightLayout: 'IOK' })
    assert.deepEqual(ct1IokG2.shape, [2, 22, 6])
    assert.equal(countAlive(), base1 + 4)

    // 2. convTranspose2d: NHWC fast-path, NCHW + OIHW, and PyTorch IOHW (groups=1 & groups=2)
    using x2Nhwc = zeros([1, 8, 8, 4])
    using w2Ohwi = zeros([6, 4, 4, 4])
    using w2Oihw = zeros([6, 4, 4, 4])
    using w2Iohw1 = zeros([4, 6, 4, 4])
    using w2IohwG2 = zeros([4, 3, 4, 4])
    using x2Nchw = zeros([1, 4, 8, 8])

    const base2 = countAlive()
    using ct2Fast = convTranspose2d(x2Nhwc, w2Ohwi, { stride: 2, padding: 1 })
    assert.deepEqual(ct2Fast.shape, [1, 16, 16, 6])
    assert.equal(countAlive(), base2 + 1)

    using ct2Oihw = convTranspose2d(x2Nchw, w2Oihw, {
      stride: [2, 3],
      padding: [1, 1],
      outputPadding: [0, 1],
      bias: b6,
      layout: 'NCHW',
      weightLayout: 'OIHW'
    })
    assert.deepEqual(ct2Oihw.shape, [1, 6, 16, 24])
    assert.equal(countAlive(), base2 + 2)

    using ct2Iohw1 = convTranspose2d(x2Nhwc, w2Iohw1, { stride: 2, weightLayout: 'IOHW' })
    assert.deepEqual(ct2Iohw1.shape, [1, 18, 18, 6])
    using ct2IohwG2 = convTranspose2d(x2Nhwc, w2IohwG2, { stride: 2, groups: 2, bias: b6, weightLayout: 'IOHW' })
    assert.deepEqual(ct2IohwG2.shape, [1, 18, 18, 6])
    assert.equal(countAlive(), base2 + 4)

    // 3. upsampleNearest2d: NHWC, NCHW, asymmetric [2, 3], and scaleFactor=1 fresh handle
    const base3 = countAlive()
    using upNhwc = upsampleNearest2d(x2Nhwc)
    assert.deepEqual(upNhwc.shape, [1, 16, 16, 4])
    using upNchw = upsampleNearest2d(x2Nchw, { scaleFactor: [2, 3], layout: 'NCHW' })
    assert.deepEqual(upNchw.shape, [1, 4, 16, 24])
    using upOne = upsampleNearest2d(x2Nhwc, { scaleFactor: 1 })
    assert.deepEqual(upOne.shape, [1, 8, 8, 4])
    assert.notEqual(upOne.ref, x2Nhwc.ref)
    assert.equal(countAlive(), base3 + 3)
    assert.ok(calls.some(c => c.op === 'convTranspose1d'))
    assert.ok(calls.some(c => c.op === 'convTranspose2d'))

    // 4. Error validation across convTranspose1d, convTranspose2d, and upsampleNearest2d
    using int3d = zeros([1, 8, 4], { dtype: 'int32' })
    using v16 = zeros([16])
    using x1Tiny = zeros([1, 1, 4])
    using w1Small = zeros([6, 1, 4])
    using w2Small = zeros([6, 1, 1, 4])
    using x2Tiny = zeros([1, 1, 1, 4])

    assert.throws(() => convTranspose1d(int3d, w1Oki), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE)
    assert.throws(() => convTranspose1d(v16, w1Oki), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => convTranspose1d(x1Nlc, v16), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => convTranspose1d(x1Nlc, w1Oki, { layout: 'NHWC' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => convTranspose1d(x1Nlc, w1Oki, { weightLayout: 'BAD' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => convTranspose1d(x1Nlc, w1Oki, { stride: 2, outputPadding: 2 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => convTranspose1d(x1Nlc, w1Oki, { weightLayout: 'IOK' }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => convTranspose1d(x1Tiny, w1Small, { padding: 2 }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)

    assert.throws(() => convTranspose2d(x1Nlc, w2Ohwi), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => convTranspose2d(x2Nhwc, w1Oki), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => convTranspose2d(x2Nhwc, w2Ohwi, { layout: 'NLC' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => convTranspose2d(x2Nhwc, w2Ohwi, { weightLayout: 'BAD' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => convTranspose2d(x2Nhwc, w2Ohwi, { stride: 2, outputPadding: [0, 2] }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => convTranspose2d(x2Nhwc, w2Ohwi, { weightLayout: 'IOHW' }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => convTranspose2d(x2Tiny, w2Small, { padding: 2 }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)

    assert.throws(() => upsampleNearest2d(x1Nlc), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => upsampleNearest2d(x2Nhwc, { layout: 'NLC' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => upsampleNearest2d(x2Nhwc, { scaleFactor: 0 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => upsampleNearest2d(x2Nhwc, [2, 2]), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
  })

  it('supports fft2, ifft2, s/n size aliases, disposable { real, imag } pairs, and tidy() escape tracking', () => {
    const { calls, countAlive } = installFftConvMock()
    using img = zeros([2, 8, 12])
    const base = countAlive()

    // 1. using disposal on rfft, fft2, and ifft2 pairs + non-enumerable dispose methods
    {
      using sig1d = zeros([16])
      using spec1d = rfft(sig1d)
      assert.deepEqual(Object.keys(spec1d), ['real', 'imag'])
      assert.equal(typeof spec1d.dispose, 'function')
      assert.equal(typeof spec1d[Symbol.dispose], 'function')

      using freq = fft2(img)
      assert.deepEqual(Object.keys(freq), ['real', 'imag'])
      assert.deepEqual(freq.real.shape, [2, 8, 12])
      assert.deepEqual(freq.imag.shape, [2, 8, 12])
      assert.deepEqual(calls[calls.length - 1], {
        op: 'fft2',
        hasImag: false,
        n: [8, 12],
        axes: [1, 2],
        normCode: 0,
        outShape: [2, 8, 12]
      })

      using recon = ifft2(freq, { norm: 'ortho' })
      assert.deepEqual(recon.real.shape, [2, 8, 12])
      assert.equal(calls[calls.length - 1].hasImag, true)
      assert.equal(calls[calls.length - 1].normCode, 1)
    }
    assert.equal(countAlive(), base, 'using block exit must dispose both real and imag handles')

    // 2. Idempotent manual .dispose(), s vs n option aliases, and explicit (real, imag, options) forms
    const sizedS = fft2(img, { s: [16, 16], axes: [-2, -1], norm: 'forward' })
    assert.deepEqual(sizedS.real.shape, [2, 16, 16])
    assert.equal(sizedS.dispose(), true)
    assert.equal(sizedS.dispose(), false)
    assert.equal(countAlive(), base)

    using sizedN = fft2(img, null, { n: [4, 6], axes: [1, 2] })
    assert.deepEqual(sizedN.real.shape, [2, 4, 6])

    using explicitPair = ifft2(sizedN.real, sizedN.imag, { s: [8, 12] })
    assert.deepEqual(explicitPair.real.shape, [2, 8, 12])

    using realOnlyPairObj = fft2({ real: img }, { n: [8, 12] })
    assert.equal(calls[calls.length - 1].hasImag, false)
    assert.deepEqual(realOnlyPairObj.real.shape, [2, 8, 12])

    // 3. tidy() keeps escaped { real, imag } pairs alive and disposes intermediate pairs
    const beforeTidy = countAlive()
    const escapedPair = tidy(() => {
      const tmpFreq = fft2(img)
      return ifft2(tmpFreq)
    })
    assert.equal(escapedPair.real.available, true)
    assert.equal(escapedPair.imag.available, true)
    assert.equal(countAlive(), beforeTidy + 2, 'tidy() must keep escaped { real, imag } and free intermediate pair')
    escapedPair.dispose()
    assert.equal(countAlive(), beforeTidy)

    // 4. Error paths on fft2 / ifft2
    using vec1d = zeros([16])
    using badImag = zeros([2, 8, 10])
    using empty2d = zeros([0, 8])

    assert.throws(() => fft2(vec1d), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => ifft2(img, badImag), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => fft2(empty2d), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => fft2(img, { axes: [1] }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => fft2(img, { axes: [1, -2] }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => fft2(img, { axes: [0, 5] }), err => err instanceof MLXError && err.code === ERR_CODES.OUT_OF_BOUNDS)
    assert.throws(() => fft2(img, { s: [8] }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => fft2(img, { n: [0, 8] }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => fft2(img, { norm: 'bad' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => fft2(img, 'bad-opts'), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => fft2(null), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE)
  })
})
