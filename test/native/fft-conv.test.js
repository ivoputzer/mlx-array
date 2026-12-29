import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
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
  groupNorm,
  silu
} from '../../lib/fast.js'
import {
  isMetalAvailable,
  memorySnapshot,
  clearCache,
  evalSync,
  evalAsync,
  tidy,
  asyncTidy,
  array,
  add,
  mul,
  argmax,
  reshape,
  transpose
} from '../../index.js'

function assertAllClose (actual, expected, atol = 1e-4) {
  assert.equal(actual.length, expected.length)
  for (let i = 0; i < actual.length; i++) {
    assert.equal(Number.isNaN(actual[i]), false, `Unexpected NaN at index ${i}`)
    assert.ok(
      Math.abs(actual[i] - expected[i]) <= atol,
      `Mismatch at index ${i}: actual=${actual[i]} vs expected=${expected[i]} (atol=${atol})`
    )
  }
}

function refConv1dNlc (inputFlat, [N, L, cIn], weightFlat, [cOut, K, wCin], {
  stride = 1,
  padding = 0,
  dilation = 1,
  groups = 1,
  bias = null
} = {}) {
  const effK = 1 + dilation * (K - 1)
  const outL = Math.floor((L + 2 * padding - effK) / stride) + 1
  const out = new Float32Array(N * outL * cOut)
  const cOutPerGroup = cOut / groups

  for (let n = 0; n < N; n++) {
    for (let ol = 0; ol < outL; ol++) {
      for (let co = 0; co < cOut; co++) {
        const g = Math.floor(co / cOutPerGroup)
        let acc = bias ? bias[co] : 0
        for (let k = 0; k < K; k++) {
          const il = ol * stride - padding + k * dilation
          if (il >= 0 && il < L) {
            for (let ci = 0; ci < wCin; ci++) {
              const inIdx = ((n * L + il) * cIn) + (g * wCin + ci)
              const wtIdx = ((co * K + k) * wCin) + ci
              acc += inputFlat[inIdx] * weightFlat[wtIdx]
            }
          }
        }
        out[(n * outL + ol) * cOut + co] = acc
      }
    }
  }
  return { out, outShape: [N, outL, cOut] }
}

function refConv2dNhwc (inputFlat, [N, H, W, cIn], weightFlat, [cOut, kH, kW, wCin], {
  stride = [1, 1],
  padding = [0, 0],
  dilation = [1, 1],
  groups = 1,
  bias = null
} = {}) {
  const [sH, sW] = stride
  const [pH, pW] = padding
  const [dH, dW] = dilation
  const effKh = 1 + dH * (kH - 1)
  const effKw = 1 + dW * (kW - 1)
  const outH = Math.floor((H + 2 * pH - effKh) / sH) + 1
  const outW = Math.floor((W + 2 * pW - effKw) / sW) + 1
  const out = new Float32Array(N * outH * outW * cOut)
  const cOutPerGroup = cOut / groups

  for (let n = 0; n < N; n++) {
    for (let oh = 0; oh < outH; oh++) {
      for (let ow = 0; ow < outW; ow++) {
        for (let co = 0; co < cOut; co++) {
          const g = Math.floor(co / cOutPerGroup)
          let acc = bias ? bias[co] : 0
          for (let kh = 0; kh < kH; kh++) {
            const ih = oh * sH - pH + kh * dH
            if (ih < 0 || ih >= H) continue
            for (let kw = 0; kw < kW; kw++) {
              const iw = ow * sW - pW + kw * dW
              if (iw < 0 || iw >= W) continue
              for (let ci = 0; ci < wCin; ci++) {
                const inIdx = (((n * H + ih) * W + iw) * cIn) + (g * wCin + ci)
                const wtIdx = (((co * kH + kh) * kW + kw) * wCin) + ci
                acc += inputFlat[inIdx] * weightFlat[wtIdx]
              }
            }
          }
          out[((n * outH + oh) * outW + ow) * cOut + co] = acc
        }
      }
    }
  }
  return { out, outShape: [N, outH, outW, cOut] }
}

describe('Phase 1 Lane C: native Metal GPU FFT, STFT & Convolution verification', { skip: !isMetalAvailable() }, () => {
  it('round-trips irfft(rfft(waveform)) within 1e-4 across even/odd lengths, axes, and norms without exposing complex64', () => {
    const N = 1024
    const raw = new Float32Array(N)
    for (let i = 0; i < N; i++) {
      const t = i / N
      raw[i] =
        0.75 * Math.sin(2 * Math.PI * 7 * t) -
        0.4 * Math.cos(2 * Math.PI * 31 * t) +
        0.2 * Math.sin(2 * Math.PI * 113 * t + 0.3)
    }

    using wave = array(raw, [N])
    const spec = rfft(wave)
    using real = spec.real
    using imag = spec.imag

    assert.equal(real.dtype, 'float32')
    assert.equal(imag.dtype, 'float32')
    assert.deepEqual(real.shape, [N / 2 + 1])
    assert.deepEqual(imag.shape, [N / 2 + 1])

    // Both irfft({ real, imag }) and irfft(real, imag) must reconstruct within 1e-4
    using recPair = irfft({ real, imag })
    using recArgs = irfft(real, imag)
    assert.equal(recPair.dtype, 'float32')
    assert.deepEqual(recPair.shape, [N])
    assertAllClose(recPair.toTypedArray(), raw, 1e-4)
    assertAllClose(recArgs.toTypedArray(), raw, 1e-4)

    // rfftMagnitude amplitude & power parity against real/imag components
    using mag = rfftMagnitude(wave)
    using pwr = rfftMagnitude(wave, { power: true })
    const reArr = real.toTypedArray()
    const imArr = imag.toTypedArray()
    const expectedMag = new Float32Array(reArr.length)
    const expectedPwr = new Float32Array(reArr.length)
    for (let i = 0; i < reArr.length; i++) {
      expectedPwr[i] = reArr[i] * reArr[i] + imArr[i] * imArr[i]
      expectedMag[i] = Math.sqrt(expectedPwr[i])
    }
    assertAllClose(mag.toTypedArray(), expectedMag, 1e-3)
    assertAllClose(pwr.toTypedArray(), expectedPwr, 1e-2)

    // Odd length N = 513 with ortho & forward normalization along axis 0 of a 2D tensor [513, 3]
    const oddLen = 513
    const raw2d = new Float32Array(oddLen * 3)
    for (let r = 0; r < oddLen; r++) {
      for (let c = 0; c < 3; c++) {
        raw2d[r * 3 + c] = Math.cos((2 * Math.PI * (c + 3) * r) / oddLen) + 0.15 * Math.sin(0.2 * r)
      }
    }
    using mat = array(raw2d, [oddLen, 3])
    for (const norm of ['backward', 'ortho', 'forward']) {
      using recOdd = tidy(() => irfft(rfft(mat, { axis: 0, norm }), { n: oddLen, axis: 0, norm }))
      assert.deepEqual(recOdd.shape, [oddLen, 3])
      assertAllClose(recOdd.toTypedArray(), raw2d, 1e-4)
    }
  })

  it('computes accurate pure-GPU hannWindow and detects exact 440 Hz peak frequency bins in 16 kHz stftMagnitude', () => {
    // 1. Verify hannWindow periodic & symmetric against analytical formula
    using winPeriodic = hannWindow(64, { periodic: true })
    using winSym = hannWindow(65, { periodic: false })
    using winOne = hannWindow(1)

    const expPeriodic = new Float32Array(64)
    for (let i = 0; i < 64; i++) expPeriodic[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / 64)
    const expSym = new Float32Array(65)
    for (let i = 0; i < 65; i++) expSym[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / 64)

    assertAllClose(winPeriodic.toTypedArray(), expPeriodic, 1e-5)
    assertAllClose(winSym.toTypedArray(), expSym, 1e-5)
    assert.deepEqual(winOne.toArray(), [1])

    // 2. 16 kHz pure 440 Hz sine wave -> Whisper STFT (nFft = 400, hopLength = 160) & high-res nFft = 1600
    const sampleRate = 16000
    const numSamples = 16000 // 1.0 second
    const freqHz = 440
    const tone440 = new Float32Array(numSamples)
    for (let i = 0; i < numSamples; i++) {
      tone440[i] = Math.sin((2 * Math.PI * freqHz * i) / sampleRate)
    }

    using pcm = array(tone440, [numSamples])

    // Whisper 16 kHz config: nFft = 400, hopLength = 160 -> expected bin = Math.round(440 * 400 / 16000) = 11
    using whisperSpec = stftMagnitude(pcm, { nFft: 400, hopLength: 160 })
    assert.deepEqual(whisperSpec.shape, [98, 201])
    using whisperPeaks = argmax(whisperSpec, { axis: -1 })
    const whisperBins = Array.from(whisperPeaks.toTypedArray())
    assert.equal(whisperBins.length, 98)
    for (let f = 0; f < whisperBins.length; f++) {
      assert.equal(whisperBins[f], 11, `Expected peak bin 11 at frame ${f}, got ${whisperBins[f]}`)
    }

    // Exact bin resolution: nFft = 1600, hopLength = 400 -> 440 * 1600 / 16000 = exact bin 44
    using hiResSpec = stftMagnitude(pcm, { nFft: 1600, hopLength: 400 })
    using hiResPower = stftMagnitude(pcm, { nFft: 1600, hopLength: 400, power: true })
    assert.deepEqual(hiResSpec.shape, [37, 801])
    using hiResPeaks = argmax(hiResSpec, { axis: -1 })
    for (const bin of hiResPeaks.toTypedArray()) {
      assert.equal(bin, 44)
    }
    const magVals = hiResSpec.toTypedArray()
    const pwrVals = hiResPower.toTypedArray()
    const magSq = new Float32Array(magVals.length)
    for (let i = 0; i < magVals.length; i++) magSq[i] = magVals[i] * magVals[i]
    assertAllClose(pwrVals, magSq, 1e-2)

    // Batched 2D [2, 16000] with center: true (batch 0: 440 Hz -> bin 11, batch 1: 1000 Hz -> bin 25)
    const batchRaw = new Float32Array(2 * numSamples)
    batchRaw.set(tone440, 0)
    for (let i = 0; i < numSamples; i++) {
      batchRaw[numSamples + i] = Math.sin((2 * Math.PI * 1000 * i) / sampleRate)
    }
    using batchPcm = array(batchRaw, [2, numSamples])
    using centeredBatchSpec = stftMagnitude(batchPcm, {
      nFft: 400,
      hopLength: 160,
      center: true,
      padMode: 'reflect'
    })
    assert.deepEqual(centeredBatchSpec.shape, [2, 101, 201])
    using batchPeaks = argmax(centeredBatchSpec, { axis: -1 })
    const [peaks0, peaks1] = batchPeaks.toArray()
    // Interior frames (avoiding tiny boundary edge effects) must hit exact bins 11 and 25
    for (let f = 2; f < peaks0.length - 2; f++) {
      assert.equal(peaks0[f], 11)
      assert.equal(peaks1[f], 25)
    }
  })

  it('matches analytical sliding-dot-product reference for conv1d across NLC, NCL, groups, dilation, padding, stride, and bias', () => {
    const N = 2
    const L = 19
    const cIn = 4
    const cOut = 6
    const K = 3
    const groups = 2
    const wCin = cIn / groups
    const stride = 2
    const padding = 2
    const dilation = 2

    const inData = new Float32Array(N * L * cIn)
    for (let i = 0; i < inData.length; i++) inData[i] = Math.sin(i * 0.37) * 1.5
    const wtData = new Float32Array(cOut * K * wCin)
    for (let i = 0; i < wtData.length; i++) wtData[i] = Math.cos(i * 0.53) * 0.8
    const biasData = new Float32Array([0.25, -0.5, 1.0, 0.0, -1.25, 0.75])

    const { out: expectedNlc, outShape: expectedNlcShape } = refConv1dNlc(
      inData,
      [N, L, cIn],
      wtData,
      [cOut, K, wCin],
      { stride, padding, dilation, groups, bias: biasData }
    )

    using xNlc = array(inData, [N, L, cIn])
    using wOki = array(wtData, [cOut, K, wCin])
    using b = array(biasData, [cOut])

    using yNlc = conv1d(xNlc, wOki, { stride, padding, dilation, groups, bias: b, layout: 'NLC' })
    assert.deepEqual(yNlc.shape, expectedNlcShape)
    assertAllClose(yNlc.toTypedArray(), expectedNlc, 1e-4)

    // NCL input + OIK weight layout must produce exact transpose of NLC output
    using xNcl = transpose(xNlc, [0, 2, 1])
    using wOik = transpose(wOki, [0, 2, 1])
    using yNcl = conv1d(xNcl, wOik, {
      stride,
      padding,
      dilation,
      groups,
      bias: b,
      layout: 'NCL',
      weightLayout: 'OIK'
    })
    assert.deepEqual(yNcl.shape, [N, cOut, expectedNlcShape[1]])
    using yNclBackToNlc = transpose(yNcl, [0, 2, 1])
    assertAllClose(yNclBackToNlc.toTypedArray(), expectedNlc, 1e-4)
  })

  it('matches analytical sliding-dot-product reference for conv2d across NHWC, NCHW, scalar/tuple params, groups, dilation, and bias', () => {
    const N = 2
    const H = 9
    const W = 11
    const cIn = 4
    const cOut = 6
    const kH = 3
    const kW = 2
    const groups = 2
    const wCin = cIn / groups
    const stride = [2, 3]
    const padding = [1, 2]
    const dilation = [2, 2]

    const inData = new Float32Array(N * H * W * cIn)
    for (let i = 0; i < inData.length; i++) inData[i] = Math.sin(i * 0.19 + 0.4)
    const wtData = new Float32Array(cOut * kH * kW * wCin)
    for (let i = 0; i < wtData.length; i++) wtData[i] = Math.cos(i * 0.41 - 0.2) * 0.7
    const biasData = new Float32Array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6])

    const { out: expectedNhwc, outShape: expectedNhwcShape } = refConv2dNhwc(
      inData,
      [N, H, W, cIn],
      wtData,
      [cOut, kH, kW, wCin],
      { stride, padding, dilation, groups, bias: biasData }
    )

    using xNhwc = array(inData, [N, H, W, cIn])
    using wOhwi = array(wtData, [cOut, kH, kW, wCin])
    using b = array(biasData, [cOut])

    using yNhwc = conv2d(xNhwc, wOhwi, { stride, padding, dilation, groups, bias: b, layout: 'NHWC' })
    assert.deepEqual(yNhwc.shape, expectedNhwcShape)
    assertAllClose(yNhwc.toTypedArray(), expectedNhwc, 1e-4)

    // NCHW input + OIHW weight layout must match transposed NHWC reference
    using xNchw = transpose(xNhwc, [0, 3, 1, 2])
    using wOihw = transpose(wOhwi, [0, 3, 1, 2])
    using yNchw = conv2d(xNchw, wOihw, {
      stride,
      padding,
      dilation,
      groups,
      bias: b,
      layout: 'NCHW',
      weightLayout: 'OIHW'
    })
    assert.deepEqual(yNchw.shape, [N, cOut, expectedNhwcShape[1], expectedNhwcShape[2]])
    using yNchwBackToNhwc = transpose(yNchw, [0, 2, 3, 1])
    assertAllClose(yNchwBackToNhwc.toTypedArray(), expectedNhwc, 1e-4)

    // Scalar stride/padding/dilation convenience check
    const { out: expScalar } = refConv2dNhwc(
      inData,
      [N, H, W, cIn],
      wtData,
      [cOut, kH, kW, wCin],
      { stride: [2, 2], padding: [1, 1], dilation: [1, 1], groups }
    )
    using yScalar = conv2d(xNhwc, wOhwi, { stride: 2, padding: 1, dilation: 1, groups })
    assertAllClose(yScalar.toTypedArray(), expScalar, 1e-4)
  })

  it('maintains 0 B active Unified Memory leak across 200 tidy() and asyncTidy() DSP/Conv iterations', async () => {
    using audio = array(new Float32Array(1600).fill(0.25), [1600])
    using x1 = array(new Float32Array(2 * 4 * 32).fill(0.5), [2, 4, 32])
    using w1 = array(new Float32Array(6 * 3 * 2).fill(0.1), [6, 3, 2])
    using b1 = array(new Float32Array(6).fill(0.05), [6])
    using x2 = array(new Float32Array(1 * 4 * 8 * 8).fill(0.3), [1, 4, 8, 8])
    using w2 = array(new Float32Array(4 * 3 * 3 * 2).fill(0.2), [4, 3, 3, 2])
    using b2 = array(new Float32Array(4).fill(-0.1), [4])

    evalSync(audio, x1, w1, b1, x2, w2, b2)

    const runStep = () => {
      const win = hannWindow(400)
      const pair = rfft(audio)
      const rec = irfft(pair)
      const mag = rfftMagnitude(rec, { power: true })
      const stft = stftMagnitude(rec, { nFft: 400, hopLength: 160, window: win, center: true })
      const c1 = conv1d(x1, w1, { stride: 2, padding: 1, groups: 2, bias: b1, layout: 'NCL' })
      const c2 = conv2d(x2, w2, { stride: 2, padding: 1, groups: 2, bias: b2, layout: 'NCHW' })
      evalSync(mag, stft, c1, c2)
    }

    // Warmup iteration so Metal pipelines & caches are initialized
    tidy(runStep)
    clearCache()
    const baselineActive = memorySnapshot().active

    for (let iter = 0; iter < 200; iter++) {
      tidy(runStep)
    }

    await asyncTidy(async () => {
      const pair = rfft(audio)
      await evalAsync(pair.real, pair.imag)
      const rec = irfft(pair)
      await evalAsync(rec)
    })

    clearCache()
    const finalActive = memorySnapshot().active
    assert.equal(
      finalActive,
      baselineActive,
      `Expected 0 B active memory leak after 200 tidy() iterations, got delta ${finalActive - baselineActive} B`
    )
  })

  it('matches analytical reference for convTranspose1d, convTranspose2d, and upsampleNearest2d across layouts and PyTorch IOK/IOHW weights', () => {
    // 1. convTranspose1d analytical reference check (NLC, NCL, OKI, OIK, and PyTorch IOK with groups=2)
    const N1 = 2
    const L1 = 5
    const cIn1 = 4
    const cOut1 = 6
    const K1 = 3
    const groups1 = 2
    const wCin1 = cIn1 / groups1
    const cOutPerG1 = cOut1 / groups1
    const stride1 = 2
    const pad1 = 1
    const dil1 = 2
    const outPad1 = 1
    const outL1 = (L1 - 1) * stride1 - 2 * pad1 + dil1 * (K1 - 1) + outPad1 + 1

    const in1 = Float32Array.from({ length: N1 * L1 * cIn1 }, (_, i) => ((i % 9) - 4) * 0.25)
    const wt1Oki = Float32Array.from({ length: cOut1 * K1 * wCin1 }, (_, i) => ((i % 7) - 3) * 0.2)
    const bias1 = Float32Array.from({ length: cOut1 }, (_, i) => (i - 2) * 0.1)

    const exp1 = new Float32Array(N1 * outL1 * cOut1)
    for (let n = 0; n < N1; n++) {
      for (let l = 0; l < outL1; l++) {
        for (let co = 0; co < cOut1; co++) {
          exp1[(n * outL1 + l) * cOut1 + co] = bias1[co]
        }
      }
      for (let g = 0; g < groups1; g++) {
        for (let li = 0; li < L1; li++) {
          for (let ci = 0; ci < wCin1; ci++) {
            const xVal = in1[(n * L1 + li) * cIn1 + (g * wCin1 + ci)]
            for (let co = 0; co < cOutPerG1; co++) {
              const absCo = g * cOutPerG1 + co
              for (let k = 0; k < K1; k++) {
                const lo = li * stride1 - pad1 + k * dil1
                if (lo >= 0 && lo < outL1) {
                  const wVal = wt1Oki[(absCo * K1 + k) * wCin1 + ci]
                  exp1[(n * outL1 + lo) * cOut1 + absCo] += xVal * wVal
                }
              }
            }
          }
        }
      }
    }

    using x1Nlc = array(in1, [N1, L1, cIn1])
    using w1OkiT = array(wt1Oki, [cOut1, K1, wCin1])
    using b1T = array(bias1, [cOut1])
    using y1Nlc = convTranspose1d(x1Nlc, w1OkiT, {
      stride: stride1,
      padding: pad1,
      dilation: dil1,
      outputPadding: outPad1,
      groups: groups1,
      bias: b1T
    })
    assert.deepEqual(y1Nlc.shape, [N1, outL1, cOut1])
    assertAllClose(y1Nlc.toTypedArray(), exp1, 1e-4)

    // NCL + PyTorch IOK [C_in, C_out / groups, K] grouped weight parity
    using x1Ncl = transpose(x1Nlc, [0, 2, 1])
    using w1IokT = tidy(() => {
      const groupedOki = reshape(w1OkiT, [groups1, cOutPerG1, K1, wCin1])
      return reshape(transpose(groupedOki, [0, 3, 1, 2]), [cIn1, cOutPerG1, K1])
    })
    using y1Ncl = convTranspose1d(x1Ncl, w1IokT, {
      stride: stride1,
      padding: pad1,
      dilation: dil1,
      outputPadding: outPad1,
      groups: groups1,
      bias: b1T,
      layout: 'NCL',
      weightLayout: 'IOK'
    })
    assert.deepEqual(y1Ncl.shape, [N1, cOut1, outL1])
    using y1Back = transpose(y1Ncl, [0, 2, 1])
    assertAllClose(y1Back.toTypedArray(), exp1, 1e-4)

    // 2. convTranspose2d analytical reference check (NHWC, NCHW, OHWI, and PyTorch IOHW with groups=2)
    const N2 = 1
    const H2 = 3
    const W2 = 4
    const cIn2 = 4
    const cOut2 = 4
    const kH = 3
    const kW = 2
    const groups2 = 2
    const wCin2 = cIn2 / groups2
    const cOutPerG2 = cOut2 / groups2
    const [sH, sW] = [2, 2]
    const [pH, pW] = [1, 0]
    const [dH, dW] = [1, 2]
    const [opH, opW] = [0, 1]
    const outH = (H2 - 1) * sH - 2 * pH + dH * (kH - 1) + opH + 1
    const outW = (W2 - 1) * sW - 2 * pW + dW * (kW - 1) + opW + 1

    const in2 = Float32Array.from({ length: N2 * H2 * W2 * cIn2 }, (_, i) => ((i % 11) - 5) * 0.2)
    const wt2Ohwi = Float32Array.from({ length: cOut2 * kH * kW * wCin2 }, (_, i) => ((i % 5) - 2) * 0.25)
    const bias2 = Float32Array.from({ length: cOut2 }, (_, i) => (i - 1.5) * 0.1)

    const exp2 = new Float32Array(N2 * outH * outW * cOut2)
    for (let n = 0; n < N2; n++) {
      for (let h = 0; h < outH; h++) {
        for (let w = 0; w < outW; w++) {
          for (let co = 0; co < cOut2; co++) {
            exp2[((n * outH + h) * outW + w) * cOut2 + co] = bias2[co]
          }
        }
      }
      for (let g = 0; g < groups2; g++) {
        for (let hi = 0; hi < H2; hi++) {
          for (let wi = 0; wi < W2; wi++) {
            for (let ci = 0; ci < wCin2; ci++) {
              const xVal = in2[((n * H2 + hi) * W2 + wi) * cIn2 + (g * wCin2 + ci)]
              for (let co = 0; co < cOutPerG2; co++) {
                const absCo = g * cOutPerG2 + co
                for (let kh = 0; kh < kH; kh++) {
                  const ho = hi * sH - pH + kh * dH
                  if (ho < 0 || ho >= outH) continue
                  for (let kw = 0; kw < kW; kw++) {
                    const wo = wi * sW - pW + kw * dW
                    if (wo < 0 || wo >= outW) continue
                    const wVal = wt2Ohwi[((absCo * kH + kh) * kW + kw) * wCin2 + ci]
                    exp2[((n * outH + ho) * outW + wo) * cOut2 + absCo] += xVal * wVal
                  }
                }
              }
            }
          }
        }
      }
    }

    using x2Nhwc = array(in2, [N2, H2, W2, cIn2])
    using w2OhwiT = array(wt2Ohwi, [cOut2, kH, kW, wCin2])
    using b2T = array(bias2, [cOut2])
    using y2Nhwc = convTranspose2d(x2Nhwc, w2OhwiT, {
      stride: [sH, sW],
      padding: [pH, pW],
      dilation: [dH, dW],
      outputPadding: [opH, opW],
      groups: groups2,
      bias: b2T
    })
    assert.deepEqual(y2Nhwc.shape, [N2, outH, outW, cOut2])
    assertAllClose(y2Nhwc.toTypedArray(), exp2, 1e-4)

    // NCHW + PyTorch IOHW [C_in, C_out / groups, Kh, Kw] grouped parity
    using x2Nchw = transpose(x2Nhwc, [0, 3, 1, 2])
    using w2IohwT = tidy(() => {
      const groupedOhwi = reshape(w2OhwiT, [groups2, cOutPerG2, kH, kW, wCin2])
      return reshape(transpose(groupedOhwi, [0, 4, 1, 2, 3]), [cIn2, cOutPerG2, kH, kW])
    })
    using y2Nchw = convTranspose2d(x2Nchw, w2IohwT, {
      stride: [sH, sW],
      padding: [pH, pW],
      dilation: [dH, dW],
      outputPadding: [opH, opW],
      groups: groups2,
      bias: b2T,
      layout: 'NCHW',
      weightLayout: 'IOHW'
    })
    assert.deepEqual(y2Nchw.shape, [N2, cOut2, outH, outW])
    using y2Back = transpose(y2Nchw, [0, 2, 3, 1])
    assertAllClose(y2Back.toTypedArray(), exp2, 1e-4)

    // 3. upsampleNearest2d exact pixel replication (NHWC + NCHW + scaleFactor=1 distinct handle)
    using patchNhwc = array([[[[1, 10], [2, 20]], [[3, 30], [4, 40]]]], { dtype: 'float32' }) // [1, 2, 2, 2]
    using up2x = upsampleNearest2d(patchNhwc, { scaleFactor: [2, 3], layout: 'NHWC' })
    assert.deepEqual(up2x.shape, [1, 4, 6, 2])
    using patchNchw = transpose(patchNhwc, [0, 3, 1, 2])
    using upNchw = upsampleNearest2d(patchNchw, { scaleFactor: [2, 3], layout: 'NCHW' })
    assert.deepEqual(upNchw.shape, [1, 2, 4, 6])
    using upNchwBack = transpose(upNchw, [0, 2, 3, 1])
    assertAllClose(up2x.toTypedArray(), upNchwBack.toTypedArray(), 0)
    // Top-left 2x3 block must replicate [1, 10]
    assert.deepEqual(Array.from(up2x.toTypedArray().slice(0, 6)), [1, 10, 1, 10, 1, 10])

    using up1x = upsampleNearest2d(patchNhwc, { scaleFactor: 1 })
    assertAllClose(up1x.toTypedArray(), patchNhwc.toTypedArray(), 0)
    up1x.dispose()
    assert.equal(patchNhwc.available, true, 'disposing scaleFactor=1 output must not dispose input')
  })

  it('executes a mini residual GroupNorm -> SiLU -> Conv2d -> Upsample2x VAE decoder block with NHWC/NCHW parity and 0 B memory leak', () => {
    const N = 1
    const H = 8
    const W = 8
    const C = 16
    const numGroups = 4

    using xNhwc = array(
      Float32Array.from({ length: N * H * W * C }, (_, i) => Math.sin(i * 0.13) * 0.8),
      [N, H, W, C]
    )
    using gnW = array(Float32Array.from({ length: C }, (_, i) => 0.8 + (i % 5) * 0.1), [C])
    using gnB = array(Float32Array.from({ length: C }, (_, i) => (i - 8) * 0.02), [C])
    using convW = array(
      Float32Array.from({ length: C * 3 * 3 * C }, (_, i) => Math.cos(i * 0.07) * 0.05),
      [C, 3, 3, C]
    )
    using convB = array(Float32Array.from({ length: C }, (_, i) => i * 0.01), [C])
    using deconvW = array(
      Float32Array.from({ length: (C / 2) * 4 * 4 * C }, (_, i) => Math.sin(i * 0.11) * 0.04),
      [C / 2, 4, 4, C]
    )
    using xNchw = transpose(xNhwc, [0, 3, 1, 2])
    using convWOihw = transpose(convW, [0, 3, 1, 2])
    using deconvWOihw = transpose(deconvW, [0, 3, 1, 2])

    evalSync(xNhwc, gnW, gnB, convW, convB, deconvW, xNchw, convWOihw, deconvWOihw)

    const vaeBlockNhwc = z => tidy(() => {
      const h1 = silu(groupNorm(z, gnW, gnB, { numGroups, eps: 1e-5, layout: 'NHWC' }))
      const h2 = conv2d(h1, convW, { padding: 1, bias: convB, layout: 'NHWC' })
      const res = add(z, h2)
      const up = upsampleNearest2d(res, { scaleFactor: 2, layout: 'NHWC' })
      return convTranspose2d(up, deconvW, { stride: 2, padding: 1, layout: 'NHWC' })
    })

    const vaeBlockNchw = z => tidy(() => {
      const h1 = silu(groupNorm(z, gnW, gnB, { numGroups, eps: 1e-5, layout: 'NCHW' }))
      const h2 = conv2d(h1, convWOihw, { padding: 1, bias: convB, layout: 'NCHW', weightLayout: 'OIHW' })
      const res = add(z, h2)
      const up = upsampleNearest2d(res, { scaleFactor: 2, layout: 'NCHW' })
      return convTranspose2d(up, deconvWOihw, { stride: 2, padding: 1, layout: 'NCHW', weightLayout: 'OIHW' })
    })

    {
      using outNhwc = vaeBlockNhwc(xNhwc)
      using outNchw = vaeBlockNchw(xNchw)
      assert.deepEqual(outNhwc.shape, [1, 32, 32, 8])
      assert.deepEqual(outNchw.shape, [1, 8, 32, 32])
      using outNchwAsNhwc = transpose(outNchw, [0, 2, 3, 1])
      assertAllClose(outNhwc.toTypedArray(), outNchwAsNhwc.toTypedArray(), 1e-4)
    }

    // Warmup and verify 0 B active Unified Memory leak across 100 VAE decoder steps
    tidy(() => {
      const warm = vaeBlockNhwc(xNhwc)
      evalSync(warm)
    })
    clearCache()
    const baselineActive = memorySnapshot().active

    for (let step = 0; step < 100; step++) {
      tidy(() => {
        const out = vaeBlockNhwc(xNhwc)
        evalSync(out)
      })
    }

    clearCache()
    const afterActive = memorySnapshot().active
    assert.equal(
      afterActive - baselineActive,
      0,
      `Expected 0 B active Unified Memory leak over 100 VAE decoder steps, got ${afterActive - baselineActive} B`
    )
  })

  it('reconstructs 2D images via ifft2(fft2(img)) within 1e-4, filters 2D spatial frequencies, and disposes { real, imag } cleanly', () => {
    const H = 16
    const W = 16
    const cleanLowFreq = new Float32Array(H * W)
    const noisyImg = new Float32Array(H * W)

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        // Smooth DC + (1, 1) fundamental mode + high-frequency Nyquist checkerboard (+1/-1)
        const low = 1.5 + 0.75 * Math.cos((2 * Math.PI * y) / H) * Math.cos((2 * Math.PI * x) / W)
        const nyquist = 0.6 * ((x + y) % 2 === 0 ? 1 : -1)
        cleanLowFreq[y * W + x] = low
        noisyImg[y * W + x] = low + nyquist
      }
    }

    using imgT = array(noisyImg, [H, W])

    // 1. Exact round-trip ifft2(fft2(img)) within 1e-4 (backward & ortho norms, using disposal)
    {
      using freq = fft2(imgT)
      assert.deepEqual(freq.real.shape, [H, W])
      assert.deepEqual(freq.imag.shape, [H, W])
      using recon = ifft2(freq)
      assertAllClose(recon.real.toTypedArray(), noisyImg, 1e-4)
      assertAllClose(recon.imag.toTypedArray(), new Float32Array(H * W), 1e-4)
    }

    {
      using freqOrtho = fft2(imgT, { s: [H, W], norm: 'ortho' })
      using reconOrtho = ifft2(freqOrtho.real, freqOrtho.imag, { n: [H, W], norm: 'ortho' })
      assertAllClose(reconOrtho.real.toTypedArray(), noisyImg, 1e-4)
    }

    // 2. 2D frequency-domain low-pass mask eliminates Nyquist checkerboard energy (k_y = H/2, k_x = W/2)
    const maskBuf = new Float32Array(H * W)
    for (let ky = 0; ky < H; ky++) {
      const fy = Math.min(ky, H - ky)
      for (let kx = 0; kx < W; kx++) {
        const fx = Math.min(kx, W - kx)
        maskBuf[ky * W + kx] = (fy <= 2 && fx <= 2) ? 1.0 : 0.0
      }
    }
    using lowPassMask = array(maskBuf, [H, W])

    using filteredReal = tidy(() => {
      const freq = fft2(imgT)
      const maskedPair = {
        real: mul(freq.real, lowPassMask),
        imag: mul(freq.imag, lowPassMask)
      }
      return ifft2(maskedPair).real
    })
    assertAllClose(filteredReal.toTypedArray(), cleanLowFreq, 1e-4)

    // 3. tidy(() => fft2(imgT)) keeps both real and imag alive, and 100 tidy() loops leak 0 B
    const escaped = tidy(() => fft2(imgT))
    assert.equal(escaped.real.available, true)
    assert.equal(escaped.imag.available, true)
    evalSync(escaped.real, escaped.imag)
    escaped.dispose()
    assert.equal(escaped.real.available, false)
    assert.equal(escaped.imag.available, false)

    clearCache()
    const baseActive = memorySnapshot().active
    for (let step = 0; step < 100; step++) {
      tidy(() => {
        const f = fft2(imgT)
        const r = ifft2({ real: mul(f.real, lowPassMask), imag: mul(f.imag, lowPassMask) })
        evalSync(r.real)
      })
    }
    clearCache()
    assert.equal(memorySnapshot().active - baseActive, 0)
  })
})
