import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { performance } from 'node:perf_hooks'
import {
  array,
  clearCache,
  deviceInfo,
  evalSync,
  formatBytes,
  isMetalAvailable,
  log,
  matmul,
  maximum,
  memorySnapshot,
  stftMagnitude,
  tidy
} from '../index.js'

const SAMPLE_RATE = 16000
const CHUNK_SECONDS = 30
const N_FFT = 400
const HOP_LENGTH = 160
const N_MELS = 80
const N_FREQS = N_FFT / 2 + 1
const F_MIN = 0
const F_MAX = SAMPLE_RATE / 2
const TARGET_TONES_HZ = [440, 1000, 2500]
const LOG_FLOOR = 1e-10

function writeAscii (view, offset, text) {
  for (let i = 0; i < text.length; i++) {
    view.setUint8(offset + i, text.charCodeAt(i))
  }
}

function readAscii (view, offset, length) {
  let out = ''
  for (let i = 0; i < length; i++) {
    out += String.fromCharCode(view.getUint8(offset + i))
  }
  return out
}

function synthesizeWavPcm16 (sampleRate, durationSeconds, tonesHz) {
  const numSamples = Math.round(sampleRate * durationSeconds)
  const dataBytes = numSamples * 2
  const buffer = new ArrayBuffer(44 + dataBytes)
  const view = new DataView(buffer)

  writeAscii(view, 0, 'RIFF')
  view.setUint32(4, 36 + dataBytes, true)
  writeAscii(view, 8, 'WAVE')
  writeAscii(view, 12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, 1, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  writeAscii(view, 36, 'data')
  view.setUint32(40, dataBytes, true)

  const gain = 0.75 / tonesHz.length
  const twoPiOverSr = (2 * Math.PI) / sampleRate
  for (let i = 0; i < numSamples; i++) {
    let sample = 0
    for (let t = 0; t < tonesHz.length; t++) {
      sample += Math.sin(twoPiOverSr * tonesHz[t] * i)
    }
    const clamped = Math.max(-1, Math.min(1, sample * gain))
    view.setInt16(44 + i * 2, Math.round(clamped * 32767), true)
  }

  return buffer
}

function parseWavPcm16 (arrayBuffer) {
  if (arrayBuffer.byteLength < 44) {
    throw new Error(`Invalid WAV buffer: expected >= 44 bytes, got ${arrayBuffer.byteLength}`)
  }

  const view = new DataView(arrayBuffer)
  if (readAscii(view, 0, 4) !== 'RIFF' || readAscii(view, 8, 4) !== 'WAVE') {
    throw new Error('Invalid WAV header: missing RIFF/WAVE signature')
  }

  let audioFormat = null
  let numChannels = null
  let sampleRate = null
  let bitsPerSample = null
  let dataOffset = -1
  let dataSize = 0

  let offset = 12
  while (offset + 8 <= view.byteLength) {
    const chunkId = readAscii(view, offset, 4)
    const chunkSize = view.getUint32(offset + 4, true)
    const chunkStart = offset + 8
    const chunkEnd = chunkStart + chunkSize

    if (chunkStart > view.byteLength) {
      break
    }

    if (chunkId === 'fmt ') {
      if (chunkSize < 16 || chunkStart + 16 > view.byteLength) {
        throw new Error('Invalid WAV fmt chunk: truncated metadata')
      }
      audioFormat = view.getUint16(chunkStart, true)
      numChannels = view.getUint16(chunkStart + 2, true)
      sampleRate = view.getUint32(chunkStart + 4, true)
      bitsPerSample = view.getUint16(chunkStart + 14, true)
    } else if (chunkId === 'data') {
      dataOffset = chunkStart
      dataSize = Math.min(chunkSize, view.byteLength - chunkStart)
    }

    // RIFF chunks are padded to an even byte boundary
    offset = chunkEnd + (chunkSize & 1)
  }

  if (audioFormat === null || dataOffset === -1) {
    throw new Error('Invalid WAV file: missing fmt or data chunk')
  }
  if (audioFormat !== 1 || bitsPerSample !== 16) {
    throw new Error(
      `Unsupported WAV format: expected PCM16 (format=1, bits=16), got format=${audioFormat}, bits=${bitsPerSample}`
    )
  }
  if (numChannels < 1) {
    throw new Error(`Invalid WAV channel count: ${numChannels}`)
  }
  if (sampleRate !== SAMPLE_RATE) {
    throw new Error(`Expected ${SAMPLE_RATE} Hz audio for Whisper DSP, got ${sampleRate} Hz`)
  }

  const bytesPerFrame = numChannels * 2
  const numFrames = Math.floor(dataSize / bytesPerFrame)
  const samples = new Float32Array(numFrames)
  const scale = 1 / 32768

  for (let i = 0; i < numFrames; i++) {
    let sum = 0
    const frameOffset = dataOffset + i * bytesPerFrame
    for (let ch = 0; ch < numChannels; ch++) {
      sum += view.getInt16(frameOffset + ch * 2, true)
    }
    samples[i] = (sum / numChannels) * scale
  }

  return {
    samples,
    sampleRate,
    numChannels,
    durationSeconds: numFrames / sampleRate
  }
}

// Slaney Mel scale matches OpenAI Whisper's filterbank spacing
const F_SP = 200 / 3
const MIN_LOG_HZ = 1000
const MIN_LOG_MEL = MIN_LOG_HZ / F_SP
const LOG_STEP = Math.log(6.4) / 27

function hzToMel (hz) {
  return hz < MIN_LOG_HZ
    ? hz / F_SP
    : MIN_LOG_MEL + Math.log(hz / MIN_LOG_HZ) / LOG_STEP
}

function melToHz (mel) {
  return mel < MIN_LOG_MEL
    ? mel * F_SP
    : MIN_LOG_HZ * Math.exp(LOG_STEP * (mel - MIN_LOG_MEL))
}

function buildMelFilterbank (nFft, sampleRate, nMels, fMin, fMax) {
  const nFreqs = Math.floor(nFft / 2) + 1
  const melMin = hzToMel(fMin)
  const melMax = hzToMel(fMax)
  const numEdges = nMels + 2

  const edgeFreqs = new Float64Array(numEdges)
  for (let i = 0; i < numEdges; i++) {
    const mel = melMin + ((melMax - melMin) * i) / (numEdges - 1)
    edgeFreqs[i] = melToHz(mel)
  }

  const fftFreqs = new Float64Array(nFreqs)
  for (let k = 0; k < nFreqs; k++) {
    fftFreqs[k] = (k * sampleRate) / nFft
  }

  // Row-major [nFreqs, nMels] for matmul(powerSpec [frames, nFreqs], filterbank [nFreqs, nMels])
  const weights = new Float32Array(nFreqs * nMels)
  const centersHz = new Float32Array(nMels)

  for (let m = 0; m < nMels; m++) {
    const fLow = edgeFreqs[m]
    const fCenter = edgeFreqs[m + 1]
    const fHigh = edgeFreqs[m + 2]
    const enorm = 2 / (fHigh - fLow)
    centersHz[m] = fCenter

    const lowerDenom = fCenter - fLow
    const upperDenom = fHigh - fCenter
    for (let k = 0; k < nFreqs; k++) {
      const f = fftFreqs[k]
      const lower = (f - fLow) / lowerDenom
      const upper = (fHigh - f) / upperDenom
      const w = Math.max(0, Math.min(lower, upper)) * enorm
      weights[k * nMels + m] = w
    }
  }

  return { weights, centersHz, edgeFreqs }
}

function computeLogMel (pcmTensor, melBankTensor) {
  return tidy(() => {
    const powerSpec = stftMagnitude(pcmTensor, {
      nFft: N_FFT,
      hopLength: HOP_LENGTH,
      center: true,
      power: true
    })
    const melSpec = matmul(powerSpec, melBankTensor)
    const clamped = maximum(melSpec, LOG_FLOOR)
    const logMel = log(clamped)
    evalSync(logMel)
    return logMel
  })
}

function findPeakMelBins (logMelData, numFrames, nMels, centersHz, count = 5) {
  const startFrame = numFrames > 4 ? 2 : 0
  const endFrame = numFrames > 4 ? numFrames - 2 : numFrames
  const usedFrames = Math.max(1, endFrame - startFrame)

  const meanLogMel = new Float64Array(nMels)
  for (let f = startFrame; f < endFrame; f++) {
    const rowOffset = f * nMels
    for (let m = 0; m < nMels; m++) {
      meanLogMel[m] += logMelData[rowOffset + m]
    }
  }
  let maxLogEnergy = -Infinity
  for (let m = 0; m < nMels; m++) {
    meanLogMel[m] /= usedFrames
    if (meanLogMel[m] > maxLogEnergy) maxLogEnergy = meanLogMel[m]
  }

  const floorThreshold = Math.max(Math.log(LOG_FLOOR) + 1, maxLogEnergy - 15)
  const peaks = []
  for (let m = 0; m < nMels; m++) {
    const val = meanLogMel[m]
    const left = m > 0 ? meanLogMel[m - 1] : -Infinity
    const right = m < nMels - 1 ? meanLogMel[m + 1] : -Infinity
    if (val >= left && val >= right && val > floorThreshold) {
      peaks.push({ bin: m, centerHz: centersHz[m], meanLogEnergy: val })
    }
  }

  peaks.sort((a, b) => b.meanLogEnergy - a.meanLogEnergy)
  return peaks.slice(0, count)
}

function main () {
  if (!isMetalAvailable()) {
    console.error('Metal GPU device is not available. Skipping Whisper Mel DSP example.')
    process.exitCode = 1
    return
  }

  const info = deviceInfo()
  const wavArg = process.argv[2]

  let wavBuffer
  let sourceLabel
  if (wavArg) {
    const resolvedPath = path.resolve(wavArg)
    const fileBuf = fs.readFileSync(resolvedPath)
    wavBuffer = fileBuf.buffer.slice(fileBuf.byteOffset, fileBuf.byteOffset + fileBuf.byteLength)
    sourceLabel = resolvedPath
  } else {
    wavBuffer = synthesizeWavPcm16(SAMPLE_RATE, CHUNK_SECONDS, TARGET_TONES_HZ)
    sourceLabel = `synthetic ${CHUNK_SECONDS}s PCM16 (${TARGET_TONES_HZ.join(' / ')} Hz)`
  }

  const parsed = parseWavPcm16(wavBuffer)
  const { weights: melWeights, centersHz, edgeFreqs } = buildMelFilterbank(
    N_FFT,
    SAMPLE_RATE,
    N_MELS,
    F_MIN,
    F_MAX
  )

  using pcmTensor = array(parsed.samples, [parsed.samples.length], { dtype: 'float32' })
  using melBankTensor = array(melWeights, [N_FREQS, N_MELS], { dtype: 'float32' })

  // Warmup Metal kernels before capturing baseline active memory and timing
  using warmup = computeLogMel(pcmTensor, melBankTensor)
  warmup.dispose()
  clearCache()

  const baselineActive = memorySnapshot().active

  const startMs = performance.now()
  using logMel = computeLogMel(pcmTensor, melBankTensor)
  const elapsedMs = performance.now() - startMs

  const shape = logMel.shape
  const [numFrames, numMels] = shape
  const logMelData = logMel.toTypedArray()

  logMel.dispose()
  clearCache()
  const afterActive = memorySnapshot().active
  const activeDelta = afterActive - baselineActive

  assert.equal(
    activeDelta,
    0,
    `Expected 0 B active Unified Memory delta after clearCache(), got ${activeDelta} B`
  )

  const throughputX = parsed.durationSeconds / (elapsedMs / 1000)
  const peaks = findPeakMelBins(logMelData, numFrames, numMels, centersHz, 5)

  console.log('=== Whisper 80-Bin Log-Mel Spectrogram (Metal GPU) ===')
  console.log(`Device:      ${info.name ?? info.architecture ?? 'Apple Silicon Metal'}`)
  console.log(`Input:       ${sourceLabel}`)
  console.log(`Audio:       ${parsed.durationSeconds.toFixed(2)} s @ ${parsed.sampleRate} Hz (${parsed.numChannels} ch, ${formatBytes(wavBuffer.byteLength)} WAV)`)
  console.log(`STFT config: nFft=${N_FFT}, hopLength=${HOP_LENGTH}, center=true, power=true`)
  console.log(`Filterbank:  [${N_FREQS}, ${N_MELS}] (${F_MIN}-${F_MAX} Hz, Slaney Mel scale)`)
  console.log(`Spectrogram: [${numFrames}, ${numMels}] float32`)
  console.log(`Compute:     ${elapsedMs.toFixed(2)} ms (${throughputX.toFixed(0)}x real-time)`)
  console.log('Peak Mel frequency bins:')
  for (const peak of peaks) {
    console.log(
      `  bin ${String(peak.bin).padStart(2, ' ')} | center ${peak.centerHz.toFixed(1).padStart(6, ' ')} Hz | mean log-energy ${peak.meanLogEnergy.toFixed(3)}`
    )
  }

  if (!wavArg) {
    for (const targetHz of TARGET_TONES_HZ) {
      const matched = peaks.find(p => {
        const halfWidth = (edgeFreqs[p.bin + 2] - edgeFreqs[p.bin]) * 0.75
        return Math.abs(p.centerHz - targetHz) <= halfWidth
      })
      assert.ok(
        matched,
        `Expected a detected peak Mel bin matching ${targetHz} Hz; got [${peaks.map(p => `${p.centerHz.toFixed(1)}Hz`).join(', ')}]`
      )
    }
    console.log(`Tone check:  PASS (matched ${TARGET_TONES_HZ.join(', ')} Hz)`)
  }

  console.log(`Memory leak: ${formatBytes(activeDelta)} active delta (baseline=${formatBytes(baselineActive)}, after=${formatBytes(afterActive)})`)
}

main()
