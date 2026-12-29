import {
  tidy,
  disposeAll,
  ones,
  zeros,
  evalSync,
  silu,
  groupNorm,
  stftMagnitude,
  fft2,
  ifft2,
  conv2d,
  convTranspose2d,
  randomKey,
  randomSplit,
  randomNormal
} from '../index.js'
import {
  isMainModule,
  measureSync,
  withZeroLeakScope,
  printSectionHeader,
  printRow,
  runStandalone
} from './_harness.js'

export const meta = {
  id: '04-dsp-vision-conv',
  tags: ['04', 'dsp', 'audio', 'stft', 'fft2', 'vision', 'conv', 'vae'],
  title: '04. Audio DSP (30s STFT), 2D FFT [1024x1024] & VAE Spatial Decoder'
}

export async function run () {
  const rows = []
  printSectionHeader(meta.title, '30s 16 kHz Whisper STFT, 1024x1024 fft2+ifft2, FP16 VAE block')

  const { leakedBytes } = await withZeroLeakScope(meta.id, async () => {
    using rootKey = randomKey(20260804)
    const keys = randomSplit(rootKey, 6)

    try {
      // 1. 30.0s 16 kHz audio STFT magnitude (480,000 samples, nFft=400, hopLength=160, center=true)
      const audioSec = 30
      const sampleRate = 16_000
      const numSamples = audioSec * sampleRate
      using pcm = randomNormal([numSamples], { scale: 0.25, dtype: 'float32', key: keys[0] })
      evalSync(pcm)

      const stftStats = measureSync({
        warmups: 5,
        runs: 20,
        fn () {
          tidy(() => {
            const spec = stftMagnitude(pcm, { nFft: 400, hopLength: 160, center: true })
            evalSync(spec)
          })
        }
      })
      const realtimeFactor = (audioSec * 1000) / stftStats.p50Ms
      rows.push(
        printRow({
          caseName: '30s 16 kHz Whisper stftMagnitude',
          p50Ms: stftStats.p50Ms,
          p95Ms: stftStats.p95Ms,
          metric: `${realtimeFactor.toFixed(0)}x real-time`,
          peakBytes: stftStats.peakBytes,
          warmups: stftStats.warmups,
          runs: stftStats.runs
        })
      )

      // 2. 2D Complex FFT + Inverse FFT round-trip on [1024, 1024] float32 image
      const imgSide = 1024
      using img2d = randomNormal([imgSide, imgSide], { scale: 1.0, dtype: 'float32', key: keys[1] })
      evalSync(img2d)

      const fft2Stats = measureSync({
        warmups: 4,
        runs: 16,
        fn () {
          tidy(() => {
            const freq = fft2(img2d, { norm: 'ortho' })
            const rec = ifft2(freq, { norm: 'ortho' })
            evalSync(rec.real, rec.imag)
          })
        }
      })
      const mpixPerSec = ((imgSide * imgSide) / 1e6) / (fft2Stats.p50Ms / 1000)
      rows.push(
        printRow({
          caseName: '2D fft2 + ifft2 ([1024, 1024] float32)',
          p50Ms: fft2Stats.p50Ms,
          p95Ms: fft2Stats.p95Ms,
          metric: `${mpixPerSec.toFixed(1)} MPix/s`,
          peakBytes: fft2Stats.peakBytes,
          warmups: fft2Stats.warmups,
          runs: fft2Stats.runs
        })
      )

      // 3. VAE Spatial Decoder Block: [1, 64, 64, 128] -> GroupNorm(32) -> SiLU -> Conv2d(3x3) -> ConvTranspose2d(2x) -> [1, 128, 128, 64]
      const cIn = 128
      const cOut = 64
      using vaeIn = randomNormal([1, 64, 64, cIn], { scale: 0.5, dtype: 'float16', key: keys[2] })
      using gnW = ones([cIn], { dtype: 'float16' })
      using gnB = zeros([cIn], { dtype: 'float16' })
      using convW = randomNormal([cIn, 3, 3, cIn], { scale: 0.05, dtype: 'float16', key: keys[3] })
      using convB = zeros([cIn], { dtype: 'float16' })
      using upConvW = randomNormal([cOut, 4, 4, cIn], { scale: 0.05, dtype: 'float16', key: keys[4] })
      using upConvB = zeros([cOut], { dtype: 'float16' })
      evalSync(vaeIn, gnW, gnB, convW, convB, upConvW, upConvB)

      const vaeStats = measureSync({
        warmups: 4,
        runs: 16,
        fn () {
          tidy(() => {
            const h0 = silu(groupNorm(vaeIn, gnW, gnB, { numGroups: 32, layout: 'NHWC' }))
            const h1 = silu(conv2d(h0, convW, { padding: 1, bias: convB }))
            const up = convTranspose2d(h1, upConvW, { stride: 2, padding: 1, bias: upConvB })
            evalSync(up)
          })
        }
      })
      const framesPerSec = 1000 / vaeStats.p50Ms
      rows.push(
        printRow({
          caseName: 'VAE Block GN+Conv2d+ConvT2d (64->128 f16)',
          p50Ms: vaeStats.p50Ms,
          p95Ms: vaeStats.p95Ms,
          metric: `${framesPerSec.toFixed(1)} frames/s`,
          peakBytes: vaeStats.peakBytes,
          warmups: vaeStats.warmups,
          runs: vaeStats.runs
        })
      )
    } finally {
      disposeAll(keys)
    }
  })

  console.log(`  Verified active Unified Memory delta: ${leakedBytes} B\n`)
  return rows
}

if (isMainModule(import.meta.url)) {
  await runStandalone(meta.id, run)
}
