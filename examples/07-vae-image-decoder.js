import assert from 'node:assert/strict'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { performance } from 'node:perf_hooks'
import {
  isMetalAvailable,
  deviceInfo,
  memorySnapshot,
  clearCache,
  formatBytes,
  tidy,
  disposeAll,
  array,
  ones,
  zeros,
  evalSync,
  add,
  mul,
  clip,
  round,
  transpose,
  squeeze,
  sigmoid,
  silu,
  groupNorm,
  conv2d,
  convTranspose2d,
  upsampleNearest2d,
  fft2,
  ifft2,
  randomKey,
  randomSplit,
  randomNormal
} from '../index.js'

const LATENT_H = 16
const LATENT_W = 16
const LATENT_C = 64
const OUT_H = 128
const OUT_W = 128

function buildStructuredLatent (noiseTensor) {
  const buf = new Float32Array(LATENT_H * LATENT_W * LATENT_C)
  const noise = noiseTensor.toTypedArray()
  for (let y = 0; y < LATENT_H; y++) {
    const ny = (y / (LATENT_H - 1)) * 2 - 1
    for (let x = 0; x < LATENT_W; x++) {
      const nx = (x / (LATENT_W - 1)) * 2 - 1
      const r = Math.hypot(nx, ny)
      for (let c = 0; c < LATENT_C; c++) {
        const idx = ((y * LATENT_W) + x) * LATENT_C + c
        const freq = 1 + (c % 6)
        const wave = Math.cos(Math.PI * freq * r) * Math.sin(Math.PI * (nx * ((c % 3) + 1) + ny))
        buf[idx] = 0.85 * wave + 0.25 * noise[idx]
      }
    }
  }
  return array(buf, [1, LATENT_H, LATENT_W, LATENT_C], { dtype: 'float32' })
}

function build2dFrequencyFilter (height, width) {
  // High-boost spectral ring response H(fy, fx) = 1 + 0.35 * exp(-((r - r0)^2) / (2 * sigma^2))
  const mask = new Float32Array(height * width)
  const r0 = 0.14
  const twoSigmaSq = 2 * (0.08 ** 2)
  for (let y = 0; y < height; y++) {
    const fy = (y <= height / 2 ? y : y - height) / height
    for (let x = 0; x < width; x++) {
      const fx = (x <= width / 2 ? x : x - width) / width
      const r = Math.hypot(fx, fy)
      mask[y * width + x] = 1.0 + 0.35 * Math.exp(-((r - r0) ** 2) / twoSigmaSq)
    }
  }
  return array(mask, [1, height, width], { dtype: 'float32' })
}

function encodePpmP6 (rgbUint8, width, height) {
  const header = Buffer.from(`P6\n${width} ${height}\n255\n`, 'ascii')
  return Buffer.concat([header, Buffer.from(rgbUint8.buffer, rgbUint8.byteOffset, rgbUint8.byteLength)])
}

function encodeBmp24 (rgbUint8, width, height) {
  const rowStride = Math.ceil((width * 3) / 4) * 4
  const pixelBytes = rowStride * height
  const fileBytes = 54 + pixelBytes
  const buf = Buffer.alloc(fileBytes)

  // 14-byte BITMAPFILEHEADER
  buf.write('BM', 0, 'ascii')
  buf.writeUInt32LE(fileBytes, 2)
  buf.writeUInt32LE(54, 10)

  // 40-byte BITMAPINFOHEADER (bottom-up 24-bit uncompressed BGR)
  buf.writeUInt32LE(40, 14)
  buf.writeInt32LE(width, 18)
  buf.writeInt32LE(height, 22)
  buf.writeUInt16LE(1, 26)
  buf.writeUInt16LE(24, 28)
  buf.writeUInt32LE(0, 30)
  buf.writeUInt32LE(pixelBytes, 34)
  buf.writeInt32LE(2835, 38)
  buf.writeInt32LE(2835, 42)

  for (let y = 0; y < height; y++) {
    const srcRow = (height - 1 - y) * width * 3
    const dstRow = 54 + y * rowStride
    for (let x = 0; x < width; x++) {
      const s = srcRow + x * 3
      const d = dstRow + x * 3
      buf[d] = rgbUint8[s + 2]
      buf[d + 1] = rgbUint8[s + 1]
      buf[d + 2] = rgbUint8[s]
    }
  }
  return buf
}

async function runVaeImageDecoderExample () {
  if (!isMetalAvailable()) {
    console.log('Skipping example: no Apple Silicon Metal GPU device accessible.')
    return
  }

  const info = deviceInfo()
  console.log('mlx-array Example 07: Latent Image VAE Upsampler & 2D FFT Spectral Filter (PPM/BMP)')
  console.log(`Device: ${info.deviceName} (${info.architecture}), Unified RAM: ${formatBytes(info.memorySize)}`)

  const customOutDir = process.argv[2] && !process.argv[2].startsWith('-') ? path.resolve(process.argv[2]) : null
  const workDir = customOutDir || await mkdtemp(path.join(os.tmpdir(), 'mlx-vae-img-'))
  const ppmPath = path.join(workDir, 'vae_decoded_128x128.ppm')
  const bmpPath = path.join(workDir, 'vae_decoded_128x128.bmp')

  try {
    clearCache()
    const baselineActive = memorySnapshot().active

    let rgbPixels
    let decodeMs = 0

    {
      using rootKey = randomKey(202607)
      const keys = randomSplit(rootKey, 8)

      try {
        using noise = randomNormal([1, LATENT_H, LATENT_W, LATENT_C], { scale: 1.0, key: keys[0] })
        using zLatent = buildStructuredLatent(noise)
        using freqMask = build2dFrequencyFilter(OUT_H, OUT_W)

        // Stage 1 (16x16x64 -> 32x32x64): Residual GroupNorm + SiLU + Conv2d -> UpsampleNearest2d(2x) + Conv2d
        using gn1W = ones([64])
        using gn1B = zeros([64])
        using res1Conv1W = randomNormal([64, 3, 3, 64], { scale: 0.08, key: keys[1] })
        using gn2W = ones([64])
        using gn2B = zeros([64])
        using res1Conv2W = randomNormal([64, 3, 3, 64], { scale: 0.08, key: keys[2] })
        using up1ConvW = randomNormal([64, 3, 3, 64], { scale: 0.1, key: keys[3] })

        // Stage 2 (32x32x64 -> 64x64x32): GroupNorm + SiLU + Conv2d -> ConvTranspose2d(stride=2)
        using gn3W = ones([64])
        using gn3B = zeros([64])
        using res2ConvW = randomNormal([64, 3, 3, 64], { scale: 0.08, key: keys[4] })
        using deconv2W = randomNormal([32, 4, 4, 64], { scale: 0.12, key: keys[5] })
        using deconv2B = zeros([32])

        // Stage 3 (64x64x32 -> 128x128x3): GroupNorm + SiLU + ConvTranspose2d(stride=2) -> RGB Conv2d
        using gn4W = ones([32])
        using gn4B = zeros([32])
        using deconv3W = randomNormal([16, 4, 4, 32], { scale: 0.14, key: keys[6] })
        using rgbConvW = randomNormal([3, 3, 3, 16], { scale: 0.45, key: keys[7] })
        using rgbConvB = array([0.05, -0.02, 0.04], [3])

        evalSync(
          zLatent, freqMask,
          gn1W, gn1B, res1Conv1W, gn2W, gn2B, res1Conv2W, up1ConvW,
          gn3W, gn3B, res2ConvW, deconv2W, deconv2B,
          gn4W, gn4B, deconv3W, rgbConvW, rgbConvB
        )

        const runVaeAndFft = () =>
          tidy(() => {
            // Stage 1: [1, 16, 16, 64] -> [1, 32, 32, 64]
            const r1 = conv2d(silu(groupNorm(zLatent, gn1W, gn1B, { numGroups: 16, layout: 'NHWC' })), res1Conv1W, { padding: 1 })
            const r2 = conv2d(silu(groupNorm(r1, gn2W, gn2B, { numGroups: 16, layout: 'NHWC' })), res1Conv2W, { padding: 1 })
            const s1 = conv2d(upsampleNearest2d(add(zLatent, r2), { scaleFactor: 2, layout: 'NHWC' }), up1ConvW, { padding: 1 })

            // Stage 2: [1, 32, 32, 64] -> [1, 64, 64, 32]
            const r3 = conv2d(silu(groupNorm(s1, gn3W, gn3B, { numGroups: 16, layout: 'NHWC' })), res2ConvW, { padding: 1 })
            const s2 = convTranspose2d(silu(add(s1, r3)), deconv2W, { stride: 2, padding: 1, bias: deconv2B })

            // Stage 3: [1, 64, 64, 32] -> [1, 128, 128, 3] in [0, 1]
            const s3 = silu(convTranspose2d(silu(groupNorm(s2, gn4W, gn4B, { numGroups: 8, layout: 'NHWC' })), deconv3W, { stride: 2, padding: 1 }))
            const rgbFloat = sigmoid(conv2d(s3, rgbConvW, { padding: 1, bias: rgbConvB }))

            // 2D FFT frequency-domain enhancement across [3, 128, 128] spatial planes
            const chw = transpose(squeeze(rgbFloat, 0), [2, 0, 1])
            const spectrum = fft2(chw, { axes: [-2, -1], norm: 'ortho' })
            const filtered = ifft2(
              { real: mul(spectrum.real, freqMask), imag: mul(spectrum.imag, freqMask) },
              { axes: [-2, -1], norm: 'ortho' }
            )
            const enhancedHwc = clip(transpose(filtered.real, [1, 2, 0]), 0.0, 1.0)
            return round(mul(enhancedHwc, 255.0)).astype('uint8')
          })

        // Warmup PSO cache, then time full decode + 2D FFT filter pass
        {
          using warm = runVaeAndFft()
          evalSync(warm)
        }
        const t0 = performance.now()
        using outUint8 = runVaeAndFft()
        evalSync(outUint8)
        decodeMs = performance.now() - t0

        assert.deepEqual(outUint8.shape, [OUT_H, OUT_W, 3])
        assert.equal(outUint8.dtype, 'uint8')
        rgbPixels = new Uint8Array(outUint8.toTypedArray())
      } finally {
        disposeAll(keys)
      }
    }

    // Compute pixel statistics and write zero-dependency binary PPM (P6) and 24-bit BMP files
    let minVal = 255
    let maxVal = 0
    let sumVal = 0
    let sumSq = 0
    for (let i = 0; i < rgbPixels.length; i++) {
      const v = rgbPixels[i]
      if (v < minVal) minVal = v
      if (v > maxVal) maxVal = v
      sumVal += v
      sumSq += v * v
    }
    const meanVal = sumVal / rgbPixels.length
    const stdVal = Math.sqrt(Math.max(0, sumSq / rgbPixels.length - meanVal * meanVal))

    const ppmBuf = encodePpmP6(rgbPixels, OUT_W, OUT_H)
    const bmpBuf = encodeBmp24(rgbPixels, OUT_W, OUT_H)
    await writeFile(ppmPath, ppmBuf)
    await writeFile(bmpPath, bmpBuf)

    const [ppmDisk, bmpDisk] = await Promise.all([readFile(ppmPath), readFile(bmpPath)])
    assert.equal(ppmDisk.subarray(0, 3).toString('ascii'), 'P6\n')
    assert.equal(ppmDisk.byteLength, Buffer.byteLength(`P6\n${OUT_W} ${OUT_H}\n255\n`) + OUT_W * OUT_H * 3)
    assert.equal(bmpDisk.subarray(0, 2).toString('ascii'), 'BM')
    assert.equal(bmpDisk.readUInt32LE(2), 54 + OUT_W * OUT_H * 3)
    assert.equal(bmpDisk.readInt32LE(18), OUT_W)
    assert.equal(bmpDisk.readInt32LE(22), OUT_H)
    assert.equal(bmpDisk.readUInt16LE(28), 24)
    assert.ok(maxVal > minVal && stdVal > 2.0, `Expected non-degenerate RGB output, got min=${minVal}, max=${maxVal}, std=${stdVal}`)

    console.log(
      `\nDecoded [1, ${LATENT_H}, ${LATENT_W}, ${LATENT_C}] -> [${OUT_H}, ${OUT_W}, 3] RGB + 2D FFT ring filter in ${decodeMs.toFixed(2)} ms`
    )
    console.log(
      `Pixel stats (uint8): min=${minVal}, max=${maxVal}, mean=${meanVal.toFixed(1)}, std=${stdVal.toFixed(1)}`
    )
    console.log(
      `Verified binary image headers: PPM (${formatBytes(ppmDisk.byteLength)}) & 24-bit BMP (${formatBytes(bmpDisk.byteLength)})`
    )

    clearCache()
    const leakedBytes = memorySnapshot().active - baselineActive
    console.log(`Active Unified Memory delta after disposal: ${leakedBytes} B`)
    assert.equal(leakedBytes, 0, `Expected 0 B active Unified Memory delta, got ${leakedBytes} B`)
  } finally {
    if (!customOutDir) {
      await rm(workDir, { recursive: true, force: true })
    }
  }
}

await runVaeImageDecoderExample()
