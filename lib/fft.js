import driver from '../driver.js'
import { MLXArray } from './array.js'
import {
  assertIntInRange,
  assertLiveArray,
  callNative,
  callNativeArray,
  ensurePlainOptions,
  INT32_MAX,
  liveRef,
  normalizeAxis,
  resolveBoolOption,
  shapesEqual
} from './_internal.js'
import { arange, array, ones } from './create.js'
import { resolveDType } from './dtype.js'
import { ERR_CODES, MLXError } from './errors.js'
import { cos, mul, sub } from './ops.js'
import { isMLXArray, tidy } from './tidy.js'

const FFT_NORM_TO_CODE = Object.freeze({
  backward: 0,
  ortho: 1,
  forward: 2
})

const STFT_PAD_MODES = new Set(['reflect', 'constant', 'symmetric', 'edge'])

function resolveFftNormCode (norm = 'backward', fnName) {
  if (typeof norm !== 'string' || !Object.hasOwn(FFT_NORM_TO_CODE, norm)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() norm must be "backward", "ortho", or "forward", received "${String(norm)}"`
    )
  }
  return FFT_NORM_TO_CODE[norm]
}

function createComplexPair (real, imag) {
  const dispose = () => {
    let freed = false
    try {
      if (real.available) {
        real.dispose()
        freed = true
      }
    } finally {
      if (imag.available) {
        imag.dispose()
        freed = true
      }
    }
    return freed
  }

  const pair = { real, imag }
  Object.defineProperties(pair, {
    dispose: {
      value: dispose,
      writable: true,
      configurable: true,
      enumerable: false
    },
    [Symbol.dispose]: {
      value () {
        dispose()
      },
      writable: true,
      configurable: true,
      enumerable: false
    }
  })
  return pair
}

function wrapRawComplexPair (raw) {
  const real = new MLXArray(raw.real)
  let imag
  try {
    imag = new MLXArray(raw.imag)
  } catch (err) {
    real.dispose()
    throw err
  }
  return createComplexPair(real, imag)
}

function parseForwardRfftOptions (shape, options, fnName) {
  if (shape.length < 1) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, `${fnName}() requires at least a 1D tensor`)
  }
  const opts = ensurePlainOptions(options, fnName)
  const rawAxis = opts.axis === undefined ? -1 : opts.axis
  const normAxis = normalizeAxis(rawAxis, shape.length, fnName)
  const normCode = resolveFftNormCode(opts.norm, fnName)

  let resolvedN
  if (opts.n === undefined || opts.n === null) {
    resolvedN = shape[normAxis]
    if (resolvedN <= 0) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `${fnName}() requires a non-empty dimension along axis ${normAxis}`
      )
    }
  } else {
    resolvedN = assertIntInRange(opts.n, 1, INT32_MAX, ERR_CODES.INVALID_ARG, fnName, 'n')
  }

  return { resolvedN, normAxis, normCode, opts }
}

export function rfft (a, options = {}) {
  assertLiveArray(a, 'rfft')
  const { resolvedN, normAxis, normCode } = parseForwardRfftOptions(a.shape, options, 'rfft')
  return callNative(() => wrapRawComplexPair(driver.rfft(liveRef(a, 'rfft'), resolvedN, normAxis, normCode)), ERR_CODES.EVAL_FAILED)
}

export function rfftMagnitude (a, options = {}) {
  assertLiveArray(a, 'rfftMagnitude')
  const { resolvedN, normAxis, normCode, opts } = parseForwardRfftOptions(a.shape, options, 'rfftMagnitude')
  const power = resolveBoolOption(opts.power, false, 'rfftMagnitude', 'power')
  return callNativeArray(
    () => driver.rfftMagnitude(liveRef(a, 'rfftMagnitude'), resolvedN, normAxis, normCode, power),
    ERR_CODES.EVAL_FAILED
  )
}

export function irfft (realOrPair, imagOrOptions, options = {}) {
  let realTensor
  let imagTensor
  let rawOptions

  if (
    !isMLXArray(realOrPair) &&
    realOrPair !== null &&
    typeof realOrPair === 'object' &&
    !Array.isArray(realOrPair) &&
    ('real' in realOrPair || 'imag' in realOrPair)
  ) {
    realTensor = realOrPair.real
    imagTensor = realOrPair.imag
    rawOptions = imagOrOptions
  } else {
    realTensor = realOrPair
    imagTensor = imagOrOptions
    rawOptions = options
  }

  assertLiveArray(realTensor, 'irfft')
  assertLiveArray(imagTensor, 'irfft')

  const rShape = realTensor.shape
  const iShape = imagTensor.shape
  if (rShape.length < 1) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, 'irfft() requires at least a 1D tensor')
  }
  if (!shapesEqual(rShape, iShape)) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `irfft() requires matching real and imag shapes, got [${rShape.join(', ')}] vs [${iShape.join(', ')}]`
    )
  }

  const opts = ensurePlainOptions(rawOptions, 'irfft')
  const rawAxis = opts.axis === undefined ? -1 : opts.axis
  const normAxis = normalizeAxis(rawAxis, rShape.length, 'irfft')
  const normCode = resolveFftNormCode(opts.norm, 'irfft')

  let resolvedN
  if (opts.n === undefined || opts.n === null) {
    if (rShape[normAxis] < 2) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `irfft() requires axis ${normAxis} length >= 2 when n is omitted (got ${rShape[normAxis]})`
      )
    }
    resolvedN = 2 * (rShape[normAxis] - 1)
  } else {
    resolvedN = assertIntInRange(opts.n, 1, INT32_MAX, ERR_CODES.INVALID_ARG, 'irfft', 'n')
  }

  return callNativeArray(
    () => driver.irfft(liveRef(realTensor, 'irfft'), liveRef(imagTensor, 'irfft'), resolvedN, normAxis, normCode),
    ERR_CODES.EVAL_FAILED
  )
}

function parseComplexFft2Call (realOrPair, imagOrOptions, options, fnName) {
  let realTensor
  let imagTensor = null
  let rawOptions

  if (
    !isMLXArray(realOrPair) &&
    realOrPair !== null &&
    typeof realOrPair === 'object' &&
    !Array.isArray(realOrPair) &&
    ('real' in realOrPair || 'imag' in realOrPair)
  ) {
    realTensor = realOrPair.real
    imagTensor = realOrPair.imag === undefined ? null : realOrPair.imag
    rawOptions = imagOrOptions
  } else if (isMLXArray(imagOrOptions)) {
    realTensor = realOrPair
    imagTensor = imagOrOptions
    rawOptions = options
  } else if (options !== undefined) {
    realTensor = realOrPair
    imagTensor = imagOrOptions === undefined ? null : imagOrOptions
    rawOptions = options
  } else {
    realTensor = realOrPair
    imagTensor = null
    rawOptions = imagOrOptions
  }

  assertLiveArray(realTensor, fnName)
  const rShape = realTensor.shape
  if (rShape.length < 2) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, `${fnName}() requires at least a 2D tensor`)
  }

  if (imagTensor !== null) {
    assertLiveArray(imagTensor, fnName)
    const iShape = imagTensor.shape
    if (!shapesEqual(rShape, iShape)) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `${fnName}() requires matching real and imag shapes, got [${rShape.join(', ')}] vs [${iShape.join(', ')}]`
      )
    }
  }

  const opts = ensurePlainOptions(rawOptions, fnName)
  const rawAxes = opts.axes === undefined ? [-2, -1] : opts.axes
  if ((!Array.isArray(rawAxes) && !(rawAxes instanceof Int32Array)) || rawAxes.length !== 2) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() axes must be a 2-element integer array`)
  }

  const ax0 = normalizeAxis(rawAxes[0], rShape.length, fnName)
  const ax1 = normalizeAxis(rawAxes[1], rShape.length, fnName)
  if (ax0 === ax1) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() axes must contain 2 distinct axes, received [${rawAxes[0]}, ${rawAxes[1]}]`
    )
  }
  const axesInt32 = new Int32Array([ax0, ax1])

  const rawSizes = opts.s ?? opts.n
  let nInt32
  if (rawSizes === undefined || rawSizes === null) {
    const n0 = rShape[ax0]
    const n1 = rShape[ax1]
    if (n0 <= 0 || n1 <= 0) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `${fnName}() requires non-empty dimensions along axes [${ax0}, ${ax1}]`
      )
    }
    nInt32 = new Int32Array([n0, n1])
  } else {
    if ((!Array.isArray(rawSizes) && !(rawSizes instanceof Int32Array)) || rawSizes.length !== 2) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `${fnName}() transform sizes (s or n) must be a 2-element array of positive integers`
      )
    }
    nInt32 = new Int32Array([
      assertIntInRange(rawSizes[0], 1, INT32_MAX, ERR_CODES.INVALID_ARG, fnName, 's[0]'),
      assertIntInRange(rawSizes[1], 1, INT32_MAX, ERR_CODES.INVALID_ARG, fnName, 's[1]')
    ])
  }

  const normCode = resolveFftNormCode(opts.norm, fnName)
  return {
    realRef: liveRef(realTensor, fnName),
    imagRef: imagTensor ? liveRef(imagTensor, fnName) : null,
    nInt32,
    axesInt32,
    normCode
  }
}

function runComplexFft2 (driverKey, realOrPair, imagOrOptions, options) {
  const { realRef, imagRef, nInt32, axesInt32, normCode } = parseComplexFft2Call(
    realOrPair,
    imagOrOptions,
    options,
    driverKey
  )
  return callNative(() => wrapRawComplexPair(driver[driverKey](realRef, imagRef, nInt32, axesInt32, normCode)), ERR_CODES.EVAL_FAILED)
}

export function fft2 (realOrPair, imagOrOptions, options) {
  return runComplexFft2('fft2', realOrPair, imagOrOptions, options)
}

export function ifft2 (realOrPair, imagOrOptions, options) {
  return runComplexFft2('ifft2', realOrPair, imagOrOptions, options)
}

export function hannWindow (length, options = {}) {
  assertIntInRange(length, 1, INT32_MAX, ERR_CODES.INVALID_ARG, 'hannWindow', 'length')
  const opts = ensurePlainOptions(options, 'hannWindow')
  const periodic = resolveBoolOption(opts.periodic, true, 'hannWindow', 'periodic')
  const targetDtype = resolveDType(opts.dtype === undefined ? 'float32' : opts.dtype)

  if (length === 1) {
    return ones([1], { dtype: targetDtype })
  }

  const denom = periodic ? length : (length - 1)
  const step = (2 * Math.PI) / denom

  return tidy(() => {
    const idx = arange(0, length, 1, { dtype: 'float32' })
    const angles = mul(idx, step)
    const win = sub(0.5, mul(0.5, cos(angles)))
    return targetDtype === 'float32' ? win : win.astype(targetDtype)
  })
}

export function stftMagnitude (pcm, options = {}) {
  const isTensor = isMLXArray(pcm)
  const isFloat32Buf = pcm instanceof Float32Array
  if (!isTensor && !isFloat32Buf) {
    throw new MLXError(
      ERR_CODES.INVALID_RESOURCE,
      'stftMagnitude() expects a 1D or 2D MLXArray (or Float32Array)'
    )
  }
  if (isTensor) {
    pcm.assertAvailable()
  }

  const inShape = isTensor ? pcm.shape : [pcm.length]
  if (inShape.length !== 1 && inShape.length !== 2) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `stftMagnitude() expects a 1D [numSamples] or 2D [batch, numSamples] input, got [${inShape.join(', ')}]`
    )
  }
  if (inShape.length === 2 && inShape[0] <= 0) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, 'stftMagnitude() batch size must be >= 1')
  }

  const opts = ensurePlainOptions(options, 'stftMagnitude')
  const nFft = assertIntInRange(opts.nFft === undefined ? 400 : opts.nFft, 1, INT32_MAX, ERR_CODES.INVALID_ARG, 'stftMagnitude', 'nFft')
  const hopLength = assertIntInRange(opts.hopLength === undefined ? 160 : opts.hopLength, 1, INT32_MAX, ERR_CODES.INVALID_ARG, 'stftMagnitude', 'hopLength')
  const winLength = assertIntInRange(opts.winLength === undefined ? nFft : opts.winLength, 1, nFft, ERR_CODES.INVALID_ARG, 'stftMagnitude', 'winLength')

  const customWindow = opts.window === undefined ? null : opts.window
  if (customWindow !== null) {
    assertLiveArray(customWindow, 'stftMagnitude')
    const wShape = customWindow.shape
    if (wShape.length !== 1 || wShape[0] !== winLength) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `stftMagnitude() window must be 1D with length winLength (${winLength}), got [${wShape.join(', ')}]`
      )
    }
  }

  let center = false
  let padMode = opts.padMode === undefined ? 'reflect' : opts.padMode
  if (opts.center !== undefined) {
    if (typeof opts.center === 'boolean') {
      center = opts.center
    } else if (typeof opts.center === 'string' && STFT_PAD_MODES.has(opts.center)) {
      center = true
      padMode = opts.center
    } else {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'stftMagnitude() center must be a boolean or padding mode ("reflect", "constant", "symmetric", "edge")'
      )
    }
  }
  if (typeof padMode !== 'string' || !STFT_PAD_MODES.has(padMode)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `stftMagnitude() padMode must be "reflect", "constant", "symmetric", or "edge", received "${String(padMode)}"`
    )
  }

  const power = resolveBoolOption(opts.power, false, 'stftMagnitude', 'power')
  resolveFftNormCode(opts.norm, 'stftMagnitude')

  const numSamples = inShape[inShape.length - 1]
  if (!center) {
    if (numSamples < winLength) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `stftMagnitude() input sample length (${numSamples}) must be >= winLength (${winLength}) when center is false`
      )
    }
  } else if (numSamples < 1) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      'stftMagnitude() input sample length must be >= 1 when center is true'
    )
  }

  if (isTensor) assertLiveArray(pcm, 'stftMagnitude')
  if (customWindow !== null) assertLiveArray(customWindow, 'stftMagnitude')

  return tidy(() => {
    let x = isTensor ? pcm : array(pcm, [pcm.length], { dtype: 'float32' })
    if (x.dtype !== 'float32') {
      x = x.astype('float32')
    }

    if (center) {
      const padWidth = Math.floor(nFft / 2)
      if (padWidth > 0) {
        x = callNativeArray(() => driver.stftPad(x.ref, x.ndim - 1, padWidth, padWidth, padMode), ERR_CODES.SHAPE_MISMATCH)
      }
    }

    const xShape = x.shape
    const totalSamples = xShape[xShape.length - 1]
    const frameWidth = center ? nFft : winLength
    const numFrames = Math.floor((totalSamples - frameWidth) / hopLength) + 1

    const frameShape = xShape.length === 1
      ? new Int32Array([numFrames, frameWidth])
      : new Int32Array([xShape[0], numFrames, frameWidth])

    const frameStrides = xShape.length === 1
      ? new BigInt64Array([BigInt(hopLength), 1n])
      : new BigInt64Array([BigInt(totalSamples), BigInt(hopLength), 1n])

    const frames = callNativeArray(() => driver.asStrided(x.ref, frameShape, frameStrides, 0), ERR_CODES.SHAPE_MISMATCH)

    let win = customWindow !== null
      ? (customWindow.dtype === 'float32' ? customWindow : customWindow.astype('float32'))
      : hannWindow(winLength, { periodic: true, dtype: 'float32' })

    if (frameWidth > winLength) {
      const padLeft = Math.floor((frameWidth - winLength) / 2)
      const padRight = frameWidth - winLength - padLeft
      win = callNativeArray(() => driver.stftPad(win.ref, 0, padLeft, padRight, 'constant'), ERR_CODES.SHAPE_MISMATCH)
    }

    const windowed = mul(frames, win)
    return rfftMagnitude(windowed, { n: nFft, axis: -1, norm: opts.norm, power })
  })
}
