import driver from '../driver.js'
import { MLXArray } from './array.js'
import { array } from './create.js'
import { resolveDType } from './dtype.js'
import { ERR_CODES, MLXError, wrapNativeError } from './errors.js'
import {
  assertLiveArray,
  div,
  expandDims,
  greater,
  liveRef,
  maximum,
  mul,
  normalizeAxes,
  normalizeAxis,
  rsqrt,
  slice,
  square,
  squeeze,
  sub,
  sum,
  transpose,
  where
} from './ops.js'
import { isMLXArray, tidy } from './tidy.js'

export function matmul (a, b) {
  assertLiveArray(a, 'matmul')
  assertLiveArray(b, 'matmul')
  if (a.ndim === 0 || b.ndim === 0) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      'matmul() does not accept 0D scalars; use mul() for scalar multiplication'
    )
  }
  try {
    return new MLXArray(driver.matmul(a.ref, b.ref))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  }
}

export function dot (a, b) {
  assertLiveArray(a, 'dot')
  assertLiveArray(b, 'dot')
  if (a.ndim === 0 || b.ndim === 0) {
    return mul(a, b)
  }
  return matmul(a, b)
}

function parseSoftmaxAxes (options, ndim, fnName) {
  if (options === undefined || options === null) {
    return {
      axes: ndim === 0 ? null : new Int32Array([ndim - 1]),
      precise: true
    }
  }
  if (typeof options === 'number') {
    const ax = normalizeAxis(options, ndim, fnName)
    return { axes: ndim === 0 ? null : new Int32Array([ax]), precise: true }
  }
  if (typeof options !== 'object' || Array.isArray(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() options must be an object or axis integer`)
  }

  const precise = options.precise === undefined ? true : Boolean(options.precise)
  if (options.axis === null) {
    return { axes: null, precise }
  }
  const rawAxis = options.axis === undefined ? -1 : options.axis
  if (ndim === 0) {
    normalizeAxis(rawAxis, 0, fnName)
    return { axes: null, precise }
  }
  const axes = normalizeAxes(rawAxis, ndim, fnName)
  if (axes.length === 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() axis array cannot be empty`)
  }
  return { axes, precise }
}

export function softmax (a, options) {
  assertLiveArray(a, 'softmax')
  const { axes, precise } = parseSoftmaxAxes(options, a.ndim, 'softmax')
  try {
    return new MLXArray(driver.softmax(liveRef(a, 'softmax'), axes, precise))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

export function logSoftmax (a, options) {
  assertLiveArray(a, 'logSoftmax')
  const { axes } = parseSoftmaxAxes(options, a.ndim, 'logSoftmax')
  try {
    return new MLXArray(driver.logSoftmax(liveRef(a, 'logSoftmax'), axes))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

export function topK (a, k, options = {}) {
  assertLiveArray(a, 'topK')
  const shape = a.shape
  if (shape.length === 0) {
    throw new MLXError(ERR_CODES.OUT_OF_BOUNDS, 'topK() requires at least a 1D tensor')
  }
  if (typeof k !== 'number' || !Number.isInteger(k)) {
    throw new MLXError(ERR_CODES.OUT_OF_BOUNDS, `topK() k must be a positive integer, received ${String(k)}`)
  }

  const rawAxis = typeof options === 'number' ? options : (options?.axis === undefined ? -1 : options.axis)
  const normAxis = normalizeAxis(rawAxis, shape.length, 'topK')
  const axisSize = shape[normAxis]

  if (k <= 0 || k > axisSize) {
    throw new MLXError(
      ERR_CODES.OUT_OF_BOUNDS,
      `topK() k (${k}) must be in range [1, ${axisSize}] along axis ${normAxis}`
    )
  }

  try {
    const raw = driver.topK(liveRef(a, 'topK'), k, normAxis)
    return {
      values: new MLXArray(raw.values),
      indices: new MLXArray(raw.indices)
    }
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

export function l2Normalize (x, options = {}) {
  assertLiveArray(x, 'l2Normalize')
  const axis = typeof options === 'number' ? options : (options?.axis === undefined ? -1 : options.axis)
  const eps = options?.eps === undefined ? 1e-12 : options.eps
  if (typeof eps !== 'number' || !Number.isFinite(eps) || eps <= 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'l2Normalize() eps must be a positive finite number')
  }
  // Validate axis upfront before building graph
  if (axis !== null) {
    normalizeAxes(axis, x.ndim, 'l2Normalize')
  }

  assertLiveArray(x, 'l2Normalize')
  return tidy(() => {
    const sqSum = sum(square(x), { axis, keepDims: true })
    const invNorm = rsqrt(maximum(sqSum, eps))
    return mul(x, invNorm)
  })
}

export function cosineSimilarity (a, b, options = {}) {
  assertLiveArray(a, 'cosineSimilarity')
  assertLiveArray(b, 'cosineSimilarity')

  const shapeA = a.shape
  const shapeB = b.shape
  if (shapeA.length < 1 || shapeA.length > 2 || shapeB.length < 1 || shapeB.length > 2) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `cosineSimilarity() expects 1D [D] or 2D [N, D] embedding tensors, got [${shapeA.join(', ')}] and [${shapeB.join(', ')}]`
    )
  }

  const dimA = shapeA[shapeA.length - 1]
  const dimB = shapeB[shapeB.length - 1]
  if (dimA !== dimB) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `cosineSimilarity() embedding dimension mismatch: ${dimA} !== ${dimB}`
    )
  }

  const normalized = Boolean(options?.normalized)
  const eps = options?.eps === undefined ? 1e-12 : options.eps

  assertLiveArray(a, 'cosineSimilarity')
  assertLiveArray(b, 'cosineSimilarity')
  return tidy(() => {
    const normA = normalized ? a : l2Normalize(a, { axis: -1, eps })
    const normB = normalized ? b : l2Normalize(b, { axis: -1, eps })

    // [D] vs [D] -> scalar []
    if (shapeA.length === 1 && shapeB.length === 1) {
      return matmul(normA, normB)
    }
    // [D] query vs [N, D] corpus -> [N]
    if (shapeA.length === 1 && shapeB.length === 2) {
      return matmul(normB, normA)
    }
    // [M, D] queries vs [D] vector -> [M]
    if (shapeA.length === 2 && shapeB.length === 1) {
      return matmul(normA, normB)
    }
    // [M, D] queries vs [N, D] corpus -> [M, N]
    return matmul(normA, transpose(normB))
  })
}

export function meanPool (hiddenStates, attentionMask, options = {}) {
  assertLiveArray(hiddenStates, 'meanPool')
  const hShape = hiddenStates.shape
  if (hShape.length !== 3 && hShape.length !== 2) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `meanPool() expects 3D [Batch, SeqLen, HiddenDim] or 2D [SeqLen, HiddenDim] hiddenStates, got [${hShape.join(', ')}]`
    )
  }

  const seqAxis = hShape.length === 3 ? 1 : 0
  if (hShape[seqAxis] === 0) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, 'meanPool() sequence length must be >= 1')
  }

  const eps = options?.eps === undefined ? 1e-9 : options.eps
  if (typeof eps !== 'number' || !Number.isFinite(eps) || eps <= 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'meanPool() eps must be a positive finite number')
  }

  assertLiveArray(hiddenStates, 'meanPool')
  if (attentionMask === undefined || attentionMask === null) {
    return tidy(() => div(sum(hiddenStates, { axis: seqAxis }), hShape[seqAxis]))
  }

  return tidy(() => {
    const maskTensor = isMLXArray(attentionMask)
      ? assertLiveArray(attentionMask, 'meanPool')
      : array(attentionMask, { dtype: 'float32' })

    const expectedMaskShape = hShape.slice(0, -1)
    const mShape = maskTensor.shape
    if (
      mShape.length !== expectedMaskShape.length ||
      mShape.some((d, i) => d !== expectedMaskShape[i])
    ) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `meanPool() attentionMask shape [${mShape.join(', ')}] must match [${expectedMaskShape.join(', ')}]`
      )
    }

    const maskFloat = maskTensor.dtype === hiddenStates.dtype
      ? maskTensor
      : maskTensor.astype(hiddenStates.dtype)
    const expandedMask = expandDims(maskFloat, -1)

    // Use where() so padded slots with garbage / Infinity / NaN are strictly zeroed without 0 * NaN
    const activeMask = greater(expandedMask, 0)
    const cleanStates = where(activeMask, hiddenStates, 0)
    const weightedStates = mul(cleanStates, expandedMask)
    const summed = sum(weightedStates, { axis: seqAxis })
    const tokenCounts = maximum(sum(expandedMask, { axis: seqAxis }), eps)
    return div(summed, tokenCounts)
  })
}

export function clsPool (hiddenStates) {
  assertLiveArray(hiddenStates, 'clsPool')
  const hShape = hiddenStates.shape
  if (hShape.length !== 3 && hShape.length !== 2) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `clsPool() expects 3D [Batch, SeqLen, HiddenDim] or 2D [SeqLen, HiddenDim] hiddenStates, got [${hShape.join(', ')}]`
    )
  }
  const seqAxis = hShape.length === 3 ? 1 : 0
  if (hShape[seqAxis] < 1) {
    throw new MLXError(ERR_CODES.OUT_OF_BOUNDS, 'clsPool() sequence length must be >= 1')
  }

  return tidy(() => {
    if (hShape.length === 3) {
      const first = slice(hiddenStates, [0, 0, 0], [hShape[0], 1, hShape[2]])
      return squeeze(first, 1)
    }
    const first = slice(hiddenStates, [0, 0], [1, hShape[1]])
    return squeeze(first, 0)
  })
}

export function prepareImageTensor (pixels, options = {}) {
  const {
    width,
    height,
    channels = 3,
    mean = [0.485, 0.456, 0.406],
    std = [0.229, 0.224, 0.225],
    layout = 'NCHW',
    dtype = 'float32'
  } = options

  if (typeof width !== 'number' || !Number.isInteger(width) || width <= 0 ||
      typeof height !== 'number' || !Number.isInteger(height) || height <= 0) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, 'prepareImageTensor() requires positive integer width and height')
  }
  if (channels !== 1 && channels !== 3 && channels !== 4) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'prepareImageTensor() target channels must be 1, 3, or 4')
  }
  if (layout !== 'NCHW' && layout !== 'NHWC' && layout !== 'CHW' && layout !== 'HWC') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'prepareImageTensor() layout must be "NCHW", "NHWC", "CHW", or "HWC"')
  }
  const targetDtype = resolveDType(dtype)

  if (mean !== null && (!Array.isArray(mean) || mean.length !== channels)) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, `prepareImageTensor() mean must have length ${channels} or be null`)
  }
  if (std !== null && (!Array.isArray(std) || std.length !== channels || std.some(v => v === 0))) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `prepareImageTensor() std must have ${channels} non-zero numbers or be null`)
  }

  return tidy(() => {
    let img
    let inputChannels

    if (isMLXArray(pixels)) {
      pixels.assertAvailable()
      const pShape = pixels.shape
      if (pShape.length !== 3 || pShape[0] !== height || pShape[1] !== width) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `prepareImageTensor() expected MLXArray of shape [${height}, ${width}, C], got [${pShape.join(', ')}]`
        )
      }
      inputChannels = pShape[2]
      img = pixels
    } else if (pixels instanceof Uint8Array || pixels instanceof Uint8ClampedArray) {
      const pixelCount = width * height
      if (pixels.length % pixelCount !== 0) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `Pixel buffer length (${pixels.length}) is not divisible by width * height (${pixelCount})`
        )
      }
      inputChannels = pixels.length / pixelCount
      if (inputChannels !== 1 && inputChannels !== 3 && inputChannels !== 4) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `Unsupported input channel count ${inputChannels}; expected 1, 3 (RGB), or 4 (RGBA)`
        )
      }
      img = array(pixels, [height, width, inputChannels], { dtype: 'uint8' })
    } else {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'prepareImageTensor() expects a Uint8Array, Uint8ClampedArray, or [H, W, C] MLXArray'
      )
    }

    if (inputChannels === 4 && channels === 3) {
      img = slice(img, [0, 0, 0], [height, width, 3])
    } else if (inputChannels !== channels) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `Cannot convert ${inputChannels}-channel image to ${channels} channels`
      )
    }

    let x = mul(img.astype('float32'), 1 / 255)

    if (mean !== null) {
      const meanTensor = array(mean, [1, 1, channels], { dtype: 'float32' })
      x = sub(x, meanTensor)
    }
    if (std !== null) {
      const stdTensor = array(std, [1, 1, channels], { dtype: 'float32' })
      x = div(x, stdTensor)
    }

    if (targetDtype !== 'float32') {
      x = x.astype(targetDtype)
    }

    if (layout === 'NCHW') {
      return expandDims(transpose(x, [2, 0, 1]), 0)
    }
    if (layout === 'CHW') {
      return transpose(x, [2, 0, 1])
    }
    if (layout === 'NHWC') {
      return expandDims(x, 0)
    }
    return x
  })
}

MLXArray.prototype.matmul = function (other) { return matmul(this, other) }
MLXArray.prototype.softmax = function (options) { return softmax(this, options) }
MLXArray.prototype.logSoftmax = function (options) { return logSoftmax(this, options) }
