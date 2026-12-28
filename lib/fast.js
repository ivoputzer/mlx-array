import driver from '../driver.js'
import { MLXArray } from './array.js'
import { normalizeShape, scalar } from './create.js'
import { resolveDTypeCode } from './dtype.js'
import { ERR_CODES, MLXError, wrapNativeError } from './errors.js'
import { add, assertLiveArray, contiguous, div, liveRef, maximum, mul, reshape, square, transpose } from './ops.js'
import { isMLXArray, tidy } from './tidy.js'

const INT32_MIN = -0x80000000
const INT32_MAX = 0x7fffffff
const SQRT_2_OVER_PI = Math.sqrt(2 / Math.PI)
const GELU_TANH_COEFF = 0.044715

const FLOAT_DTYPES = new Set(['float16', 'bfloat16', 'float32'])
const INTEGER_DTYPES = new Set([
  'int8',
  'int16',
  'int32',
  'int64',
  'uint8',
  'uint16',
  'uint32'
])

function coerceActivationOperand (value, fnName) {
  if (isMLXArray(value)) {
    value.assertAvailable()
    return { tensor: value, temporary: false }
  }
  if (typeof value === 'number' || typeof value === 'boolean' || typeof value === 'bigint') {
    return { tensor: scalar(value), temporary: true }
  }
  throw new MLXError(
    ERR_CODES.INVALID_RESOURCE,
    `${fnName}() expects an MLXArray instance or primitive JS scalar`
  )
}

function runUnaryActivation (driverKey, fnName, x) {
  let op = null
  try {
    op = coerceActivationOperand(x, fnName)
    return new MLXArray(driver[driverKey](op.tensor.ref))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.EVAL_FAILED)
  } finally {
    if (op?.temporary) op.tensor.dispose()
  }
}

export function sigmoid (x) {
  return runUnaryActivation('sigmoid', 'sigmoid', x)
}

export function tanh (x) {
  return runUnaryActivation('tanh', 'tanh', x)
}

export function erf (x) {
  return runUnaryActivation('erf', 'erf', x)
}

export function relu (x) {
  if (isMLXArray(x)) {
    x.assertAvailable()
  } else if (typeof x !== 'number' && typeof x !== 'boolean' && typeof x !== 'bigint') {
    throw new MLXError(
      ERR_CODES.INVALID_RESOURCE,
      'relu() expects an MLXArray instance or primitive JS scalar'
    )
  }
  return maximum(x, 0)
}

export function silu (x) {
  let op = null
  try {
    op = coerceActivationOperand(x, 'silu')
    const t = op.tensor
    return tidy(() => mul(t, sigmoid(t)))
  } finally {
    if (op?.temporary) op.tensor.dispose()
  }
}

function parseGeluApproximate (options) {
  if (options === undefined || options === null) return false
  if (typeof options === 'boolean') return options
  if (typeof options === 'string') {
    if (options === 'none') return false
    if (options === 'tanh') return true
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `gelu() approximate mode must be "none" or "tanh", received "${options}"`
    )
  }
  if (typeof options === 'object' && !Array.isArray(options)) {
    const approx = options.approximate === undefined ? 'none' : options.approximate
    if (approx === 'none' || approx === false) return false
    if (approx === 'tanh' || approx === true) return true
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `gelu() approximate option must be "none", "tanh", or boolean, received ${String(approx)}`
    )
  }
  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    'gelu() options must be a boolean or an object like { approximate: "none" | "tanh" }'
  )
}

export function gelu (x, options) {
  const useTanh = parseGeluApproximate(options)
  let op = null
  try {
    op = coerceActivationOperand(x, 'gelu')
    const t = op.tensor
    return tidy(() => {
      if (useTanh) {
        const xCubed = mul(t, square(t))
        const inner = mul(SQRT_2_OVER_PI, add(t, mul(GELU_TANH_COEFF, xCubed)))
        return mul(mul(0.5, t), add(1, tanh(inner)))
      }
      return mul(mul(0.5, t), add(1, erf(div(t, Math.SQRT2))))
    })
  } finally {
    if (op?.temporary) op.tensor.dispose()
  }
}

function parseDiagonalOffset (kOrOptions, fnName) {
  if (kOrOptions === undefined || kOrOptions === null) return 0
  let k = kOrOptions
  if (typeof kOrOptions === 'object' && !Array.isArray(kOrOptions)) {
    k = kOrOptions.k === undefined ? 0 : kOrOptions.k
  }
  if (typeof k !== 'number' || !Number.isInteger(k) || k < INT32_MIN || k > INT32_MAX) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() diagonal offset k must be a 32-bit integer, received ${String(k)}`
    )
  }
  return k
}

export function tril (x, k = 0) {
  assertLiveArray(x, 'tril')
  if (x.ndim < 2) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `tril() requires at least a 2D tensor, got rank ${x.ndim}`
    )
  }
  const offset = parseDiagonalOffset(k, 'tril')
  try {
    return new MLXArray(driver.tril(liveRef(x, 'tril'), offset))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  }
}

export function triu (x, k = 0) {
  assertLiveArray(x, 'triu')
  if (x.ndim < 2) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `triu() requires at least a 2D tensor, got rank ${x.ndim}`
    )
  }
  const offset = parseDiagonalOffset(k, 'triu')
  try {
    return new MLXArray(driver.triu(liveRef(x, 'triu'), offset))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  }
}

function parseEpsArg (epsOrOptions, fnName) {
  let eps = 1e-5
  if (epsOrOptions === undefined || epsOrOptions === null) {
    return eps
  }
  if (typeof epsOrOptions === 'number') {
    eps = epsOrOptions
  } else if (typeof epsOrOptions === 'object' && !Array.isArray(epsOrOptions)) {
    eps = epsOrOptions.eps === undefined ? 1e-5 : epsOrOptions.eps
  } else {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() eps must be a positive finite number or { eps } options object`
    )
  }
  if (typeof eps !== 'number' || !Number.isFinite(eps) || eps <= 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() eps must be a positive finite number, received ${String(eps)}`
    )
  }
  return eps
}

function assertFloatingArray (tensor, fnName, paramName = 'input') {
  if (!FLOAT_DTYPES.has(tensor.dtype)) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `${fnName}() ${paramName} must have a floating-point dtype (float16, bfloat16, or float32), received "${tensor.dtype}"`
    )
  }
}

export function fastRmsNorm (x, weight = null, eps = 1e-5) {
  assertLiveArray(x, 'fastRmsNorm')
  const xShape = x.shape
  if (xShape.length < 1) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      'fastRmsNorm() input must have at least 1 dimension'
    )
  }
  assertFloatingArray(x, 'fastRmsNorm', 'input')

  let resolvedWeight = weight
  let resolvedEpsArg = eps
  if (
    weight !== null &&
    weight !== undefined &&
    typeof weight === 'object' &&
    !isMLXArray(weight) &&
    !Array.isArray(weight) &&
    Object.hasOwn(weight, 'eps') &&
    arguments.length === 2
  ) {
    resolvedWeight = null
    resolvedEpsArg = weight
  }

  const lastDim = xShape[xShape.length - 1]
  let weightRef = null
  if (resolvedWeight !== null && resolvedWeight !== undefined) {
    assertLiveArray(resolvedWeight, 'fastRmsNorm')
    assertFloatingArray(resolvedWeight, 'fastRmsNorm', 'weight')
    const wShape = resolvedWeight.shape
    if (wShape.length !== 1 || wShape[0] !== lastDim) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `fastRmsNorm() weight must be 1D with length ${lastDim}, got [${wShape.join(', ')}]`
      )
    }
    weightRef = resolvedWeight.ref
  }

  const epsVal = parseEpsArg(resolvedEpsArg, 'fastRmsNorm')
  const xRef = liveRef(x, 'fastRmsNorm')
  if (resolvedWeight !== null && resolvedWeight !== undefined) {
    weightRef = liveRef(resolvedWeight, 'fastRmsNorm')
  }

  try {
    return new MLXArray(driver.fastRmsNorm(xRef, weightRef, epsVal))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  }
}

export function fastLayerNorm (x, weight = null, bias = null, eps = 1e-5) {
  assertLiveArray(x, 'fastLayerNorm')
  const xShape = x.shape
  if (xShape.length < 1) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      'fastLayerNorm() input must have at least 1 dimension'
    )
  }
  assertFloatingArray(x, 'fastLayerNorm', 'input')

  const lastDim = xShape[xShape.length - 1]

  let weightRef = null
  if (weight !== null && weight !== undefined) {
    assertLiveArray(weight, 'fastLayerNorm')
    assertFloatingArray(weight, 'fastLayerNorm', 'weight')
    const wShape = weight.shape
    if (wShape.length !== 1 || wShape[0] !== lastDim) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `fastLayerNorm() weight must be 1D with length ${lastDim}, got [${wShape.join(', ')}]`
      )
    }
    weightRef = weight.ref
  }

  let biasRef = null
  if (bias !== null && bias !== undefined) {
    assertLiveArray(bias, 'fastLayerNorm')
    assertFloatingArray(bias, 'fastLayerNorm', 'bias')
    const bShape = bias.shape
    if (bShape.length !== 1 || bShape[0] !== lastDim) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `fastLayerNorm() bias must be 1D with length ${lastDim}, got [${bShape.join(', ')}]`
      )
    }
    biasRef = bias.ref
  }

  const epsVal = parseEpsArg(eps, 'fastLayerNorm')
  const xRef = liveRef(x, 'fastLayerNorm')
  if (weight !== null && weight !== undefined) {
    weightRef = liveRef(weight, 'fastLayerNorm')
  }
  if (bias !== null && bias !== undefined) {
    biasRef = liveRef(bias, 'fastLayerNorm')
  }

  try {
    return new MLXArray(driver.fastLayerNorm(xRef, weightRef, biasRef, epsVal))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  }
}

export function fastRope (x, dims, options = {}) {
  assertLiveArray(x, 'fastRope')
  const xShape = x.shape
  if (xShape.length < 3) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `fastRope() input must have at least 3 dimensions, got [${xShape.join(', ')}]`
    )
  }
  assertFloatingArray(x, 'fastRope', 'input')

  if (typeof dims !== 'number' || !Number.isInteger(dims) || dims <= 0 || dims % 2 !== 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `fastRope() dims must be a positive even integer, received ${String(dims)}`
    )
  }
  const lastDim = xShape[xShape.length - 1]
  if (dims > lastDim) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `fastRope() dims (${dims}) must not exceed input last dimension (${lastDim})`
    )
  }

  if (options === null || typeof options !== 'object' || Array.isArray(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'fastRope() options must be an object')
  }

  const traditional = options.traditional === undefined ? false : options.traditional
  if (typeof traditional !== 'boolean') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'fastRope() traditional must be a boolean')
  }

  const scale = options.scale === undefined ? 1.0 : options.scale
  if (typeof scale !== 'number' || !Number.isFinite(scale) || scale <= 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `fastRope() scale must be a positive finite number, received ${String(scale)}`
    )
  }

  let freqsTensor = null
  let freqsRef = null
  if (options.freqs !== undefined && options.freqs !== null) {
    assertLiveArray(options.freqs, 'fastRope')
    assertFloatingArray(options.freqs, 'fastRope', 'freqs')
    const fShape = options.freqs.shape
    if (fShape.length !== 1 || fShape[0] !== dims / 2) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `fastRope() freqs must be 1D with length ${dims / 2}, got [${fShape.join(', ')}]`
      )
    }
    freqsTensor = options.freqs
    freqsRef = freqsTensor.ref
  }

  let baseArg = null
  if (freqsRef !== null) {
    if (options.base !== undefined && options.base !== null) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'fastRope() accepts either base or freqs, not both'
      )
    }
    baseArg = null
  } else {
    if (options.base === null) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'fastRope() requires either base or freqs'
      )
    }
    const baseVal = options.base === undefined ? 10000 : options.base
    if (typeof baseVal !== 'number' || !Number.isFinite(baseVal) || baseVal <= 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `fastRope() base must be a positive finite number, received ${String(baseVal)}`
      )
    }
    baseArg = baseVal
  }

  const rawOffset = options.offset === undefined ? 0 : options.offset
  let offsetArg
  if (isMLXArray(rawOffset)) {
    rawOffset.assertAvailable()
    if (!INTEGER_DTYPES.has(rawOffset.dtype)) {
      throw new MLXError(
        ERR_CODES.INVALID_DTYPE,
        `fastRope() offset tensor must have an integer dtype, received "${rawOffset.dtype}"`
      )
    }
    const offShape = rawOffset.shape
    const offSize = rawOffset.size
    if (offShape.length > 1 || (offSize !== 1 && offSize !== xShape[0])) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `fastRope() offset tensor must be a scalar or 1D vector of length ${xShape[0]}, got [${offShape.join(', ')}]`
      )
    }
    offsetArg = liveRef(rawOffset, 'fastRope')
  } else if (
    typeof rawOffset === 'number' &&
    Number.isInteger(rawOffset) &&
    rawOffset >= INT32_MIN &&
    rawOffset <= INT32_MAX
  ) {
    offsetArg = rawOffset
  } else {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'fastRope() offset must be a 32-bit integer or integer MLXArray'
    )
  }

  const xRef = liveRef(x, 'fastRope')
  if (freqsTensor !== null) {
    freqsRef = liveRef(freqsTensor, 'fastRope')
  }

  try {
    return new MLXArray(
      driver.fastRope(xRef, dims, traditional, baseArg, scale, offsetArg, freqsRef)
    )
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  }
}

function isBroadcastableTo (srcShape, targetShape) {
  if (srcShape.length > targetShape.length) return false
  const offset = targetShape.length - srcShape.length
  for (let i = srcShape.length - 1; i >= 0; i--) {
    const s = srcShape[i]
    const t = targetShape[offset + i]
    if (s !== t && s !== 1) return false
  }
  return true
}

export function fastScaledDotProductAttention (q, k, v, options = {}) {
  assertLiveArray(q, 'fastScaledDotProductAttention')
  assertLiveArray(k, 'fastScaledDotProductAttention')
  assertLiveArray(v, 'fastScaledDotProductAttention')

  const qShape = q.shape
  const kShape = k.shape
  const vShape = v.shape

  if (qShape.length !== 4 || kShape.length !== 4 || vShape.length !== 4) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `fastScaledDotProductAttention() requires 4D [B, H, L, D] q, k, v tensors, got [${qShape.join(', ')}], [${kShape.join(', ')}], [${vShape.join(', ')}]`
    )
  }

  assertFloatingArray(q, 'fastScaledDotProductAttention', 'queries')
  assertFloatingArray(k, 'fastScaledDotProductAttention', 'keys')
  assertFloatingArray(v, 'fastScaledDotProductAttention', 'values')

  if (qShape[0] !== kShape[0] || qShape[0] !== vShape[0]) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `fastScaledDotProductAttention() batch dimension mismatch: q=${qShape[0]}, k=${kShape[0]}, v=${vShape[0]}`
    )
  }

  const nQHeads = qShape[1]
  const nKvHeads = kShape[1]
  if (nKvHeads !== vShape[1] || nKvHeads <= 0 || nQHeads <= 0 || nQHeads % nKvHeads !== 0) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `fastScaledDotProductAttention() head count mismatch: qHeads=${nQHeads}, kHeads=${nKvHeads}, vHeads=${vShape[1]} (qHeads must be a positive multiple of kvHeads)`
    )
  }

  if (kShape[2] !== vShape[2]) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `fastScaledDotProductAttention() key/value sequence length mismatch: k=${kShape[2]}, v=${vShape[2]}`
    )
  }

  const headDim = qShape[3]
  if (headDim <= 0 || headDim !== kShape[3]) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `fastScaledDotProductAttention() query/key head dimension mismatch: q=${headDim}, k=${kShape[3]}`
    )
  }

  if (options === null || typeof options !== 'object' || Array.isArray(options)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'fastScaledDotProductAttention() options must be an object'
    )
  }

  const scale = options.scale === undefined ? 1 / Math.sqrt(headDim) : options.scale
  if (typeof scale !== 'number' || !Number.isFinite(scale)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `fastScaledDotProductAttention() scale must be a finite number, received ${String(scale)}`
    )
  }

  const rawMaskMode = options.maskMode === undefined ? '' : options.maskMode
  if (rawMaskMode !== '' && rawMaskMode !== 'causal' && rawMaskMode !== 'array') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `fastScaledDotProductAttention() maskMode must be "", "causal", or "array", received "${String(rawMaskMode)}"`
    )
  }

  const rawMask = options.mask === undefined ? null : options.mask
  let resolvedMaskMode = rawMaskMode
  let maskRef = null

  if (rawMask === 'causal') {
    if (rawMaskMode === 'array') {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'fastScaledDotProductAttention() cannot combine maskMode "array" with mask "causal"'
      )
    }
    resolvedMaskMode = 'causal'
  } else if (rawMask !== null) {
    assertLiveArray(rawMask, 'fastScaledDotProductAttention')
    if (rawMaskMode === 'causal') {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'fastScaledDotProductAttention() cannot specify both maskMode "causal" and a mask tensor'
      )
    }
    if (rawMask.dtype !== 'bool' && !FLOAT_DTYPES.has(rawMask.dtype)) {
      throw new MLXError(
        ERR_CODES.INVALID_DTYPE,
        `fastScaledDotProductAttention() mask tensor must have bool or floating-point dtype, received "${rawMask.dtype}"`
      )
    }
    const mShape = rawMask.shape
    const targetMaskShape = [qShape[0], nQHeads, qShape[2], kShape[2]]
    if (mShape.length > 4 || !isBroadcastableTo(mShape, targetMaskShape)) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `fastScaledDotProductAttention() mask shape [${mShape.join(', ')}] is not broadcast-compatible with [${targetMaskShape.join(', ')}]`
      )
    }
    resolvedMaskMode = 'array'
    maskRef = rawMask.ref
  } else if (rawMaskMode === 'array') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'fastScaledDotProductAttention() maskMode "array" requires a mask MLXArray'
    )
  }

  if (rawMask !== null && rawMask !== 'causal') {
    maskRef = liveRef(rawMask, 'fastScaledDotProductAttention')
  }
  const qRef = liveRef(q, 'fastScaledDotProductAttention')
  const kRef = liveRef(k, 'fastScaledDotProductAttention')
  const vRef = liveRef(v, 'fastScaledDotProductAttention')

  try {
    return new MLXArray(
      driver.fastScaledDotProductAttention(qRef, kRef, vRef, scale, resolvedMaskMode, maskRef)
    )
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  }
}

export function groupNorm (x, weight = null, bias = null, options = {}) {
  assertLiveArray(x, 'groupNorm')
  assertFloatingArray(x, 'groupNorm', 'input')

  const xShape = x.shape
  const ndim = xShape.length
  if (ndim < 2 || ndim > 4) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `groupNorm() expects a 2D, 3D, or 4D tensor, got [${xShape.join(', ')}]`
    )
  }

  let resolvedWeight = weight
  let resolvedBias = bias
  let resolvedOptions = options
  if (
    arguments.length === 2 &&
    weight !== null &&
    weight !== undefined &&
    typeof weight === 'object' &&
    !isMLXArray(weight) &&
    !Array.isArray(weight)
  ) {
    resolvedWeight = null
    resolvedBias = null
    resolvedOptions = weight
  }

  if (
    resolvedOptions !== undefined &&
    resolvedOptions !== null &&
    (typeof resolvedOptions !== 'object' || Array.isArray(resolvedOptions) || isMLXArray(resolvedOptions))
  ) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'groupNorm() options must be a plain object')
  }
  const opts = resolvedOptions ?? {}

  const numGroups = opts.numGroups === undefined ? 32 : opts.numGroups
  if (typeof numGroups !== 'number' || !Number.isInteger(numGroups) || numGroups < 1 || numGroups > INT32_MAX) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `groupNorm() numGroups must be a positive integer, received ${String(numGroups)}`
    )
  }
  const epsVal = parseEpsArg(opts.eps, 'groupNorm')

  let layout
  if (ndim === 4) {
    layout = opts.layout === undefined ? 'NHWC' : opts.layout
    if (layout !== 'NHWC' && layout !== 'NCHW') {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `groupNorm() 4D layout must be "NHWC" or "NCHW", received "${String(layout)}"`
      )
    }
  } else if (ndim === 3) {
    layout = opts.layout === undefined ? 'NLC' : opts.layout
    if (layout !== 'NLC' && layout !== 'NCL') {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `groupNorm() 3D layout must be "NLC" or "NCL", received "${String(layout)}"`
      )
    }
  } else {
    layout = opts.layout === undefined ? 'NC' : opts.layout
    if (layout !== 'NC') {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `groupNorm() 2D layout must be "NC", received "${String(layout)}"`
      )
    }
  }

  const channelsFirst = layout === 'NCHW' || layout === 'NCL' || layout === 'NC'
  const n = xShape[0]
  const channels = channelsFirst ? xShape[1] : xShape[ndim - 1]
  if (channels < 1 || channels % numGroups !== 0) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `groupNorm() channel count (${channels}) must be >= 1 and divisible by numGroups (${numGroups})`
    )
  }

  let spatialProd = 1
  if (ndim === 4) {
    const h = channelsFirst ? xShape[2] : xShape[1]
    const w = channelsFirst ? xShape[3] : xShape[2]
    if (h < 1 || w < 1) {
      throw new MLXError(ERR_CODES.SHAPE_MISMATCH, 'groupNorm() spatial dimensions must be >= 1')
    }
    spatialProd = h * w
  } else if (ndim === 3) {
    const l = channelsFirst ? xShape[2] : xShape[1]
    if (l < 1) {
      throw new MLXError(ERR_CODES.SHAPE_MISMATCH, 'groupNorm() sequence length must be >= 1')
    }
    spatialProd = l
  }

  if (resolvedWeight !== null && resolvedWeight !== undefined) {
    assertLiveArray(resolvedWeight, 'groupNorm')
    assertFloatingArray(resolvedWeight, 'groupNorm', 'weight')
    const wShape = resolvedWeight.shape
    if (wShape.length !== 1 || wShape[0] !== channels) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `groupNorm() weight must be 1D with shape [${channels}], got [${wShape.join(', ')}]`
      )
    }
  }

  if (resolvedBias !== null && resolvedBias !== undefined) {
    assertLiveArray(resolvedBias, 'groupNorm')
    assertFloatingArray(resolvedBias, 'groupNorm', 'bias')
    const bShape = resolvedBias.shape
    if (bShape.length !== 1 || bShape[0] !== channels) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `groupNorm() bias must be 1D with shape [${channels}], got [${bShape.join(', ')}]`
      )
    }
  }

  assertLiveArray(x, 'groupNorm')
  if (resolvedWeight !== null && resolvedWeight !== undefined) assertLiveArray(resolvedWeight, 'groupNorm')
  if (resolvedBias !== null && resolvedBias !== undefined) assertLiveArray(resolvedBias, 'groupNorm')
  const cPerGroup = channels / numGroups

  return tidy(() => {
    let out
    if (channelsFirst) {
      const grouped = reshape(x, [n, numGroups, cPerGroup * spatialProd])
      let normed
      try {
        normed = new MLXArray(driver.fastLayerNorm(grouped.ref, null, null, epsVal))
      } catch (err) {
        throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
      }
      out = reshape(normed, xShape)
      const affineShape = ndim === 4 ? [1, channels, 1, 1] : (ndim === 3 ? [1, channels, 1] : [1, channels])
      if (resolvedWeight !== null && resolvedWeight !== undefined) {
        out = mul(out, reshape(resolvedWeight, affineShape))
      }
      if (resolvedBias !== null && resolvedBias !== undefined) {
        out = add(out, reshape(resolvedBias, affineShape))
      }
      return out
    }

    if (ndim === 4) {
      const [, h, w] = xShape
      const split = reshape(x, [n, h, w, numGroups, cPerGroup])
      const perm = transpose(split, [0, 3, 1, 2, 4])
      const grouped = reshape(contiguous(perm), [n, numGroups, h * w * cPerGroup])
      let normed
      try {
        normed = new MLXArray(driver.fastLayerNorm(grouped.ref, null, null, epsVal))
      } catch (err) {
        throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
      }
      const unflat = reshape(normed, [n, numGroups, h, w, cPerGroup])
      const back = transpose(unflat, [0, 2, 3, 1, 4])
      out = reshape(contiguous(back), [n, h, w, channels])
    } else {
      const [, l] = xShape
      const split = reshape(x, [n, l, numGroups, cPerGroup])
      const perm = transpose(split, [0, 2, 1, 3])
      const grouped = reshape(contiguous(perm), [n, numGroups, l * cPerGroup])
      let normed
      try {
        normed = new MLXArray(driver.fastLayerNorm(grouped.ref, null, null, epsVal))
      } catch (err) {
        throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
      }
      const unflat = reshape(normed, [n, numGroups, l, cPerGroup])
      const back = transpose(unflat, [0, 2, 1, 3])
      out = reshape(contiguous(back), [n, l, channels])
    }

    if (resolvedWeight !== null && resolvedWeight !== undefined) {
      out = mul(out, resolvedWeight)
    }
    if (resolvedBias !== null && resolvedBias !== undefined) {
      out = add(out, resolvedBias)
    }
    return out
  })
}

// ============================================================================
// v0.3-m3: INLINE CUSTOM APPLE METAL SHADING LANGUAGE (MSL) KERNELS
// ============================================================================

const MSL_IDENTIFIER_RE = /^[A-Za-z_][A-Za-z0-9_]*$/

function isPlainRecord (val) {
  if (val === null || typeof val !== 'object' || Array.isArray(val) || isMLXArray(val)) {
    return false
  }
  const proto = Object.getPrototypeOf(val)
  return proto === Object.prototype || proto === null
}

function normalizeIdentifierList (list, fieldName, allowEmpty) {
  if (!Array.isArray(list) || (!allowEmpty && list.length === 0)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `fastMetalKernel() ${fieldName} must be a${allowEmpty ? 'n' : ' non-empty'} array of identifier strings`
    )
  }
  const seen = new Set()
  const out = new Array(list.length)
  for (let i = 0; i < list.length; i++) {
    const id = list[i]
    if (typeof id !== 'string' || !MSL_IDENTIFIER_RE.test(id)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `fastMetalKernel() ${fieldName}[${i}] must be a valid C/MSL identifier string, received ${String(id)}`
      )
    }
    if (seen.has(id)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `fastMetalKernel() ${fieldName} contains duplicate identifier "${id}"`
      )
    }
    seen.add(id)
    out[i] = id
  }
  return Object.freeze(out)
}

function normalizeDim3Tuple (raw, fieldName) {
  let vals
  if (typeof raw === 'number') {
    vals = [raw, 1, 1]
  } else if ((Array.isArray(raw) || raw instanceof Int32Array) && raw.length >= 1 && raw.length <= 3) {
    vals = [raw[0], raw[1] ?? 1, raw[2] ?? 1]
  } else {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `fastMetalKernel.execute() ${fieldName} must be a positive integer or [x, y?, z?] tuple of 1 to 3 positive integers`
    )
  }

  const out = new Int32Array(3)
  for (let i = 0; i < 3; i++) {
    const v = vals[i]
    if (typeof v !== 'number' || !Number.isInteger(v) || v < 1 || v > INT32_MAX) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `fastMetalKernel.execute() ${fieldName}[${i}] must be an integer >= 1, received ${String(v)}`
      )
    }
    out[i] = v
  }
  return out
}

function normalizeTemplateArgEntry (name, val) {
  if (typeof name !== 'string' || !MSL_IDENTIFIER_RE.test(name)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `fastMetalKernel.execute() templateArg name must be a valid C/MSL identifier, received "${String(name)}"`
    )
  }
  if (typeof val === 'string') {
    return [name, 0, resolveDTypeCode(val)]
  }
  if (typeof val === 'boolean') {
    return [name, 2, val]
  }
  if (typeof val === 'number' && Number.isInteger(val) && val >= INT32_MIN && val <= INT32_MAX) {
    return [name, 1, val]
  }
  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    `fastMetalKernel.execute() templateArg "${name}" value must be a DType string, boolean, or 32-bit integer, received ${String(val)}`
  )
}

function normalizeTemplateArgs (raw) {
  if (raw === undefined || raw === null) {
    return []
  }
  if (Array.isArray(raw)) {
    const out = new Array(raw.length)
    for (let i = 0; i < raw.length; i++) {
      const pair = raw[i]
      if (!Array.isArray(pair) || pair.length !== 2) {
        throw new MLXError(
          ERR_CODES.INVALID_ARG,
          `fastMetalKernel.execute() templateArgs[${i}] must be a [name, valueOrDtype] pair`
        )
      }
      out[i] = normalizeTemplateArgEntry(pair[0], pair[1])
    }
    return out
  }
  if (isPlainRecord(raw)) {
    const keys = Object.keys(raw)
    const out = new Array(keys.length)
    for (let i = 0; i < keys.length; i++) {
      out[i] = normalizeTemplateArgEntry(keys[i], raw[keys[i]])
    }
    return out
  }
  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    'fastMetalKernel.execute() templateArgs must be an array of [name, value] pairs or a plain { name: value } object'
  )
}

export class MLXMetalKernel {
  #ref = null
  #disposed = false
  #name
  #inputNames
  #outputNames

  constructor (ref, { name, inputNames, outputNames }) {
    if (ref == null || typeof ref !== 'object') {
      throw new MLXError(ERR_CODES.INVALID_RESOURCE, 'Cannot construct MLXMetalKernel from a null or invalid native pointer')
    }
    this.#ref = ref
    this.#name = name
    this.#inputNames = inputNames
    this.#outputNames = outputNames
  }

  get name () {
    return this.#name
  }

  get inputNames () {
    return this.#inputNames
  }

  get outputNames () {
    return this.#outputNames
  }

  get ref () {
    return this.#ref
  }

  get available () {
    return !this.#disposed && this.#ref !== null
  }

  assertAvailable () {
    if (!this.available) {
      throw new MLXError(ERR_CODES.DISPOSED, `MLXMetalKernel "${this.#name}" has already been disposed`)
    }
  }

  execute (inputs, config) {
    this.assertAvailable()

    let inputList
    if (Array.isArray(inputs)) {
      inputList = inputs
    } else if (isMLXArray(inputs) && this.#inputNames.length === 1) {
      inputList = [inputs]
    } else {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `fastMetalKernel.execute() inputs must be an array of ${this.#inputNames.length} MLXArray tensor(s)`
      )
    }

    if (inputList.length !== this.#inputNames.length) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `fastMetalKernel.execute() expected ${this.#inputNames.length} input tensor(s) matching [${this.#inputNames.join(', ')}], got ${inputList.length}`
      )
    }

    for (let i = 0; i < inputList.length; i++) {
      assertLiveArray(inputList[i], 'fastMetalKernel.execute')
    }

    if (!isPlainRecord(config)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'fastMetalKernel.execute() config must be a plain object with { outputShapes, outputDtypes, grid, threadgroup }'
      )
    }

    const expectedOutCount = this.#outputNames.length
    if (!Array.isArray(config.outputShapes) || config.outputShapes.length !== expectedOutCount) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `fastMetalKernel.execute() outputShapes must be an array of ${expectedOutCount} shape array(s) matching [${this.#outputNames.join(', ')}]`
      )
    }
    if (!Array.isArray(config.outputDtypes) || config.outputDtypes.length !== expectedOutCount) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `fastMetalKernel.execute() outputDtypes must be an array of ${expectedOutCount} DType string(s) matching [${this.#outputNames.join(', ')}]`
      )
    }

    const outputShapesInt32 = new Array(expectedOutCount)
    const outputDtypeCodes = new Int32Array(expectedOutCount)
    for (let i = 0; i < expectedOutCount; i++) {
      outputShapesInt32[i] = normalizeShape(config.outputShapes[i]).shapeInt32
      outputDtypeCodes[i] = resolveDTypeCode(config.outputDtypes[i])
    }

    const gridInt32 = normalizeDim3Tuple(config.grid, 'grid')
    const tgInt32 = normalizeDim3Tuple(config.threadgroup, 'threadgroup')
    const templateArgsNorm = normalizeTemplateArgs(config.templateArgs)

    let initValue = null
    if (config.initValue !== undefined && config.initValue !== null) {
      if (typeof config.initValue !== 'number' || !Number.isFinite(config.initValue)) {
        throw new MLXError(
          ERR_CODES.INVALID_ARG,
          `fastMetalKernel.execute() initValue must be a finite number or null, received ${String(config.initValue)}`
        )
      }
      initValue = config.initValue
    }

    const verbose = config.verbose === undefined ? false : config.verbose
    if (typeof verbose !== 'boolean') {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'fastMetalKernel.execute() verbose option must be a boolean'
      )
    }

    // Re-verify kernel and all input tensor handles AFTER config/templateArgs getters execute (TOCTOU defense)
    this.assertAvailable()
    const inputRefs = new Array(inputList.length)
    for (let i = 0; i < inputList.length; i++) {
      inputRefs[i] = liveRef(inputList[i], 'fastMetalKernel.execute')
    }

    let rawHandles
    try {
      rawHandles = driver.fastMetalKernelApply(
        this.#ref,
        inputRefs,
        outputShapesInt32,
        outputDtypeCodes,
        gridInt32,
        tgInt32,
        templateArgsNorm,
        initValue,
        verbose
      )
    } catch (err) {
      throw wrapNativeError(err, ERR_CODES.EVAL_FAILED)
    }

    const outputs = []
    try {
      for (let i = 0; i < rawHandles.length; i++) {
        outputs.push(new MLXArray(rawHandles[i]))
      }
      return outputs
    } catch (err) {
      for (const t of outputs) t.dispose()
      throw wrapNativeError(err, ERR_CODES.EVAL_FAILED)
    }
  }

  dispose () {
    if (this.#disposed || this.#ref === null) {
      return false
    }
    const ref = this.#ref
    this.#ref = null
    this.#disposed = true
    return Boolean(driver.freeMetalKernel(ref))
  }

  [Symbol.dispose] () {
    this.dispose()
  }
}

export function fastMetalKernel (spec) {
  if (!isPlainRecord(spec)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'fastMetalKernel() expects a configuration object { name, inputNames, outputNames, source, header?, ensureRowContiguous?, atomicOutputs? }'
    )
  }

  const { name, source } = spec
  if (typeof name !== 'string' || !MSL_IDENTIFIER_RE.test(name)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `fastMetalKernel() name must be a valid C/MSL identifier string, received ${String(name)}`
    )
  }

  const inputNames = normalizeIdentifierList(spec.inputNames, 'inputNames', true)
  const outputNames = normalizeIdentifierList(spec.outputNames, 'outputNames', false)
  for (let i = 0; i < outputNames.length; i++) {
    if (inputNames.includes(outputNames[i])) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `fastMetalKernel() identifier "${outputNames[i]}" cannot appear in both inputNames and outputNames`
      )
    }
  }

  if (typeof source !== 'string' || source.trim().length === 0 || source.includes('\0')) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'fastMetalKernel() source must be a non-empty Metal Shading Language body string without NUL bytes'
    )
  }

  const header = spec.header === undefined || spec.header === null ? '' : spec.header
  if (typeof header !== 'string' || header.includes('\0')) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'fastMetalKernel() header must be a string without NUL bytes'
    )
  }

  const ensureRowContiguous = spec.ensureRowContiguous === undefined ? true : spec.ensureRowContiguous
  if (typeof ensureRowContiguous !== 'boolean') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'fastMetalKernel() ensureRowContiguous must be a boolean'
    )
  }

  const atomicOutputs = spec.atomicOutputs === undefined ? false : spec.atomicOutputs
  if (typeof atomicOutputs !== 'boolean') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'fastMetalKernel() atomicOutputs must be a boolean'
    )
  }

  try {
    const ref = driver.fastMetalKernelNew(
      name,
      Array.from(inputNames),
      Array.from(outputNames),
      source,
      header,
      ensureRowContiguous,
      atomicOutputs
    )
    return new MLXMetalKernel(ref, { name, inputNames, outputNames })
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.INVALID_ARG)
  }
}
