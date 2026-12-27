import driver from '../driver.js'
import { MLXArray } from './array.js'
import { ERR_CODES, MLXError, wrapNativeError } from './errors.js'
import { add, assertLiveArray, transpose } from './ops.js'
import { tidy } from './tidy.js'

const INT32_MAX = 0x7fffffff
const FLOAT_DTYPES = new Set(['float16', 'bfloat16', 'float32'])

function assertConvOptions (options, fnName) {
  if (options === undefined || options === null) return {}
  if (typeof options !== 'object' || Array.isArray(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() options must be a plain object`)
  }
  return options
}

function assertFloatTensor (tensor, argName, fnName) {
  if (!FLOAT_DTYPES.has(tensor.dtype)) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `${fnName}() ${argName} must be a floating-point tensor (float16, bfloat16, float32), received "${tensor.dtype}"`
    )
  }
}

function parseSingleIntParam (value, defaultVal, minVal, paramName, fnName) {
  let raw = value === undefined ? defaultVal : value
  if ((Array.isArray(raw) || raw instanceof Int32Array) && raw.length === 1) {
    raw = raw[0]
  }
  if (typeof raw !== 'number' || !Number.isInteger(raw) || raw < minVal || raw > INT32_MAX) {
    const desc = minVal === 1 ? 'a positive integer' : 'a non-negative integer'
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${paramName} must be ${desc}, received ${String(value)}`
    )
  }
  return raw
}

function parsePairIntParam (value, defaultPair, minVal, paramName, fnName) {
  if (value === undefined) return defaultPair
  if (typeof value === 'number') {
    if (!Number.isInteger(value) || value < minVal || value > INT32_MAX) {
      const desc = minVal === 1 ? 'a positive integer' : 'a non-negative integer'
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `${fnName}() ${paramName} must be ${desc} or [h, w] pair, received ${String(value)}`
      )
    }
    return [value, value]
  }
  if ((Array.isArray(value) || value instanceof Int32Array) && value.length === 2) {
    const h = value[0]
    const w = value[1]
    if (
      typeof h !== 'number' || !Number.isInteger(h) || h < minVal || h > INT32_MAX ||
      typeof w !== 'number' || !Number.isInteger(w) || w < minVal || w > INT32_MAX
    ) {
      const desc = minVal === 1 ? 'positive integers' : 'non-negative integers'
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `${fnName}() ${paramName} [h, w] elements must be ${desc}, received [${String(h)}, ${String(w)}]`
      )
    }
    return [h, w]
  }
  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    `${fnName}() ${paramName} must be an integer or [h, w] 2-tuple`
  )
}

function validateConvChannelsAndGroups (cIn, cOut, wCinPerGroup, groups, fnName) {
  if (cIn <= 0 || cOut <= 0) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, `${fnName}() input and output channel counts must be >= 1`)
  }
  if (cIn % groups !== 0) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() input channels (${cIn}) must be divisible by groups (${groups})`
    )
  }
  if (cOut % groups !== 0) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() output channels (${cOut}) must be divisible by groups (${groups})`
    )
  }
  if (wCinPerGroup * groups !== cIn) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() weight input channels (${wCinPerGroup}) * groups (${groups}) must equal input channels (${cIn})`
    )
  }
}

function validateBias (bias, cOut, fnName) {
  if (bias === null || bias === undefined) return null
  assertLiveArray(bias, fnName)
  assertFloatTensor(bias, 'bias', fnName)
  const bShape = bias.shape
  if (bShape.length !== 1 || bShape[0] !== cOut) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() bias must be 1D with shape [${cOut}], got [${bShape.join(', ')}]`
    )
  }
  return bias
}

export function conv1d (input, weight, options = {}) {
  assertLiveArray(input, 'conv1d')
  assertLiveArray(weight, 'conv1d')
  assertFloatTensor(input, 'input', 'conv1d')
  assertFloatTensor(weight, 'weight', 'conv1d')

  const opts = assertConvOptions(options, 'conv1d')
  const layout = opts.layout === undefined ? 'NLC' : opts.layout
  if (layout !== 'NLC' && layout !== 'NCL') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `conv1d() layout must be "NLC" or "NCL", received "${String(layout)}"`
    )
  }

  const weightLayout = opts.weightLayout === undefined ? 'OKI' : opts.weightLayout
  if (weightLayout !== 'OKI' && weightLayout !== 'OIK') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `conv1d() weightLayout must be "OKI" or "OIK", received "${String(weightLayout)}"`
    )
  }

  const inShape = input.shape
  if (inShape.length !== 3) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `conv1d() expects a 3D input tensor (${layout === 'NLC' ? '[N, L, C_in]' : '[N, C_in, L]'}), got [${inShape.join(', ')}]`
    )
  }

  const wShape = weight.shape
  if (wShape.length !== 3) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `conv1d() expects a 3D weight tensor (${weightLayout === 'OKI' ? '[C_out, K, C_in/groups]' : '[C_out, C_in/groups, K]'}), got [${wShape.join(', ')}]`
    )
  }

  const stride = parseSingleIntParam(opts.stride, 1, 1, 'stride', 'conv1d')
  const padding = parseSingleIntParam(opts.padding, 0, 0, 'padding', 'conv1d')
  const dilation = parseSingleIntParam(opts.dilation, 1, 1, 'dilation', 'conv1d')
  const groups = parseSingleIntParam(opts.groups, 1, 1, 'groups', 'conv1d')

  const seqLen = layout === 'NLC' ? inShape[1] : inShape[2]
  const cIn = layout === 'NLC' ? inShape[2] : inShape[1]
  const cOut = wShape[0]
  const kernelSize = weightLayout === 'OKI' ? wShape[1] : wShape[2]
  const wCinPerGroup = weightLayout === 'OKI' ? wShape[2] : wShape[1]

  if (kernelSize <= 0) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, 'conv1d() weight kernel size must be >= 1')
  }
  validateConvChannelsAndGroups(cIn, cOut, wCinPerGroup, groups, 'conv1d')

  const effectiveK = 1 + dilation * (kernelSize - 1)
  const paddedLen = seqLen + 2 * padding
  if (paddedLen < effectiveK) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `conv1d() padded input length (${paddedLen}) is smaller than dilated kernel size (${effectiveK})`
    )
  }

  const bias = validateBias(opts.bias, cOut, 'conv1d')

  if (layout === 'NLC' && weightLayout === 'OKI' && bias === null) {
    try {
      return new MLXArray(driver.conv1d(input.ref, weight.ref, stride, padding, dilation, groups))
    } catch (err) {
      throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
    }
  }

  return tidy(() => {
    const xNlc = layout === 'NCL' ? transpose(input, [0, 2, 1]) : input
    const wOki = weightLayout === 'OIK' ? transpose(weight, [0, 2, 1]) : weight
    let out
    try {
      out = new MLXArray(driver.conv1d(xNlc.ref, wOki.ref, stride, padding, dilation, groups))
    } catch (err) {
      throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
    }
    if (bias !== null) {
      out = add(out, bias)
    }
    return layout === 'NCL' ? transpose(out, [0, 2, 1]) : out
  })
}

export function conv2d (input, weight, options = {}) {
  assertLiveArray(input, 'conv2d')
  assertLiveArray(weight, 'conv2d')
  assertFloatTensor(input, 'input', 'conv2d')
  assertFloatTensor(weight, 'weight', 'conv2d')

  const opts = assertConvOptions(options, 'conv2d')
  const layout = opts.layout === undefined ? 'NHWC' : opts.layout
  if (layout !== 'NHWC' && layout !== 'NCHW') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `conv2d() layout must be "NHWC" or "NCHW", received "${String(layout)}"`
    )
  }

  const weightLayout = opts.weightLayout === undefined ? 'OHWI' : opts.weightLayout
  if (weightLayout !== 'OHWI' && weightLayout !== 'OIHW') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `conv2d() weightLayout must be "OHWI" or "OIHW", received "${String(weightLayout)}"`
    )
  }

  const inShape = input.shape
  if (inShape.length !== 4) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `conv2d() expects a 4D input tensor (${layout === 'NHWC' ? '[N, H, W, C_in]' : '[N, C_in, H, W]'}), got [${inShape.join(', ')}]`
    )
  }

  const wShape = weight.shape
  if (wShape.length !== 4) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `conv2d() expects a 4D weight tensor (${weightLayout === 'OHWI' ? '[C_out, Kh, Kw, C_in/groups]' : '[C_out, C_in/groups, Kh, Kw]'}), got [${wShape.join(', ')}]`
    )
  }

  const [strideH, strideW] = parsePairIntParam(opts.stride, [1, 1], 1, 'stride', 'conv2d')
  const [padH, padW] = parsePairIntParam(opts.padding, [0, 0], 0, 'padding', 'conv2d')
  const [dilH, dilW] = parsePairIntParam(opts.dilation, [1, 1], 1, 'dilation', 'conv2d')
  const groups = parseSingleIntParam(opts.groups, 1, 1, 'groups', 'conv2d')

  const inH = layout === 'NHWC' ? inShape[1] : inShape[2]
  const inW = layout === 'NHWC' ? inShape[2] : inShape[3]
  const cIn = layout === 'NHWC' ? inShape[3] : inShape[1]

  const cOut = wShape[0]
  const kH = weightLayout === 'OHWI' ? wShape[1] : wShape[2]
  const kW = weightLayout === 'OHWI' ? wShape[2] : wShape[3]
  const wCinPerGroup = weightLayout === 'OHWI' ? wShape[3] : wShape[1]

  if (kH <= 0 || kW <= 0) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, 'conv2d() weight spatial kernel dimensions must be >= 1')
  }
  validateConvChannelsAndGroups(cIn, cOut, wCinPerGroup, groups, 'conv2d')

  const effKh = 1 + dilH * (kH - 1)
  const effKw = 1 + dilW * (kW - 1)
  const paddedH = inH + 2 * padH
  const paddedW = inW + 2 * padW
  if (paddedH < effKh || paddedW < effKw) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `conv2d() padded spatial shape [${paddedH}, ${paddedW}] is smaller than dilated kernel [${effKh}, ${effKw}]`
    )
  }

  const bias = validateBias(opts.bias, cOut, 'conv2d')

  if (layout === 'NHWC' && weightLayout === 'OHWI' && bias === null) {
    try {
      return new MLXArray(
        driver.conv2d(input.ref, weight.ref, strideH, strideW, padH, padW, dilH, dilW, groups)
      )
    } catch (err) {
      throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
    }
  }

  return tidy(() => {
    const xNhwc = layout === 'NCHW' ? transpose(input, [0, 2, 3, 1]) : input
    const wOhwi = weightLayout === 'OIHW' ? transpose(weight, [0, 2, 3, 1]) : weight
    let out
    try {
      out = new MLXArray(
        driver.conv2d(xNhwc.ref, wOhwi.ref, strideH, strideW, padH, padW, dilH, dilW, groups)
      )
    } catch (err) {
      throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
    }
    if (bias !== null) {
      out = add(out, bias)
    }
    return layout === 'NCHW' ? transpose(out, [0, 3, 1, 2]) : out
  })
}
