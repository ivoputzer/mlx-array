import driver from '../driver.js'
import {
  assert1dFloatParam,
  assertFloatArray,
  assertIntInRange,
  assertLiveArray,
  callNativeArray,
  ensurePlainOptions,
  INT32_MAX,
  isAxisArray,
  liveRef
} from './_internal.js'
import { ERR_CODES, MLXError } from './errors.js'
import { add, broadcastTo, contiguous, reshape, transpose } from './ops.js'
import { tidy } from './tidy.js'

const LAYOUTS_1D = new Set(['NLC', 'NCL'])
const LAYOUTS_2D = new Set(['NHWC', 'NCHW'])
const WLAYOUTS_1D = new Set(['OKI', 'OIK'])
const WLAYOUTS_2D = new Set(['OHWI', 'OIHW'])
const WLAYOUTS_T1D = new Set(['OKI', 'OIK', 'IOK'])
const WLAYOUTS_T2D = new Set(['OHWI', 'OIHW', 'IOHW'])

function parseSingleIntParam (value, defaultVal, minVal, paramName, fnName) {
  let raw = value === undefined ? defaultVal : value
  if (isAxisArray(raw) && raw.length === 1) raw = raw[0]
  return assertIntInRange(raw, minVal, INT32_MAX, ERR_CODES.INVALID_ARG, fnName, paramName)
}

function parsePairIntParam (value, defaultPair, minVal, paramName, fnName) {
  if (value === undefined) return defaultPair
  if (typeof value === 'number') {
    const v = assertIntInRange(value, minVal, INT32_MAX, ERR_CODES.INVALID_ARG, fnName, paramName)
    return [v, v]
  }
  if (isAxisArray(value) && value.length === 2) {
    return [
      assertIntInRange(value[0], minVal, INT32_MAX, ERR_CODES.INVALID_ARG, fnName, `${paramName}[0]`),
      assertIntInRange(value[1], minVal, INT32_MAX, ERR_CODES.INVALID_ARG, fnName, `${paramName}[1]`)
    ]
  }
  throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() ${paramName} must be an integer or [h, w] 2-tuple`)
}

function validateConvHeader (
  input,
  weight,
  options,
  expectedRank,
  allowedLayouts,
  defaultLayout,
  allowedWeightLayouts,
  defaultWeightLayout,
  fnName
) {
  assertLiveArray(input, fnName)
  assertLiveArray(weight, fnName)
  assertFloatArray(input, fnName, 'input')
  assertFloatArray(weight, fnName, 'weight')

  const opts = ensurePlainOptions(options, fnName)
  const layout = opts.layout === undefined ? defaultLayout : opts.layout
  if (!allowedLayouts.has(layout)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() layout must be one of [${Array.from(allowedLayouts).join(', ')}], received "${String(layout)}"`
    )
  }

  const weightLayout = opts.weightLayout === undefined ? defaultWeightLayout : opts.weightLayout
  if (!allowedWeightLayouts.has(weightLayout)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() weightLayout must be one of [${Array.from(allowedWeightLayouts).join(', ')}], received "${String(weightLayout)}"`
    )
  }

  const inShape = input.shape
  if (inShape.length !== expectedRank) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, `${fnName}() expects a ${expectedRank}D input tensor, got [${inShape.join(', ')}]`)
  }
  const wShape = weight.shape
  if (wShape.length !== expectedRank) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, `${fnName}() expects a ${expectedRank}D weight tensor, got [${wShape.join(', ')}]`)
  }

  return { opts, layout, weightLayout, inShape, wShape }
}

function validateConvChannelsAndGroups (cIn, cOut, wCinPerGroup, groups, fnName) {
  if (cIn <= 0 || cOut <= 0) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, `${fnName}() input and output channel counts must be >= 1`)
  }
  if (cIn % groups !== 0 || cOut % groups !== 0 || wCinPerGroup * groups !== cIn) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() incompatible channels/groups (cIn=${cIn}, cOut=${cOut}, wCinPerGroup=${wCinPerGroup}, groups=${groups})`
    )
  }
}

function assertConvSpatialAxis (inDim, kDim, pad, dil, fnName) {
  if (kDim <= 0) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, `${fnName}() weight spatial kernel dimensions must be >= 1`)
  }
  const effK = 1n + BigInt(dil) * BigInt(kDim - 1)
  const padded = BigInt(inDim) + 2n * BigInt(pad)
  if (effK > BigInt(INT32_MAX) || padded > BigInt(INT32_MAX) || padded < effK) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, `${fnName}() padded spatial size (${padded}) and dilated kernel (${effK}) are invalid`)
  }
}

function assertConvTransposeSpatialAxis (inDim, kDim, stride, pad, dil, outPad, fnName) {
  const maxOutPad = Math.max(stride, dil)
  if (outPad >= maxOutPad) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() outputPadding (${outPad}) must be smaller than max(stride, dilation) (${maxOutPad})`
    )
  }
  if (inDim <= 0 || kDim <= 0) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, `${fnName}() input and weight spatial dimensions must be >= 1`)
  }
  const outDim = BigInt(inDim - 1) * BigInt(stride) - 2n * BigInt(pad) + BigInt(dil) * BigInt(kDim - 1) + BigInt(outPad) + 1n
  if (outDim <= 0n || outDim > BigInt(INT32_MAX)) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, `${fnName}() computed output dimension (${outDim}) must be in [1, ${INT32_MAX}]`)
  }
}

function resolveTransposedWeightDims (wShape, weightLayout, nativeTag, oikTag, cIn, groups, fnName) {
  const spatial = weightLayout === nativeTag ? wShape.slice(1, -1) : wShape.slice(2)
  if (weightLayout === nativeTag) {
    return { cOut: wShape[0], wCinPerGroup: wShape[wShape.length - 1], spatial }
  }
  if (weightLayout === oikTag) {
    return { cOut: wShape[0], wCinPerGroup: wShape[1], spatial }
  }
  if (wShape[0] !== cIn || cIn <= 0 || cIn % groups !== 0) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() ${weightLayout} weight leading dimension (${wShape[0]}) must equal input channels (${cIn}) divisible by groups (${groups})`
    )
  }
  return { cOut: wShape[1] * groups, wCinPerGroup: cIn / groups, spatial }
}

function runConvExecution (input, weight, bias, isChannelFirst, isNativeWeight, convertWeightFn, fnName, callDriverFn) {
  assertLiveArray(input, fnName)
  assertLiveArray(weight, fnName)
  if (!isChannelFirst && isNativeWeight && bias === null) {
    return callNativeArray(() => callDriverFn(liveRef(input, fnName), liveRef(weight, fnName)), ERR_CODES.SHAPE_MISMATCH)
  }
  const toLastPerm = input.ndim === 3 ? [0, 2, 1] : [0, 2, 3, 1]
  const toFirstPerm = input.ndim === 3 ? [0, 2, 1] : [0, 3, 1, 2]
  return tidy(() => {
    const xLast = isChannelFirst ? transpose(input, toLastPerm) : input
    const wNative = isNativeWeight ? weight : convertWeightFn(weight)
    let out = callNativeArray(() => callDriverFn(xLast.ref, wNative.ref), ERR_CODES.SHAPE_MISMATCH)
    if (bias !== null) out = add(out, bias)
    return isChannelFirst ? transpose(out, toFirstPerm) : out
  })
}

export function conv1d (input, weight, options = {}) {
  const { opts, layout, weightLayout, inShape, wShape } = validateConvHeader(
    input, weight, options, 3, LAYOUTS_1D, 'NLC', WLAYOUTS_1D, 'OKI', 'conv1d'
  )
  const stride = parseSingleIntParam(opts.stride, 1, 1, 'stride', 'conv1d')
  const padding = parseSingleIntParam(opts.padding, 0, 0, 'padding', 'conv1d')
  const dilation = parseSingleIntParam(opts.dilation, 1, 1, 'dilation', 'conv1d')
  const groups = parseSingleIntParam(opts.groups, 1, 1, 'groups', 'conv1d')

  const isNcl = layout === 'NCL'
  const seqLen = isNcl ? inShape[2] : inShape[1]
  const cIn = isNcl ? inShape[1] : inShape[2]
  const cOut = wShape[0]
  const kernelSize = weightLayout === 'OKI' ? wShape[1] : wShape[2]
  const wCinPerGroup = weightLayout === 'OKI' ? wShape[2] : wShape[1]

  assertConvSpatialAxis(seqLen, kernelSize, padding, dilation, 'conv1d')
  validateConvChannelsAndGroups(cIn, cOut, wCinPerGroup, groups, 'conv1d')
  const bias = assert1dFloatParam(opts.bias, cOut, 'conv1d', 'bias')

  return runConvExecution(
    input, weight, bias, isNcl, weightLayout === 'OKI',
    w => transpose(w, [0, 2, 1]),
    'conv1d',
    (xRef, wRef) => driver.conv1d(xRef, wRef, stride, padding, dilation, groups)
  )
}

export function conv2d (input, weight, options = {}) {
  const { opts, layout, weightLayout, inShape, wShape } = validateConvHeader(
    input, weight, options, 4, LAYOUTS_2D, 'NHWC', WLAYOUTS_2D, 'OHWI', 'conv2d'
  )
  const [strideH, strideW] = parsePairIntParam(opts.stride, [1, 1], 1, 'stride', 'conv2d')
  const [padH, padW] = parsePairIntParam(opts.padding, [0, 0], 0, 'padding', 'conv2d')
  const [dilH, dilW] = parsePairIntParam(opts.dilation, [1, 1], 1, 'dilation', 'conv2d')
  const groups = parseSingleIntParam(opts.groups, 1, 1, 'groups', 'conv2d')

  const isNchw = layout === 'NCHW'
  const inH = isNchw ? inShape[2] : inShape[1]
  const inW = isNchw ? inShape[3] : inShape[2]
  const cIn = isNchw ? inShape[1] : inShape[3]
  const cOut = wShape[0]
  const kH = weightLayout === 'OHWI' ? wShape[1] : wShape[2]
  const kW = weightLayout === 'OHWI' ? wShape[2] : wShape[3]
  const wCinPerGroup = weightLayout === 'OHWI' ? wShape[3] : wShape[1]

  assertConvSpatialAxis(inH, kH, padH, dilH, 'conv2d')
  assertConvSpatialAxis(inW, kW, padW, dilW, 'conv2d')
  validateConvChannelsAndGroups(cIn, cOut, wCinPerGroup, groups, 'conv2d')
  const bias = assert1dFloatParam(opts.bias, cOut, 'conv2d', 'bias')

  return runConvExecution(
    input, weight, bias, isNchw, weightLayout === 'OHWI',
    w => transpose(w, [0, 2, 3, 1]),
    'conv2d',
    (xRef, wRef) => driver.conv2d(xRef, wRef, strideH, strideW, padH, padW, dilH, dilW, groups)
  )
}

export function convTranspose1d (input, weight, options = {}) {
  const { opts, layout, weightLayout, inShape, wShape } = validateConvHeader(
    input, weight, options, 3, LAYOUTS_1D, 'NLC', WLAYOUTS_T1D, 'OKI', 'convTranspose1d'
  )
  const stride = parseSingleIntParam(opts.stride, 1, 1, 'stride', 'convTranspose1d')
  const padding = parseSingleIntParam(opts.padding, 0, 0, 'padding', 'convTranspose1d')
  const dilation = parseSingleIntParam(opts.dilation, 1, 1, 'dilation', 'convTranspose1d')
  const outputPadding = parseSingleIntParam(opts.outputPadding, 0, 0, 'outputPadding', 'convTranspose1d')
  const groups = parseSingleIntParam(opts.groups, 1, 1, 'groups', 'convTranspose1d')

  const isNcl = layout === 'NCL'
  const seqLen = isNcl ? inShape[2] : inShape[1]
  const cIn = isNcl ? inShape[1] : inShape[2]
  const { cOut, wCinPerGroup, spatial: [kernelSize] } = resolveTransposedWeightDims(
    wShape, weightLayout, 'OKI', 'OIK', cIn, groups, 'convTranspose1d'
  )

  assertConvTransposeSpatialAxis(seqLen, kernelSize, stride, padding, dilation, outputPadding, 'convTranspose1d')
  validateConvChannelsAndGroups(cIn, cOut, wCinPerGroup, groups, 'convTranspose1d')
  const bias = assert1dFloatParam(opts.bias, cOut, 'convTranspose1d', 'bias')

  return runConvExecution(
    input, weight, bias, isNcl, weightLayout === 'OKI',
    w => {
      if (weightLayout === 'OIK') return transpose(w, [0, 2, 1])
      if (groups === 1) return transpose(w, [1, 2, 0])
      const grouped = reshape(w, [groups, wCinPerGroup, cOut / groups, kernelSize])
      return reshape(contiguous(transpose(grouped, [0, 2, 3, 1])), [cOut, kernelSize, wCinPerGroup])
    },
    'convTranspose1d',
    (xRef, wRef) => driver.convTranspose1d(xRef, wRef, stride, padding, dilation, outputPadding, groups)
  )
}

export function convTranspose2d (input, weight, options = {}) {
  const { opts, layout, weightLayout, inShape, wShape } = validateConvHeader(
    input, weight, options, 4, LAYOUTS_2D, 'NHWC', WLAYOUTS_T2D, 'OHWI', 'convTranspose2d'
  )
  const [strideH, strideW] = parsePairIntParam(opts.stride, [1, 1], 1, 'stride', 'convTranspose2d')
  const [padH, padW] = parsePairIntParam(opts.padding, [0, 0], 0, 'padding', 'convTranspose2d')
  const [dilH, dilW] = parsePairIntParam(opts.dilation, [1, 1], 1, 'dilation', 'convTranspose2d')
  const [outPadH, outPadW] = parsePairIntParam(opts.outputPadding, [0, 0], 0, 'outputPadding', 'convTranspose2d')
  const groups = parseSingleIntParam(opts.groups, 1, 1, 'groups', 'convTranspose2d')

  const isNchw = layout === 'NCHW'
  const inH = isNchw ? inShape[2] : inShape[1]
  const inW = isNchw ? inShape[3] : inShape[2]
  const cIn = isNchw ? inShape[1] : inShape[3]
  const { cOut, wCinPerGroup, spatial: [kH, kW] } = resolveTransposedWeightDims(
    wShape, weightLayout, 'OHWI', 'OIHW', cIn, groups, 'convTranspose2d'
  )

  assertConvTransposeSpatialAxis(inH, kH, strideH, padH, dilH, outPadH, 'convTranspose2d')
  assertConvTransposeSpatialAxis(inW, kW, strideW, padW, dilW, outPadW, 'convTranspose2d')
  validateConvChannelsAndGroups(cIn, cOut, wCinPerGroup, groups, 'convTranspose2d')
  const bias = assert1dFloatParam(opts.bias, cOut, 'convTranspose2d', 'bias')

  return runConvExecution(
    input, weight, bias, isNchw, weightLayout === 'OHWI',
    w => {
      if (weightLayout === 'OIHW') return transpose(w, [0, 2, 3, 1])
      if (groups === 1) return transpose(w, [1, 2, 3, 0])
      const grouped = reshape(w, [groups, wCinPerGroup, cOut / groups, kH, kW])
      return reshape(contiguous(transpose(grouped, [0, 2, 3, 4, 1])), [cOut, kH, kW, wCinPerGroup])
    },
    'convTranspose2d',
    (xRef, wRef) => driver.convTranspose2d(xRef, wRef, strideH, strideW, padH, padW, dilH, dilW, outPadH, outPadW, groups)
  )
}

export function upsampleNearest2d (input, options = {}) {
  assertLiveArray(input, 'upsampleNearest2d')
  const opts = ensurePlainOptions(options, 'upsampleNearest2d')
  const layout = opts.layout === undefined ? 'NHWC' : opts.layout
  if (!LAYOUTS_2D.has(layout)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `upsampleNearest2d() layout must be "NHWC" or "NCHW", received "${String(layout)}"`
    )
  }

  const inShape = input.shape
  if (inShape.length !== 4) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `upsampleNearest2d() expects a 4D input tensor (${layout === 'NHWC' ? '[N, H, W, C]' : '[N, C, H, W]'}), got [${inShape.join(', ')}]`
    )
  }

  const [scaleH, scaleW] = parsePairIntParam(opts.scaleFactor, [2, 2], 1, 'scaleFactor', 'upsampleNearest2d')
  const inH = layout === 'NHWC' ? inShape[1] : inShape[2]
  const inW = layout === 'NHWC' ? inShape[2] : inShape[3]
  const channels = layout === 'NHWC' ? inShape[3] : inShape[1]
  if (inH <= 0 || inW <= 0 || channels <= 0) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `upsampleNearest2d() spatial and channel dimensions must be >= 1, got [${inShape.join(', ')}]`
    )
  }
  if (BigInt(inH) * BigInt(scaleH) > BigInt(INT32_MAX) || BigInt(inW) * BigInt(scaleW) > BigInt(INT32_MAX)) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, 'upsampleNearest2d() output spatial dimensions overflow int32')
  }

  assertLiveArray(input, 'upsampleNearest2d')
  return tidy(() => {
    if (scaleH === 1 && scaleW === 1) return contiguous(input)
    if (layout === 'NHWC') {
      const [n, h, w, c] = inShape
      return reshape(broadcastTo(reshape(input, [n, h, 1, w, 1, c]), [n, h, scaleH, w, scaleW, c]), [n, h * scaleH, w * scaleW, c])
    }
    const [n, c, h, w] = inShape
    return reshape(broadcastTo(reshape(input, [n, c, h, 1, w, 1]), [n, c, h, scaleH, w, scaleW]), [n, c, h * scaleH, w * scaleW])
  })
}
