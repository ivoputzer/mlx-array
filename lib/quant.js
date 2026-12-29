import driver from '../driver.js'
import { MLXArray } from './array.js'
import {
  assertFloatArray,
  assertIntInRange,
  assertLiveArray,
  callNative,
  callNativeArray,
  ensurePlainOptions,
  FLOAT_DTYPES,
  INT32_MAX,
  INTEGER_DTYPES,
  isPlainObject,
  liveRef,
  resolveBoolOption,
  shapesEqual
} from './_internal.js'
import { array } from './create.js'
import { resolveDType, resolveDTypeCode } from './dtype.js'
import { ERR_CODES, MLXError, wrapNativeError } from './errors.js'
import { isMLXArray } from './tidy.js'

const AFFINE_GROUP_SIZES = new Set([32, 64, 128])
const AFFINE_BITS = new Set([1, 2, 3, 4, 5, 6, 8])
const QUANT_MODES = new Set(['affine', 'mxfp4', 'mxfp8', 'nvfp4'])

const DEQUANT_OPTION_KEYS = new Set(['groupSize', 'bits', 'dtype', 'mode', 'biases'])
const QMM_OPTION_KEYS = new Set(['transpose', 'groupSize', 'bits', 'mode', 'biases'])
const GATHER_QMM_OPTION_KEYS = new Set([
  'transpose',
  'groupSize',
  'bits',
  'mode',
  'biases',
  'lhsIndices',
  'rhsIndices',
  'globalScale',
  'sortedIndices'
])

function resolveQuantParams (options, fnName) {
  const opts = ensurePlainOptions(options, fnName)
  const mode = opts.mode === undefined ? 'affine' : opts.mode
  if (typeof mode !== 'string' || !QUANT_MODES.has(mode)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() mode must be one of "affine", "mxfp4", "mxfp8", or "nvfp4", received "${String(mode)}"`
    )
  }

  let defaultGroupSize = 64
  let defaultBits = 4
  if (mode === 'mxfp4') {
    defaultGroupSize = 32
    defaultBits = 4
  } else if (mode === 'mxfp8') {
    defaultGroupSize = 32
    defaultBits = 8
  } else if (mode === 'nvfp4') {
    defaultGroupSize = 16
    defaultBits = 4
  }

  const groupSize = assertIntInRange(
    opts.groupSize === undefined ? defaultGroupSize : opts.groupSize,
    1,
    INT32_MAX,
    ERR_CODES.INVALID_ARG,
    fnName,
    'groupSize'
  )
  const bits = assertIntInRange(
    opts.bits === undefined ? defaultBits : opts.bits,
    1,
    INT32_MAX,
    ERR_CODES.INVALID_ARG,
    fnName,
    'bits'
  )

  if (mode === 'affine') {
    if (!AFFINE_GROUP_SIZES.has(groupSize)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `${fnName}() affine groupSize must be 32, 64, or 128, received ${groupSize}`
      )
    }
    if (!AFFINE_BITS.has(bits)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `${fnName}() affine bits must be one of 1, 2, 3, 4, 5, 6, or 8, received ${bits}`
      )
    }
  } else if (groupSize !== defaultGroupSize || bits !== defaultBits) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() mode "${mode}" requires groupSize=${defaultGroupSize} and bits=${defaultBits}, received groupSize=${groupSize}, bits=${bits}`
    )
  }

  return { groupSize, bits, mode, opts }
}

function splitBiasesAndOptions (biasesOrOptions, maybeOptions, hasMaybeOptions, allowedKeys, fnName) {
  if (biasesOrOptions === null) {
    return { biases: null, options: maybeOptions }
  }
  if (isMLXArray(biasesOrOptions)) {
    biasesOrOptions.assertAvailable()
    return { biases: biasesOrOptions, options: maybeOptions }
  }
  if (!hasMaybeOptions && isPlainObject(biasesOrOptions)) {
    const keys = Object.keys(biasesOrOptions)
    if (keys.length === 0 || keys.every(k => allowedKeys.has(k))) {
      const optBiases = biasesOrOptions.biases === undefined ? null : biasesOrOptions.biases
      if (optBiases !== null) {
        assertLiveArray(optBiases, fnName)
      }
      return { biases: optBiases, options: biasesOrOptions }
    }
  }
  throw new MLXError(
    ERR_CODES.INVALID_RESOURCE,
    `${fnName}() biases must be an MLXArray instance, null, or an options object`
  )
}

function validateQuantizedTensors (weights, scales, biases, groupSize, bits, mode, fnName) {
  if (weights.dtype !== 'uint32') {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `${fnName}() quantized weights must have dtype "uint32", received "${weights.dtype}"`
    )
  }
  const wShape = weights.shape
  const sShape = scales.shape
  if (wShape.length < 2) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() quantized weights must be at least 2D, got [${wShape.join(', ')}]`
    )
  }
  if (sShape.length !== wShape.length) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() scales rank (${sShape.length}) must match weights rank (${wShape.length})`
    )
  }
  for (let i = 0; i < wShape.length - 1; i++) {
    if (wShape[i] !== sShape[i]) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `${fnName}() scales shape [${sShape.join(', ')}] does not match weights leading shape [${wShape.join(', ')}]`
      )
    }
  }

  if (mode === 'affine') {
    if (biases === null) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `${fnName}() requires a biases tensor when mode is "affine"`
      )
    }
    if (!FLOAT_DTYPES.has(scales.dtype) || !FLOAT_DTYPES.has(biases.dtype)) {
      throw new MLXError(
        ERR_CODES.INVALID_DTYPE,
        `${fnName}() affine scales and biases must have floating-point dtypes, got "${scales.dtype}" and "${biases.dtype}"`
      )
    }
    const bShape = biases.shape
    if (!shapesEqual(bShape, sShape)) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `${fnName}() biases shape [${bShape.join(', ')}] must match scales shape [${sShape.join(', ')}]`
      )
    }
  } else {
    if (biases !== null) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `${fnName}() biases must be null when mode is "${mode}"`
      )
    }
    if (scales.dtype !== 'uint8') {
      throw new MLXError(
        ERR_CODES.INVALID_DTYPE,
        `${fnName}() scales must have dtype "uint8" for mode "${mode}", received "${scales.dtype}"`
      )
    }
  }

  const unpackedCols = (wShape[wShape.length - 1] * 32) / bits
  const expectedCols = sShape[sShape.length - 1] * groupSize
  if (unpackedCols !== expectedCols) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() packed weights shape [${wShape.join(', ')}] and scales shape [${sShape.join(', ')}] are incompatible with groupSize=${groupSize}, bits=${bits}`
    )
  }

  return { wShape, unpackedCols }
}

export function quantize (w, options = {}) {
  assertLiveArray(w, 'quantize')
  assertFloatArray(w, 'quantize', 'weight tensor')
  const wShape = w.shape
  if (wShape.length < 2) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `quantize() weight tensor must be at least 2D, got [${wShape.join(', ')}]`
    )
  }

  const { groupSize, bits, mode } = resolveQuantParams(options, 'quantize')
  const lastDim = wShape[wShape.length - 1]
  if (lastDim === 0 || lastDim % groupSize !== 0) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `quantize() last dimension (${lastDim}) must be positive and divisible by groupSize (${groupSize})`
    )
  }

  return callNative(() => {
    const raw = driver.quantize(liveRef(w, 'quantize'), groupSize, bits, mode)
    return {
      weights: new MLXArray(raw[0]),
      scales: new MLXArray(raw[1]),
      biases: raw[2] != null ? new MLXArray(raw[2]) : null
    }
  }, ERR_CODES.SHAPE_MISMATCH)
}

export function dequantize (weights, scales, biases = null, options) {
  assertLiveArray(weights, 'dequantize')
  assertLiveArray(scales, 'dequantize')

  const hasFourthArg = arguments.length >= 4 && options !== undefined
  const { biases: resolvedBiases, options: resolvedOptions } = splitBiasesAndOptions(
    biases,
    options,
    hasFourthArg,
    DEQUANT_OPTION_KEYS,
    'dequantize'
  )

  const { groupSize, bits, mode, opts } = resolveQuantParams(resolvedOptions, 'dequantize')
  validateQuantizedTensors(weights, scales, resolvedBiases, groupSize, bits, mode, 'dequantize')

  let dtypeCode = null
  if (opts.dtype !== null) {
    const rawDtype = opts.dtype === undefined ? 'float16' : opts.dtype
    const resolvedDtype = resolveDType(rawDtype)
    if (!FLOAT_DTYPES.has(resolvedDtype)) {
      throw new MLXError(
        ERR_CODES.INVALID_DTYPE,
        `dequantize() target dtype must be float16, bfloat16, or float32, received "${resolvedDtype}"`
      )
    }
    dtypeCode = resolveDTypeCode(resolvedDtype)
  }

  return callNativeArray(
    () =>
      driver.dequantize(
        liveRef(weights, 'dequantize'),
        liveRef(scales, 'dequantize'),
        resolvedBiases ? liveRef(resolvedBiases, 'dequantize') : null,
        groupSize,
        bits,
        dtypeCode,
        mode
      ),
    ERR_CODES.SHAPE_MISMATCH
  )
}

function prepareQuantMatmul (x, weights, scales, biases, options, hasFifthArg, allowedKeys, fnName) {
  assertLiveArray(x, fnName)
  assertLiveArray(weights, fnName)
  assertLiveArray(scales, fnName)
  assertFloatArray(x, fnName, 'input tensor x')

  const xShape = x.shape
  if (xShape.length < 1) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, `${fnName}() input tensor x must be at least 1D`)
  }

  const { biases: resolvedBiases, options: resolvedOptions } = splitBiasesAndOptions(
    biases,
    options,
    hasFifthArg,
    allowedKeys,
    fnName
  )

  const { groupSize, bits, mode, opts } = resolveQuantParams(resolvedOptions, fnName)
  const transpose = resolveBoolOption(opts.transpose, true, fnName, 'transpose')
  const { wShape, unpackedCols } = validateQuantizedTensors(
    weights,
    scales,
    resolvedBiases,
    groupSize,
    bits,
    mode,
    fnName
  )

  const wInner = transpose ? unpackedCols : wShape[wShape.length - 2]
  const xInner = xShape[xShape.length - 1]
  if (xInner !== wInner) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() inner dimension mismatch: x last dim (${xInner}) !== expanded weight inner dim (${wInner}) with transpose=${transpose}`
    )
  }

  return { xShape, resolvedBiases, groupSize, bits, mode, opts, transpose }
}

export function quantizedMatmul (x, weights, scales, biases = null, options) {
  const { resolvedBiases, groupSize, bits, mode, transpose } = prepareQuantMatmul(
    x,
    weights,
    scales,
    biases,
    options,
    arguments.length >= 5 && options !== undefined,
    QMM_OPTION_KEYS,
    'quantizedMatmul'
  )

  return callNativeArray(
    () =>
      driver.quantizedMatmul(
        liveRef(x, 'quantizedMatmul'),
        liveRef(weights, 'quantizedMatmul'),
        liveRef(scales, 'quantizedMatmul'),
        resolvedBiases ? liveRef(resolvedBiases, 'quantizedMatmul') : null,
        transpose,
        groupSize,
        bits,
        mode
      ),
    ERR_CODES.SHAPE_MISMATCH
  )
}

function assertIntegerIndexLeaves (node, paramName) {
  if (Array.isArray(node)) {
    for (let i = 0; i < node.length; i++) {
      assertIntegerIndexLeaves(node[i], paramName)
    }
    return
  }
  if (typeof node === 'bigint') return
  if (typeof node === 'number' && Number.isInteger(node) && node >= 0) return
  throw new MLXError(
    ERR_CODES.INVALID_DTYPE,
    `gatherQmm() ${paramName} array must contain only non-negative integers, received ${String(node)}`
  )
}

function coerceOptionalGatherIndices (raw, paramName) {
  if (raw === undefined || raw === null) {
    return { tensor: null, owns: false }
  }
  if (isMLXArray(raw)) {
    raw.assertAvailable()
    if (!INTEGER_DTYPES.has(raw.dtype)) {
      throw new MLXError(
        ERR_CODES.INVALID_DTYPE,
        `gatherQmm() ${paramName} tensor must have an integer dtype, received "${raw.dtype}"`
      )
    }
    return { tensor: raw, owns: false }
  }
  if (Array.isArray(raw)) {
    assertIntegerIndexLeaves(raw, paramName)
    return { tensor: array(raw, { dtype: 'uint32' }), owns: true }
  }
  if (
    raw instanceof Uint32Array ||
    raw instanceof Int32Array ||
    raw instanceof Uint16Array ||
    raw instanceof Int16Array ||
    raw instanceof Uint8Array ||
    raw instanceof Int8Array ||
    raw instanceof BigInt64Array
  ) {
    return { tensor: array(raw), owns: true }
  }
  if (ArrayBuffer.isView(raw)) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `gatherQmm() ${paramName} TypedArray must have an integer element type`
    )
  }
  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    `gatherQmm() ${paramName} must be an integer MLXArray, integer TypedArray, nested integer array, or null`
  )
}

export function gatherQmm (x, weights, scales, biases = null, options) {
  const { xShape, resolvedBiases, groupSize, bits, mode, opts, transpose } = prepareQuantMatmul(
    x,
    weights,
    scales,
    biases,
    options,
    arguments.length >= 5 && options !== undefined,
    GATHER_QMM_OPTION_KEYS,
    'gatherQmm'
  )
  const sortedIndices = resolveBoolOption(opts.sortedIndices, false, 'gatherQmm', 'sortedIndices')

  let globalScaleTensor = null
  if (opts.globalScale !== undefined && opts.globalScale !== null) {
    assertLiveArray(opts.globalScale, 'gatherQmm')
    if (mode !== 'nvfp4') {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `gatherQmm() globalScale is only supported for mode "nvfp4", received mode "${mode}"`
      )
    }
    if (opts.globalScale.dtype !== 'float32') {
      throw new MLXError(
        ERR_CODES.INVALID_DTYPE,
        `gatherQmm() globalScale must have dtype "float32", received "${opts.globalScale.dtype}"`
      )
    }
    globalScaleTensor = opts.globalScale
  }

  let lhsWrap = null
  let rhsWrap = null
  let out
  try {
    lhsWrap = coerceOptionalGatherIndices(opts.lhsIndices, 'lhsIndices')
    rhsWrap = coerceOptionalGatherIndices(opts.rhsIndices, 'rhsIndices')

    const hasIndices = lhsWrap.tensor !== null || rhsWrap.tensor !== null
    if (!hasIndices && globalScaleTensor !== null) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'gatherQmm() globalScale is not supported when both lhsIndices and rhsIndices are null'
      )
    }
    if (hasIndices && xShape.length < 2) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `gatherQmm() input tensor x must be at least 2D when expert indices are provided, got [${xShape.join(', ')}]`
      )
    }

    out = new MLXArray(
      driver.gatherQmm(
        liveRef(x, 'gatherQmm'),
        liveRef(weights, 'gatherQmm'),
        liveRef(scales, 'gatherQmm'),
        resolvedBiases ? liveRef(resolvedBiases, 'gatherQmm') : null,
        lhsWrap.tensor ? liveRef(lhsWrap.tensor, 'gatherQmm') : null,
        rhsWrap.tensor ? liveRef(rhsWrap.tensor, 'gatherQmm') : null,
        transpose,
        groupSize,
        bits,
        mode,
        globalScaleTensor ? liveRef(globalScaleTensor, 'gatherQmm') : null,
        sortedIndices
      )
    )
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  } finally {
    if (lhsWrap?.owns) lhsWrap.tensor.dispose()
    if (rhsWrap?.owns) rhsWrap.tensor.dispose()
  }
  return out
}
