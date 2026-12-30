import driver from '../driver.js'
import { MLXArray } from './array.js'
import {
  assertIntInRange,
  assertLiveArray,
  callNative,
  callNativeArray,
  definePrototypeMethods,
  FLOAT_DTYPES,
  INT32_MAX,
  INT32_MIN,
  INTEGER_DTYPES,
  isAxisArray,
  liveRef,
  liveRefs,
  MAX_NDIM,
  normalizeAxes,
  normalizeAxis,
  shapesEqual,
  withOwnedTemps
} from './_internal.js'
import { array, normalizeShape, scalar } from './create.js'
import { ERR_CODES, MLXError } from './errors.js'
import { isMLXArray } from './tidy.js'

export { assertLiveArray, liveRef, normalizeAxes, normalizeAxis }

export function reshape (a, shape) {
  assertLiveArray(a, 'reshape')
  if (!isAxisArray(shape)) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, 'reshape() expects a target shape array')
  }
  if (shape.length > MAX_NDIM) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `reshape() target rank (${shape.length}) exceeds maximum supported rank (${MAX_NDIM})`
    )
  }

  const totalSize = a.size
  const resolved = new Int32Array(shape.length)
  let inferIdx = -1
  let knownProduct = 1

  for (let i = 0; i < shape.length; i++) {
    const d = shape[i]
    if (typeof d !== 'number' || !Number.isInteger(d) || d < -1 || d > INT32_MAX) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `Invalid reshape dimension at axis ${i}: ${String(d)}`
      )
    }
    if (d === -1) {
      if (inferIdx !== -1) {
        throw new MLXError(ERR_CODES.SHAPE_MISMATCH, 'reshape() allows at most one inferred (-1) dimension')
      }
      inferIdx = i
    } else {
      if (d > 0 && knownProduct > Math.floor(Number.MAX_SAFE_INTEGER / d)) {
        throw new MLXError(ERR_CODES.SHAPE_MISMATCH, 'reshape() target element count overflows safe integer bounds')
      }
      resolved[i] = d
      knownProduct *= d
    }
  }

  if (inferIdx !== -1) {
    if (knownProduct === 0 || totalSize % knownProduct !== 0) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `Cannot reshape tensor of size ${totalSize} into [${Array.from(shape).join(', ')}]`
      )
    }
    resolved[inferIdx] = totalSize / knownProduct
  } else if (knownProduct !== totalSize) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `Cannot reshape tensor of size ${totalSize} into [${Array.from(shape).join(', ')}] (product ${knownProduct})`
    )
  }

  return callNativeArray(() => driver.reshape(liveRef(a, 'reshape'), resolved), ERR_CODES.SHAPE_MISMATCH)
}

export function flatten (a, startAxis = 0, endAxis = -1) {
  assertLiveArray(a, 'flatten')
  const ndim = a.ndim
  if (ndim === 0) {
    normalizeAxis(startAxis, 0, 'flatten')
    normalizeAxis(endAxis, 0, 'flatten')
    return callNativeArray(() => driver.flatten(a.ref, 0, -1), ERR_CODES.OUT_OF_BOUNDS)
  }

  const normStart = normalizeAxis(startAxis, ndim, 'flatten')
  const normEnd = normalizeAxis(endAxis, ndim, 'flatten')
  if (normStart > normEnd) {
    throw new MLXError(
      ERR_CODES.OUT_OF_BOUNDS,
      `flatten() startAxis (${normStart}) cannot exceed endAxis (${normEnd})`
    )
  }

  return callNativeArray(() => driver.flatten(liveRef(a, 'flatten'), normStart, normEnd), ERR_CODES.OUT_OF_BOUNDS)
}

export function squeeze (a, axes) {
  assertLiveArray(a, 'squeeze')
  if (axes === undefined || axes === null) {
    return callNativeArray(() => driver.squeeze(a.ref, null), ERR_CODES.SHAPE_MISMATCH)
  }

  const currentShape = a.shape
  const normAxes = normalizeAxes(axes, currentShape.length, 'squeeze')
  for (let i = 0; i < normAxes.length; i++) {
    const ax = normAxes[i]
    if (currentShape[ax] !== 1) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `Cannot squeeze axis ${ax} with size ${currentShape[ax]} (must be 1)`
      )
    }
  }

  return callNativeArray(() => driver.squeeze(liveRef(a, 'squeeze'), normAxes), ERR_CODES.SHAPE_MISMATCH)
}

export function expandDims (a, axes) {
  assertLiveArray(a, 'expandDims')
  if (axes === undefined || axes === null) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'expandDims() requires an axis or array of axes')
  }
  const rawList = isAxisArray(axes) ? Array.from(axes) : [axes]
  if (rawList.length === 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'expandDims() requires at least one axis')
  }

  const outNdim = a.ndim + rawList.length
  if (outNdim > MAX_NDIM) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, `expandDims() target rank (${outNdim}) exceeds maximum supported rank (${MAX_NDIM})`)
  }
  const normAxes = normalizeAxes(rawList, outNdim, 'expandDims')

  return callNativeArray(() => driver.expandDims(liveRef(a, 'expandDims'), normAxes), ERR_CODES.OUT_OF_BOUNDS)
}

export function transpose (a, axes) {
  assertLiveArray(a, 'transpose')
  if (axes === undefined || axes === null) {
    return callNativeArray(() => driver.transpose(a.ref, null), ERR_CODES.SHAPE_MISMATCH)
  }

  if (!isAxisArray(axes)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'transpose() axes must be an array of axis indices')
  }
  const ndim = a.ndim
  if (axes.length !== ndim) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `transpose() axes length (${axes.length}) must match tensor rank (${ndim})`
    )
  }
  const normAxes = normalizeAxes(axes, ndim, 'transpose')

  return callNativeArray(() => driver.transpose(liveRef(a, 'transpose'), normAxes), ERR_CODES.SHAPE_MISMATCH)
}

export function broadcastTo (a, shape) {
  assertLiveArray(a, 'broadcastTo')
  const { shapeInt32 } = normalizeShape(shape)
  const srcShape = a.shape

  if (shapeInt32.length < srcShape.length) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `Cannot broadcast shape [${srcShape.join(', ')}] to lower-rank shape [${Array.from(shapeInt32).join(', ')}]`
    )
  }

  const offset = shapeInt32.length - srcShape.length
  for (let i = srcShape.length - 1; i >= 0; i--) {
    const srcDim = srcShape[i]
    const dstDim = shapeInt32[offset + i]
    if (srcDim !== dstDim && srcDim !== 1) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `Cannot broadcast shape [${srcShape.join(', ')}] to [${Array.from(shapeInt32).join(', ')}]`
      )
    }
  }

  return callNativeArray(() => driver.broadcastTo(liveRef(a, 'broadcastTo'), shapeInt32), ERR_CODES.SHAPE_MISMATCH)
}

export function contiguous (a) {
  assertLiveArray(a, 'contiguous')
  return callNativeArray(() => driver.contiguous(a.ref))
}

export function slice (a, start, stop, strides) {
  assertLiveArray(a, 'slice')
  if (!isAxisArray(start)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'slice() start must be an array of indices')
  }
  if (!isAxisArray(stop)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'slice() stop must be an array of indices')
  }
  if (strides !== undefined && strides !== null && !isAxisArray(strides)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'slice() strides must be an array of non-zero integers')
  }

  const srcShape = a.shape
  const ndim = srcShape.length

  if (start.length > ndim || stop.length > ndim || (strides && strides.length > ndim)) {
    throw new MLXError(
      ERR_CODES.OUT_OF_BOUNDS,
      `slice() index arrays exceed tensor rank ${ndim}`
    )
  }

  const startArr = new Int32Array(ndim)
  const stopArr = new Int32Array(ndim)
  const stridesArr = new Int32Array(ndim)

  for (let i = 0; i < ndim; i++) {
    const dim = srcShape[i]
    const st = strides && i < strides.length ? strides[i] : 1
    if (typeof st !== 'number' || !Number.isInteger(st) || st === 0) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `slice() stride at axis ${i} must be a non-zero integer`)
    }
    stridesArr[i] = st

    if (i < start.length) {
      const s = start[i]
      if (typeof s !== 'number' || !Number.isInteger(s)) {
        throw new MLXError(ERR_CODES.OUT_OF_BOUNDS, `slice() start at axis ${i} must be an integer`)
      }
      startArr[i] = s
    } else {
      startArr[i] = st > 0 ? 0 : dim - 1
    }

    if (i < stop.length) {
      const e = stop[i]
      if (typeof e !== 'number' || !Number.isInteger(e)) {
        throw new MLXError(ERR_CODES.OUT_OF_BOUNDS, `slice() stop at axis ${i} must be an integer`)
      }
      stopArr[i] = e
    } else {
      stopArr[i] = st > 0 ? dim : -dim - 1
    }
  }

  return callNativeArray(() => driver.slice(liveRef(a, 'slice'), startArr, stopArr, stridesArr), ERR_CODES.OUT_OF_BOUNDS)
}

export function take (a, indices, options) {
  assertLiveArray(a, 'take')

  let axis = null
  if (typeof options === 'number') {
    axis = normalizeAxis(options, a.ndim, 'take')
  } else if (options && typeof options === 'object' && options.axis !== undefined && options.axis !== null) {
    axis = normalizeAxis(options.axis, a.ndim, 'take')
  }

  return withOwnedTemps(ERR_CODES.OUT_OF_BOUNDS, track => {
    let idxTensor
    if (isMLXArray(indices)) {
      indices.assertAvailable()
      if (!INTEGER_DTYPES.has(indices.dtype)) {
        throw new MLXError(
          ERR_CODES.INVALID_DTYPE,
          `take() indices tensor must have an integer dtype, received "${indices.dtype}"`
        )
      }
      idxTensor = indices
    } else if (
      Array.isArray(indices) ||
      indices instanceof Int32Array ||
      indices instanceof Uint32Array ||
      indices instanceof Int16Array ||
      indices instanceof Uint16Array ||
      indices instanceof Int8Array ||
      indices instanceof Uint8Array ||
      typeof indices === 'number'
    ) {
      idxTensor = track(array(indices, { dtype: 'int32' }))
    } else {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'take() indices must be an integer MLXArray, Int32Array, JS integer array, or integer index'
      )
    }
    return new MLXArray(driver.take(liveRef(a, 'take'), liveRef(idxTensor, 'take'), axis))
  })
}

export function concat (arrays, options = {}) {
  if (!Array.isArray(arrays) || arrays.length === 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'concat() requires a non-empty array of MLXArray instances')
  }
  for (let i = 0; i < arrays.length; i++) {
    assertLiveArray(arrays[i], 'concat')
  }

  const rawAxis = typeof options === 'number' ? options : (options?.axis === undefined ? 0 : options.axis)
  if (rawAxis === null) {
    return callNativeArray(() => driver.concat(liveRefs(arrays, 'concat'), null), ERR_CODES.SHAPE_MISMATCH)
  }

  const baseShape = arrays[0].shape
  const normAxis = normalizeAxis(rawAxis, baseShape.length, 'concat')

  for (let i = 1; i < arrays.length; i++) {
    const s = arrays[i].shape
    if (s.length !== baseShape.length) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `concat() rank mismatch: tensor 0 has rank ${baseShape.length}, tensor ${i} has rank ${s.length}`
      )
    }
    for (let d = 0; d < baseShape.length; d++) {
      if (d !== normAxis && s[d] !== baseShape[d]) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `concat() shape mismatch at non-concat axis ${d}: ${baseShape[d]} !== ${s[d]}`
        )
      }
    }
  }

  return callNativeArray(() => driver.concat(liveRefs(arrays, 'concat'), normAxis), ERR_CODES.SHAPE_MISMATCH)
}

export function stack (arrays, options = {}) {
  if (!Array.isArray(arrays) || arrays.length === 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'stack() requires a non-empty array of MLXArray instances')
  }
  for (let i = 0; i < arrays.length; i++) {
    assertLiveArray(arrays[i], 'stack')
  }

  const baseShape = arrays[0].shape
  for (let i = 1; i < arrays.length; i++) {
    const s = arrays[i].shape
    if (!shapesEqual(s, baseShape)) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `stack() requires all tensors to have identical shapes: [${baseShape.join(', ')}] vs [${s.join(', ')}]`
      )
    }
  }

  const rawAxis = typeof options === 'number' ? options : (options?.axis ?? 0)
  const normAxis = normalizeAxis(rawAxis, baseShape.length + 1, 'stack')

  return callNativeArray(() => driver.stack(liveRefs(arrays, 'stack'), normAxis), ERR_CODES.SHAPE_MISMATCH)
}

export function split (a, indicesOrSections, options = {}) {
  assertLiveArray(a, 'split')
  const srcShape = a.shape
  const rawAxis = typeof options === 'number' ? options : (options?.axis ?? 0)
  const normAxis = normalizeAxis(rawAxis, srcShape.length, 'split')
  const axisDim = srcShape[normAxis]

  if (typeof indicesOrSections === 'number') {
    assertIntInRange(indicesOrSections, 1, INT32_MAX, ERR_CODES.INVALID_ARG, 'split', 'sections')
    if (axisDim % indicesOrSections !== 0) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `Cannot split axis ${normAxis} of size ${axisDim} into ${indicesOrSections} equal sections`
      )
    }
    return callNative(
      () => driver.splitEqual(liveRef(a, 'split'), indicesOrSections, normAxis).map(ref => new MLXArray(ref)),
      ERR_CODES.SHAPE_MISMATCH
    )
  }

  if (isAxisArray(indicesOrSections)) {
    const idxArr = new Int32Array(indicesOrSections.length)
    for (let i = 0; i < indicesOrSections.length; i++) {
      const v = indicesOrSections[i]
      if (typeof v !== 'number' || !Number.isInteger(v)) {
        throw new MLXError(ERR_CODES.INVALID_ARG, 'split() section indices must be integers')
      }
      idxArr[i] = v < 0 && v >= -axisDim ? v + axisDim : v
    }
    return callNative(
      () => driver.splitSections(liveRef(a, 'split'), idxArr, normAxis).map(ref => new MLXArray(ref)),
      ERR_CODES.SHAPE_MISMATCH
    )
  }

  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    'split() second argument must be a positive integer count or an array of split indices'
  )
}

// ============================================================================
// MILESTONE 5: ELEMENTWISE ARITHMETIC, MASKING & AXIS REDUCTIONS
// ============================================================================

function inferPeerScalarDtype (val, peerTensor) {
  if (typeof val === 'boolean') return 'bool'
  if (typeof val === 'bigint') return 'int64'
  if (peerTensor && isMLXArray(peerTensor) && peerTensor.available) {
    const pd = peerTensor.dtype
    if (FLOAT_DTYPES.has(pd)) return pd
    if (Number.isInteger(val)) {
      if (pd === 'int64') return 'int64'
      if (pd === 'int32' && val >= -2147483648 && val <= 2147483647) return 'int32'
      if (pd === 'int16' && val >= -32768 && val <= 32767) return 'int16'
      if (pd === 'int8' && val >= -128 && val <= 127) return 'int8'
      if (pd === 'uint8' && val >= 0 && val <= 255) return 'uint8'
      if (pd === 'uint16' && val >= 0 && val <= 65535) return 'uint16'
      if (pd === 'uint32' && val >= 0 && val <= 0xffffffff) return 'uint32'
    }
  }
  return 'float32'
}

function coerceOperand (value, peerTensor, fnName, track) {
  if (isMLXArray(value)) {
    value.assertAvailable()
    return value
  }
  if (typeof value === 'number' || typeof value === 'boolean' || typeof value === 'bigint') {
    return track(scalar(value, inferPeerScalarDtype(value, peerTensor)))
  }
  throw new MLXError(
    ERR_CODES.INVALID_RESOURCE,
    `${fnName}() operands must be MLXArray instances or primitive JS scalars`
  )
}

function runUnary (driverKey, fnName, a) {
  assertLiveArray(a, fnName)
  return callNativeArray(() => driver[driverKey](a.ref), ERR_CODES.EVAL_FAILED)
}

function runBinary (driverKey, fnName, a, b) {
  const peerForA = isMLXArray(b) ? b : null
  const peerForB = isMLXArray(a) ? a : null
  return withOwnedTemps(ERR_CODES.SHAPE_MISMATCH, track => {
    const opA = coerceOperand(a, peerForA, fnName, track)
    const opB = coerceOperand(b, peerForB ?? opA, fnName, track)
    return new MLXArray(driver[driverKey](liveRef(opA, fnName), liveRef(opB, fnName)))
  })
}

export function add (a, b) { return runBinary('add', 'add', a, b) }
export function sub (a, b) { return runBinary('sub', 'sub', a, b) }
export function mul (a, b) { return runBinary('mul', 'mul', a, b) }
export function div (a, b) { return runBinary('div', 'div', a, b) }
export function pow (a, b) { return runBinary('pow', 'pow', a, b) }
export function minimum (a, b) { return runBinary('minimum', 'minimum', a, b) }
export function maximum (a, b) { return runBinary('maximum', 'maximum', a, b) }
export function equal (a, b) { return runBinary('equal', 'equal', a, b) }
export function notEqual (a, b) { return runBinary('notEqual', 'notEqual', a, b) }
export function less (a, b) { return runBinary('less', 'less', a, b) }
export function lessEqual (a, b) { return runBinary('lessEqual', 'lessEqual', a, b) }
export function greater (a, b) { return runBinary('greater', 'greater', a, b) }
export function greaterEqual (a, b) { return runBinary('greaterEqual', 'greaterEqual', a, b) }
export function atan2 (y, x) { return runBinary('atan2', 'atan2', y, x) }

export function neg (a) { return runUnary('neg', 'neg', a) }
export function abs (a) { return runUnary('abs', 'abs', a) }
export function sqrt (a) { return runUnary('sqrt', 'sqrt', a) }
export function rsqrt (a) { return runUnary('rsqrt', 'rsqrt', a) }
export function square (a) { return runUnary('square', 'square', a) }
export function exp (a) { return runUnary('exp', 'exp', a) }
export function log (a) { return runUnary('log', 'log', a) }
export function log1p (a) { return runUnary('log1p', 'log1p', a) }
export function expm1 (a) { return runUnary('expm1', 'expm1', a) }
export function sin (a) { return runUnary('sin', 'sin', a) }
export function cos (a) { return runUnary('cos', 'cos', a) }
export function floor (a) { return runUnary('floor', 'floor', a) }
export function ceil (a) { return runUnary('ceil', 'ceil', a) }
export function sign (a) { return runUnary('sign', 'sign', a) }
export function isnan (a) { return runUnary('isnan', 'isnan', a) }
export function isinf (a) { return runUnary('isinf', 'isinf', a) }
export function isfinite (a) { return runUnary('isfinite', 'isfinite', a) }

export function round (a, decimalsOrOptions = 0) {
  assertLiveArray(a, 'round')
  let decimals = 0
  if (typeof decimalsOrOptions === 'number') {
    decimals = assertIntInRange(decimalsOrOptions, INT32_MIN, INT32_MAX, ERR_CODES.INVALID_ARG, 'round', 'decimals')
  } else if (decimalsOrOptions !== null && typeof decimalsOrOptions === 'object' && !Array.isArray(decimalsOrOptions)) {
    if (decimalsOrOptions.decimals !== undefined) {
      decimals = assertIntInRange(decimalsOrOptions.decimals, INT32_MIN, INT32_MAX, ERR_CODES.INVALID_ARG, 'round', 'decimals')
    }
  } else {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'round() second argument must be an integer decimals count or { decimals } options object'
    )
  }

  return callNativeArray(() => driver.round(liveRef(a, 'round'), decimals), ERR_CODES.EVAL_FAILED)
}

export function where (condition, x, y) {
  const peer = isMLXArray(x) ? x : (isMLXArray(y) ? y : null)
  return withOwnedTemps(ERR_CODES.SHAPE_MISMATCH, track => {
    const opCond = coerceOperand(condition, null, 'where', track)
    const opX = coerceOperand(x, peer, 'where', track)
    const opY = coerceOperand(y, peer ?? opX, 'where', track)
    return new MLXArray(driver.where(liveRef(opCond, 'where'), liveRef(opX, 'where'), liveRef(opY, 'where')))
  })
}

export function clip (a, minVal = null, maxVal = null) {
  assertLiveArray(a, 'clip')
  if (minVal === null && maxVal === null) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'clip() requires at least one of min or max bounds')
  }

  return withOwnedTemps(ERR_CODES.SHAPE_MISMATCH, track => {
    const opMin = minVal !== null ? coerceOperand(minVal, a, 'clip', track) : null
    const opMax = maxVal !== null ? coerceOperand(maxVal, a, 'clip', track) : null
    return new MLXArray(
      driver.clip(
        liveRef(a, 'clip'),
        opMin ? liveRef(opMin, 'clip') : null,
        opMax ? liveRef(opMax, 'clip') : null
      )
    )
  })
}

function resolveReductionAxisSpec (rawAxis, ndim, fnName, singleAxisOnly) {
  if (rawAxis === undefined || rawAxis === null) {
    return { axes: null, singleAxis: null }
  }
  if (isAxisArray(rawAxis)) {
    if (singleAxisOnly) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() expects a single integer axis`)
    }
    if (rawAxis.length === 0) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() axis array cannot be empty`)
    }
    return { axes: normalizeAxes(rawAxis, ndim, fnName), singleAxis: null }
  }
  const singleAxis = normalizeAxis(rawAxis, ndim, fnName)
  return { axes: new Int32Array([singleAxis]), singleAxis }
}

function parseReductionOptions (options, ndim, fnName, singleAxisOnly = false) {
  if (options === undefined || options === null) {
    return { axes: null, singleAxis: null, keepDims: false, ddof: 0, ord: null }
  }
  if (typeof options === 'number' || isAxisArray(options)) {
    return { ...resolveReductionAxisSpec(options, ndim, fnName, singleAxisOnly), keepDims: false, ddof: 0, ord: null }
  }
  if (typeof options !== 'object') {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() options must be an object or axis index`)
  }

  const keepDims = options.keepDims === undefined ? false : Boolean(options.keepDims)
  const ddof = options.ddof === undefined ? 0 : options.ddof
  if (!Number.isInteger(ddof) || ddof < 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() ddof must be a non-negative integer`)
  }

  const ord = options.ord === undefined ? null : options.ord
  if (ord !== null && typeof ord !== 'number') {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() ord must be a number`)
  }

  return { ...resolveReductionAxisSpec(options.axis, ndim, fnName, singleAxisOnly), keepDims, ddof, ord }
}

function runAxisReduce (driverKey, a, options) {
  assertLiveArray(a, driverKey)
  const { axes, keepDims } = parseReductionOptions(options, a.ndim, driverKey)
  return callNativeArray(() => driver[driverKey](liveRef(a, driverKey), axes, keepDims), ERR_CODES.OUT_OF_BOUNDS)
}

function runMomentReduce (driverKey, a, options) {
  assertLiveArray(a, driverKey)
  const { axes, keepDims, ddof } = parseReductionOptions(options, a.ndim, driverKey)
  return callNativeArray(() => driver[driverKey](liveRef(a, driverKey), axes, keepDims, ddof), ERR_CODES.OUT_OF_BOUNDS)
}

function runArgReduce (driverKey, a, options) {
  assertLiveArray(a, driverKey)
  const { singleAxis, keepDims } = parseReductionOptions(options, a.ndim, driverKey, true)
  return callNativeArray(() => driver[driverKey](liveRef(a, driverKey), singleAxis, keepDims), ERR_CODES.OUT_OF_BOUNDS)
}

export function sum (a, options) { return runAxisReduce('sum', a, options) }
export function mean (a, options) { return runAxisReduce('mean', a, options) }
export function min (a, options) { return runAxisReduce('min', a, options) }
export function max (a, options) { return runAxisReduce('max', a, options) }

export function logsumexp (a, options) {
  assertLiveArray(a, 'logsumexp')
  if (a.size === 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'logsumexp() requires a non-empty tensor')
  }
  const { axes, keepDims } = parseReductionOptions(options, a.ndim, 'logsumexp')
  return callNativeArray(() => driver.logsumexp(liveRef(a, 'logsumexp'), axes, keepDims), ERR_CODES.OUT_OF_BOUNDS)
}

export function variance (a, options) { return runMomentReduce('variance', a, options) }
export function std (a, options) { return runMomentReduce('std', a, options) }

export function norm (a, options) {
  assertLiveArray(a, 'norm')
  const { axes, keepDims, ord } = parseReductionOptions(options, a.ndim, 'norm')
  return callNativeArray(() => driver.norm(liveRef(a, 'norm'), ord, axes, keepDims), ERR_CODES.OUT_OF_BOUNDS)
}

export function argmax (a, options) { return runArgReduce('argmax', a, options) }
export function argmin (a, options) { return runArgReduce('argmin', a, options) }

definePrototypeMethods(MLXArray, [
  ['reshape', reshape], ['flatten', flatten], ['squeeze', squeeze], ['expandDims', expandDims],
  ['transpose', transpose], ['broadcastTo', broadcastTo], ['contiguous', contiguous], ['slice', slice],
  ['take', take], ['split', split], ['add', add], ['sub', sub], ['mul', mul], ['div', div], ['pow', pow],
  ['neg', neg], ['abs', abs], ['sqrt', sqrt], ['rsqrt', rsqrt], ['square', square], ['exp', exp],
  ['log', log], ['log1p', log1p], ['expm1', expm1], ['sin', sin], ['cos', cos], ['floor', floor],
  ['ceil', ceil], ['round', round], ['sign', sign], ['isnan', isnan], ['isinf', isinf],
  ['isfinite', isfinite], ['clip', clip], ['sum', sum], ['mean', mean], ['min', min], ['max', max],
  ['logsumexp', logsumexp], ['variance', variance], ['std', std], ['norm', norm],
  ['argmax', argmax], ['argmin', argmin]
])
Object.defineProperty(MLXArray.prototype, 'T', {
  get () {
    return transpose(this)
  },
  configurable: true,
  enumerable: false
})
