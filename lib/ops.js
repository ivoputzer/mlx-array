import driver from '../driver.js'
import { MLXArray } from './array.js'
import { array, normalizeShape, scalar } from './create.js'
import { ERR_CODES, MLXError, wrapNativeError } from './errors.js'
import { isMLXArray } from './tidy.js'

const INT32_MAX = 0x7fffffff
const MAX_NDIM = 64
const INTEGER_INDEX_DTYPES = new Set([
  'int8',
  'int16',
  'int32',
  'int64',
  'uint8',
  'uint16',
  'uint32'
])

export function assertLiveArray (value, fnName) {
  if (!isMLXArray(value)) {
    throw new MLXError(ERR_CODES.INVALID_RESOURCE, `${fnName}() expects an MLXArray instance`)
  }
  value.assertAvailable()
  return value
}

export function liveRef (value, fnName) {
  assertLiveArray(value, fnName)
  return value.ref
}

export function normalizeAxis (axis, ndim, fnName = 'operation') {
  if (typeof axis !== 'number' || !Number.isInteger(axis)) {
    throw new MLXError(ERR_CODES.OUT_OF_BOUNDS, `${fnName}() axis must be an integer, received ${String(axis)}`)
  }
  if (ndim === 0) {
    if (axis === 0 || axis === -1) return 0
    throw new MLXError(ERR_CODES.OUT_OF_BOUNDS, `${fnName}() axis ${axis} is out of bounds for 0D scalar tensor`)
  }
  const normalized = axis < 0 ? axis + ndim : axis
  if (normalized < 0 || normalized >= ndim) {
    throw new MLXError(
      ERR_CODES.OUT_OF_BOUNDS,
      `${fnName}() axis ${axis} is out of bounds for tensor of rank ${ndim}`
    )
  }
  return normalized
}

export function normalizeAxes (axes, ndim, fnName = 'operation', allowDuplicates = false) {
  const list = Array.isArray(axes) || axes instanceof Int32Array ? Array.from(axes) : [axes]
  const out = new Int32Array(list.length)
  const seen = new Set()
  for (let i = 0; i < list.length; i++) {
    const norm = normalizeAxis(list[i], ndim, fnName)
    if (!allowDuplicates && seen.has(norm)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() received duplicate axis ${list[i]}`)
    }
    seen.add(norm)
    out[i] = norm
  }
  return out
}

export function reshape (a, shape) {
  assertLiveArray(a, 'reshape')
  if (!Array.isArray(shape) && !(shape instanceof Int32Array)) {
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

  try {
    return new MLXArray(driver.reshape(liveRef(a, 'reshape'), resolved))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  }
}

export function flatten (a, startAxis = 0, endAxis = -1) {
  assertLiveArray(a, 'flatten')
  const ndim = a.ndim
  if (ndim === 0) {
    normalizeAxis(startAxis, 0, 'flatten')
    normalizeAxis(endAxis, 0, 'flatten')
    try {
      return new MLXArray(driver.flatten(a.ref, 0, -1))
    } catch (err) {
      throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
    }
  }

  const normStart = normalizeAxis(startAxis, ndim, 'flatten')
  const normEnd = normalizeAxis(endAxis, ndim, 'flatten')
  if (normStart > normEnd) {
    throw new MLXError(
      ERR_CODES.OUT_OF_BOUNDS,
      `flatten() startAxis (${normStart}) cannot exceed endAxis (${normEnd})`
    )
  }

  try {
    return new MLXArray(driver.flatten(liveRef(a, 'flatten'), normStart, normEnd))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

export function squeeze (a, axes) {
  assertLiveArray(a, 'squeeze')
  if (axes === undefined || axes === null) {
    try {
      return new MLXArray(driver.squeeze(a.ref, null))
    } catch (err) {
      throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
    }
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

  try {
    return new MLXArray(driver.squeeze(liveRef(a, 'squeeze'), normAxes))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  }
}

export function expandDims (a, axes) {
  assertLiveArray(a, 'expandDims')
  if (axes === undefined || axes === null) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'expandDims() requires an axis or array of axes')
  }
  const rawList = Array.isArray(axes) || axes instanceof Int32Array ? Array.from(axes) : [axes]
  if (rawList.length === 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'expandDims() requires at least one axis')
  }

  const outNdim = a.ndim + rawList.length
  if (outNdim > MAX_NDIM) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, `expandDims() target rank (${outNdim}) exceeds maximum supported rank (${MAX_NDIM})`)
  }
  const normAxes = normalizeAxes(rawList, outNdim, 'expandDims')

  try {
    return new MLXArray(driver.expandDims(liveRef(a, 'expandDims'), normAxes))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

export function transpose (a, axes) {
  assertLiveArray(a, 'transpose')
  if (axes === undefined || axes === null) {
    try {
      return new MLXArray(driver.transpose(a.ref, null))
    } catch (err) {
      throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
    }
  }

  if (!Array.isArray(axes) && !(axes instanceof Int32Array)) {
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

  try {
    return new MLXArray(driver.transpose(liveRef(a, 'transpose'), normAxes))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  }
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

  try {
    return new MLXArray(driver.broadcastTo(liveRef(a, 'broadcastTo'), shapeInt32))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  }
}

export function contiguous (a) {
  assertLiveArray(a, 'contiguous')
  try {
    return new MLXArray(driver.contiguous(a.ref))
  } catch (err) {
    throw wrapNativeError(err)
  }
}

export function slice (a, start, stop, strides) {
  assertLiveArray(a, 'slice')
  if (!Array.isArray(start) && !(start instanceof Int32Array)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'slice() start must be an array of indices')
  }
  if (!Array.isArray(stop) && !(stop instanceof Int32Array)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'slice() stop must be an array of indices')
  }
  if (strides !== undefined && strides !== null && !Array.isArray(strides) && !(strides instanceof Int32Array)) {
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

  try {
    return new MLXArray(driver.slice(liveRef(a, 'slice'), startArr, stopArr, stridesArr))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

export function take (a, indices, options) {
  assertLiveArray(a, 'take')

  let axis = null
  if (typeof options === 'number') {
    axis = normalizeAxis(options, a.ndim, 'take')
  } else if (options && typeof options === 'object' && options.axis !== undefined && options.axis !== null) {
    axis = normalizeAxis(options.axis, a.ndim, 'take')
  }

  let idxTensor = null
  let ownsIdx = false

  if (isMLXArray(indices)) {
    indices.assertAvailable()
    if (!INTEGER_INDEX_DTYPES.has(indices.dtype)) {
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
    idxTensor = array(indices, { dtype: 'int32' })
    ownsIdx = true
  } else {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'take() indices must be an integer MLXArray, Int32Array, JS integer array, or integer index'
    )
  }

  try {
    return new MLXArray(driver.take(liveRef(a, 'take'), liveRef(idxTensor, 'take'), axis))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  } finally {
    if (ownsIdx && idxTensor) {
      idxTensor.dispose()
    }
  }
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
    try {
      return new MLXArray(driver.concat(arrays.map(t => liveRef(t, 'concat')), null))
    } catch (err) {
      throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
    }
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

  try {
    return new MLXArray(driver.concat(arrays.map(t => liveRef(t, 'concat')), normAxis))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  }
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
    if (s.length !== baseShape.length || s.some((dim, idx) => dim !== baseShape[idx])) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `stack() requires all tensors to have identical shapes: [${baseShape.join(', ')}] vs [${s.join(', ')}]`
      )
    }
  }

  const rawAxis = typeof options === 'number' ? options : (options?.axis ?? 0)
  const normAxis = normalizeAxis(rawAxis, baseShape.length + 1, 'stack')

  try {
    return new MLXArray(driver.stack(arrays.map(t => liveRef(t, 'stack')), normAxis))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  }
}

export function split (a, indicesOrSections, options = {}) {
  assertLiveArray(a, 'split')
  const srcShape = a.shape
  const rawAxis = typeof options === 'number' ? options : (options?.axis ?? 0)
  const normAxis = normalizeAxis(rawAxis, srcShape.length, 'split')
  const axisDim = srcShape[normAxis]

  if (typeof indicesOrSections === 'number') {
    if (!Number.isInteger(indicesOrSections) || indicesOrSections <= 0) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'split() sections count must be a positive integer')
    }
    if (axisDim % indicesOrSections !== 0) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `Cannot split axis ${normAxis} of size ${axisDim} into ${indicesOrSections} equal sections`
      )
    }
    try {
      return driver.splitEqual(liveRef(a, 'split'), indicesOrSections, normAxis).map(ref => new MLXArray(ref))
    } catch (err) {
      throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
    }
  }

  if (Array.isArray(indicesOrSections) || indicesOrSections instanceof Int32Array) {
    const idxArr = new Int32Array(indicesOrSections.length)
    for (let i = 0; i < indicesOrSections.length; i++) {
      const v = indicesOrSections[i]
      if (typeof v !== 'number' || !Number.isInteger(v)) {
        throw new MLXError(ERR_CODES.INVALID_ARG, 'split() section indices must be integers')
      }
      idxArr[i] = v < 0 && v >= -axisDim ? v + axisDim : v
    }
    try {
      return driver.splitSections(liveRef(a, 'split'), idxArr, normAxis).map(ref => new MLXArray(ref))
    } catch (err) {
      throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
    }
  }

  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    'split() second argument must be a positive integer count or an array of split indices'
  )
}

// ============================================================================
// MILESTONE 5: ELEMENTWISE ARITHMETIC, MASKING & AXIS REDUCTIONS
// ============================================================================

const FLOAT_DTYPES = new Set(['float16', 'bfloat16', 'float32'])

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

function coerceOperand (value, peerTensor, fnName) {
  if (isMLXArray(value)) {
    value.assertAvailable()
    return { tensor: value, temporary: false }
  }
  if (typeof value === 'number' || typeof value === 'boolean' || typeof value === 'bigint') {
    const dt = inferPeerScalarDtype(value, peerTensor)
    return { tensor: scalar(value, dt), temporary: true }
  }
  throw new MLXError(
    ERR_CODES.INVALID_RESOURCE,
    `${fnName}() operands must be MLXArray instances or primitive JS scalars`
  )
}

function runUnary (driverKey, fnName, a) {
  assertLiveArray(a, fnName)
  try {
    return new MLXArray(driver[driverKey](a.ref))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.EVAL_FAILED)
  }
}

function runBinary (driverKey, fnName, a, b) {
  const peerForA = isMLXArray(b) ? b : null
  const peerForB = isMLXArray(a) ? a : null
  let opA = null
  let opB = null
  try {
    opA = coerceOperand(a, peerForA, fnName)
    opB = coerceOperand(b, peerForB ?? opA.tensor, fnName)
    return new MLXArray(driver[driverKey](liveRef(opA.tensor, fnName), liveRef(opB.tensor, fnName)))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  } finally {
    if (opA?.temporary) opA.tensor.dispose()
    if (opB?.temporary) opB.tensor.dispose()
  }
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
  if (decimalsOrOptions === undefined) {
    decimals = 0
  } else if (typeof decimalsOrOptions === 'number') {
    if (!Number.isInteger(decimalsOrOptions) || decimalsOrOptions < -2147483648 || decimalsOrOptions > INT32_MAX) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `round() decimals must be a 32-bit integer, received ${String(decimalsOrOptions)}`
      )
    }
    decimals = decimalsOrOptions
  } else if (decimalsOrOptions !== null && typeof decimalsOrOptions === 'object' && !Array.isArray(decimalsOrOptions)) {
    if (decimalsOrOptions.decimals !== undefined) {
      const d = decimalsOrOptions.decimals
      if (typeof d !== 'number' || !Number.isInteger(d) || d < -2147483648 || d > INT32_MAX) {
        throw new MLXError(
          ERR_CODES.INVALID_ARG,
          `round() decimals must be a 32-bit integer, received ${String(d)}`
        )
      }
      decimals = d
    }
  } else {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'round() second argument must be an integer decimals count or { decimals } options object'
    )
  }

  try {
    return new MLXArray(driver.round(liveRef(a, 'round'), decimals))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.EVAL_FAILED)
  }
}

export function where (condition, x, y) {
  const peer = isMLXArray(x) ? x : (isMLXArray(y) ? y : null)
  let opCond = null
  let opX = null
  let opY = null
  try {
    opCond = coerceOperand(condition, null, 'where')
    opX = coerceOperand(x, peer, 'where')
    opY = coerceOperand(y, peer ?? opX.tensor, 'where')
    return new MLXArray(driver.where(liveRef(opCond.tensor, 'where'), liveRef(opX.tensor, 'where'), liveRef(opY.tensor, 'where')))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  } finally {
    if (opCond?.temporary) opCond.tensor.dispose()
    if (opX?.temporary) opX.tensor.dispose()
    if (opY?.temporary) opY.tensor.dispose()
  }
}

export function clip (a, minVal = null, maxVal = null) {
  assertLiveArray(a, 'clip')
  if ((minVal === null || minVal === undefined) && (maxVal === null || maxVal === undefined)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'clip() requires at least one of min or max bounds')
  }

  let opMin = null
  let opMax = null
  try {
    if (minVal !== null && minVal !== undefined) {
      opMin = coerceOperand(minVal, a, 'clip')
    }
    if (maxVal !== null && maxVal !== undefined) {
      opMax = coerceOperand(maxVal, a, 'clip')
    }
    return new MLXArray(
      driver.clip(
        liveRef(a, 'clip'),
        opMin ? liveRef(opMin.tensor, 'clip') : null,
        opMax ? liveRef(opMax.tensor, 'clip') : null
      )
    )
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  } finally {
    if (opMin?.temporary) opMin.tensor.dispose()
    if (opMax?.temporary) opMax.tensor.dispose()
  }
}

function parseReductionOptions (options, ndim, fnName, singleAxisOnly = false) {
  if (options === undefined || options === null) {
    return { axes: null, singleAxis: null, keepDims: false, ddof: 0, ord: null }
  }
  if (typeof options === 'number') {
    const singleAxis = normalizeAxis(options, ndim, fnName)
    return {
      axes: new Int32Array([singleAxis]),
      singleAxis,
      keepDims: false,
      ddof: 0,
      ord: null
    }
  }
  if (Array.isArray(options) || options instanceof Int32Array) {
    if (singleAxisOnly) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() expects a single integer axis`)
    }
    if (options.length === 0) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() axis array cannot be empty`)
    }
    return {
      axes: normalizeAxes(options, ndim, fnName),
      singleAxis: null,
      keepDims: false,
      ddof: 0,
      ord: null
    }
  }
  if (typeof options !== 'object') {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() options must be an object or axis index`)
  }

  const keepDims = options.keepDims === undefined ? false : Boolean(options.keepDims)
  const ddof = options.ddof === undefined ? 0 : options.ddof
  if (typeof ddof !== 'number' || !Number.isInteger(ddof) || ddof < 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() ddof must be a non-negative integer`)
  }

  const ord = options.ord === undefined ? null : options.ord
  if (ord !== null && typeof ord !== 'number') {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() ord must be a number`)
  }

  const rawAxis = options.axis
  if (rawAxis === undefined || rawAxis === null) {
    return { axes: null, singleAxis: null, keepDims, ddof, ord }
  }
  if (Array.isArray(rawAxis) || rawAxis instanceof Int32Array) {
    if (singleAxisOnly) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() expects a single integer axis`)
    }
    if (rawAxis.length === 0) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() axis array cannot be empty`)
    }
    return {
      axes: normalizeAxes(rawAxis, ndim, fnName),
      singleAxis: null,
      keepDims,
      ddof,
      ord
    }
  }

  const singleAxis = normalizeAxis(rawAxis, ndim, fnName)
  return {
    axes: new Int32Array([singleAxis]),
    singleAxis,
    keepDims,
    ddof,
    ord
  }
}

export function sum (a, options) {
  assertLiveArray(a, 'sum')
  const { axes, keepDims } = parseReductionOptions(options, a.ndim, 'sum')
  try {
    return new MLXArray(driver.sum(liveRef(a, 'sum'), axes, keepDims))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

export function mean (a, options) {
  assertLiveArray(a, 'mean')
  const { axes, keepDims } = parseReductionOptions(options, a.ndim, 'mean')
  try {
    return new MLXArray(driver.mean(liveRef(a, 'mean'), axes, keepDims))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

export function min (a, options) {
  assertLiveArray(a, 'min')
  const { axes, keepDims } = parseReductionOptions(options, a.ndim, 'min')
  try {
    return new MLXArray(driver.min(liveRef(a, 'min'), axes, keepDims))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

export function max (a, options) {
  assertLiveArray(a, 'max')
  const { axes, keepDims } = parseReductionOptions(options, a.ndim, 'max')
  try {
    return new MLXArray(driver.max(liveRef(a, 'max'), axes, keepDims))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

export function logsumexp (a, options) {
  assertLiveArray(a, 'logsumexp')
  if (a.size === 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'logsumexp() requires a non-empty tensor')
  }
  const { axes, keepDims } = parseReductionOptions(options, a.ndim, 'logsumexp')
  try {
    return new MLXArray(driver.logsumexp(liveRef(a, 'logsumexp'), axes, keepDims))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

export function variance (a, options) {
  assertLiveArray(a, 'variance')
  const { axes, keepDims, ddof } = parseReductionOptions(options, a.ndim, 'variance')
  try {
    return new MLXArray(driver.variance(liveRef(a, 'variance'), axes, keepDims, ddof))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

export function std (a, options) {
  assertLiveArray(a, 'std')
  const { axes, keepDims, ddof } = parseReductionOptions(options, a.ndim, 'std')
  try {
    return new MLXArray(driver.std(liveRef(a, 'std'), axes, keepDims, ddof))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

export function norm (a, options) {
  assertLiveArray(a, 'norm')
  const { axes, keepDims, ord } = parseReductionOptions(options, a.ndim, 'norm')
  try {
    return new MLXArray(driver.norm(liveRef(a, 'norm'), ord, axes, keepDims))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

export function argmax (a, options) {
  assertLiveArray(a, 'argmax')
  const { singleAxis, keepDims } = parseReductionOptions(options, a.ndim, 'argmax', true)
  try {
    return new MLXArray(driver.argmax(liveRef(a, 'argmax'), singleAxis, keepDims))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

export function argmin (a, options) {
  assertLiveArray(a, 'argmin')
  const { singleAxis, keepDims } = parseReductionOptions(options, a.ndim, 'argmin', true)
  try {
    return new MLXArray(driver.argmin(liveRef(a, 'argmin'), singleAxis, keepDims))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

// Attach chainable shape/view methods onto MLXArray.prototype
MLXArray.prototype.reshape = function (shape) {
  return reshape(this, shape)
}
MLXArray.prototype.flatten = function (startAxis, endAxis) {
  return flatten(this, startAxis, endAxis)
}
MLXArray.prototype.squeeze = function (axes) {
  return squeeze(this, axes)
}
MLXArray.prototype.expandDims = function (axes) {
  return expandDims(this, axes)
}
MLXArray.prototype.transpose = function (axes) {
  return transpose(this, axes)
}
Object.defineProperty(MLXArray.prototype, 'T', {
  get () {
    return transpose(this)
  },
  configurable: true,
  enumerable: false
})
MLXArray.prototype.broadcastTo = function (shape) {
  return broadcastTo(this, shape)
}
MLXArray.prototype.contiguous = function () {
  return contiguous(this)
}
MLXArray.prototype.slice = function (start, stop, strides) {
  return slice(this, start, stop, strides)
}
MLXArray.prototype.take = function (indices, options) {
  return take(this, indices, options)
}
MLXArray.prototype.split = function (indicesOrSections, options) {
  return split(this, indicesOrSections, options)
}
MLXArray.prototype.add = function (other) { return add(this, other) }
MLXArray.prototype.sub = function (other) { return sub(this, other) }
MLXArray.prototype.mul = function (other) { return mul(this, other) }
MLXArray.prototype.div = function (other) { return div(this, other) }
MLXArray.prototype.pow = function (other) { return pow(this, other) }
MLXArray.prototype.neg = function () { return neg(this) }
MLXArray.prototype.abs = function () { return abs(this) }
MLXArray.prototype.sqrt = function () { return sqrt(this) }
MLXArray.prototype.rsqrt = function () { return rsqrt(this) }
MLXArray.prototype.square = function () { return square(this) }
MLXArray.prototype.exp = function () { return exp(this) }
MLXArray.prototype.log = function () { return log(this) }
MLXArray.prototype.log1p = function () { return log1p(this) }
MLXArray.prototype.expm1 = function () { return expm1(this) }
MLXArray.prototype.sin = function () { return sin(this) }
MLXArray.prototype.cos = function () { return cos(this) }
MLXArray.prototype.floor = function () { return floor(this) }
MLXArray.prototype.ceil = function () { return ceil(this) }
MLXArray.prototype.round = function (decimalsOrOptions) { return round(this, decimalsOrOptions) }
MLXArray.prototype.sign = function () { return sign(this) }
MLXArray.prototype.isnan = function () { return isnan(this) }
MLXArray.prototype.isinf = function () { return isinf(this) }
MLXArray.prototype.isfinite = function () { return isfinite(this) }
MLXArray.prototype.clip = function (minVal, maxVal) { return clip(this, minVal, maxVal) }
MLXArray.prototype.sum = function (options) { return sum(this, options) }
MLXArray.prototype.mean = function (options) { return mean(this, options) }
MLXArray.prototype.min = function (options) { return min(this, options) }
MLXArray.prototype.max = function (options) { return max(this, options) }
MLXArray.prototype.logsumexp = function (options) { return logsumexp(this, options) }
MLXArray.prototype.variance = function (options) { return variance(this, options) }
MLXArray.prototype.std = function (options) { return std(this, options) }
MLXArray.prototype.norm = function (options) { return norm(this, options) }
MLXArray.prototype.argmax = function (options) { return argmax(this, options) }
MLXArray.prototype.argmin = function (options) { return argmin(this, options) }
