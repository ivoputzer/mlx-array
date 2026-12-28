import driver from '../driver.js'
import { MLXArray } from './array.js'
import { array, scalar } from './create.js'
import { resolveDTypeCode } from './dtype.js'
import { ERR_CODES, MLXError, wrapNativeError } from './errors.js'
import { assertLiveArray, liveRef } from './ops.js'
import { isMLXArray } from './tidy.js'

const INT32_MAX = 0x7fffffff

const INTEGER_INDEX_DTYPES = new Set([
  'int8',
  'int16',
  'int32',
  'int64',
  'uint8',
  'uint16',
  'uint32'
])

const FLOAT_DTYPES = new Set([
  'float16',
  'bfloat16',
  'float32'
])

function normalizeStrictAxis (axis, ndim, fnName) {
  if (typeof axis !== 'number' || !Number.isInteger(axis)) {
    throw new MLXError(
      ERR_CODES.OUT_OF_BOUNDS,
      `${fnName}() axis must be an integer, received ${String(axis)}`
    )
  }
  if (ndim === 0) {
    throw new MLXError(
      ERR_CODES.OUT_OF_BOUNDS,
      `${fnName}() axis ${axis} is out of bounds for 0D scalar tensor`
    )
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

function parseOptionalAxis (options, ndim, fnName, defaultAxis) {
  if (options === undefined) {
    return defaultAxis === null ? null : normalizeStrictAxis(defaultAxis, ndim, fnName)
  }
  if (options === null) {
    return null
  }
  if (typeof options === 'number') {
    return normalizeStrictAxis(options, ndim, fnName)
  }
  if (typeof options !== 'object' || Array.isArray(options)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() options must be an object, axis integer, or null`
    )
  }
  const rawAxis = options.axis === undefined ? defaultAxis : options.axis
  if (rawAxis === null) {
    return null
  }
  return normalizeStrictAxis(rawAxis, ndim, fnName)
}

function assertIntegerLeaves (node, fnName) {
  if (Array.isArray(node)) {
    for (let i = 0; i < node.length; i++) {
      assertIntegerLeaves(node[i], fnName)
    }
    return
  }
  if (typeof node === 'bigint') return
  if (typeof node === 'number' && Number.isInteger(node)) return
  throw new MLXError(
    ERR_CODES.INVALID_DTYPE,
    `${fnName}() indices array must contain only integers, received ${String(node)}`
  )
}

// ============================================================================
// 1. SORTING, CUMULATIVE & STRUCTURAL INDEXING / PADDING OPS (GPU STREAM)
// ============================================================================

export function sort (a, options) {
  assertLiveArray(a, 'sort')
  const normAxis = parseOptionalAxis(options, a.ndim, 'sort', -1)
  try {
    return new MLXArray(driver.sort(liveRef(a, 'sort'), normAxis))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

export function argsort (a, options) {
  assertLiveArray(a, 'argsort')
  const normAxis = parseOptionalAxis(options, a.ndim, 'argsort', -1)
  try {
    return new MLXArray(driver.argsort(liveRef(a, 'argsort'), normAxis))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

export function argpartition (a, kth, options) {
  assertLiveArray(a, 'argpartition')
  if (typeof kth !== 'number' || !Number.isInteger(kth)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `argpartition() kth must be an integer, received ${String(kth)}`
    )
  }

  const shape = a.shape
  const normAxis = parseOptionalAxis(options, shape.length, 'argpartition', -1)
  const axisSize = normAxis === null
    ? shape.reduce((acc, d) => acc * d, 1)
    : shape[normAxis]

  const normKth = kth < 0 ? kth + axisSize : kth
  if (normKth < 0 || normKth >= axisSize) {
    throw new MLXError(
      ERR_CODES.OUT_OF_BOUNDS,
      `argpartition() kth (${kth}) is out of bounds for axis size ${axisSize}`
    )
  }

  try {
    return new MLXArray(driver.argpartition(liveRef(a, 'argpartition'), normKth, normAxis))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

export function takeAlongAxis (a, indices, options) {
  assertLiveArray(a, 'takeAlongAxis')
  const aShape = a.shape
  const normAxis = parseOptionalAxis(options, aShape.length, 'takeAlongAxis', -1)

  let idxTensor = null
  let ownsIdx = false

  if (isMLXArray(indices)) {
    indices.assertAvailable()
    if (!INTEGER_INDEX_DTYPES.has(indices.dtype)) {
      throw new MLXError(
        ERR_CODES.INVALID_DTYPE,
        `takeAlongAxis() indices tensor must have an integer dtype, received "${indices.dtype}"`
      )
    }
    idxTensor = indices
  } else if (Array.isArray(indices)) {
    assertIntegerLeaves(indices, 'takeAlongAxis')
    idxTensor = array(indices, { dtype: 'int32' })
    ownsIdx = true
  } else if (
    indices instanceof Int32Array ||
    indices instanceof Uint32Array ||
    indices instanceof Int16Array ||
    indices instanceof Uint16Array ||
    indices instanceof Int8Array ||
    indices instanceof Uint8Array ||
    indices instanceof BigInt64Array
  ) {
    idxTensor = array(indices)
    ownsIdx = true
  } else {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'takeAlongAxis() indices must be an integer MLXArray, integer TypedArray, or nested JS integer array'
    )
  }

  let out
  try {
    const idxShape = idxTensor.shape
    if (normAxis === null) {
      if (idxShape.length !== 1) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `takeAlongAxis() with axis: null expects 1D indices, got rank ${idxShape.length}`
        )
      }
    } else {
      if (idxShape.length !== aShape.length) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `takeAlongAxis() indices rank (${idxShape.length}) must match input rank (${aShape.length})`
        )
      }
      for (let d = 0; d < aShape.length; d++) {
        if (d === normAxis) continue
        if (aShape[d] !== idxShape[d] && aShape[d] !== 1 && idxShape[d] !== 1) {
          throw new MLXError(
            ERR_CODES.SHAPE_MISMATCH,
            `takeAlongAxis() shape mismatch at axis ${d}: [${aShape.join(', ')}] vs [${idxShape.join(', ')}]`
          )
        }
      }
    }

    out = new MLXArray(driver.takeAlongAxis(liveRef(a, 'takeAlongAxis'), liveRef(idxTensor, 'takeAlongAxis'), normAxis))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  } finally {
    if (ownsIdx && idxTensor) {
      idxTensor.dispose()
    }
  }
  return out
}

function coerceAxisIndices (indices, fnName) {
  if (isMLXArray(indices)) {
    indices.assertAvailable()
    if (!INTEGER_INDEX_DTYPES.has(indices.dtype)) {
      throw new MLXError(
        ERR_CODES.INVALID_DTYPE,
        `${fnName}() indices tensor must have an integer dtype, received "${indices.dtype}"`
      )
    }
    return { tensor: indices, owns: false }
  }
  if (Array.isArray(indices)) {
    assertIntegerLeaves(indices, fnName)
    return { tensor: array(indices, { dtype: 'int32' }), owns: true }
  }
  if (
    indices instanceof Int32Array ||
    indices instanceof Uint32Array ||
    indices instanceof Int16Array ||
    indices instanceof Uint16Array ||
    indices instanceof Int8Array ||
    indices instanceof Uint8Array ||
    indices instanceof BigInt64Array
  ) {
    return { tensor: array(indices), owns: true }
  }
  if (ArrayBuffer.isView(indices)) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `${fnName}() indices TypedArray must have an integer element type`
    )
  }
  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    `${fnName}() indices must be an integer MLXArray, integer TypedArray, or nested JS integer array`
  )
}

function coercePutValues (values, targetDtype) {
  if (isMLXArray(values)) {
    values.assertAvailable()
    return { tensor: values, owns: false }
  }
  if (typeof values === 'number' || typeof values === 'boolean' || typeof values === 'bigint') {
    return { tensor: scalar(values, targetDtype), owns: true }
  }
  if (Array.isArray(values) || (ArrayBuffer.isView(values) && !(values instanceof DataView))) {
    return { tensor: array(values, { dtype: targetDtype }), owns: true }
  }
  throw new MLXError(
    ERR_CODES.INVALID_RESOURCE,
    'putAlongAxis() values must be an MLXArray, TypedArray, nested array, or primitive scalar'
  )
}

function assertValuesBroadcastToIndices (valShape, idxShape) {
  let effectiveVal = valShape
  if (valShape.length > idxShape.length) {
    const extra = valShape.length - idxShape.length
    for (let i = 0; i < extra; i++) {
      if (valShape[i] !== 1) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `putAlongAxis() values shape [${valShape.join(', ')}] cannot broadcast to indices shape [${idxShape.join(', ')}]`
        )
      }
    }
    effectiveVal = valShape.slice(extra)
  }

  const offset = idxShape.length - effectiveVal.length
  for (let i = 0; i < effectiveVal.length; i++) {
    const vd = effectiveVal[i]
    const id = idxShape[offset + i]
    if (vd !== id && vd !== 1 && id !== 1) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `putAlongAxis() values shape [${valShape.join(', ')}] cannot broadcast with indices shape [${idxShape.join(', ')}]`
      )
    }
  }
}

export function putAlongAxis (a, indices, values, options) {
  assertLiveArray(a, 'putAlongAxis')
  const aShape = a.shape
  const normAxis = parseOptionalAxis(options, aShape.length, 'putAlongAxis', -1)

  let idxWrap = null
  let valWrap = null
  let out
  try {
    idxWrap = coerceAxisIndices(indices, 'putAlongAxis')
    valWrap = coercePutValues(values, a.dtype)

    const idxShape = idxWrap.tensor.shape
    const valShape = valWrap.tensor.shape

    if (normAxis === null) {
      if (idxShape.length !== 1) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `putAlongAxis() with axis: null expects 1D indices, got rank ${idxShape.length}`
        )
      }
      assertValuesBroadcastToIndices(valShape, idxShape)
    } else {
      if (idxShape.length !== aShape.length) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `putAlongAxis() indices rank (${idxShape.length}) must match input rank (${aShape.length})`
        )
      }
      for (let d = 0; d < aShape.length; d++) {
        if (d === normAxis) continue
        if (aShape[d] !== idxShape[d] && aShape[d] !== 1 && idxShape[d] !== 1) {
          throw new MLXError(
            ERR_CODES.SHAPE_MISMATCH,
            `putAlongAxis() shape mismatch at axis ${d}: [${aShape.join(', ')}] vs [${idxShape.join(', ')}]`
          )
        }
      }
      assertValuesBroadcastToIndices(valShape, idxShape)
    }

    out = new MLXArray(
      driver.putAlongAxis(
        liveRef(a, 'putAlongAxis'),
        liveRef(idxWrap.tensor, 'putAlongAxis'),
        liveRef(valWrap.tensor, 'putAlongAxis'),
        normAxis
      )
    )
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  } finally {
    if (idxWrap?.owns) idxWrap.tensor.dispose()
    if (valWrap?.owns) valWrap.tensor.dispose()
  }
  return out
}

function runCumulative (driverKey, fnName, a, options) {
  assertLiveArray(a, fnName)

  let normAxis = null
  let reverse = false
  let inclusive = true
  let dtypeCode = null

  if (options === undefined || options === null) {
    normAxis = null
  } else if (typeof options === 'number') {
    normAxis = normalizeStrictAxis(options, a.ndim, fnName)
  } else if (typeof options === 'object' && !Array.isArray(options)) {
    if (options.axis !== undefined && options.axis !== null) {
      normAxis = normalizeStrictAxis(options.axis, a.ndim, fnName)
    }
    if (options.reverse !== undefined) {
      if (typeof options.reverse !== 'boolean') {
        throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() reverse option must be a boolean`)
      }
      reverse = options.reverse
    }
    if (options.inclusive !== undefined) {
      if (typeof options.inclusive !== 'boolean') {
        throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() inclusive option must be a boolean`)
      }
      inclusive = options.inclusive
    }
    if (options.dtype !== undefined && options.dtype !== null) {
      dtypeCode = resolveDTypeCode(options.dtype)
    }
  } else {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() options must be an object, axis integer, or null`
    )
  }

  try {
    const aRef = liveRef(a, fnName)
    const ref = dtypeCode === null
      ? driver[driverKey](aRef, normAxis, reverse, inclusive)
      : driver[driverKey](aRef, normAxis, reverse, inclusive, dtypeCode)
    return new MLXArray(ref)
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

export function cumsum (a, options) {
  return runCumulative('cumsum', 'cumsum', a, options)
}

export function cumprod (a, options) {
  return runCumulative('cumprod', 'cumprod', a, options)
}

export function einsum (subscripts, ...operands) {
  if (typeof subscripts !== 'string' || subscripts.trim().length === 0 || subscripts.includes('\0')) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'einsum() subscripts must be a non-empty string without NUL bytes')
  }

  const rawList = (operands.length === 1 && Array.isArray(operands[0]))
    ? operands[0]
    : operands

  if (rawList.length === 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'einsum() requires at least one operand tensor')
  }

  // Snapshot operand elements once, then extract liveRef() after all array getters have executed (TOCTOU defense)
  const list = Array.from(rawList)
  for (let i = 0; i < list.length; i++) {
    assertLiveArray(list[i], 'einsum')
  }
  const refs = new Array(list.length)
  for (let i = 0; i < list.length; i++) {
    refs[i] = liveRef(list[i], 'einsum')
  }

  try {
    return new MLXArray(driver.einsum(subscripts, refs))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.INVALID_ARG)
  }
}

export function repeat (a, repeats, options) {
  assertLiveArray(a, 'repeat')
  if (typeof repeats !== 'number' || !Number.isInteger(repeats) || repeats < 0 || repeats > INT32_MAX) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `repeat() repeats must be a non-negative integer, received ${String(repeats)}`
    )
  }

  const normAxis = parseOptionalAxis(options, a.ndim, 'repeat', null)
  const srcShape = a.shape
  const targetLen = normAxis === null
    ? srcShape.reduce((acc, d) => acc * d, 1) * repeats
    : srcShape[normAxis] * repeats
  if (targetLen > INT32_MAX) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, 'repeat() output dimension overflows int32')
  }
  try {
    return new MLXArray(driver.repeat(liveRef(a, 'repeat'), repeats, normAxis))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

export function tile (a, reps) {
  assertLiveArray(a, 'tile')

  let repsList
  if (typeof reps === 'number') {
    if (!Number.isInteger(reps) || reps < 0 || reps > INT32_MAX) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `tile() reps must be a non-negative integer or array of non-negative integers, received ${String(reps)}`
      )
    }
    repsList = [reps]
  } else if (Array.isArray(reps) || reps instanceof Int32Array) {
    if (reps.length === 0) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'tile() reps array cannot be empty')
    }
    repsList = Array.from(reps)
  } else {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'tile() reps must be a non-negative integer or non-empty array of non-negative integers'
    )
  }

  const repsInt32 = new Int32Array(repsList.length)
  for (let i = 0; i < repsList.length; i++) {
    const r = repsList[i]
    if (typeof r !== 'number' || !Number.isInteger(r) || r < 0 || r > INT32_MAX) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `tile() repetition count at index ${i} must be a non-negative integer, received ${String(r)}`
      )
    }
    repsInt32[i] = r
  }

  const srcShape = a.shape
  const outRank = Math.max(srcShape.length, repsInt32.length)
  for (let i = 0; i < outRank; i++) {
    const dim = srcShape[srcShape.length - 1 - i] ?? 1
    const rep = repsInt32[repsInt32.length - 1 - i] ?? 1
    if (dim * rep > INT32_MAX) {
      throw new MLXError(ERR_CODES.SHAPE_MISMATCH, 'tile() output dimension overflows int32')
    }
  }

  try {
    return new MLXArray(driver.tile(liveRef(a, 'tile'), repsInt32))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  }
}

function normalizePadWidth (padWidth, ndim) {
  const axes = new Int32Array(ndim)
  const lowPad = new Int32Array(ndim)
  const highPad = new Int32Array(ndim)
  for (let i = 0; i < ndim; i++) {
    axes[i] = i
  }

  const assertPadInt = (v, label) => {
    if (typeof v !== 'number' || !Number.isInteger(v) || v < 0 || v > INT32_MAX) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `pad() ${label} must be a non-negative integer, received ${String(v)}`
      )
    }
    return v
  }

  if (typeof padWidth === 'number') {
    const p = assertPadInt(padWidth, 'padWidth')
    lowPad.fill(p)
    highPad.fill(p)
    return { axes, lowPad, highPad }
  }

  if (!Array.isArray(padWidth) && !(padWidth instanceof Int32Array)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'pad() padWidth must be a non-negative integer, [before, after] pair, or per-axis [[before, after], ...] pairs'
    )
  }

  if (padWidth.length === 2 && typeof padWidth[0] === 'number' && typeof padWidth[1] === 'number') {
    const before = assertPadInt(padWidth[0], 'before')
    const after = assertPadInt(padWidth[1], 'after')
    lowPad.fill(before)
    highPad.fill(after)
    return { axes, lowPad, highPad }
  }

  if (padWidth instanceof Int32Array) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'pad() Int32Array padWidth must be a 2-element [before, after] pair'
    )
  }

  for (let i = 0; i < padWidth.length; i++) {
    const pair = padWidth[i]
    if ((!Array.isArray(pair) && !(pair instanceof Int32Array)) || pair.length !== 2) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'pad() padWidth must be a non-negative integer, [before, after] pair, or per-axis [[before, after], ...] pairs'
      )
    }
    assertPadInt(pair[0], `padWidth[${i}][0]`)
    assertPadInt(pair[1], `padWidth[${i}][1]`)
  }

  if (padWidth.length !== ndim) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `pad() per-axis padWidth length (${padWidth.length}) must match tensor rank (${ndim})`
    )
  }

  for (let i = 0; i < ndim; i++) {
    lowPad[i] = padWidth[i][0]
    highPad[i] = padWidth[i][1]
  }
  return { axes, lowPad, highPad }
}

export function pad (a, padWidth, options = {}) {
  assertLiveArray(a, 'pad')
  if (typeof options !== 'object' || options === null || Array.isArray(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'pad() options must be an object')
  }

  const mode = options.mode === undefined ? 'constant' : options.mode
  if (mode !== 'constant' && mode !== 'edge') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `pad() mode must be "constant" or "edge", received "${String(mode)}"`
    )
  }

  const shape = a.shape
  const { axes, lowPad, highPad } = normalizePadWidth(padWidth, shape.length)
  for (let i = 0; i < shape.length; i++) {
    if (shape[i] + lowPad[i] + highPad[i] > INT32_MAX) {
      throw new MLXError(ERR_CODES.SHAPE_MISMATCH, `pad() output size along axis ${i} overflows int32`)
    }
    if (mode === 'edge' && shape[i] === 0 && (lowPad[i] > 0 || highPad[i] > 0)) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `pad() with mode "edge" cannot pad empty axis ${i} of size 0`
      )
    }
  }

  const rawValue = options.value === undefined ? 0 : options.value
  const targetDtype = a.dtype
  let valTensor = null
  let ownsVal = false

  if (isMLXArray(rawValue)) {
    rawValue.assertAvailable()
    if (rawValue.ndim !== 0) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `pad() value tensor must be a 0D scalar, got shape [${rawValue.shape.join(', ')}]`
      )
    }
    if (rawValue.dtype === targetDtype) {
      valTensor = rawValue
    } else {
      valTensor = rawValue.astype(targetDtype)
      ownsVal = true
    }
  } else if (typeof rawValue === 'number' || typeof rawValue === 'boolean' || typeof rawValue === 'bigint') {
    if (typeof rawValue === 'number' && targetDtype === 'int64' && (!Number.isFinite(rawValue) || !Number.isInteger(rawValue))) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `Cannot convert pad value ${String(rawValue)} to int64`)
    }
    valTensor = scalar(rawValue, { dtype: targetDtype })
    ownsVal = true
  } else {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'pad() value must be a scalar number, boolean, bigint, or 0D MLXArray'
    )
  }

  let out
  try {
    out = new MLXArray(driver.pad(liveRef(a, 'pad'), axes, lowPad, highPad, liveRef(valTensor, 'pad'), mode))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.INVALID_ARG)
  } finally {
    if (ownsVal && valTensor) {
      valTensor.dispose()
    }
  }
  return out
}

// ============================================================================
// 2. DENSE LINEAR ALGEBRA DECOMPOSITIONS (CPU LAPACK STREAM & GPU CROSS)
// ============================================================================

function ensureFloat32ForLapack (tensor, fnName) {
  const dt = tensor.dtype
  if (!FLOAT_DTYPES.has(dt)) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `${fnName}() requires a floating-point tensor, received dtype "${dt}"`
    )
  }
  if (dt === 'float32') {
    return { tensor, temporary: false }
  }
  return { tensor: tensor.astype('float32'), temporary: true }
}

export function linalgQr (a) {
  assertLiveArray(a, 'linalgQr')
  const shape = a.shape
  if (shape.length < 2) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `linalgQr() requires at least a 2D matrix, got shape [${shape.join(', ')}]`
    )
  }

  let workA = null
  let out
  try {
    workA = ensureFloat32ForLapack(a, 'linalgQr')
    const raw = driver.linalgQr(workA.tensor.ref)
    out = {
      q: new MLXArray(raw.q),
      r: new MLXArray(raw.r)
    }
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.EVAL_FAILED)
  } finally {
    if (workA?.temporary) workA.tensor.dispose()
  }
  return out
}

export function linalgSvd (a, options = {}) {
  assertLiveArray(a, 'linalgSvd')
  if (typeof options !== 'object' || options === null || Array.isArray(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'linalgSvd() options must be an object')
  }
  if (options.computeUv !== undefined && typeof options.computeUv !== 'boolean') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'linalgSvd() computeUv option must be a boolean')
  }
  const computeUv = options.computeUv ?? true

  const shape = a.shape
  if (shape.length < 2) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `linalgSvd() requires at least a 2D matrix, got shape [${shape.join(', ')}]`
    )
  }

  let workA = null
  let out
  try {
    workA = ensureFloat32ForLapack(a, 'linalgSvd')
    const raw = driver.linalgSvd(liveRef(workA.tensor, 'linalgSvd'), computeUv)
    out = !computeUv
      ? new MLXArray(raw)
      : {
          u: new MLXArray(raw.u),
          s: new MLXArray(raw.s),
          vt: new MLXArray(raw.vt)
        }
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.EVAL_FAILED)
  } finally {
    if (workA?.temporary) workA.tensor.dispose()
  }
  return out
}

export function linalgInv (a) {
  assertLiveArray(a, 'linalgInv')
  const shape = a.shape
  if (shape.length < 2 || shape[shape.length - 1] !== shape[shape.length - 2]) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `linalgInv() requires a square [..., N, N] matrix, got shape [${shape.join(', ')}]`
    )
  }

  let workA = null
  let out
  try {
    workA = ensureFloat32ForLapack(a, 'linalgInv')
    out = new MLXArray(driver.linalgInv(workA.tensor.ref))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.EVAL_FAILED)
  } finally {
    if (workA?.temporary) workA.tensor.dispose()
  }
  return out
}

export function linalgCholesky (a, options = {}) {
  assertLiveArray(a, 'linalgCholesky')
  if (typeof options !== 'object' || options === null || Array.isArray(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'linalgCholesky() options must be an object')
  }
  if (options.upper !== undefined && typeof options.upper !== 'boolean') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'linalgCholesky() upper option must be a boolean')
  }
  const upper = options.upper ?? false

  const shape = a.shape
  if (shape.length < 2 || shape[shape.length - 1] !== shape[shape.length - 2]) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `linalgCholesky() requires a square [..., N, N] matrix, got shape [${shape.join(', ')}]`
    )
  }

  let workA = null
  let out
  try {
    workA = ensureFloat32ForLapack(a, 'linalgCholesky')
    out = new MLXArray(driver.linalgCholesky(liveRef(workA.tensor, 'linalgCholesky'), upper))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.EVAL_FAILED)
  } finally {
    if (workA?.temporary) workA.tensor.dispose()
  }
  return out
}

export function linalgSolve (a, b) {
  assertLiveArray(a, 'linalgSolve')
  assertLiveArray(b, 'linalgSolve')

  const aShape = a.shape
  const bShape = b.shape
  if (aShape.length < 2 || aShape[aShape.length - 1] !== aShape[aShape.length - 2]) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `linalgSolve() requires a square [..., N, N] coefficient matrix, got [${aShape.join(', ')}]`
    )
  }
  if (bShape.length < 1) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      'linalgSolve() right-hand side b must be at least 1D'
    )
  }

  const n = aShape[aShape.length - 1]
  if (bShape.length === 1) {
    if (aShape.length !== 2 || bShape[0] !== n) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `linalgSolve() incompatible shapes [${aShape.join(', ')}] and [${bShape.join(', ')}]`
      )
    }
  } else {
    if (bShape.length !== aShape.length || bShape[bShape.length - 2] !== n) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `linalgSolve() incompatible shapes [${aShape.join(', ')}] and [${bShape.join(', ')}]`
      )
    }
    for (let i = 0; i < aShape.length - 2; i++) {
      if (aShape[i] !== bShape[i] && aShape[i] !== 1 && bShape[i] !== 1) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `linalgSolve() incompatible batch dimensions [${aShape.join(', ')}] and [${bShape.join(', ')}]`
        )
      }
    }
  }

  let workA = null
  let workB = null
  let out
  try {
    workA = ensureFloat32ForLapack(a, 'linalgSolve')
    workB = ensureFloat32ForLapack(b, 'linalgSolve')
    out = new MLXArray(driver.linalgSolve(liveRef(workA.tensor, 'linalgSolve'), liveRef(workB.tensor, 'linalgSolve')))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.EVAL_FAILED)
  } finally {
    if (workA?.temporary) workA.tensor.dispose()
    if (workB?.temporary) workB.tensor.dispose()
  }
  return out
}

export function linalgCross (a, b, options) {
  assertLiveArray(a, 'linalgCross')
  assertLiveArray(b, 'linalgCross')

  if (a.dtype === 'bool' || b.dtype === 'bool') {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      'linalgCross() does not support boolean tensors'
    )
  }

  let rawAxis = -1
  if (options === undefined) {
    rawAxis = -1
  } else if (typeof options === 'number') {
    rawAxis = options
  } else if (typeof options === 'object' && options !== null && !Array.isArray(options)) {
    rawAxis = options.axis === undefined ? -1 : options.axis
  } else {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'linalgCross() options must be an object or axis integer'
    )
  }

  const aShape = a.shape
  const bShape = b.shape
  const axisA = normalizeStrictAxis(rawAxis, aShape.length, 'linalgCross')
  const axisB = normalizeStrictAxis(rawAxis, bShape.length, 'linalgCross')

  if (aShape[axisA] !== 3 || bShape[axisB] !== 3) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `linalgCross() requires dimension size 3 along axis ${rawAxis}, got [${aShape.join(', ')}] and [${bShape.join(', ')}]`
    )
  }

  const maxRank = Math.max(aShape.length, bShape.length)
  for (let i = 0; i < maxRank; i++) {
    const da = aShape[aShape.length - 1 - i] ?? 1
    const db = bShape[bShape.length - 1 - i] ?? 1
    if (da !== db && da !== 1 && db !== 1) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `linalgCross() shapes [${aShape.join(', ')}] and [${bShape.join(', ')}] are not broadcast-compatible`
      )
    }
  }

  const passAxis = aShape.length === bShape.length ? axisA : rawAxis
  try {
    return new MLXArray(driver.linalgCross(liveRef(a, 'linalgCross'), liveRef(b, 'linalgCross'), passAxis))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  }
}
