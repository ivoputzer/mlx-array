import driver from '../driver.js'
import { MLXArray } from './array.js'
import {
  assertFloatArray,
  assertIntInRange,
  assertLiveArray,
  assertObjectOptions,
  callNativeArray,
  INT32_MAX,
  INTEGER_DTYPES,
  liveRef,
  resolveBoolOption
} from './_internal.js'
import { array, scalar } from './create.js'
import { resolveDTypeCode } from './dtype.js'
import { ERR_CODES, MLXError, wrapNativeError } from './errors.js'
import { isMLXArray } from './tidy.js'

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
  return callNativeArray(() => driver.sort(liveRef(a, 'sort'), normAxis), ERR_CODES.OUT_OF_BOUNDS)
}

export function argsort (a, options) {
  assertLiveArray(a, 'argsort')
  const normAxis = parseOptionalAxis(options, a.ndim, 'argsort', -1)
  return callNativeArray(() => driver.argsort(liveRef(a, 'argsort'), normAxis), ERR_CODES.OUT_OF_BOUNDS)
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

  return callNativeArray(() => driver.argpartition(liveRef(a, 'argpartition'), normKth, normAxis), ERR_CODES.OUT_OF_BOUNDS)
}

function coerceAxisIndices (indices, fnName) {
  if (isMLXArray(indices)) {
    indices.assertAvailable()
    if (!INTEGER_DTYPES.has(indices.dtype)) {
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

function assertAlongAxisShapes (aShape, idxShape, normAxis, fnName) {
  if (normAxis === null) {
    if (idxShape.length !== 1) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `${fnName}() with axis: null expects 1D indices, got rank ${idxShape.length}`
      )
    }
    return
  }
  if (idxShape.length !== aShape.length) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() indices rank (${idxShape.length}) must match input rank (${aShape.length})`
    )
  }
  for (let d = 0; d < aShape.length; d++) {
    if (d !== normAxis && aShape[d] !== idxShape[d] && aShape[d] !== 1 && idxShape[d] !== 1) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `${fnName}() shape mismatch at axis ${d}: [${aShape.join(', ')}] vs [${idxShape.join(', ')}]`
      )
    }
  }
}

export function takeAlongAxis (a, indices, options) {
  assertLiveArray(a, 'takeAlongAxis')
  const aShape = a.shape
  const normAxis = parseOptionalAxis(options, aShape.length, 'takeAlongAxis', -1)

  let idxWrap = null
  let out
  try {
    idxWrap = coerceAxisIndices(indices, 'takeAlongAxis')
    assertAlongAxisShapes(aShape, idxWrap.tensor.shape, normAxis, 'takeAlongAxis')
    out = new MLXArray(driver.takeAlongAxis(liveRef(a, 'takeAlongAxis'), liveRef(idxWrap.tensor, 'takeAlongAxis'), normAxis))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  } finally {
    if (idxWrap?.owns) idxWrap.tensor.dispose()
  }
  return out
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
    assertAlongAxisShapes(aShape, idxShape, normAxis, 'putAlongAxis')
    assertValuesBroadcastToIndices(valWrap.tensor.shape, idxShape)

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
    reverse = resolveBoolOption(options.reverse, false, fnName, 'reverse')
    inclusive = resolveBoolOption(options.inclusive, true, fnName, 'inclusive')
    if (options.dtype !== undefined && options.dtype !== null) {
      dtypeCode = resolveDTypeCode(options.dtype)
    }
  } else {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() options must be an object, axis integer, or null`
    )
  }

  return callNativeArray(() => {
    const aRef = liveRef(a, fnName)
    return dtypeCode === null
      ? driver[driverKey](aRef, normAxis, reverse, inclusive)
      : driver[driverKey](aRef, normAxis, reverse, inclusive, dtypeCode)
  }, ERR_CODES.OUT_OF_BOUNDS)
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

  return callNativeArray(() => driver.einsum(subscripts, refs), ERR_CODES.INVALID_ARG)
}

export function repeat (a, repeats, options) {
  assertLiveArray(a, 'repeat')
  assertIntInRange(repeats, 0, INT32_MAX, ERR_CODES.INVALID_ARG, 'repeat', 'repeats')

  const normAxis = parseOptionalAxis(options, a.ndim, 'repeat', null)
  const srcShape = a.shape
  const targetLen = normAxis === null
    ? srcShape.reduce((acc, d) => acc * d, 1) * repeats
    : srcShape[normAxis] * repeats
  if (targetLen > INT32_MAX) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, 'repeat() output dimension overflows int32')
  }
  return callNativeArray(() => driver.repeat(liveRef(a, 'repeat'), repeats, normAxis), ERR_CODES.OUT_OF_BOUNDS)
}

export function tile (a, reps) {
  assertLiveArray(a, 'tile')

  let repsList
  if (typeof reps === 'number') {
    repsList = [assertIntInRange(reps, 0, INT32_MAX, ERR_CODES.INVALID_ARG, 'tile', 'reps')]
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
    repsInt32[i] = assertIntInRange(repsList[i], 0, INT32_MAX, ERR_CODES.INVALID_ARG, 'tile', `reps[${i}]`)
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

  return callNativeArray(() => driver.tile(liveRef(a, 'tile'), repsInt32), ERR_CODES.SHAPE_MISMATCH)
}

function normalizePadWidth (padWidth, ndim) {
  const axes = new Int32Array(ndim)
  const lowPad = new Int32Array(ndim)
  const highPad = new Int32Array(ndim)
  for (let i = 0; i < ndim; i++) {
    axes[i] = i
  }

  const assertPadInt = (v, label) =>
    assertIntInRange(v, 0, INT32_MAX, ERR_CODES.INVALID_ARG, 'pad', label)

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
  assertObjectOptions(options, 'pad')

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
  assertFloatArray(tensor, fnName, 'input')
  if (tensor.dtype === 'float32') {
    return { tensor, temporary: false }
  }
  return { tensor: tensor.astype('float32'), temporary: true }
}

function runUnaryLapack (a, fnName, requireSquare, execFn) {
  assertLiveArray(a, fnName)
  const shape = a.shape
  if (shape.length < 2 || (requireSquare && shape[shape.length - 1] !== shape[shape.length - 2])) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() requires a ${requireSquare ? 'square [..., N, N]' : '2D+'} matrix, got shape [${shape.join(', ')}]`
    )
  }

  const workA = ensureFloat32ForLapack(a, fnName)
  let out
  try {
    out = execFn(workA.tensor)
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.EVAL_FAILED)
  } finally {
    if (workA.temporary) workA.tensor.dispose()
  }
  return out
}

export function linalgQr (a) {
  return runUnaryLapack(a, 'linalgQr', false, work => {
    const raw = driver.linalgQr(work.ref)
    return { q: new MLXArray(raw.q), r: new MLXArray(raw.r) }
  })
}

export function linalgSvd (a, options = {}) {
  assertLiveArray(a, 'linalgSvd')
  assertObjectOptions(options, 'linalgSvd')
  const computeUv = resolveBoolOption(options.computeUv, true, 'linalgSvd', 'computeUv')
  return runUnaryLapack(a, 'linalgSvd', false, work => {
    const raw = driver.linalgSvd(liveRef(work, 'linalgSvd'), computeUv)
    return !computeUv
      ? new MLXArray(raw)
      : { u: new MLXArray(raw.u), s: new MLXArray(raw.s), vt: new MLXArray(raw.vt) }
  })
}

export function linalgInv (a) {
  return runUnaryLapack(a, 'linalgInv', true, work => new MLXArray(driver.linalgInv(work.ref)))
}

export function linalgCholesky (a, options = {}) {
  assertLiveArray(a, 'linalgCholesky')
  assertObjectOptions(options, 'linalgCholesky')
  const upper = resolveBoolOption(options.upper, false, 'linalgCholesky', 'upper')
  return runUnaryLapack(a, 'linalgCholesky', true, work =>
    new MLXArray(driver.linalgCholesky(liveRef(work, 'linalgCholesky'), upper))
  )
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
  return callNativeArray(() => driver.linalgCross(liveRef(a, 'linalgCross'), liveRef(b, 'linalgCross'), passAxis), ERR_CODES.SHAPE_MISMATCH)
}
