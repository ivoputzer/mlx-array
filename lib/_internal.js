import os from 'node:os'
import path from 'node:path'
import { MLXArray } from './array.js'
import { ERR_CODES, MLXError, wrapNativeError } from './errors.js'
import { isMLXArray } from './tidy.js'

export const INT32_MIN = -0x80000000
export const INT32_MAX = 0x7fffffff
export const MAX_NDIM = 64

export const FLOAT_DTYPES = new Set(['float16', 'bfloat16', 'float32'])
export const INTEGER_DTYPES = new Set(['int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32'])

export function isAxisArray (val) {
  return Array.isArray(val) || val instanceof Int32Array
}

export function isIntegerTypedArray (val) {
  return (
    val instanceof Int32Array ||
    val instanceof Uint32Array ||
    val instanceof Int16Array ||
    val instanceof Uint16Array ||
    val instanceof Int8Array ||
    val instanceof Uint8Array ||
    val instanceof BigInt64Array
  )
}

export function assertIntegerLeaves (node, requireNonNegative, errMsg) {
  if (Array.isArray(node)) {
    for (let i = 0; i < node.length; i++) {
      assertIntegerLeaves(node[i], requireNonNegative, errMsg)
    }
    return
  }
  if (typeof node === 'bigint') return
  if (Number.isInteger(node) && (!requireNonNegative || node >= 0)) return
  throw new MLXError(ERR_CODES.INVALID_DTYPE, `${errMsg}, received ${String(node)}`)
}

export function isPlainObject (val) {
  if (
    val === null ||
    typeof val !== 'object' ||
    Array.isArray(val) ||
    isMLXArray(val) ||
    ArrayBuffer.isView(val)
  ) {
    return false
  }
  const proto = Object.getPrototypeOf(val)
  return proto === Object.prototype || proto === null
}

export function ensurePlainOptions (options, fnName) {
  if (options === undefined || options === null) return {}
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() options must be a plain object`)
  }
  return options
}

export function assertObjectOptions (options, fnName) {
  if (options === null || typeof options !== 'object' || Array.isArray(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() options must be an object`)
  }
}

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

export function liveRefs (list, fnName) {
  return list.map(t => liveRef(t, fnName))
}

export function assertFloatArray (tensor, fnName, label) {
  if (!FLOAT_DTYPES.has(tensor.dtype)) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `${fnName}() ${label} must have a floating-point dtype (float16, bfloat16, or float32), received "${tensor.dtype}"`
    )
  }
}

export function assert1dFloatParam (tensor, expectedLen, fnName, label) {
  if (tensor === null || tensor === undefined) return null
  assertLiveArray(tensor, fnName)
  assertFloatArray(tensor, fnName, label)
  const shape = tensor.shape
  if (shape.length !== 1 || shape[0] !== expectedLen) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() ${label} must be 1D with length ${expectedLen}, got [${shape.join(', ')}]`
    )
  }
  return tensor
}

export function resolveBoolOption (val, defaultVal, fnName, optName) {
  const resolved = val === undefined ? defaultVal : val
  if (typeof resolved !== 'boolean') {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() ${optName} must be a boolean`)
  }
  return resolved
}

export function assertPositiveFinite (val, fnName, optName) {
  if (typeof val !== 'number' || !Number.isFinite(val) || val <= 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${optName} must be a positive finite number, received ${String(val)}`
    )
  }
  return val
}

export function assertIntInRange (val, min, max, code, fnName, optName) {
  if (!Number.isInteger(val) || val < min || val > max) {
    throw new MLXError(
      code,
      `${fnName}() ${optName} must be an integer in [${min}, ${max}], received ${String(val)}`
    )
  }
  return val
}

export function shapesEqual (a, b) {
  if (a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false
  }
  return true
}

export function normalizeAxis (axis, ndim, fnName = 'operation', allowScalar = true) {
  if (!Number.isInteger(axis)) {
    throw new MLXError(ERR_CODES.OUT_OF_BOUNDS, `${fnName}() axis must be an integer, received ${String(axis)}`)
  }
  if (ndim === 0) {
    if (allowScalar && (axis === 0 || axis === -1)) return 0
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

export function normalizeAxes (axes, ndim, fnName = 'operation') {
  const list = isAxisArray(axes) ? Array.from(axes) : [axes]
  const out = new Int32Array(list.length)
  const seen = new Set()
  for (let i = 0; i < list.length; i++) {
    const norm = normalizeAxis(list[i], ndim, fnName)
    if (seen.has(norm)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() received duplicate axis ${list[i]}`)
    }
    seen.add(norm)
    out[i] = norm
  }
  return out
}

export function callNative (callFn, fallbackCode) {
  try {
    return callFn()
  } catch (err) {
    throw wrapNativeError(err, fallbackCode)
  }
}

export function callNativeArray (callFn, fallbackCode) {
  try {
    return new MLXArray(callFn())
  } catch (err) {
    throw wrapNativeError(err, fallbackCode)
  }
}

export function withOwnedTemps (fallbackCode, fn) {
  const temps = []
  const track = tensor => {
    temps.push(tensor)
    return tensor
  }
  let result
  try {
    result = fn(track)
  } catch (err) {
    throw wrapNativeError(err, fallbackCode)
  } finally {
    for (let i = 0; i < temps.length; i++) {
      temps[i].dispose()
    }
  }
  return result
}

export function wrapRawHandles (handles) {
  const out = []
  try {
    for (let i = 0; i < handles.length; i++) {
      out.push(new MLXArray(handles[i]))
    }
    return out
  } catch (err) {
    for (let i = 0; i < out.length; i++) out[i].dispose()
    throw wrapNativeError(err, ERR_CODES.EVAL_FAILED)
  }
}

export function definePrototypeMethods (Ctor, entries) {
  for (let i = 0; i < entries.length; i++) {
    const [name, fn] = entries[i]
    Ctor.prototype[name] = function (...args) {
      return fn(this, ...args)
    }
  }
}

export function resolveFilePath (filePath, fnName) {
  if (typeof filePath !== 'string' || filePath.trim().length === 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() requires a non-empty file path string`)
  }
  if (filePath.includes('\0')) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() file path must not contain embedded NUL bytes`)
  }
  if (filePath === '~') return os.homedir()
  if (filePath.startsWith('~/') || filePath.startsWith('~\\')) {
    return path.resolve(os.homedir(), filePath.slice(2))
  }
  return path.resolve(filePath)
}
