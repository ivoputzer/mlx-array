import driver from '../driver.js'
import { MLXArray } from './array.js'
import {
  createStagingTypedArray,
  DTYPE_TO_CODE,
  inspectTypedArray,
  resolveDType,
  resolveDTypeCode
} from './dtype.js'
import { ERR_CODES, MLXError, wrapNativeError } from './errors.js'
import { isMLXArray } from './tidy.js'

const INT32_MAX = 0x7fffffff
const MAX_NDIM = 64
const MAX_ALIGNED_BUFFER_BYTES = 4 * 1024 * 1024 * 1024

function extractDTypeOption (options, defaultDtype = 'float32') {
  if (options === undefined || options === null) return resolveDType(defaultDtype)
  if (typeof options === 'string') return resolveDType(options)
  if (typeof options === 'object' && !Array.isArray(options)) {
    return options.dtype !== undefined ? resolveDType(options.dtype) : resolveDType(defaultDtype)
  }
  throw new MLXError(ERR_CODES.INVALID_ARG, 'Options must be an object like { dtype: "float32" }')
}

export function normalizeShape (shape) {
  if (!Array.isArray(shape) && !(shape instanceof Int32Array)) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, 'Shape must be an array of non-negative integers')
  }
  if (shape.length > MAX_NDIM) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `Shape rank (${shape.length}) exceeds maximum supported rank (${MAX_NDIM})`
    )
  }
  const out = new Int32Array(shape.length)
  let product = 1
  for (let i = 0; i < shape.length; i++) {
    const dim = shape[i]
    if (typeof dim !== 'number' || !Number.isInteger(dim) || dim < 0 || dim > INT32_MAX) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `Invalid shape dimension at axis ${i}: ${String(dim)} (expected non-negative integer)`
      )
    }
    if (dim > 0 && product > Math.floor(Number.MAX_SAFE_INTEGER / dim)) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        'Shape element count exceeds Number.MAX_SAFE_INTEGER'
      )
    }
    out[i] = dim
    product *= dim
  }
  return { shapeInt32: out, product }
}

function inferNestedArray (root) {
  const shape = []
  let probe = root
  while (Array.isArray(probe)) {
    shape.push(probe.length)
    if (probe.length === 0) break
    probe = probe[0]
  }

  const leaves = []
  let hasBool = false
  let hasNumber = false
  let hasBigInt = false

  function walk (node, depth) {
    if (depth < shape.length) {
      if (!Array.isArray(node) || node.length !== shape[depth]) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `Ragged nested array at depth ${depth}: expected length ${shape[depth]}`
        )
      }
      for (let i = 0; i < node.length; i++) {
        walk(node[i], depth + 1)
      }
      return
    }

    if (Array.isArray(node)) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `Ragged nested array: unexpected nested array beyond depth ${shape.length}`
      )
    }

    const t = typeof node
    if (t === 'boolean') {
      hasBool = true
    } else if (t === 'number') {
      hasNumber = true
    } else if (t === 'bigint') {
      hasBigInt = true
    } else {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `Unsupported array element value of type "${t}"`
      )
    }
    leaves.push(node)
  }

  walk(root, 0)

  if (hasBigInt && (hasNumber || hasBool)) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      'Cannot mix BigInt with Number or Boolean elements without converting types explicitly'
    )
  }

  let inferredDtype = 'float32'
  if (leaves.length > 0) {
    if (hasBigInt) inferredDtype = 'int64'
    else if (hasBool && !hasNumber) inferredDtype = 'bool'
  }

  return { shape, leaves, inferredDtype }
}

function packLeaves (leaves, targetDtype) {
  const { view, srcCode } = createStagingTypedArray(targetDtype, leaves.length)
  if (targetDtype === 'int64') {
    for (let i = 0; i < leaves.length; i++) {
      const v = leaves[i]
      if (typeof v === 'bigint') {
        view[i] = v
      } else if (typeof v === 'boolean') {
        view[i] = v ? 1n : 0n
      } else {
        if (!Number.isFinite(v) || !Number.isInteger(v)) {
          throw new MLXError(ERR_CODES.INVALID_ARG, `Cannot convert non-integer ${String(v)} to int64`)
        }
        view[i] = BigInt(v)
      }
    }
  } else if (targetDtype === 'bool') {
    for (let i = 0; i < leaves.length; i++) {
      view[i] = leaves[i] ? 1 : 0
    }
  } else {
    for (let i = 0; i < leaves.length; i++) {
      const v = leaves[i]
      view[i] = typeof v === 'bigint' ? Number(v) : (typeof v === 'boolean' ? (v ? 1 : 0) : v)
    }
  }
  return { view, srcCode }
}

function createScalarRef (value, explicitDtype) {
  const t = typeof value
  if (t === 'boolean') {
    const dtype = explicitDtype ? resolveDType(explicitDtype) : 'bool'
    return driver.fromScalarBool(value, DTYPE_TO_CODE[dtype])
  }
  if (t === 'bigint') {
    const dtype = explicitDtype ? resolveDType(explicitDtype) : 'int64'
    const buf = BigInt64Array.of(value)
    return driver.fromTypedArray(buf, new Int32Array(0), DTYPE_TO_CODE.int64, DTYPE_TO_CODE[dtype])
  }
  if (t === 'number') {
    const dtype = explicitDtype ? resolveDType(explicitDtype) : 'float32'
    const code = DTYPE_TO_CODE[dtype]
    if (
      (dtype === 'int32' || dtype === 'int16' || dtype === 'int8' || dtype === 'uint8' || dtype === 'uint16') &&
      Number.isInteger(value) &&
      value >= -2147483648 &&
      value <= 2147483647
    ) {
      return driver.fromScalarInt(value, code)
    }
    if (dtype === 'uint32' && Number.isInteger(value) && value >= 0 && value <= 0xffffffff) {
      const buf = Uint32Array.of(value)
      return driver.fromTypedArray(buf, new Int32Array(0), DTYPE_TO_CODE.uint32, code)
    }
    if (dtype === 'int64') {
      if (!Number.isFinite(value) || !Number.isInteger(value)) {
        throw new MLXError(ERR_CODES.INVALID_ARG, `Cannot convert ${String(value)} to int64 scalar`)
      }
      const buf = BigInt64Array.of(BigInt(value))
      return driver.fromTypedArray(buf, new Int32Array(0), DTYPE_TO_CODE.int64, code)
    }
    return driver.fromScalarFloat(value, code)
  }

  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    `Scalar value must be a boolean, number, or bigint; received ${t}`
  )
}

export function scalar (value, options) {
  const explicitDtype = options !== undefined ? extractDTypeOption(options) : undefined
  try {
    return new MLXArray(createScalarRef(value, explicitDtype))
  } catch (err) {
    throw wrapNativeError(err)
  }
}

export function array (input, shapeOrOptions, maybeOptions) {
  let explicitShape = null
  let options = maybeOptions

  if (shapeOrOptions !== undefined) {
    if (Array.isArray(shapeOrOptions) || shapeOrOptions instanceof Int32Array) {
      explicitShape = shapeOrOptions
    } else if (typeof shapeOrOptions === 'object' && shapeOrOptions !== null) {
      options = shapeOrOptions
    } else if (typeof shapeOrOptions === 'string') {
      options = { dtype: shapeOrOptions }
    } else {
      throw new MLXError(ERR_CODES.SHAPE_MISMATCH, 'Second argument to array() must be a shape array or options object')
    }
  }

  const hasExplicitDtype =
    typeof options === 'string' ||
    (typeof options === 'object' && options !== null && options.dtype !== undefined)
  const targetDtype = hasExplicitDtype ? extractDTypeOption(options) : null

  // 1. Primitive JS scalar (number, boolean, bigint)
  if (typeof input === 'number' || typeof input === 'boolean' || typeof input === 'bigint') {
    if (!explicitShape) {
      return scalar(input, targetDtype ? { dtype: targetDtype } : undefined)
    }
    const { shapeInt32, product } = normalizeShape(explicitShape)
    if (product !== 1) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `Scalar input contains 1 element, which cannot fill explicit shape [${Array.from(shapeInt32).join(', ')}] (${product} elements); use full() instead`
      )
    }
    const resolved = targetDtype ?? (typeof input === 'boolean' ? 'bool' : (typeof input === 'bigint' ? 'int64' : 'float32'))
    const { view, srcCode } = packLeaves([input], resolved)
    try {
      return new MLXArray(driver.fromTypedArray(view, shapeInt32, srcCode, DTYPE_TO_CODE[resolved]))
    } catch (err) {
      throw wrapNativeError(err)
    }
  }

  // 2. TypedArray / ArrayBufferView
  if (ArrayBuffer.isView(input)) {
    if (input instanceof DataView) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'DataView is not supported; pass a TypedArray view')
    }

    const info = inspectTypedArray(input)
    if (info.isFloat64) {
      if (!targetDtype) {
        throw new MLXError(
          ERR_CODES.FLOAT64_UNSUPPORTED,
          'Metal GPU does not support float64; pass Float32Array or specify { dtype: "float32" } to downcast'
        )
      }
      const { shapeInt32, product } = normalizeShape(explicitShape ?? [input.length])
      if (input.length !== product) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `TypedArray length (${input.length}) does not match shape [${Array.from(shapeInt32).join(', ')}] (${product} elements)`
        )
      }
      const converted = targetDtype === 'int64'
        ? BigInt64Array.from(input, v => BigInt(Math.trunc(v)))
        : new Float32Array(input)
      const srcCode = targetDtype === 'int64' ? DTYPE_TO_CODE.int64 : DTYPE_TO_CODE.float32
      try {
        return new MLXArray(driver.fromTypedArray(converted, shapeInt32, srcCode, DTYPE_TO_CODE[targetDtype]))
      } catch (err) {
        throw wrapNativeError(err)
      }
    }

    const { shapeInt32, product } = normalizeShape(explicitShape ?? [info.view.length])
    if (info.view.length !== product) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `TypedArray length (${info.view.length}) does not match shape [${Array.from(shapeInt32).join(', ')}] (${product} elements)`
      )
    }

    const finalDtype = targetDtype ?? info.dtype
    const finalCode = DTYPE_TO_CODE[finalDtype]

    // Uint16Array with explicit float16 or bfloat16 represents raw 16-bit half/bfloat16 storage
    const srcCode =
      info.view instanceof Uint16Array && (finalDtype === 'float16' || finalDtype === 'bfloat16')
        ? finalCode
        : (info.view instanceof Uint8Array && finalDtype === 'bool' ? DTYPE_TO_CODE.bool : info.code)

    try {
      return new MLXArray(driver.fromTypedArray(info.view, shapeInt32, srcCode, finalCode))
    } catch (err) {
      throw wrapNativeError(err)
    }
  }

  // 3. Nested JS Arrays
  if (Array.isArray(input)) {
    const { shape: inferredShape, leaves, inferredDtype } = inferNestedArray(input)
    const { shapeInt32, product } = normalizeShape(explicitShape ?? inferredShape)
    if (leaves.length !== product) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `Nested array contains ${leaves.length} elements, which does not match shape [${Array.from(shapeInt32).join(', ')}] (${product} elements)`
      )
    }

    const finalDtype = targetDtype ?? inferredDtype
    const { view, srcCode } = packLeaves(leaves, finalDtype)
    try {
      return new MLXArray(driver.fromTypedArray(view, shapeInt32, srcCode, DTYPE_TO_CODE[finalDtype]))
    } catch (err) {
      throw wrapNativeError(err)
    }
  }

  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    'array() expects a TypedArray, nested JS array, or scalar primitive'
  )
}

export function zeros (shape, options) {
  const { shapeInt32 } = normalizeShape(shape)
  const dtypeCode = resolveDTypeCode(extractDTypeOption(options, 'float32'))
  try {
    return new MLXArray(driver.zeros(shapeInt32, dtypeCode))
  } catch (err) {
    throw wrapNativeError(err)
  }
}

export function ones (shape, options) {
  const { shapeInt32 } = normalizeShape(shape)
  const dtypeCode = resolveDTypeCode(extractDTypeOption(options, 'float32'))
  try {
    return new MLXArray(driver.ones(shapeInt32, dtypeCode))
  } catch (err) {
    throw wrapNativeError(err)
  }
}

export function full (shape, fillValue, options) {
  const { shapeInt32 } = normalizeShape(shape)

  if (isMLXArray(fillValue)) {
    fillValue.assertAvailable()
    const dtypeCode = resolveDTypeCode(extractDTypeOption(options, fillValue.dtype))
    fillValue.assertAvailable()
    try {
      return new MLXArray(driver.full(shapeInt32, fillValue.ref, dtypeCode))
    } catch (err) {
      throw wrapNativeError(err)
    }
  }

  const defaultDtype =
    typeof fillValue === 'boolean'
      ? 'bool'
      : (typeof fillValue === 'bigint' ? 'int64' : 'float32')
  const targetDtype = extractDTypeOption(options, defaultDtype)
  const dtypeCode = resolveDTypeCode(targetDtype)

  let tempRef = null
  let out
  try {
    tempRef = createScalarRef(fillValue, targetDtype)
    out = new MLXArray(driver.full(shapeInt32, tempRef, dtypeCode))
  } catch (err) {
    throw wrapNativeError(err)
  } finally {
    if (tempRef !== null) {
      driver.freeArray(tempRef)
    }
  }
  return out
}

export function arange (startOrStop, stopOrOptions, stepOrOptions, maybeOptions) {
  let start = 0
  let stop
  let step = 1
  let options = maybeOptions

  if (typeof startOrStop !== 'number' || !Number.isFinite(startOrStop)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'arange() requires a finite numeric start/stop argument')
  }

  if (stopOrOptions === undefined) {
    stop = startOrStop
  } else if (typeof stopOrOptions === 'object' || typeof stopOrOptions === 'string') {
    stop = startOrStop
    options = stopOrOptions
  } else if (typeof stopOrOptions === 'number') {
    start = startOrStop
    stop = stopOrOptions
    if (typeof stepOrOptions === 'number') {
      step = stepOrOptions
    } else if (stepOrOptions !== undefined) {
      options = stepOrOptions
    }
  } else {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'arange() stop argument must be a finite number')
  }

  if (!Number.isFinite(stop) || typeof step !== 'number' || !Number.isFinite(step) || step === 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'arange() requires finite bounds and a non-zero step')
  }

  const dtypeCode = resolveDTypeCode(extractDTypeOption(options, 'float32'))
  try {
    return new MLXArray(driver.arange(start, stop, step, dtypeCode))
  } catch (err) {
    throw wrapNativeError(err)
  }
}

export function linspace (start, stop, numOrOptions = 50, maybeOptions) {
  let num = 50
  let options = maybeOptions

  if (typeof numOrOptions === 'object' || typeof numOrOptions === 'string') {
    options = numOrOptions
  } else {
    num = numOrOptions
  }

  if (typeof start !== 'number' || !Number.isFinite(start) || typeof stop !== 'number' || !Number.isFinite(stop)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'linspace() requires finite numeric start and stop values')
  }
  if (typeof num !== 'number' || !Number.isInteger(num) || num < 0 || num > INT32_MAX) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `linspace() num must be a non-negative integer, received ${String(num)}`)
  }

  const dtypeCode = resolveDTypeCode(extractDTypeOption(options, 'float32'))
  try {
    return new MLXArray(driver.linspace(start, stop, num, dtypeCode))
  } catch (err) {
    throw wrapNativeError(err)
  }
}

export function eye (n, mOrOptions, kOrOptions, maybeOptions) {
  if (typeof n !== 'number' || !Number.isInteger(n) || n < 0 || n > INT32_MAX) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, `eye() n must be a non-negative integer, received ${String(n)}`)
  }

  let m = n
  let k = 0
  let options = maybeOptions

  if (typeof mOrOptions === 'object' || typeof mOrOptions === 'string') {
    options = mOrOptions
  } else if (mOrOptions !== undefined) {
    if (typeof mOrOptions !== 'number' || !Number.isInteger(mOrOptions) || mOrOptions < 0 || mOrOptions > INT32_MAX) {
      throw new MLXError(ERR_CODES.SHAPE_MISMATCH, `eye() m must be a non-negative integer, received ${String(mOrOptions)}`)
    }
    m = mOrOptions
    if (typeof kOrOptions === 'object' || typeof kOrOptions === 'string') {
      options = kOrOptions
    } else if (kOrOptions !== undefined) {
      if (typeof kOrOptions !== 'number' || !Number.isInteger(kOrOptions)) {
        throw new MLXError(ERR_CODES.INVALID_ARG, `eye() k diagonal offset must be an integer, received ${String(kOrOptions)}`)
      }
      k = kOrOptions
    }
  }

  const dtypeCode = resolveDTypeCode(extractDTypeOption(options, 'float32'))
  try {
    return new MLXArray(driver.eye(n, m, k, dtypeCode))
  } catch (err) {
    throw wrapNativeError(err)
  }
}

export function createAlignedBuffer (byteLength) {
  if (
    typeof byteLength !== 'number' ||
    !Number.isSafeInteger(byteLength) ||
    byteLength < 0 ||
    byteLength > MAX_ALIGNED_BUFFER_BYTES
  ) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `createAlignedBuffer() expects a non-negative integer byteLength <= ${MAX_ALIGNED_BUFFER_BYTES}, received ${String(byteLength)}`
    )
  }
  try {
    return driver.allocateAlignedBuffer(byteLength)
  } catch (err) {
    throw wrapNativeError(err)
  }
}

export function createAlignedFloat32Array (length) {
  if (
    typeof length !== 'number' ||
    !Number.isSafeInteger(length) ||
    length < 0 ||
    length > (MAX_ALIGNED_BUFFER_BYTES / 4)
  ) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `createAlignedFloat32Array() expects a non-negative integer length <= ${MAX_ALIGNED_BUFFER_BYTES / 4}, received ${String(length)}`
    )
  }
  const byteLength = length * 4
  const { buffer, isPageAligned } = createAlignedBuffer(byteLength)
  const view = new Float32Array(buffer, 0, length)
  Object.defineProperty(view, 'isPageAligned', {
    value: Boolean(isPageAligned),
    enumerable: false,
    configurable: true
  })
  return view
}

export function fromBufferZeroCopy (input, shapeOrOptions, maybeOptions) {
  if (!ArrayBuffer.isView(input) || input instanceof DataView) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'fromBufferZeroCopy() expects a TypedArray view')
  }

  let explicitShape = null
  let options = maybeOptions
  if (shapeOrOptions !== undefined) {
    if (Array.isArray(shapeOrOptions) || shapeOrOptions instanceof Int32Array) {
      explicitShape = shapeOrOptions
    } else if (typeof shapeOrOptions === 'object' && shapeOrOptions !== null) {
      options = shapeOrOptions
    } else if (typeof shapeOrOptions === 'string') {
      options = { dtype: shapeOrOptions }
    } else {
      throw new MLXError(ERR_CODES.SHAPE_MISMATCH, 'Second argument must be a shape array or options object')
    }
  }

  const info = inspectTypedArray(input)
  if (info.isFloat64) {
    throw new MLXError(
      ERR_CODES.FLOAT64_UNSUPPORTED,
      'Metal GPU does not support Float64Array; pass Float32Array for zero-copy sharing'
    )
  }

  const hasExplicitDtype =
    typeof options === 'string' ||
    (typeof options === 'object' && options !== null && options.dtype !== undefined)
  const targetDtype = hasExplicitDtype ? extractDTypeOption(options) : info.dtype

  const { shapeInt32, product } = normalizeShape(explicitShape ?? [info.view.length])
  if (info.view.length !== product) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `TypedArray length (${info.view.length}) does not match shape [${Array.from(shapeInt32).join(', ')}] (${product} elements)`
    )
  }

  // Zero-copy requires matching byte layout without dtype conversion
  const rawCompatible =
    targetDtype === info.dtype ||
    (info.view instanceof Uint16Array && (targetDtype === 'float16' || targetDtype === 'bfloat16')) ||
    (info.view instanceof Uint8Array && targetDtype === 'bool')

  if (!rawCompatible) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `fromBufferZeroCopy() cannot reinterpret ${input.constructor.name} as "${targetDtype}" without copying; use array() instead`
    )
  }

  try {
    const { handle, isZeroCopy } = driver.fromBufferZeroCopy(
      info.view,
      shapeInt32,
      DTYPE_TO_CODE[targetDtype]
    )
    return new MLXArray(handle, { isZeroCopy })
  } catch (err) {
    throw wrapNativeError(err)
  }
}
