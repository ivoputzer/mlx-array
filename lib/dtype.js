import { ERR_CODES, MLXError } from './errors.js'

export const DType = Object.freeze({
  bool: 'bool',
  uint8: 'uint8',
  uint16: 'uint16',
  uint32: 'uint32',
  int8: 'int8',
  int16: 'int16',
  int32: 'int32',
  int64: 'int64',
  float16: 'float16',
  bfloat16: 'bfloat16',
  float32: 'float32'
})

// Must match enum mlx_dtype_ in mlx/c/array.h
export const DTYPE_TO_CODE = Object.freeze({
  bool: 0,
  uint8: 1,
  uint16: 2,
  uint32: 3,
  int8: 5,
  int16: 6,
  int32: 7,
  int64: 8,
  float16: 9,
  float32: 10,
  bfloat16: 12
})

const CODE_TO_DTYPE = Object.freeze({
  0: 'bool',
  1: 'uint8',
  2: 'uint16',
  3: 'uint32',
  5: 'int8',
  6: 'int16',
  7: 'int32',
  8: 'int64',
  9: 'float16',
  10: 'float32',
  12: 'bfloat16'
})

export const DTYPE_ITEMSIZE = Object.freeze({
  bool: 1,
  uint8: 1,
  uint16: 2,
  uint32: 4,
  int8: 1,
  int16: 2,
  int32: 4,
  int64: 8,
  float16: 2,
  bfloat16: 2,
  float32: 4
})

export function resolveDType (dtype = 'float32') {
  if (dtype === 'float64') {
    throw new MLXError(
      ERR_CODES.FLOAT64_UNSUPPORTED,
      'Metal GPU does not support float64; specify "float32" instead'
    )
  }
  if (typeof dtype !== 'string' || !Object.hasOwn(DTYPE_TO_CODE, dtype)) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `Unsupported dtype "${String(dtype)}"; expected one of: ${Object.keys(DTYPE_TO_CODE).join(', ')}`
    )
  }
  return dtype
}

export function resolveDTypeCode (dtype = 'float32') {
  return DTYPE_TO_CODE[resolveDType(dtype)]
}

export function dtypeFromCode (code) {
  const name = CODE_TO_DTYPE[code]
  if (!name) {
    throw new MLXError(ERR_CODES.INVALID_DTYPE, `Unknown native MLX dtype code: ${String(code)}`)
  }
  return name
}

const HasFloat16Array = typeof globalThis.Float16Array === 'function'

export function inspectTypedArray (view) {
  if (view instanceof Float32Array) {
    return { dtype: 'float32', code: DTYPE_TO_CODE.float32, view }
  }
  if (view instanceof Int32Array) {
    return { dtype: 'int32', code: DTYPE_TO_CODE.int32, view }
  }
  if (view instanceof Uint8Array) {
    return { dtype: 'uint8', code: DTYPE_TO_CODE.uint8, view }
  }
  if (view instanceof Uint8ClampedArray) {
    return {
      dtype: 'uint8',
      code: DTYPE_TO_CODE.uint8,
      view: new Uint8Array(view.buffer, view.byteOffset, view.length)
    }
  }
  if (view instanceof Uint16Array) {
    return { dtype: 'uint16', code: DTYPE_TO_CODE.uint16, view }
  }
  if (view instanceof Uint32Array) {
    return { dtype: 'uint32', code: DTYPE_TO_CODE.uint32, view }
  }
  if (view instanceof Int8Array) {
    return { dtype: 'int8', code: DTYPE_TO_CODE.int8, view }
  }
  if (view instanceof Int16Array) {
    return { dtype: 'int16', code: DTYPE_TO_CODE.int16, view }
  }
  if (view instanceof BigInt64Array) {
    return { dtype: 'int64', code: DTYPE_TO_CODE.int64, view }
  }
  if (HasFloat16Array && view instanceof globalThis.Float16Array) {
    return {
      dtype: 'float16',
      code: DTYPE_TO_CODE.float16,
      view: new Uint16Array(view.buffer, view.byteOffset, view.length)
    }
  }
  if (view instanceof Float64Array) {
    return { isFloat64: true, view }
  }
  if (view instanceof BigUint64Array) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      'BigUint64Array (uint64) is not supported; use BigInt64Array (int64) or Uint32Array (uint32)'
    )
  }
  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    'Expected a TypedArray, nested JS array, or scalar value'
  )
}

export function createStagingTypedArray (dtype, length) {
  switch (dtype) {
    case 'bool':
    case 'uint8':
      return { view: new Uint8Array(length), srcCode: DTYPE_TO_CODE[dtype] }
    case 'uint16':
      return { view: new Uint16Array(length), srcCode: DTYPE_TO_CODE.uint16 }
    case 'uint32':
      return { view: new Uint32Array(length), srcCode: DTYPE_TO_CODE.uint32 }
    case 'int8':
      return { view: new Int8Array(length), srcCode: DTYPE_TO_CODE.int8 }
    case 'int16':
      return { view: new Int16Array(length), srcCode: DTYPE_TO_CODE.int16 }
    case 'int32':
      return { view: new Int32Array(length), srcCode: DTYPE_TO_CODE.int32 }
    case 'int64':
      return { view: new BigInt64Array(length), srcCode: DTYPE_TO_CODE.int64 }
    case 'float16':
    case 'bfloat16':
    case 'float32':
      // Float16/BFloat16 nested JS numbers stage as float32 and cast cleanly in C via mlx_astype
      return { view: new Float32Array(length), srcCode: DTYPE_TO_CODE.float32 }
    default:
      throw new MLXError(ERR_CODES.INVALID_DTYPE, `Unsupported dtype: ${String(dtype)}`)
  }
}
