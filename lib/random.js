import driver from '../driver.js'
import { MLXArray } from './array.js'
import { normalizeShape, scalar } from './create.js'
import { resolveDType, resolveDTypeCode } from './dtype.js'
import { ERR_CODES, MLXError, wrapNativeError } from './errors.js'
import { softmax } from './nn.js'
import {
  argmax,
  assertLiveArray,
  greaterEqual,
  less,
  liveRef,
  max,
  mul,
  normalizeAxis,
  where
} from './ops.js'
import { isMLXArray, tidy } from './tidy.js'

const INT32_MIN = -0x80000000
const INT32_MAX = 0x7fffffff
const MAX_RANDOM_SPLIT = 65536
const UINT64_MAX = 0xffffffffffffffffn

const FLOAT_DTYPES = new Set(['float16', 'bfloat16', 'float32'])
const INTEGER_DTYPES = new Set([
  'int8',
  'int16',
  'int32',
  'int64',
  'uint8',
  'uint16',
  'uint32'
])

function ensureOptionsObject (options, fnName) {
  if (options === null) return {}
  if (typeof options !== 'object' || Array.isArray(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() options must be a plain object`)
  }
  return options
}

function normalizeUint64Seed (seed, fnName) {
  if (typeof seed === 'bigint') {
    if (seed < 0n || seed > UINT64_MAX) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `${fnName}() BigInt seed must be in uint64 range [0n, ${UINT64_MAX}n], received ${String(seed)}n`
      )
    }
    return seed
  }

  if (typeof seed === 'number') {
    if (!Number.isSafeInteger(seed) || seed < 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `${fnName}() numeric seed must be a non-negative safe integer in [0, ${Number.MAX_SAFE_INTEGER}], received ${String(seed)}`
      )
    }
    return BigInt(seed)
  }

  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    `${fnName}() seed must be a non-negative safe integer or uint64 BigInt, received ${typeof seed}`
  )
}

function validateRequiredKey (key, fnName) {
  assertLiveArray(key, fnName)
  if (key.dtype !== 'uint32') {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `${fnName}() key must have dtype "uint32", received "${key.dtype}"`
    )
  }
  const keyShape = key.shape
  if (keyShape.length !== 1 || keyShape[0] !== 2) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() key must have shape [2], received [${keyShape.join(', ')}]`
    )
  }
  return key.ref
}

function validateOptionalKey (key, fnName) {
  if (key === undefined || key === null) return null
  return validateRequiredKey(key, fnName)
}

function resolveFloatRandomDType (dtype, fnName) {
  const resolved = resolveDType(dtype)
  if (!FLOAT_DTYPES.has(resolved)) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `${fnName}() requires a floating-point dtype ("float16", "bfloat16", or "float32"), received "${resolved}"`
    )
  }
  return resolved
}

function resolveIntegerRandomDType (dtype, fnName) {
  const resolved = resolveDType(dtype)
  if (!INTEGER_DTYPES.has(resolved)) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `${fnName}() requires an integer dtype, received "${resolved}"`
    )
  }
  return resolved
}

function coerceFloatBound (value, targetDtype, fnName, paramName) {
  if (isMLXArray(value)) {
    value.assertAvailable()
    return { tensor: value, temporary: false }
  }
  if (typeof value === 'number' && Number.isFinite(value)) {
    return { tensor: scalar(value, targetDtype), temporary: true }
  }
  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    `${fnName}() ${paramName} must be a finite number or MLXArray, received ${String(value)}`
  )
}

function coerceIntegerBound (value, fnName, paramName) {
  if (isMLXArray(value)) {
    value.assertAvailable()
    if (!INTEGER_DTYPES.has(value.dtype) && value.dtype !== 'bool') {
      throw new MLXError(
        ERR_CODES.INVALID_DTYPE,
        `${fnName}() ${paramName} tensor must have an integer dtype, received "${value.dtype}"`
      )
    }
    return { tensor: value, temporary: false, scalarBigInt: null }
  }
  if (typeof value === 'bigint') {
    return { tensor: scalar(value, 'int64'), temporary: true, scalarBigInt: value }
  }
  if (typeof value === 'number' && Number.isFinite(value) && Number.isInteger(value)) {
    const dt = (value >= INT32_MIN && value <= INT32_MAX) ? 'int32' : 'int64'
    return { tensor: scalar(value, dt), temporary: true, scalarBigInt: BigInt(value) }
  }
  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    `${fnName}() ${paramName} must be an integer, BigInt, or integer MLXArray, received ${String(value)}`
  )
}

export function randomSeed (seed) {
  const seedU64 = normalizeUint64Seed(seed, 'randomSeed')
  try {
    driver.randomSeed(seedU64)
  } catch (err) {
    throw wrapNativeError(err)
  }
}

export function randomKey (seed) {
  const seedU64 = normalizeUint64Seed(seed, 'randomKey')
  try {
    return new MLXArray(driver.randomKey(seedU64))
  } catch (err) {
    throw wrapNativeError(err)
  }
}

export function randomSplit (key, num = 2) {
  validateRequiredKey(key, 'randomSplit')
  if (typeof num !== 'number' || !Number.isInteger(num) || num < 1 || num > MAX_RANDOM_SPLIT) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `randomSplit() num must be an integer in [1, ${MAX_RANDOM_SPLIT}], received ${String(num)}`
    )
  }

  try {
    return driver.randomSplit(liveRef(key, 'randomSplit'), num).map(ref => new MLXArray(ref))
  } catch (err) {
    throw wrapNativeError(err)
  }
}

export function randomUniform (shape = [], options = {}) {
  const { shapeInt32 } = normalizeShape(shape)
  const {
    low = 0,
    high = 1,
    dtype = 'float32',
    key = null
  } = ensureOptionsObject(options, 'randomUniform')

  const resolvedDtype = resolveFloatRandomDType(dtype, 'randomUniform')
  const dtypeCode = resolveDTypeCode(resolvedDtype)
  validateOptionalKey(key, 'randomUniform')

  let opLow = null
  let opHigh = null
  let out
  try {
    opLow = coerceFloatBound(low, resolvedDtype, 'randomUniform', 'low')
    opHigh = coerceFloatBound(high, resolvedDtype, 'randomUniform', 'high')
    out = new MLXArray(
      driver.randomUniform(
        shapeInt32,
        liveRef(opLow.tensor, 'randomUniform'),
        liveRef(opHigh.tensor, 'randomUniform'),
        dtypeCode,
        key == null ? null : liveRef(key, 'randomUniform')
      )
    )
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  } finally {
    if (opLow?.temporary) opLow.tensor.dispose()
    if (opHigh?.temporary) opHigh.tensor.dispose()
  }
  return out
}

export function randomNormal (shape = [], options = {}) {
  const { shapeInt32 } = normalizeShape(shape)
  const {
    loc = 0,
    scale = 1,
    dtype = 'float32',
    key = null
  } = ensureOptionsObject(options, 'randomNormal')

  const resolvedDtype = resolveFloatRandomDType(dtype, 'randomNormal')
  const dtypeCode = resolveDTypeCode(resolvedDtype)
  validateOptionalKey(key, 'randomNormal')

  if (!isMLXArray(loc) && !isMLXArray(scale)) {
    if (typeof loc !== 'number' || !Number.isFinite(loc)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `randomNormal() loc must be a finite number or MLXArray, received ${String(loc)}`
      )
    }
    if (typeof scale !== 'number' || !Number.isFinite(scale) || scale < 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `randomNormal() scale must be a non-negative finite number or MLXArray, received ${String(scale)}`
      )
    }

    try {
      return new MLXArray(
        driver.randomNormal(
          shapeInt32,
          dtypeCode,
          loc,
          scale,
          key == null ? null : liveRef(key, 'randomNormal')
        )
      )
    } catch (err) {
      throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
    }
  }

  if (typeof scale === 'number' && (!Number.isFinite(scale) || scale < 0)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `randomNormal() scale must be a non-negative finite number or MLXArray, received ${String(scale)}`
    )
  }

  let opLoc = null
  let opScale = null
  let out
  try {
    opLoc = coerceFloatBound(loc, resolvedDtype, 'randomNormal', 'loc')
    opScale = coerceFloatBound(scale, resolvedDtype, 'randomNormal', 'scale')
    out = new MLXArray(
      driver.randomNormalBroadcast(
        shapeInt32,
        dtypeCode,
        liveRef(opLoc.tensor, 'randomNormal'),
        liveRef(opScale.tensor, 'randomNormal'),
        key == null ? null : liveRef(key, 'randomNormal')
      )
    )
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  } finally {
    if (opLoc?.temporary) opLoc.tensor.dispose()
    if (opScale?.temporary) opScale.tensor.dispose()
  }
  return out
}

export function randomBernoulli (p = 0.5, options = {}) {
  const { shape = null, key = null } = ensureOptionsObject(options, 'randomBernoulli')
  validateOptionalKey(key, 'randomBernoulli')

  let opP = null
  let out
  try {
    if (isMLXArray(p)) {
      p.assertAvailable()
      if (!FLOAT_DTYPES.has(p.dtype)) {
        throw new MLXError(
          ERR_CODES.INVALID_DTYPE,
          `randomBernoulli() probability tensor p must have a floating-point dtype, received "${p.dtype}"`
        )
      }
      opP = { tensor: p, temporary: false }
    } else if (typeof p === 'number' && Number.isFinite(p)) {
      opP = { tensor: scalar(p, 'float32'), temporary: true }
    } else {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `randomBernoulli() p must be a finite number or floating-point MLXArray, received ${String(p)}`
      )
    }

    const { shapeInt32 } = normalizeShape(shape === null ? opP.tensor.shape : shape)
    out = new MLXArray(
      driver.randomBernoulli(
        liveRef(opP.tensor, 'randomBernoulli'),
        shapeInt32,
        key == null ? null : liveRef(key, 'randomBernoulli')
      )
    )
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  } finally {
    if (opP?.temporary) opP.tensor.dispose()
  }
  return out
}

export function randomRandint (low, high, shape = [], options = {}) {
  const { shapeInt32 } = normalizeShape(shape)
  const { dtype = 'int32', key = null } = ensureOptionsObject(options, 'randomRandint')
  const resolvedDtype = resolveIntegerRandomDType(dtype, 'randomRandint')
  const dtypeCode = resolveDTypeCode(resolvedDtype)
  validateOptionalKey(key, 'randomRandint')

  let opLow = null
  let opHigh = null
  let out
  try {
    opLow = coerceIntegerBound(low, 'randomRandint', 'low')
    opHigh = coerceIntegerBound(high, 'randomRandint', 'high')

    if (opLow.scalarBigInt !== null && opHigh.scalarBigInt !== null && opLow.scalarBigInt >= opHigh.scalarBigInt) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `randomRandint() requires low < high, received low=${String(low)} and high=${String(high)}`
      )
    }

    out = new MLXArray(
      driver.randomRandint(
        liveRef(opLow.tensor, 'randomRandint'),
        liveRef(opHigh.tensor, 'randomRandint'),
        shapeInt32,
        dtypeCode,
        key == null ? null : liveRef(key, 'randomRandint')
      )
    )
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
  } finally {
    if (opLow?.temporary) opLow.tensor.dispose()
    if (opHigh?.temporary) opHigh.tensor.dispose()
  }
  return out
}

export function randomCategorical (logits, options = {}) {
  assertLiveArray(logits, 'randomCategorical')
  if (!FLOAT_DTYPES.has(logits.dtype)) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `randomCategorical() logits must have a floating-point dtype, received "${logits.dtype}"`
    )
  }

  const logitsShape = logits.shape
  if (logitsShape.length === 0) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      'randomCategorical() requires at least a 1D logits tensor'
    )
  }

  const {
    axis = -1,
    numSamples = null,
    shape = null,
    key = null
  } = ensureOptionsObject(options, 'randomCategorical')

  const normAxis = normalizeAxis(axis, logitsShape.length, 'randomCategorical')
  if (logitsShape[normAxis] < 1) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `randomCategorical() category dimension along axis ${normAxis} must be >= 1`
    )
  }

  if (numSamples !== null && shape !== null) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'randomCategorical() accepts at most one of numSamples or shape, not both'
    )
  }

  validateOptionalKey(key, 'randomCategorical')

  if (numSamples !== null) {
    if (typeof numSamples !== 'number' || !Number.isInteger(numSamples) || numSamples < 0 || numSamples > INT32_MAX) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `randomCategorical() numSamples must be a non-negative integer, received ${String(numSamples)}`
      )
    }
    try {
      return new MLXArray(
        driver.randomCategoricalNumSamples(
          liveRef(logits, 'randomCategorical'),
          normAxis,
          numSamples,
          key == null ? null : liveRef(key, 'randomCategorical')
        )
      )
    } catch (err) {
      throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
    }
  }

  if (shape !== null) {
    const { shapeInt32 } = normalizeShape(shape)
    try {
      return new MLXArray(
        driver.randomCategoricalShape(
          liveRef(logits, 'randomCategorical'),
          normAxis,
          shapeInt32,
          key == null ? null : liveRef(key, 'randomCategorical')
        )
      )
    } catch (err) {
      throw wrapNativeError(err, ERR_CODES.SHAPE_MISMATCH)
    }
  }

  try {
    return new MLXArray(
      driver.randomCategorical(
        liveRef(logits, 'randomCategorical'),
        normAxis,
        key == null ? null : liveRef(key, 'randomCategorical')
      )
    )
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.OUT_OF_BOUNDS)
  }
}

/**
 * Composed on-GPU LLM token sampler executing 100% on Metal inside tidy()
 * with zero CPU readback and zero leaked intermediates.
 * Returns uint32 token IDs matching randomCategorical() & argmax() shape and dtype.
 */
export function sampleLogits (logits, options = {}) {
  assertLiveArray(logits, 'sampleLogits')
  if (!FLOAT_DTYPES.has(logits.dtype)) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `sampleLogits() logits must have a floating-point dtype, received "${logits.dtype}"`
    )
  }

  const logitsShape = logits.shape
  if (logitsShape.length === 0) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      'sampleLogits() requires a 1D [V] or ND [..., V] logits tensor'
    )
  }

  const vocabSize = logitsShape[logitsShape.length - 1]
  if (vocabSize < 1) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      'sampleLogits() vocab dimension (last axis) must be >= 1'
    )
  }

  const {
    temperature = 1.0,
    topK = 0,
    topP = 1.0,
    minP = 0.0,
    key = null
  } = ensureOptionsObject(options, 'sampleLogits')

  if (typeof temperature !== 'number' || !Number.isFinite(temperature) || temperature < 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `sampleLogits() temperature must be a finite number >= 0, received ${String(temperature)}`
    )
  }
  if (typeof topK !== 'number' || !Number.isInteger(topK) || topK < 0 || topK > INT32_MAX) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `sampleLogits() topK must be an integer >= 0, received ${String(topK)}`
    )
  }
  if (typeof topP !== 'number' || !Number.isFinite(topP) || topP <= 0 || topP > 1) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `sampleLogits() topP must satisfy 0 < topP <= 1, received ${String(topP)}`
    )
  }
  if (typeof minP !== 'number' || !Number.isFinite(minP) || minP < 0 || minP > 1) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `sampleLogits() minP must satisfy 0 <= minP <= 1, received ${String(minP)}`
    )
  }

  // Validate key and logits upfront even on the greedy fast-path (after option getters execute)
  assertLiveArray(logits, 'sampleLogits')
  validateOptionalKey(key, 'sampleLogits')

  return tidy(() => {
    // Greedy fast-path: argmax returns uint32 with shape logits.shape.slice(0, -1), matching randomCategorical
    if (temperature === 0) {
      return argmax(logits, { axis: -1 })
    }

    // Cast float16/bfloat16 to float32 for numerical stability in softmax and cumulative sums
    let x = logits.dtype === 'float32' ? logits : logits.astype('float32')

    if (temperature !== 1) {
      x = mul(x, 1 / temperature)
    }

    if (topK > 0 && topK < vocabSize) {
      try {
        x = new MLXArray(driver.randomTopKMask(x.ref, topK))
      } catch (err) {
        throw wrapNativeError(err)
      }
    }

    if (minP > 0) {
      const probs = softmax(x, { axis: -1, precise: true })
      const maxProb = max(probs, { axis: -1, keepDims: true })
      const maxLogit = max(x, { axis: -1, keepDims: true })
      const belowMinP = less(probs, mul(maxProb, minP))
      const isMaxToken = greaterEqual(x, maxLogit)
      const maskOut = where(isMaxToken, false, belowMinP)
      x = where(maskOut, -Infinity, x)
    }

    if (topP < 1.0) {
      let filteredSorted
      let sortedIndices
      try {
        const raw = driver.randomTopPFilter(x.ref, topP)
        filteredSorted = new MLXArray(raw.sortedLogits)
        sortedIndices = new MLXArray(raw.sortedIndices)
      } catch (err) {
        throw wrapNativeError(err)
      }

      const sampledSorted = randomCategorical(filteredSorted, { axis: -1, key })
      try {
        return new MLXArray(driver.randomTakeSortedTokens(sortedIndices.ref, sampledSorted.ref))
      } catch (err) {
        throw wrapNativeError(err)
      }
    }

    return randomCategorical(x, { axis: -1, key })
  })
}
