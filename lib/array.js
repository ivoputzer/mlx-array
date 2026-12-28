import util from 'node:util'
import driver from '../driver.js'
import { dtypeFromCode, resolveDTypeCode } from './dtype.js'
import { ERR_CODES, MLXError, wrapNativeError } from './errors.js'
import { ARRAY_BRAND, MLXResource } from './resource.js'
import { isMLXArray, tidy, trackResource } from './tidy.js'

function unflattenToShape (flat, shape) {
  if (shape.length === 0) {
    return flat[0]
  }

  let cursor = 0
  function build (axis) {
    const len = shape[axis]
    const out = new Array(len)
    if (axis === shape.length - 1) {
      for (let i = 0; i < len; i++) {
        out[i] = flat[cursor++]
      }
    } else {
      for (let i = 0; i < len; i++) {
        out[i] = build(axis + 1)
      }
    }
    return out
  }

  return build(0)
}

export class MLXArray extends MLXResource {
  #isZeroCopy = false

  constructor (ref, { isZeroCopy = false } = {}) {
    super(ref)
    this.#isZeroCopy = Boolean(isZeroCopy)
    trackResource(this)
  }

  get isZeroCopy () {
    return this.#isZeroCopy
  }

  get [ARRAY_BRAND] () {
    return true
  }

  get shape () {
    this.assertAvailable()
    try {
      return driver.arrayShape(this.ref)
    } catch (err) {
      throw wrapNativeError(err)
    }
  }

  get ndim () {
    return this.shape.length
  }

  get dtype () {
    this.assertAvailable()
    try {
      return dtypeFromCode(driver.arrayDtype(this.ref))
    } catch (err) {
      throw wrapNativeError(err)
    }
  }

  get size () {
    this.assertAvailable()
    try {
      return driver.arraySize(this.ref)
    } catch (err) {
      throw wrapNativeError(err)
    }
  }

  get itemsize () {
    this.assertAvailable()
    try {
      return driver.arrayItemsize(this.ref)
    } catch (err) {
      throw wrapNativeError(err)
    }
  }

  get nbytes () {
    this.assertAvailable()
    try {
      return driver.arrayNbytes(this.ref)
    } catch (err) {
      throw wrapNativeError(err)
    }
  }

  astype (targetDtype) {
    this.assertAvailable()
    const code = resolveDTypeCode(targetDtype)
    this.assertAvailable()
    try {
      return new MLXArray(driver.astype(this.ref, code))
    } catch (err) {
      throw wrapNativeError(err)
    }
  }

  toTypedArray () {
    this.assertAvailable()
    try {
      return driver.toTypedArray(this.ref)
    } catch (err) {
      throw wrapNativeError(err, ERR_CODES.EVAL_FAILED)
    }
  }

  toFloat32Array () {
    this.assertAvailable()
    if (this.dtype === 'float32') {
      return this.toTypedArray()
    }
    return tidy(() => this.astype('float32').toTypedArray())
  }

  item () {
    this.assertAvailable()
    const currentSize = this.size
    if (currentSize !== 1) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `item() requires a single-element tensor (size === 1), got shape [${this.shape.join(', ')}] (size === ${currentSize})`
      )
    }

    const dt = this.dtype
    if (dt === 'bool') {
      return Boolean(this.toTypedArray()[0])
    }
    if (dt === 'int64') {
      return this.toTypedArray()[0]
    }
    if (dt === 'float16' || dt === 'bfloat16') {
      return this.toFloat32Array()[0]
    }
    return Number(this.toTypedArray()[0])
  }

  toArray () {
    this.assertAvailable()
    const currentShape = this.shape
    const dt = this.dtype

    let flat
    if (dt === 'bool') {
      flat = Array.from(this.toTypedArray(), v => Boolean(v))
    } else if (dt === 'float16' || dt === 'bfloat16') {
      flat = Array.from(this.toFloat32Array())
    } else {
      flat = Array.from(this.toTypedArray())
    }

    return unflattenToShape(flat, currentShape)
  }

  toString () {
    if (!this.available) return 'MLXArray(<disposed>)'
    return `MLXArray(shape=[${this.shape.join(', ')}], dtype=${this.dtype})`
  }

  [util.inspect.custom] () {
    return this.toString()
  }
}

export function astype (a, targetDtype) {
  if (!isMLXArray(a)) {
    throw new MLXError(ERR_CODES.INVALID_RESOURCE, 'astype() expects an MLXArray instance')
  }
  return a.astype(targetDtype)
}
