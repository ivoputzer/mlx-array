import util from 'node:util'
import driver from '../driver.js'
import { dtypeFromCode } from './dtype.js'
import { wrapNativeError } from './errors.js'
import { ARRAY_BRAND, MLXResource } from './resource.js'
import { trackResource } from './tidy.js'

export class MLXArray extends MLXResource {
  constructor (ref) {
    super(ref)
    trackResource(this)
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

  toString () {
    if (!this.available) return 'MLXArray(<disposed>)'
    return `MLXArray(shape=[${this.shape.join(', ')}], dtype=${this.dtype})`
  }

  [util.inspect.custom] () {
    return this.toString()
  }
}
