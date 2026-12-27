import driver from '../driver.js'
import { ERR_CODES, MLXError, wrapNativeError } from './errors.js'

export const ARRAY_BRAND = Symbol.for('mlx-array.MLXArray')

export class MLXResource {
  #ref = null

  constructor (ref) {
    if (!ref) {
      throw new MLXError(ERR_CODES.INVALID_RESOURCE, 'Invalid native resource pointer')
    }
    this.#ref = ref
  }

  get ref () {
    return this.#ref
  }

  get available () {
    return this.#ref !== null
  }

  assertAvailable () {
    if (this.#ref === null) {
      throw new MLXError(ERR_CODES.DISPOSED, 'Cannot operate on a disposed MLXArray')
    }
  }

  dispose () {
    if (this.#ref === null) return false
    const ref = this.#ref
    this.#ref = null
    try {
      driver.freeArray(ref)
    } catch (err) {
      throw wrapNativeError(err, ERR_CODES.INVALID_RESOURCE)
    }
    return true
  }

  [Symbol.dispose] () {
    this.dispose()
  }
}
