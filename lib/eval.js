import driver from '../driver.js'
import { ERR_CODES, MLXError, wrapNativeError } from './errors.js'
import { isMLXArray } from './tidy.js'

function collectEvalTensors (items, out) {
  for (let i = 0; i < items.length; i++) {
    const item = items[i]
    if (Array.isArray(item)) {
      collectEvalTensors(item, out)
      continue
    }
    if (!isMLXArray(item)) {
      throw new MLXError(
        ERR_CODES.INVALID_RESOURCE,
        'eval expects MLXArray instances or an array of MLXArray instances'
      )
    }
    item.assertAvailable()
    out.push(item)
  }
}

function isEvalOptionsObject (arg) {
  if (!arg || typeof arg !== 'object' || Array.isArray(arg) || isMLXArray(arg)) {
    return false
  }
  const proto = Object.getPrototypeOf(arg)
  return proto === Object.prototype || proto === null
}

function createAbortError (signal) {
  if (signal?.reason instanceof Error) return signal.reason
  return new DOMException(
    signal?.reason ? String(signal.reason) : 'The operation was aborted',
    'AbortError'
  )
}

export function evalSync (...args) {
  const tensors = []
  collectEvalTensors(args, tensors)
  if (tensors.length === 0) return
  const refs = new Array(tensors.length)
  for (let i = 0; i < tensors.length; i++) {
    tensors[i].assertAvailable()
    refs[i] = tensors[i].ref
  }
  try {
    driver.evalSync(refs)
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.EVAL_FAILED)
  }
}

export async function evalAsync (...args) {
  let signal
  let tensorArgs = args

  if (args.length > 0 && isEvalOptionsObject(args[args.length - 1])) {
    const opts = args[args.length - 1]
    signal = opts.signal
    tensorArgs = args.slice(0, -1)
  }

  const tensors = []
  collectEvalTensors(tensorArgs, tensors)

  if (signal?.aborted) {
    throw createAbortError(signal)
  }

  if (tensors.length === 0) return

  const { promise, resolve, reject } = Promise.withResolvers()
  let settled = false
  let onAbort = null

  const cleanup = () => {
    if (signal && onAbort) {
      signal.removeEventListener('abort', onAbort)
      onAbort = null
    }
  }

  if (signal) {
    onAbort = () => {
      if (settled) return
      settled = true
      cleanup()
      reject(createAbortError(signal))
    }
    signal.addEventListener('abort', onAbort, { once: true })
  }

  const refs = new Array(tensors.length)
  for (let i = 0; i < tensors.length; i++) {
    tensors[i].assertAvailable()
    refs[i] = tensors[i].ref
  }

  try {
    driver.evalAsync(refs, err => {
      if (settled) return
      settled = true
      cleanup()
      if (err) reject(wrapNativeError(err, ERR_CODES.EVAL_FAILED))
      else resolve()
    })
  } catch (err) {
    if (!settled) {
      settled = true
      cleanup()
    }
    throw wrapNativeError(err, ERR_CODES.EVAL_FAILED)
  }

  return promise
}
