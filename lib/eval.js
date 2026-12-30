import driver from '../driver.js'
import { assertLiveArray, callNative, isPlainObject, liveRefs } from './_internal.js'
import { ERR_CODES, wrapNativeError } from './errors.js'

function collectEvalTensors (items, out) {
  for (let i = 0; i < items.length; i++) {
    const item = items[i]
    if (Array.isArray(item)) {
      collectEvalTensors(item, out)
      continue
    }
    out.push(assertLiveArray(item, 'eval'))
  }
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
  const refs = liveRefs(tensors, 'evalSync')
  callNative(() => driver.evalSync(refs), ERR_CODES.EVAL_FAILED)
}

export async function evalAsync (...args) {
  let signal
  let tensorArgs = args

  if (args.length > 0 && isPlainObject(args[args.length - 1])) {
    signal = args[args.length - 1].signal
    tensorArgs = args.slice(0, -1)
  }

  const tensors = []
  collectEvalTensors(tensorArgs, tensors)

  if (signal?.aborted) throw createAbortError(signal)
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
      settled = true
      cleanup()
      reject(createAbortError(signal))
    }
    signal.addEventListener('abort', onAbort, { once: true })
  }

  const refs = liveRefs(tensors, 'evalAsync')

  try {
    driver.evalAsync(refs, err => {
      if (settled) return
      settled = true
      cleanup()
      if (err) reject(wrapNativeError(err, ERR_CODES.EVAL_FAILED))
      else resolve()
    })
  } catch (err) {
    settled = true
    cleanup()
    throw wrapNativeError(err, ERR_CODES.EVAL_FAILED)
  }

  return promise
}
