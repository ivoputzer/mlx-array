import { ERR_CODES, MLXError } from './errors.js'
import { ARRAY_BRAND } from './resource.js'

const scopeStack = []
const keptResources = new WeakSet()

export function isMLXArray (value) {
  return Boolean(value && typeof value === 'object' && value[ARRAY_BRAND] === true)
}

export function trackResource (resource) {
  if (scopeStack.length > 0) {
    scopeStack[scopeStack.length - 1].add(resource)
  }
}

export function keep (tensor) {
  if (!isMLXArray(tensor)) {
    throw new MLXError(ERR_CODES.INVALID_RESOURCE, 'keep() expects an MLXArray instance')
  }
  tensor.assertAvailable()
  keptResources.add(tensor)
  return tensor
}

function collectEscapedTensors (value, escaped, visited = new Set()) {
  if (!value || typeof value !== 'object') return
  if (isMLXArray(value)) {
    escaped.add(value)
    return
  }
  if (visited.has(value)) return
  visited.add(value)

  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) {
      collectEscapedTensors(value[i], escaped, visited)
    }
    return
  }

  if (value instanceof Map) {
    for (const v of value.values()) {
      collectEscapedTensors(v, escaped, visited)
    }
    return
  }

  if (value instanceof Set) {
    for (const v of value.values()) {
      collectEscapedTensors(v, escaped, visited)
    }
    return
  }

  const proto = Object.getPrototypeOf(value)
  if (proto === Object.prototype || proto === null) {
    for (const key of Object.keys(value)) {
      collectEscapedTensors(value[key], escaped, visited)
    }
  }
}

export function tidy (fn) {
  if (typeof fn !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'tidy(fn) expects a synchronous callback function')
  }

  const currentScope = new Set()
  scopeStack.push(currentScope)
  let succeeded = false
  let result

  try {
    result = fn()
    if (result !== null && (typeof result === 'object' || typeof result === 'function') && typeof result.then === 'function') {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'tidy(fn) does not accept an async callback or Promise return; build graphs synchronously and await evalAsync() outside tidy()'
      )
    }
    succeeded = true
    return result
  } finally {
    scopeStack.pop()
    const parentScope = scopeStack.length > 0 ? scopeStack[scopeStack.length - 1] : null

    if (succeeded) {
      const escaped = new Set()
      collectEscapedTensors(result, escaped)

      for (const tensor of currentScope) {
        if (keptResources.has(tensor)) {
          continue
        }
        if (escaped.has(tensor)) {
          if (parentScope) parentScope.add(tensor)
          continue
        }
        if (tensor.available) {
          tensor.dispose()
        }
      }
    } else {
      for (const tensor of currentScope) {
        if (!keptResources.has(tensor) && tensor.available) {
          tensor.dispose()
        }
      }
    }
  }
}
