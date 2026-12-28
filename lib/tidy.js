import { AsyncLocalStorage } from 'node:async_hooks'
import { ERR_CODES, MLXError } from './errors.js'
import { ARRAY_BRAND } from './resource.js'

const scopeStorage = new AsyncLocalStorage()
const rootSyncStack = []
const keptResources = new WeakSet()

function getActiveStack () {
  return scopeStorage.getStore() ?? rootSyncStack
}

export function isMLXArray (value) {
  return Boolean(value && typeof value === 'object' && value[ARRAY_BRAND] === true)
}

export function trackResource (resource) {
  const activeStack = getActiveStack()
  if (activeStack.length > 0) {
    activeStack[activeStack.length - 1].tensors.add(resource)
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

  if (typeof value[Symbol.dispose] === 'function' && value.tensors && typeof value.tensors === 'object') {
    collectEscapedTensors(value.tensors, escaped, visited)
    return
  }

  const proto = Object.getPrototypeOf(value)
  if (proto === Object.prototype || proto === null) {
    for (const key of Object.keys(value)) {
      collectEscapedTensors(value[key], escaped, visited)
    }
  }
}

function finalizeScope (currentScope, parentScope, succeeded, result) {
  if (succeeded) {
    const escaped = new Set()
    collectEscapedTensors(result, escaped)

    for (const tensor of currentScope.tensors) {
      if (keptResources.has(tensor)) {
        continue
      }
      if (escaped.has(tensor)) {
        if (parentScope && !parentScope.closed) {
          parentScope.tensors.add(tensor)
        }
        continue
      }
      if (tensor.available) {
        tensor.dispose()
      }
    }
  } else {
    for (const tensor of currentScope.tensors) {
      if (!keptResources.has(tensor) && tensor.available) {
        tensor.dispose()
      }
    }
  }
}

export function tidy (fn) {
  if (typeof fn !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'tidy(fn) expects a synchronous callback function')
  }

  const activeStack = getActiveStack()
  const currentScope = { tensors: new Set(), closed: false }
  activeStack.push(currentScope)
  let succeeded = false
  let result

  try {
    result = fn()
    if (result !== null && (typeof result === 'object' || typeof result === 'function') && typeof result.then === 'function') {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'tidy(fn) does not accept an async callback or Promise return; use asyncTidy(fn) or await evalAsync() outside tidy()'
      )
    }
    succeeded = true
    return result
  } finally {
    activeStack.pop()
    currentScope.closed = true
    const parentScope = activeStack.length > 0 ? activeStack[activeStack.length - 1] : null
    finalizeScope(currentScope, parentScope, succeeded, result)
  }
}

export async function asyncTidy (fn) {
  if (typeof fn !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'asyncTidy(fn) expects a callback function')
  }

  const parentStack = getActiveStack()
  const parentScope = parentStack.length > 0 ? parentStack[parentStack.length - 1] : null
  const currentScope = { tensors: new Set(), closed: false }
  const branchStack = [...parentStack, currentScope]

  let succeeded = false
  let result

  try {
    result = await scopeStorage.run(branchStack, fn)
    succeeded = true
    return result
  } finally {
    currentScope.closed = true
    finalizeScope(currentScope, parentScope, succeeded, result)
  }
}
