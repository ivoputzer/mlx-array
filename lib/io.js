import { rename, unlink } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import driver from '../driver.js'
import { MLXArray } from './array.js'
import { ERR_CODES, MLXError, wrapNativeError } from './errors.js'
import { isMLXArray } from './tidy.js'

let tempCounter = 0

export function resolveFilePath (filePath, fnName) {
  if (typeof filePath !== 'string' || filePath.trim().length === 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() requires a non-empty file path string`)
  }
  if (filePath === '~') {
    return os.homedir()
  }
  if (filePath.startsWith('~/') || filePath.startsWith('~\\')) {
    return path.resolve(os.homedir(), filePath.slice(2))
  }
  return path.resolve(filePath)
}

export function disposeAll (container) {
  if (!container || typeof container !== 'object') return 0
  if (isMLXArray(container)) {
    return container.dispose() ? 1 : 0
  }
  if (container instanceof SafetensorsBundle) {
    return container.dispose()
  }
  let count = 0
  if (Array.isArray(container)) {
    for (const item of container) count += disposeAll(item)
    return count
  }
  if (container instanceof Map || container instanceof Set) {
    for (const item of container.values()) count += disposeAll(item)
    return count
  }
  for (const key of Object.keys(container)) {
    count += disposeAll(container[key])
  }
  return count
}

export class SafetensorsBundle {
  constructor (tensors, metadata) {
    this.tensors = tensors
    this.metadata = metadata
  }

  get available () {
    const keys = Object.keys(this.tensors)
    return keys.length > 0 && keys.some(k => this.tensors[k].available)
  }

  dispose () {
    let freed = 0
    for (const key of Object.keys(this.tensors)) {
      if (this.tensors[key]?.dispose()) {
        freed++
      }
    }
    return freed
  }

  [Symbol.dispose] () {
    this.dispose()
  }
}

export async function saveNpy (filePath, tensor) {
  const resolved = resolveFilePath(filePath, 'saveNpy')
  if (!isMLXArray(tensor)) {
    throw new MLXError(ERR_CODES.INVALID_RESOURCE, 'saveNpy() expects an MLXArray instance')
  }
  tensor.assertAvailable()

  const tmpPath = `${resolved}.${process.pid}.${++tempCounter}.tmp.npy`
  const { promise, resolve, reject } = Promise.withResolvers()

  try {
    driver.saveNpy(tmpPath, tensor.ref, err => {
      if (err) reject(wrapNativeError(err, ERR_CODES.IO))
      else resolve()
    })
    await promise
    await rename(tmpPath, resolved)
  } catch (err) {
    await unlink(tmpPath).catch(() => {})
    throw wrapNativeError(err, ERR_CODES.IO)
  }
}

export async function loadNpy (filePath) {
  const resolved = resolveFilePath(filePath, 'loadNpy')
  const { promise, resolve, reject } = Promise.withResolvers()

  try {
    driver.loadNpy(resolved, (err, handle) => {
      if (err) reject(wrapNativeError(err, ERR_CODES.IO))
      else resolve(new MLXArray(handle))
    })
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.IO)
  }

  return promise
}

export async function saveSafetensors (filePath, tensorsRecord, metadataRecord = {}) {
  const resolved = resolveFilePath(filePath, 'saveSafetensors')

  if (!tensorsRecord || typeof tensorsRecord !== 'object' || Array.isArray(tensorsRecord)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'saveSafetensors() expects a non-empty plain object mapping tensor names to MLXArray instances'
    )
  }

  const tensorKeys = Object.keys(tensorsRecord)
  if (tensorKeys.length === 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'saveSafetensors() requires at least one tensor to save')
  }

  const handles = new Array(tensorKeys.length)
  for (let i = 0; i < tensorKeys.length; i++) {
    const key = tensorKeys[i]
    if (key.length === 0) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'saveSafetensors() tensor name cannot be empty')
    }
    const val = tensorsRecord[key]
    if (!isMLXArray(val)) {
      throw new MLXError(
        ERR_CODES.INVALID_RESOURCE,
        `saveSafetensors() value for key "${key}" is not an MLXArray`
      )
    }
    val.assertAvailable()
    handles[i] = val.ref
  }

  if (metadataRecord === null || typeof metadataRecord !== 'object' || Array.isArray(metadataRecord)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'saveSafetensors() metadata must be a plain object of string key-value pairs')
  }

  const metaKeys = Object.keys(metadataRecord)
  const metaVals = new Array(metaKeys.length)
  for (let i = 0; i < metaKeys.length; i++) {
    const mk = metaKeys[i]
    const mv = metadataRecord[mk]
    if (typeof mv !== 'string') {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `saveSafetensors() metadata["${mk}"] must be a string, received ${typeof mv}`
      )
    }
    metaVals[i] = mv
  }

  const tmpPath = `${resolved}.${process.pid}.${++tempCounter}.tmp.safetensors`
  const { promise, resolve, reject } = Promise.withResolvers()

  try {
    driver.saveSafetensors(tmpPath, tensorKeys, handles, metaKeys, metaVals, err => {
      if (err) reject(wrapNativeError(err, ERR_CODES.IO))
      else resolve()
    })
    await promise
    await rename(tmpPath, resolved)
  } catch (err) {
    await unlink(tmpPath).catch(() => {})
    throw wrapNativeError(err, ERR_CODES.IO)
  }
}

export async function loadSafetensors (filePath) {
  const resolved = resolveFilePath(filePath, 'loadSafetensors')
  const { promise, resolve, reject } = Promise.withResolvers()

  try {
    driver.loadSafetensors(resolved, (err, rawBundle) => {
      if (err) {
        reject(wrapNativeError(err, ERR_CODES.IO))
        return
      }
      const tensors = Object.create(null)
      for (const [k, handle] of Object.entries(rawBundle.tensors)) {
        tensors[k] = new MLXArray(handle)
      }
      const metadata = { ...rawBundle.metadata }
      resolve(new SafetensorsBundle(tensors, metadata))
    })
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.IO)
  }

  return promise
}
