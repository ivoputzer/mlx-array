import driver from '../driver.js'
import { ERR_CODES, MLXError, wrapNativeError } from './errors.js'

function validateByteLimit (bytes, name) {
  if (
    typeof bytes !== 'number' ||
    !Number.isFinite(bytes) ||
    bytes < 0 ||
    !Number.isSafeInteger(bytes)
  ) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${name} expects a non-negative safe integer byte count, received ${String(bytes)}`
    )
  }
}

export function isMetalAvailable () {
  return Boolean(driver.isMetalAvailable())
}

export function deviceInfo () {
  try {
    return driver.deviceInfo()
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.NO_METAL_DEVICE)
  }
}

export function memorySnapshot () {
  let raw
  try {
    raw = driver.memorySnapshot()
  } catch (err) {
    throw wrapNativeError(err)
  }

  const active = raw.active ?? 0
  const cache = raw.cache ?? 0
  const peak = raw.peak ?? 0
  const memoryLimit = raw.memoryLimit ?? 0
  const cacheLimit = raw.cacheLimit ?? 0
  const total = active + cache
  const usage = memoryLimit > 0 ? total / memoryLimit : 0
  const usagePercent = memoryLimit > 0 ? usage * 100 : 0

  return {
    active,
    cache,
    peak,
    total,
    memoryLimit,
    cacheLimit,
    usage,
    usagePercent
  }
}

export function clearCache () {
  try {
    driver.clearCache()
  } catch (err) {
    throw wrapNativeError(err)
  }
}

export function resetPeakMemory () {
  try {
    driver.resetPeakMemory()
  } catch (err) {
    throw wrapNativeError(err)
  }
}

export function setCacheLimit (bytes) {
  validateByteLimit(bytes, 'setCacheLimit')
  try {
    return driver.setCacheLimit(bytes)
  } catch (err) {
    throw wrapNativeError(err)
  }
}

export function setMemoryLimit (bytes) {
  validateByteLimit(bytes, 'setMemoryLimit')
  try {
    return driver.setMemoryLimit(bytes)
  } catch (err) {
    throw wrapNativeError(err)
  }
}

export function formatBytes (bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB', 'TB', 'PB']
  const idx = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1)
  const scaled = bytes / (1024 ** idx)
  return `${Number(scaled.toFixed(2))} ${units[idx]}`
}

export function formatMemory (snapshot = memorySnapshot()) {
  const active = snapshot.active ?? 0
  const cache = snapshot.cache ?? 0
  const peak = snapshot.peak ?? 0
  const memoryLimit = snapshot.memoryLimit ?? 0
  const total = snapshot.total ?? (active + cache)
  const usagePercent = snapshot.usagePercent ?? (memoryLimit > 0 ? (total / memoryLimit) * 100 : 0)

  return [
    'MLX Unified Memory:',
    `  Active: ${formatBytes(active)}`,
    `  Cache:  ${formatBytes(cache)}`,
    `  Total:  ${formatBytes(total)} / ${formatBytes(memoryLimit)} (${usagePercent.toFixed(1)}%)`,
    `  Peak:   ${formatBytes(peak)}`
  ].join('\n')
}
