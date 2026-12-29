import assert from 'node:assert/strict'
import os from 'node:os'
import { performance } from 'node:perf_hooks'
import { pathToFileURL } from 'node:url'
import {
  version,
  isMetalAvailable,
  deviceInfo,
  memorySnapshot,
  clearCache,
  resetPeakMemory,
  formatBytes
} from '../index.js'

export function isMainModule (metaUrl) {
  return Boolean(process.argv[1]) && metaUrl === pathToFileURL(process.argv[1]).href
}

export function percentile (samples, p) {
  assert.ok(samples.length > 0, 'percentile() requires at least one sample')
  const sorted = [...samples].sort((a, b) => a - b)
  if (sorted.length === 1) return sorted[0]
  const rank = (p / 100) * (sorted.length - 1)
  const lo = Math.floor(rank)
  const hi = Math.ceil(rank)
  const weight = rank - lo
  return sorted[lo] * (1 - weight) + sorted[hi] * weight
}

export function summarizeSamples (samples) {
  const p50Ms = percentile(samples, 50)
  const p95Ms = percentile(samples, 95)
  const minMs = Math.min(...samples)
  const maxMs = Math.max(...samples)
  const meanMs = samples.reduce((acc, v) => acc + v, 0) / samples.length
  return { p50Ms, p95Ms, minMs, maxMs, meanMs, runs: samples.length }
}

export function measureSync ({ warmups = 4, runs = 15, scale = 1, fn }) {
  for (let w = 0; w < warmups; w++) {
    fn()
  }
  resetPeakMemory()
  const samples = new Array(runs)
  for (let r = 0; r < runs; r++) {
    const t0 = performance.now()
    fn()
    samples[r] = (performance.now() - t0) / scale
  }
  const peakBytes = memorySnapshot().peak
  return { ...summarizeSamples(samples), warmups, peakBytes }
}

export async function withZeroLeakScope (label, fn) {
  clearCache()
  resetPeakMemory()
  const baseActive = memorySnapshot().active
  const result = await fn(baseActive)
  clearCache()
  const finalActive = memorySnapshot().active
  const leakedBytes = finalActive - baseActive
  assert.equal(
    leakedBytes,
    0,
    `[${label}] Expected 0 B active Unified Memory leak, got ${leakedBytes} B`
  )
  return { result, leakedBytes, baseActive, finalActive }
}

export function printHardwareHeader (filterLabel = 'all') {
  const info = deviceInfo()
  const cpus = os.cpus()
  const cpuModel = cpus[0]?.model?.trim() || info.deviceName
  console.log('====================================================================================================')
  console.log(`mlx-array v${version} — Apple Silicon Metal GPU Benchmark Suite`)
  console.log('----------------------------------------------------------------------------------------------------')
  console.log(`Device:       ${info.deviceName} (${info.architecture})`)
  console.log(`CPU / Cores:  ${cpuModel} (${os.availableParallelism()} logical cores)`)
  console.log(`Unified RAM:  ${formatBytes(info.memorySize)} (max working set ${formatBytes(info.maxRecommendedWorkingSetSize)})`)
  console.log(`OS / Runtime: ${os.type()} ${os.release()} (${process.platform}-${process.arch}) | Node.js ${process.version}`)
  console.log(`Filter:       ${filterLabel}`)
  console.log('====================================================================================================\n')
}

export function printSectionHeader (title, subtitle = '') {
  console.log(`▶ ${title}${subtitle ? ` — ${subtitle}` : ''}`)
  console.log(
    `  ${'Case'.padEnd(40)} | ${'p50 (ms)'.padStart(9)} | ${'p95 (ms)'.padStart(9)} | ${'Throughput'.padStart(20)} | ${'Peak RAM'.padStart(10)} | ${'Leak'.padStart(6)}`
  )
  console.log(`  ${'-'.repeat(40)}-+-${'-'.repeat(9)}-+-${'-'.repeat(9)}-+-${'-'.repeat(20)}-+-${'-'.repeat(10)}-+-${'-'.repeat(6)}`)
}

export function printRow ({ caseName, p50Ms, p95Ms, metric, peakBytes, leakedBytes = 0, warmups, runs }) {
  const fmtLatency = ms => (ms < 1 ? ms.toFixed(3) : ms.toFixed(2))
  console.log(
    `  ${caseName.padEnd(40)} | ${fmtLatency(p50Ms).padStart(9)} | ${fmtLatency(p95Ms).padStart(9)} | ${metric.padStart(20)} | ${formatBytes(peakBytes).padStart(10)} | ${(leakedBytes + ' B').padStart(6)}`
  )
  return { caseName, p50Ms, p95Ms, metric, peakBytes, leakedBytes, warmups, runs }
}

export async function runStandalone (title, benchFn) {
  if (!isMetalAvailable()) {
    console.log(`Skipping ${title}: no Apple Silicon Metal GPU device accessible.`)
    return
  }
  printHardwareHeader(title)
  await benchFn()
}
