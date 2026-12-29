import assert from 'node:assert/strict'
import { performance } from 'node:perf_hooks'
import { isMetalAvailable, memorySnapshot, clearCache, formatBytes } from '../index.js'
import { printHardwareHeader } from './_harness.js'
import * as b01 from './01-matmul-tflops.js'
import * as b02 from './02-rag-vector-search.js'
import * as b03 from './03-llm-decoder-prefill.js'
import * as b04 from './04-dsp-vision-conv.js'
import * as b05 from './05-compile-autograd-metal.js'

const SUITES = [b01, b02, b03, b04, b05]

function selectSuites (filters) {
  if (filters.length === 0) return SUITES
  const terms = filters.map(f => f.toLowerCase())
  return SUITES.filter(s =>
    terms.some(term =>
      s.meta.id.toLowerCase().includes(term) ||
      s.meta.title.toLowerCase().includes(term) ||
      s.meta.tags.some(tag => tag.toLowerCase().includes(term))
    )
  )
}

async function main () {
  if (!isMetalAvailable()) {
    console.log('Skipping benchmark suite: no Apple Silicon Metal GPU device accessible.')
    return
  }

  const filters = process.argv.slice(2).filter(arg => !arg.startsWith('-'))
  const selected = selectSuites(filters)
  if (selected.length === 0) {
    throw new Error(
      `No benchmark suites matched filter "${filters.join(' ')}". Available: ${SUITES.map(s => s.meta.id).join(', ')}`
    )
  }

  printHardwareHeader(filters.length > 0 ? filters.join(', ') : `all (${selected.length} suites)`)

  clearCache()
  const suiteBaselineActive = memorySnapshot().active
  const t0 = performance.now()
  let totalCases = 0

  for (const suite of selected) {
    const rows = await suite.run()
    totalCases += rows.length
  }

  clearCache()
  const suiteFinalActive = memorySnapshot().active
  const totalLeakedBytes = suiteFinalActive - suiteBaselineActive
  const elapsedSec = (performance.now() - t0) / 1000

  console.log('====================================================================================================')
  console.log(
    `Completed ${selected.length} suite(s) / ${totalCases} benchmark cases in ${elapsedSec.toFixed(2)} s | ` +
    `Active Unified Memory: ${formatBytes(suiteBaselineActive)} -> ${formatBytes(suiteFinalActive)} (leak: ${totalLeakedBytes} B)`
  )
  console.log('====================================================================================================')

  assert.equal(
    totalLeakedBytes,
    0,
    `Expected 0 B active Unified Memory leak across benchmark run, got ${totalLeakedBytes} B`
  )
}

await main()
