import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import driver from '../../driver.js'
import * as mx from '../../index.js'

const pkg = JSON.parse(await readFile(new URL('../../package.json', import.meta.url), 'utf8'))
const indexDts = await readFile(new URL('../../index.d.ts', import.meta.url), 'utf8')
const driverDts = await readFile(new URL('../../driver.d.ts', import.meta.url), 'utf8')

function parseReexportedRuntimeSymbols (dtsSource) {
  const symbols = []
  const valueExportBlocks = dtsSource.matchAll(/export\s*\{([^}]+)\}\s*from\s*['"][^'"]+['"]/g)
  for (const match of valueExportBlocks) {
    for (const rawEntry of match[1].split(',')) {
      const entry = rawEntry.trim()
      if (!entry || entry.startsWith('type ')) continue
      const parts = entry.split(/\s+as\s+/)
      symbols.push((parts[1] ?? parts[0]).trim())
    }
  }
  return symbols.sort()
}

describe('TypeScript .d.ts export parity with runtime modules', () => {
  it('declares every runtime export of index.js in index.d.ts', () => {
    const runtimeExports = Object.keys(mx).sort()
    assert.ok(runtimeExports.length >= 147, `Expected >= 147 public exports, found ${runtimeExports.length}`)
    for (const expected of [
      'asyncTidy',
      'atan2',
      'log1p',
      'expm1',
      'floor',
      'ceil',
      'round',
      'sign',
      'isnan',
      'isinf',
      'isfinite',
      'logsumexp',
      'fastRmsNorm',
      'fastLayerNorm',
      'fastRope',
      'fastScaledDotProductAttention',
      'groupNorm',
      'MLXMetalKernel',
      'fastMetalKernel',
      'quantize',
      'dequantize',
      'quantizedMatmul',
      'gatherQmm',
      'treeFlatten',
      'treeUnflatten',
      'treeMap',
      'stopGradient',
      'vjp',
      'jvp',
      'valueAndGrad',
      'grad',
      'checkpoint',
      'compile',
      'enableCompile',
      'disableCompile',
      'setCompileMode',
      'randomKey',
      'sampleLogits',
      'rfft',
      'irfft',
      'fft2',
      'ifft2',
      'stftMagnitude',
      'conv1d',
      'conv2d',
      'convTranspose1d',
      'convTranspose2d',
      'upsampleNearest2d',
      'putAlongAxis',
      'cumprod',
      'einsum',
      'linalgQr',
      'linalgSvd',
      'linalgSolve'
    ]) {
      assert.ok(runtimeExports.includes(expected), `Expected ${expected} to be exported from index.js`)
    }

    for (const name of runtimeExports) {
      const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
      const pattern = new RegExp(
        `export\\s+declare\\s+(?:function|const|class)\\s+${escaped}\\b|export\\s*\\{[^}]*\\bas\\s+${escaped}\\b`
      )
      assert.match(
        indexDts,
        pattern,
        `Runtime export "${name}" in index.js is missing from index.d.ts`
      )
    }
  })

  it('declares every native method of driver.js on MLXDriver in driver.d.ts', () => {
    const driverKeys = Object.keys(driver).sort()
    assert.ok(driverKeys.length >= 166, `Expected >= 166 native driver properties, found ${driverKeys.length}`)
    for (const key of driverKeys) {
      const escaped = key.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
      const pattern = new RegExp(`\\b${escaped}\\s*(?:\\(|:)`)
      assert.match(
        driverDts,
        pattern,
        `Driver property "${key}" on driver.js is missing from driver.d.ts`
      )
    }
  })

  it('keeps every public package subpath a strict subset of root exports with 100% .d.ts parity and blocks private paths', async () => {
    const rootKeys = new Set(Object.keys(mx))
    const subpathEntries = Object.entries(pkg.exports).filter(([subpath]) => subpath !== './driver')
    assert.equal(subpathEntries.length, 10, 'Expected root "." plus 9 domain subpaths in package.json exports')

    for (const [subpath, target] of subpathEntries) {
      const specifier = subpath === '.' ? 'mlx-core' : `mlx-core/${subpath.slice(2)}`
      const subMod = await import(specifier)
      const subKeys = Object.keys(subMod).sort()
      assert.ok(subKeys.length > 0, `Subpath "${specifier}" must export at least one public symbol`)

      for (const key of subKeys) {
        assert.ok(
          rootKeys.has(key),
          `Subpath "${specifier}" leaked non-public symbol "${key}" absent from root index.js`
        )
        assert.strictEqual(
          subMod[key],
          mx[key],
          `Subpath "${specifier}" export "${key}" must reference the exact binding exported by root index.js`
        )
      }

      if (subpath !== '.') {
        const dtsSource = await readFile(new URL(`../../${target.types}`, import.meta.url), 'utf8')
        const dtsSymbols = parseReexportedRuntimeSymbols(dtsSource)
        assert.deepEqual(
          dtsSymbols,
          subKeys,
          `Runtime exports of "${specifier}" drifted from value re-exports in ${target.types}`
        )
      }
    }

    for (const blockedSpecifier of ['mlx-core/lib/_internal.js', 'mlx-core/_internal']) {
      await assert.rejects(
        () => import(blockedSpecifier),
        { code: 'ERR_PACKAGE_PATH_NOT_EXPORTED' }
      )
    }
  })
})
