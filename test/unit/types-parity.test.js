import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import driver from '../../driver.js'
import * as mx from '../../index.js'

const indexDts = await readFile(new URL('../../index.d.ts', import.meta.url), 'utf8')
const driverDts = await readFile(new URL('../../driver.d.ts', import.meta.url), 'utf8')

describe('TypeScript .d.ts export parity with runtime modules', () => {
  it('declares every runtime export of index.js in index.d.ts', () => {
    const runtimeExports = Object.keys(mx).sort()
    assert.ok(runtimeExports.length >= 66, `Expected >= 66 public exports, found ${runtimeExports.length}`)
    assert.ok(runtimeExports.includes('asyncTidy'), 'Expected asyncTidy to be exported from index.js')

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
})
