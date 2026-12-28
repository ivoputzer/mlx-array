import { describe, it, mock } from 'node:test'
import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { copyFile, mkdtemp, readFile, rm } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { pathToFileURL } from 'node:url'
import driver from '../../driver.js'
import { memorySnapshot, isMetalAvailable } from '../../lib/memory.js'

const require = createRequire(import.meta.url)
const rawAddon = require(new URL('../../mlx.node', import.meta.url).pathname)
const pkg = JSON.parse(await readFile(new URL('../../package.json', import.meta.url), 'utf8'))

describe('driver.js mutable proxy contract', () => {
  it('mirrors every own property of mlx.node with matching typeof', () => {
    const addonKeys = Object.getOwnPropertyNames(rawAddon).sort()
    const driverKeys = Object.getOwnPropertyNames(driver).sort()
    assert.deepEqual(driverKeys, addonKeys)

    for (const key of addonKeys) {
      assert.equal(typeof driver[key], typeof rawAddon[key], `typeof mismatch for ${key}`)
    }
  })

  it('exposes writable, enumerable, and configurable descriptors on every property', () => {
    for (const key of Object.getOwnPropertyNames(driver)) {
      const desc = Object.getOwnPropertyDescriptor(driver, key)
      assert.equal(desc.writable, true, `${key} must be writable`)
      assert.equal(desc.configurable, true, `${key} must be configurable`)
      assert.equal(desc.enumerable, true, `${key} must be enumerable`)
    }
  })

  it('matches package.json version', () => {
    assert.equal(driver.version, pkg.version)
  })

  it('allows node:test mock.method to intercept and cleanly restore calls from lib/*', () => {
    const fakeFn = mock.method(driver, 'memorySnapshot', () => ({
      active: 1024,
      cache: 2048,
      peak: 4096,
      memoryLimit: 8192,
      cacheLimit: 4096
    }))

    try {
      const snap = memorySnapshot()
      assert.equal(fakeFn.mock.callCount(), 1)
      assert.equal(snap.active, 1024)
      assert.equal(snap.cache, 2048)
      assert.equal(snap.total, 3072)
      assert.equal(snap.usagePercent, 37.5)
    } finally {
      fakeFn.mock.restore()
    }

    assert.equal(driver.memorySnapshot, rawAddon.memorySnapshot)

    const metalMock = mock.method(driver, 'isMetalAvailable', () => false)
    try {
      assert.equal(isMetalAvailable(), false)
    } finally {
      metalMock.mock.restore()
    }
  })

  it('fails fast with MODULE_NOT_FOUND when mlx.node is absent in an isolated directory', async () => {
    const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'mlx-driver-missing-'))
    const isolatedDriver = path.join(tmpDir, 'driver.js')
    try {
      await copyFile(new URL('../../driver.js', import.meta.url), isolatedDriver)
      await assert.rejects(
        () => import(pathToFileURL(isolatedDriver).href),
        err => err && err.code === 'MODULE_NOT_FOUND'
      )
    } finally {
      await rm(tmpDir, { recursive: true, force: true })
    }
  })
})
