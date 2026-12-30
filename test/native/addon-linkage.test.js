import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { access, mkdtemp, readFile, rm } from 'node:fs/promises'
import { existsSync } from 'node:fs'
import { execFile } from 'node:child_process'
import path from 'node:path'
import { promisify } from 'node:util'
import driver from '../../driver.js'
import { version } from '../../index.js'

const execFileAsync = promisify(execFile)
const rootUrl = new URL('../../', import.meta.url)
const addonPath = new URL('./mlx.node', rootUrl).pathname
const metallibPath = new URL('./default.metallib', rootUrl).pathname
const pkg = JSON.parse(await readFile(new URL('./package.json', rootUrl), 'utf8'))

describe('native addon build & standalone linkage', () => {
  it('produces mlx.node and default.metallib at package root', async () => {
    await access(addonPath)
    await access(metallibPath)
  })

  it('exports package version through driver.js and index.js without crashing', () => {
    assert.equal(driver.version, pkg.version)
    assert.equal(version, pkg.version)
  })

  it('links strictly against macOS system libraries and frameworks (zero external dylibs)', async () => {
    const { stdout } = await execFileAsync('otool', ['-L', addonPath])
    const lines = stdout
      .split('\n')
      .slice(1)
      .map(line => line.trim())
      .filter(Boolean)

    assert.ok(lines.length > 0, 'Expected otool -L to report linked libraries')

    for (const line of lines) {
      const libPath = line.split(' (compatibility version')[0].trim()
      const isSystemLib =
        libPath.startsWith('/usr/lib/') ||
        libPath.startsWith('/System/Library/Frameworks/')
      assert.ok(
        isSystemLib,
        `Unexpected non-system dynamic library linked into mlx.node: ${libPath}`
      )
    }
  })

  it('packs strictly whitelisted runtime files in npm pack --dry-run', async () => {
    const tmpCache = await mkdtemp('/tmp/mlx-core-npm-cache-')
    const npmCli = path.resolve(process.execPath, '..', '..', 'lib', 'node_modules', 'npm', 'bin', 'npm-cli.js')
    const useBundledCa = process.allowedNodeEnvironmentFlags.has('--use-bundled-ca')
    const bin = existsSync(npmCli) ? process.execPath : 'npm'
    const args = existsSync(npmCli)
      ? [...(useBundledCa ? ['--use-bundled-ca'] : []), npmCli, 'pack', '--dry-run', '--json', '--cache', tmpCache]
      : ['pack', '--dry-run', '--json', '--cache', tmpCache]
    try {
      const cleanEnv = {
        PATH: process.env.PATH,
        HOME: tmpCache,
        TMPDIR: '/tmp',
        npm_config_cache: tmpCache,
        npm_config_update_notifier: 'false'
      }
      const { stdout } = await execFileAsync(bin, args, {
        cwd: rootUrl.pathname,
        env: cleanEnv
      })
      const [packInfo] = JSON.parse(stdout)
      const packedPaths = packInfo.files.map(f => f.path)

      assert.ok(packedPaths.includes('package.json'))
      assert.ok(packedPaths.includes('LICENSE'))
      assert.ok(packedPaths.includes('NOTICE'))
      assert.ok(packedPaths.includes('README.md'))
      assert.ok(packedPaths.includes('index.js'))
      assert.ok(packedPaths.includes('driver.js'))
      assert.ok(packedPaths.includes('mlx.node'))
      assert.ok(packedPaths.includes('default.metallib'))
      for (const domain of ['fast', 'linalg', 'fft', 'conv', 'random', 'quant', 'io', 'memory', 'transforms']) {
        assert.ok(packedPaths.includes(`lib/${domain}.js`), `Missing lib/${domain}.js in npm pack tarball`)
        assert.ok(packedPaths.includes(`lib/${domain}.d.ts`), `Missing lib/${domain}.d.ts in npm pack tarball`)
      }

      const allowedExact = new Set([
        'LICENSE',
        'NOTICE',
        'package.json',
        'README.md',
        'index.js',
        'index.d.ts',
        'driver.js',
        'driver.d.ts',
        'mlx.node',
        'default.metallib'
      ])

      for (const p of packedPaths) {
        const isWhitelisted =
          allowedExact.has(p) ||
          (p.startsWith('lib/') && (p.endsWith('.js') || p.endsWith('.d.ts')))
        assert.ok(isWhitelisted, `Unexpected file included in npm pack tarball: ${p}`)
      }
    } finally {
      await rm(tmpCache, { recursive: true, force: true })
    }
  })
})
