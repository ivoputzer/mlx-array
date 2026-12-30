import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'

const pkgUrl = new URL('../../package.json', import.meta.url)
const pkg = JSON.parse(await readFile(pkgUrl, 'utf8'))

describe('package scaffold invariants', () => {
  it('enforces zero runtime dependencies and ESM module mode', () => {
    assert.equal(pkg.name, 'mlx-core')
    assert.equal(pkg.version, '1.1.0')
    assert.equal(pkg.homepage, 'https://github.com/ivoputzer/mlx-core#readme')
    assert.equal(pkg.repository?.url, 'git+https://github.com/ivoputzer/mlx-core.git')
    assert.equal(pkg.bugs?.url, 'https://github.com/ivoputzer/mlx-core/issues')
    assert.equal(pkg.type, 'module')
    assert.equal(pkg.license, 'MIT')
    assert.deepEqual(pkg.dependencies, {})
  })

  it('targets darwin arm64 and Node >= 24.0.0', () => {
    assert.deepEqual(pkg.os, ['darwin'])
    assert.deepEqual(pkg.cpu, ['arm64'])
    assert.equal(pkg.engines?.node, '>=24.0.0')
  })

  it('whitelists strictly runtime and type entry files for npm pack', () => {
    assert.deepEqual(pkg.files, [
      'LICENSE',
      'NOTICE',
      'README.md',
      'index.js',
      'index.d.ts',
      'driver.js',
      'driver.d.ts',
      'lib/',
      'mlx.node',
      'default.metallib'
    ])
    assert.deepEqual(pkg.exports, {
      '.': { types: './index.d.ts', default: './index.js' },
      './fast': { types: './lib/fast.d.ts', default: './lib/fast.js' },
      './linalg': { types: './lib/linalg.d.ts', default: './lib/linalg.js' },
      './fft': { types: './lib/fft.d.ts', default: './lib/fft.js' },
      './conv': { types: './lib/conv.d.ts', default: './lib/conv.js' },
      './random': { types: './lib/random.d.ts', default: './lib/random.js' },
      './quant': { types: './lib/quant.d.ts', default: './lib/quant.js' },
      './io': { types: './lib/io.d.ts', default: './lib/io.js' },
      './memory': { types: './lib/memory.d.ts', default: './lib/memory.js' },
      './transforms': { types: './lib/transforms.d.ts', default: './lib/transforms.js' },
      './driver': { types: './driver.d.ts', default: './driver.js' }
    })
  })

  it('defines macOS CI workflow gating edge binary uploads to main branch pushes', async () => {
    const ciYaml = await readFile(new URL('../../.github/workflows/cd.yml', import.meta.url), 'utf8')
    assert.match(ciYaml, /runs-on:\s*macos-latest/)
    assert.match(ciYaml, /npm run test:examples/)
    assert.match(ciYaml, /npm run fuzz/)
    assert.match(ciYaml, /if:\s*github\.event_name == 'push' && github\.ref == 'refs\/heads\/main'/)
    assert.match(ciYaml, /environment:\s*\$\{\{\s*github\.event_name == 'push' && github\.ref == 'refs\/heads\/main' && 'npm' \|\| (?:''|null)\s*\}\}/)
    assert.match(ciYaml, /npm publish --provenance --access public/)
    assert.match(ciYaml, /gh release upload edge \.\/mlx\.node \.\/default\.metallib --clobber/)
  })

  it('maintains MIT license and third-party static linkage attributions in LICENSE and NOTICE', async () => {
    const licenseText = await readFile(new URL('../../LICENSE', import.meta.url), 'utf8')
    const noticeText = await readFile(new URL('../../NOTICE', import.meta.url), 'utf8')

    assert.match(licenseText, /^MIT License/m)
    assert.match(licenseText, /Copyright \(c\) 2026 Ivo von Putzer Reibegg/)

    assert.match(noticeText, /Copyright \(c\) 2023 Apple Inc\./)
    assert.match(noticeText, /Copyright \(c\) 2023 ml-explore/)
    assert.match(noticeText, /metal-cpp/)
    assert.match(noticeText, /Apache License, Version 2\.0/)
  })
})
