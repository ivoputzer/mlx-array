import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { readdir, readFile } from 'node:fs/promises'
import * as mlx from '../../index.js'

const DOC_DIR = new URL('../../doc/', import.meta.url)
const PKG_URL = new URL('../../package.json', import.meta.url)

const EXPECTED_DOC_FILES = [
  'README.md',
  '01-architecture-and-memory.md',
  '02-tensors-math-and-views.md',
  '03-transformers-quantization-and-sampling.md',
  '04-vision-audio-dsp-and-linalg.md',
  '05-autograd-compile-and-metal-kernels.md',
  '06-io-errors-and-building.md'
]

function escapeRegExp (str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

describe('doc/* reference manual completeness & drift guard', () => {
  it('contains all expected chapter files and keeps doc/ out of the npm binary tarball whitelist', async () => {
    const [entries, pkgRaw] = await Promise.all([
      readdir(DOC_DIR),
      readFile(PKG_URL, 'utf8')
    ])
    for (const expected of EXPECTED_DOC_FILES) {
      assert.ok(entries.includes(expected), `Missing documentation chapter doc/${expected}`)
    }

    const pkg = JSON.parse(pkgRaw)
    assert.ok(!pkg.files.includes('doc/'), 'doc/ should live on GitHub and stay excluded from npm tarball files')
    assert.ok(!pkg.files.includes('bench/'), 'bench/ should stay excluded from npm tarball files')
  })

  it('documents 100% of public runtime exports from index.js and MLXArray.prototype members across doc/*.md', async () => {
    const contents = await Promise.all(
      EXPECTED_DOC_FILES.map(name => readFile(new URL(name, DOC_DIR), 'utf8'))
    )
    const combinedDocs = contents.join('\n')

    const missingExports = []
    for (const symbol of Object.keys(mlx).sort()) {
      const pattern = new RegExp(`\\b${escapeRegExp(symbol)}\\b`)
      if (!pattern.test(combinedDocs)) {
        missingExports.push(symbol)
      }
    }
    assert.deepEqual(
      missingExports,
      [],
      `Public exports from index.js missing from doc/*.md: ${missingExports.join(', ')}`
    )

    const protoMembers = Object.getOwnPropertyNames(mlx.MLXArray.prototype).filter(k => k !== 'constructor')
    const missingProto = []
    for (const member of protoMembers) {
      const pattern = new RegExp(`\\b${escapeRegExp(member)}\\b`)
      if (!pattern.test(combinedDocs)) {
        missingProto.push(member)
      }
    }
    assert.deepEqual(
      missingProto,
      [],
      `MLXArray.prototype members missing from doc/*.md: ${missingProto.join(', ')}`
    )
  })

  it('documents every ERR_CODES key and MLX_ERR_* code string in doc/06-io-errors-and-building.md', async () => {
    const ch06 = await readFile(new URL('06-io-errors-and-building.md', DOC_DIR), 'utf8')

    for (const [key, codeValue] of Object.entries(mlx.ERR_CODES)) {
      assert.match(
        ch06,
        new RegExp(`\\bERR_CODES\\.${escapeRegExp(key)}\\b`),
        `Missing ERR_CODES.${key} in doc/06-io-errors-and-building.md`
      )
      assert.match(
        ch06,
        new RegExp(`\\b${escapeRegExp(codeValue)}\\b`),
        `Missing error code "${codeValue}" in doc/06-io-errors-and-building.md`
      )
    }
  })
})
