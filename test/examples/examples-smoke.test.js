import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { execFile } from 'node:child_process'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'
import { isMetalAvailable } from '../../index.js'

const execFileAsync = promisify(execFile)
const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..')

const EXAMPLES = [
  { file: 'examples/01-safetensors-rag.js', args: [] },
  { file: 'examples/02-lora-surgeon.js', args: [] },
  { file: 'examples/03-whisper-mel-dsp.js', args: [] },
  { file: 'examples/04-qwen3-minimal.js', args: ['--synthetic'] },
  { file: 'examples/05-custom-metal-kernel.js', args: [] },
  { file: 'examples/06-autograd-lora-train.js', args: [] },
  { file: 'examples/07-vae-image-decoder.js', args: [] },
  { file: 'examples/08-moe-expert-router.js', args: [] },
  { file: 'examples/09-svd-pca-kalman.js', args: [] }
]

describe('examples/ end-to-end integration smoke suite (01-09)', () => {
  for (const { file, args } of EXAMPLES) {
    it(`executes ${file} cleanly with 0 B leaked Unified Memory`, async () => {
      const scriptPath = path.join(ROOT_DIR, file)
      const { stdout, stderr } = await execFileAsync(process.execPath, [scriptPath, ...args], {
        cwd: ROOT_DIR,
        timeout: 30_000,
        maxBuffer: 8 * 1024 * 1024
      })

      assert.equal(stderr, '', `Expected empty stderr from ${file}, got:\n${stderr}`)
      if (!isMetalAvailable()) {
        assert.match(stdout, /Skipping .*no Apple Silicon Metal GPU device accessible\./)
        return
      }

      assert.match(
        stdout,
        /0 B/,
        `Expected ${file} output to confirm 0 B Unified Memory leak, got:\n${stdout}`
      )
    })
  }
})
