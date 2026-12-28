import assert from 'node:assert/strict'
import { mkdtemp, rm, stat } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { performance } from 'node:perf_hooks'
import {
  isMetalAvailable,
  deviceInfo,
  memorySnapshot,
  clearCache,
  formatBytes,
  tidy,
  evalSync,
  randomKey,
  randomSplit,
  randomNormal,
  matmul,
  mul,
  add,
  saveSafetensors,
  loadSafetensors
} from '../index.js'

const LORA_RANK = 16
const LORA_ALPHA = 32
const PROJECTIONS = [
  { name: 'layers.0.self_attn.q_proj', outFeatures: 1024, inFeatures: 1024 },
  { name: 'layers.0.self_attn.v_proj', outFeatures: 512, inFeatures: 1024 }
]

function printTensorTable (title, fileSize, bundle) {
  console.log(`\n${title} (${formatBytes(fileSize)}):`)
  for (const [name, tensor] of Object.entries(bundle.tensors)) {
    const shapeStr = `[${tensor.shape.join(', ')}]`
    console.log(
      `  ${name.padEnd(36, ' ')} ${shapeStr.padEnd(14, ' ')} ${tensor.dtype.padEnd(8, ' ')} ${formatBytes(tensor.nbytes).padStart(9, ' ')}`
    )
  }
  console.log(`  metadata: ${JSON.stringify(bundle.metadata)}`)
}

function cpuReferenceCell (baseArr, aArr, bArr, inFeatures, rank, alpha, row, col) {
  let dot = 0
  const bOffset = row * rank
  for (let r = 0; r < rank; r++) {
    dot += bArr[bOffset + r] * aArr[r * inFeatures + col]
  }
  return baseArr[row * inFeatures + col] + alpha * dot
}

async function runLoraSurgeonExample () {
  if (!isMetalAvailable()) {
    console.log('Skipping example: no Apple Silicon Metal GPU device accessible.')
    return
  }

  const info = deviceInfo()
  console.log('mlx-array Example 02: LoRA Adapter Inspector & Weight Merger')
  console.log(`Device: ${info.deviceName} (${info.architecture}), Unified RAM: ${formatBytes(info.memorySize)}`)

  let tempDir
  try {
    tempDir = await mkdtemp(path.join(os.tmpdir(), 'mlx-lora-'))
    const basePath = path.join(tempDir, 'base.safetensors')
    const adapterPath = path.join(tempDir, 'adapter.safetensors')
    const mergedPath = path.join(tempDir, 'merged.safetensors')

    // Create synthetic base model weights and LoRA adapter files in temp storage
    using rootKey = randomKey(202602)
    const keys = randomSplit(rootKey, PROJECTIONS.length * 3)

    const baseTensors = Object.create(null)
    const adapterTensors = Object.create(null)

    try {
      tidy(() => {
        const savedBase = []
        const savedAdapter = []
        for (let i = 0; i < PROJECTIONS.length; i++) {
          const { name, outFeatures, inFeatures } = PROJECTIONS[i]
          const w = randomNormal([outFeatures, inFeatures], {
            scale: 0.02,
            dtype: 'float16',
            key: keys[i * 3]
          })
          const loraA = randomNormal([LORA_RANK, inFeatures], {
            scale: 0.02,
            dtype: 'float16',
            key: keys[i * 3 + 1]
          })
          const loraB = randomNormal([outFeatures, LORA_RANK], {
            scale: 0.02,
            dtype: 'float16',
            key: keys[i * 3 + 2]
          })
          baseTensors[`${name}.weight`] = w
          adapterTensors[`${name}.lora_a`] = loraA
          adapterTensors[`${name}.lora_b`] = loraB
          savedBase.push(w)
          savedAdapter.push(loraA, loraB)
        }
        evalSync(savedBase, savedAdapter)
        return { baseTensors, adapterTensors }
      })

      await saveSafetensors(basePath, baseTensors, {
        format: 'mlx',
        model_type: 'synthetic-transformer',
        dtype: 'float16'
      })
      await saveSafetensors(adapterPath, adapterTensors, {
        format: 'lora',
        lora_rank: String(LORA_RANK),
        lora_alpha: String(LORA_ALPHA),
        target_modules: PROJECTIONS.map(p => p.name).join(',')
      })
    } finally {
      for (const k of keys) k.dispose()
      for (const t of Object.values(baseTensors)) t.dispose()
      for (const t of Object.values(adapterTensors)) t.dispose()
    }

    const [baseStats, adapterStats] = await Promise.all([stat(basePath), stat(adapterPath)])

    // Mmap-load and inspect base weights + LoRA adapter
    using baseBundle = await loadSafetensors(basePath)
    using adapterBundle = await loadSafetensors(adapterPath)

    printTensorTable('Base Weights (base.safetensors)', baseStats.size, baseBundle)
    printTensorTable('LoRA Adapter (adapter.safetensors)', adapterStats.size, adapterBundle)

    const loraRank = Number(adapterBundle.metadata.lora_rank)
    const loraAlpha = Number(adapterBundle.metadata.lora_alpha)
    assert.ok(Number.isInteger(loraRank) && loraRank > 0, 'Invalid lora_rank metadata')
    assert.ok(Number.isFinite(loraAlpha), 'Invalid lora_alpha metadata')
    const alpha = loraAlpha / loraRank

    console.log(`\nMerging formula: float16(W + ${alpha} * (B @ A))  [lora_alpha=${loraAlpha} / lora_rank=${loraRank}]`)

    // Warm up GPU merge path before taking active memory baseline
    tidy(() => {
      const sample = PROJECTIONS[0]
      const w = baseBundle.tensors[`${sample.name}.weight`]
      const a = adapterBundle.tensors[`${sample.name}.lora_a`]
      const b = adapterBundle.tensors[`${sample.name}.lora_b`]
      const warm = add(w.astype('float32'), mul(matmul(b, a).astype('float32'), alpha)).astype('float16')
      evalSync(warm)
    })
    clearCache()
    const baselineActive = memorySnapshot().active

    // Perform full GPU merge inside tidy() and persist merged.safetensors
    const tMergeStart = performance.now()
    const mergedTensors = tidy(() => {
      const out = Object.create(null)
      const toEval = []
      for (const { name } of PROJECTIONS) {
        const w = baseBundle.tensors[`${name}.weight`]
        const a = adapterBundle.tensors[`${name}.lora_a`]
        const b = adapterBundle.tensors[`${name}.lora_b`]
        const merged = add(
          w.astype('float32'),
          mul(matmul(b, a).astype('float32'), alpha)
        ).astype('float16')
        out[`${name}.weight`] = merged
        toEval.push(merged)
      }
      evalSync(toEval)
      return out
    })
    const mergeMs = performance.now() - tMergeStart

    const mergedMetadata = {
      ...baseBundle.metadata,
      lora_merged: 'true',
      lora_rank: String(loraRank),
      lora_alpha: String(loraAlpha),
      lora_scaling: String(alpha)
    }

    try {
      await saveSafetensors(mergedPath, mergedTensors, mergedMetadata)
    } finally {
      for (const t of Object.values(mergedTensors)) t.dispose()
    }

    const mergedStats = await stat(mergedPath)

    // Reload merged.safetensors and verify metadata round-trip & numerical parity
    {
      using reloaded = await loadSafetensors(mergedPath)
      printTensorTable('Merged Weights (merged.safetensors)', mergedStats.size, reloaded)

      assert.equal(reloaded.metadata.lora_merged, 'true')
      assert.equal(reloaded.metadata.lora_rank, String(LORA_RANK))
      assert.equal(reloaded.metadata.lora_alpha, String(LORA_ALPHA))
      assert.equal(reloaded.metadata.lora_scaling, String(alpha))
      assert.equal(reloaded.metadata.format, 'mlx')

      let maxAbsError = 0
      for (const { name, outFeatures, inFeatures } of PROJECTIONS) {
        const wKey = `${name}.weight`
        const baseW = baseBundle.tensors[wKey]
        const loraA = adapterBundle.tensors[`${name}.lora_a`]
        const loraB = adapterBundle.tensors[`${name}.lora_b`]
        const mergedW = reloaded.tensors[wKey]

        assert.deepEqual(mergedW.shape, baseW.shape)
        assert.equal(mergedW.dtype, 'float16')

        const baseArr = baseW.toFloat32Array()
        const aArr = loraA.toFloat32Array()
        const bArr = loraB.toFloat32Array()
        const mergedArr = mergedW.toFloat32Array()

        // Spot-check deterministic grid across every merged matrix against CPU FP64 math
        const rowStep = Math.max(1, Math.floor(outFeatures / 16))
        const colStep = Math.max(1, Math.floor(inFeatures / 16))
        for (let r = 0; r < outFeatures; r += rowStep) {
          for (let c = 0; c < inFeatures; c += colStep) {
            const expected = cpuReferenceCell(baseArr, aArr, bArr, inFeatures, loraRank, alpha, r, c)
            const actual = mergedArr[r * inFeatures + c]
            const err = Math.abs(actual - expected)
            if (err > maxAbsError) maxAbsError = err
          }
        }
      }

      console.log('\nVerification:')
      console.log(`  Merge Time (GPU):     ${mergeMs.toFixed(2)} ms`)
      console.log(`  Max Abs Error vs CPU: ${maxAbsError.toExponential(2)} (float16 parity)`)
      assert.ok(maxAbsError < 1e-3, `Expected float16 parity < 1e-3, got ${maxAbsError}`)
    }

    clearCache()
    const afterActive = memorySnapshot().active
    const activeDelta = afterActive - baselineActive

    console.log('\nUnified Memory Leak Check:')
    console.log(`  Active Baseline:      ${formatBytes(baselineActive)}`)
    console.log(`  Active After:         ${formatBytes(afterActive)}`)
    console.log(`  Active Delta:         ${activeDelta} B`)

    assert.equal(activeDelta, 0, `Expected 0 B active Unified Memory leak, got ${activeDelta} B`)
  } finally {
    if (tempDir) {
      await rm(tempDir, { recursive: true, force: true })
    }
  }
}

runLoraSurgeonExample().catch(err => {
  console.error(err)
  process.exitCode = 1
})
