import assert from 'node:assert/strict'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { performance } from 'node:perf_hooks'
import {
  isMetalAvailable,
  deviceInfo,
  memorySnapshot,
  clearCache,
  formatBytes,
  tidy,
  disposeAll,
  evalSync,
  zeros,
  scalar,
  randomKey,
  randomSplit,
  randomNormal,
  add,
  sub,
  mul,
  div,
  pow,
  sqrt,
  square,
  mean,
  matmul,
  quantize,
  quantizedMatmul,
  saveSafetensors,
  loadSafetensors,
  treeFlatten,
  treeMap,
  valueAndGrad,
  compile
} from '../index.js'

const IN_DIM = 512
const OUT_DIM = 512
const BATCH_SIZE = 32
const LORA_RANK = 8
const LORA_ALPHA = 16
const LORA_SCALE = LORA_ALPHA / LORA_RANK
const TRAIN_STEPS = 120
const BENCH_STEPS = 40

function disposeStateTree (state) {
  if (!state) return
  disposeAll(treeFlatten(state).leaves)
}

async function runAutogradLoraExample () {
  if (!isMetalAvailable()) {
    console.log('Skipping example: no Apple Silicon Metal GPU device accessible.')
    return
  }

  const info = deviceInfo()
  console.log('mlx-array Example 06: Pure-JS 4-Bit LoRA Fine-Tuning (valueAndGrad + compile + AdamW)')
  console.log(`Device: ${info.deviceName} (${info.architecture}), Unified RAM: ${formatBytes(info.memorySize)}`)

  const workDir = await mkdtemp(join(tmpdir(), 'mlx-lora-train-'))
  const adapterPath = join(workDir, 'lora_adapter.safetensors')

  try {
    clearCache()
    const baselineActive = memorySnapshot().active

    {
      using rootKey = randomKey(202604)
      const keys = randomSplit(rootKey, 6)

      let frozenBase = null
      let trainX = null
      let targetY = null
      let state = null
      let benchEagerState = null
      let benchCompiledState = null

      try {
        // 1. Frozen 4-bit quantized base projection [OUT_DIM, IN_DIM] + ground-truth domain shift delta
        {
          using baseWeightF16 = randomNormal([OUT_DIM, IN_DIM], { scale: 0.05, dtype: 'float16', key: keys[0] })
          frozenBase = quantize(baseWeightF16, { groupSize: 64, bits: 4, mode: 'affine' })
        }

        trainX = randomNormal([BATCH_SIZE, IN_DIM], { scale: 0.5, dtype: 'float32', key: keys[1] })
        {
          using teacherA = randomNormal([IN_DIM, LORA_RANK], { scale: 0.2, dtype: 'float32', key: keys[2] })
          using teacherB = randomNormal([LORA_RANK, OUT_DIM], { scale: 0.2, dtype: 'float32', key: keys[3] })
          targetY = tidy(() => {
            const baseOut = quantizedMatmul(trainX, frozenBase.weights, frozenBase.scales, frozenBase.biases)
            const delta = mul(LORA_SCALE, matmul(matmul(trainX, teacherA), teacherB))
            return add(baseOut, delta)
          })
        }
        evalSync(frozenBase.weights, frozenBase.scales, frozenBase.biases, trainX, targetY)

        const baseBytes = frozenBase.weights.nbytes + frozenBase.scales.nbytes + frozenBase.biases.nbytes
        const loraParamCount = IN_DIM * LORA_RANK + LORA_RANK * OUT_DIM
        console.log(
          `\nModel: frozen Q4_64 base [${OUT_DIM}, ${IN_DIM}] (${formatBytes(baseBytes)}) + ` +
          `trainable float32 LoRA rank=${LORA_RANK} (${loraParamCount.toLocaleString()} params)`
        )

        const forwardLora = (params, xBatch) => {
          const baseOut = quantizedMatmul(xBatch, frozenBase.weights, frozenBase.scales, frozenBase.biases)
          const loraOut = mul(LORA_SCALE, matmul(matmul(xBatch, params.loraA), params.loraB))
          return add(baseOut, loraOut)
        }

        // 2. Reverse-mode autograd over { loraA, loraB } parameter tree while frozen Q4 weights stay untouched
        using lossAndGrad = valueAndGrad((params, xBatch, yBatch) => {
          const pred = forwardLora(params, xBatch)
          return mean(square(sub(pred, yBatch)))
        })

        // 3. Pure functional AdamW step operating over nested { params, m, v, step } tensor tree
        const lr = 0.025
        const beta1 = 0.9
        const beta2 = 0.999
        const eps = 1e-8
        const weightDecay = 0.01

        const adamwStep = (st, xBatch, yBatch) => {
          const [loss, grads] = lossAndGrad(st.params, xBatch, yBatch)
          const nextStep = add(st.step, 1.0)
          const nextM = treeMap((m, g) => add(mul(beta1, m), mul(1.0 - beta1, g)), st.m, grads)
          const nextV = treeMap((v, g) => add(mul(beta2, v), mul(1.0 - beta2, square(g))), st.v, grads)
          const bc1 = sub(1.0, pow(beta1, nextStep))
          const bc2 = sub(1.0, pow(beta2, nextStep))
          const nextParams = treeMap((p, m, v) => {
            const mHat = div(m, bc1)
            const vHat = div(v, bc2)
            const decayed = mul(1.0 - lr * weightDecay, p)
            return sub(decayed, mul(lr, div(mHat, add(sqrt(vHat), eps))))
          }, st.params, nextM, nextV)
          return [loss, { params: nextParams, m: nextM, v: nextV, step: nextStep }]
        }

        let compileTraces = 0
        using compiledAdamwStep = compile((st, xBatch, yBatch) => {
          compileTraces++
          return adamwStep(st, xBatch, yBatch)
        })

        const makeInitialState = () => {
          // Standard LoRA init: Kaiming/normal on A, zeros on B so initial delta === 0
          const st = {
            params: {
              loraA: randomNormal([IN_DIM, LORA_RANK], { scale: 1 / Math.sqrt(IN_DIM), key: keys[4] }),
              loraB: zeros([LORA_RANK, OUT_DIM])
            },
            m: {
              loraA: zeros([IN_DIM, LORA_RANK]),
              loraB: zeros([LORA_RANK, OUT_DIM])
            },
            v: {
              loraA: zeros([IN_DIM, LORA_RANK]),
              loraB: zeros([LORA_RANK, OUT_DIM])
            },
            step: scalar(0.0)
          }
          evalSync(...treeFlatten(st).leaves)
          return st
        }

        const advanceState = (runner, currentSt) => {
          let lossVal = 0
          const nextSt = tidy(() => {
            const [loss, updated] = runner(currentSt, trainX, targetY)
            evalSync(loss, ...treeFlatten(updated).leaves)
            lossVal = loss.item()
            return updated
          })
          disposeStateTree(currentSt)
          return { state: nextSt, loss: lossVal }
        }

        // 4. Benchmark Eager vs. compile() step throughput
        benchEagerState = makeInitialState()
        benchCompiledState = makeInitialState()
        // Warmup (triggers single JS graph trace for compiledAdamwStep)
        benchEagerState = advanceState(adamwStep, benchEagerState).state
        benchCompiledState = advanceState(compiledAdamwStep, benchCompiledState).state

        const tEager0 = performance.now()
        for (let i = 0; i < BENCH_STEPS; i++) {
          benchEagerState = advanceState(adamwStep, benchEagerState).state
        }
        const eagerMsPerStep = (performance.now() - tEager0) / BENCH_STEPS

        const tComp0 = performance.now()
        for (let i = 0; i < BENCH_STEPS; i++) {
          benchCompiledState = advanceState(compiledAdamwStep, benchCompiledState).state
        }
        const compiledMsPerStep = (performance.now() - tComp0) / BENCH_STEPS
        disposeStateTree(benchEagerState)
        benchEagerState = null
        disposeStateTree(benchCompiledState)
        benchCompiledState = null

        const eagerStepsPerSec = 1000 / eagerMsPerStep
        const compiledStepsPerSec = 1000 / compiledMsPerStep
        const speedup = eagerMsPerStep / compiledMsPerStep

        console.log(
          `Throughput (${BENCH_STEPS} steps): ` +
          `eager = ${eagerMsPerStep.toFixed(2)} ms/step (${eagerStepsPerSec.toFixed(0)} steps/s) | ` +
          `compile() = ${compiledMsPerStep.toFixed(2)} ms/step (${compiledStepsPerSec.toFixed(0)} steps/s, ${speedup.toFixed(2)}x, JS traces=${compileTraces})`
        )
        assert.equal(compileTraces, 1, 'Expected compile() to trace JS graph exactly once')

        // 5. Full compiled training run
        state = makeInitialState()
        let initialLoss = 0
        let finalLoss = 0

        console.log(`\nTraining for ${TRAIN_STEPS} compiled AdamW steps:`)
        for (let step = 1; step <= TRAIN_STEPS; step++) {
          const res = advanceState(compiledAdamwStep, state)
          state = res.state
          if (step === 1) initialLoss = res.loss
          if (step === TRAIN_STEPS) finalLoss = res.loss
          if (step === 1 || step % 30 === 0 || step === TRAIN_STEPS) {
            console.log(`  step ${String(step).padStart(3, ' ')}/${TRAIN_STEPS} | MSE loss = ${res.loss.toExponential(4)}`)
          }
        }

        const reductionPct = (1 - finalLoss / initialLoss) * 100
        console.log(`Loss reduction: ${initialLoss.toExponential(4)} -> ${finalLoss.toExponential(4)} (-${reductionPct.toFixed(2)}%)`)
        assert.ok(finalLoss < initialLoss * 0.01, `Expected >99% MSE reduction, got ${initialLoss} -> ${finalLoss}`)

        // 6. Save & reload trained LoRA adapter via .safetensors and verify bit-exact inference parity
        await saveSafetensors(
          adapterPath,
          {
            'lora_a.weight': state.params.loraA,
            'lora_b.weight': state.params.loraB
          },
          {
            format: 'mlx-lora',
            lora_rank: String(LORA_RANK),
            lora_alpha: String(LORA_ALPHA),
            base_quant: 'affine_q4_g64'
          }
        )

        {
          using bundle = await loadSafetensors(adapterPath)
          assert.equal(bundle.metadata.format, 'mlx-lora')
          assert.equal(bundle.metadata.lora_rank, String(LORA_RANK))

          using livePred = tidy(() => forwardLora(state.params, trainX))
          using diskPred = tidy(() => forwardLora({
            loraA: bundle.tensors['lora_a.weight'],
            loraB: bundle.tensors['lora_b.weight']
          }, trainX))

          const aVals = livePred.toTypedArray()
          const bVals = diskPred.toTypedArray()
          let maxDiff = 0
          for (let i = 0; i < aVals.length; i++) {
            const d = Math.abs(aVals[i] - bVals[i])
            if (d > maxDiff) maxDiff = d
          }
          console.log(`Safetensors round-trip parity (lora_a + lora_b): max |live - reloaded| = ${maxDiff.toExponential(2)}`)
          assert.equal(maxDiff, 0)
        }
      } finally {
        for (const k of keys) k.dispose()
        if (frozenBase) disposeAll([frozenBase.weights, frozenBase.scales, frozenBase.biases])
        if (trainX) trainX.dispose()
        if (targetY) targetY.dispose()
        disposeStateTree(state)
        disposeStateTree(benchEagerState)
        disposeStateTree(benchCompiledState)
      }
    }

    clearCache()
    const leakedBytes = memorySnapshot().active - baselineActive
    console.log(`Active Unified Memory delta after disposal: ${leakedBytes} B`)
    assert.equal(leakedBytes, 0, `Expected 0 B leaked Unified Memory, got ${leakedBytes} B`)
  } finally {
    await rm(workDir, { recursive: true, force: true })
  }
}

await runAutogradLoraExample()
