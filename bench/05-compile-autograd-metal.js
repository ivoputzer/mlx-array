import assert from 'node:assert/strict'
import {
  tidy,
  disposeAll,
  zeros,
  scalar,
  evalSync,
  add,
  sub,
  mul,
  div,
  pow,
  sqrt,
  square,
  mean,
  matmul,
  silu,
  quantize,
  quantizedMatmul,
  fastMetalKernel,
  treeFlatten,
  treeMap,
  valueAndGrad,
  compile,
  randomKey,
  randomSplit,
  randomNormal
} from '../index.js'
import {
  isMainModule,
  measureSync,
  withZeroLeakScope,
  printSectionHeader,
  printRow,
  runStandalone
} from './_harness.js'

export const meta = {
  id: '05-compile-autograd-metal',
  tags: ['05', 'compile', 'autograd', 'lora', 'metal', 'kernel'],
  title: '05. Graph Fusion compile() Autograd & Custom MSL fastMetalKernel'
}

export async function run () {
  const rows = []
  printSectionHeader(meta.title, 'Eager vs compile() LoRA AdamW + Composed vs Custom MSL SwiGLU')

  const { leakedBytes } = await withZeroLeakScope(meta.id, async () => {
    using rootKey = randomKey(20260805)
    const keys = randomSplit(rootKey, 8)

    try {
      // 1. Eager vs compile() LoRA valueAndGrad + functional AdamW step
      const dim = 1024
      const batch = 64
      const rank = 16
      const scale = 2.0

      const frozenBase = tidy(() => {
        const w = randomNormal([dim, dim], { scale: 0.04, dtype: 'float16', key: keys[0] })
        const q = quantize(w, { groupSize: 64, bits: 4, mode: 'affine' })
        evalSync(q.weights, q.scales, q.biases)
        return q
      })

      try {
        using trainX = randomNormal([batch, dim], { scale: 0.5, dtype: 'float32', key: keys[1] })
        using targetY = randomNormal([batch, dim], { scale: 0.5, dtype: 'float32', key: keys[2] })
        evalSync(trainX, targetY)

        using lossAndGrad = valueAndGrad((params, xB, yB) => {
          const baseOut = quantizedMatmul(xB, frozenBase.weights, frozenBase.scales, frozenBase.biases)
          const pred = add(baseOut, mul(scale, matmul(matmul(xB, params.loraA), params.loraB)))
          return mean(square(sub(pred, yB)))
        })

        const lr = 0.01
        const beta1 = 0.9
        const beta2 = 0.999
        const eps = 1e-8
        const wd = 0.01

        const adamwStep = (st, xB, yB) => {
          const [loss, grads] = lossAndGrad(st.params, xB, yB)
          const nextStep = add(st.step, 1.0)
          const nextM = treeMap((m, g) => add(mul(beta1, m), mul(1.0 - beta1, g)), st.m, grads)
          const nextV = treeMap((v, g) => add(mul(beta2, v), mul(1.0 - beta2, square(g))), st.v, grads)
          const bc1 = sub(1.0, pow(beta1, nextStep))
          const bc2 = sub(1.0, pow(beta2, nextStep))
          const nextParams = treeMap((p, m, v) => {
            const mHat = div(m, bc1)
            const vHat = div(v, bc2)
            return sub(mul(1.0 - lr * wd, p), mul(lr, div(mHat, add(sqrt(vHat), eps))))
          }, st.params, nextM, nextV)
          return [loss, { params: nextParams, m: nextM, v: nextV, step: nextStep }]
        }

        let traceCount = 0
        using compiledStep = compile((st, xB, yB) => {
          traceCount++
          return adamwStep(st, xB, yB)
        })

        const makeState = () => {
          const st = {
            params: {
              loraA: randomNormal([dim, rank], { scale: 1 / Math.sqrt(dim), key: keys[3] }),
              loraB: zeros([rank, dim])
            },
            m: { loraA: zeros([dim, rank]), loraB: zeros([rank, dim]) },
            v: { loraA: zeros([dim, rank]), loraB: zeros([rank, dim]) },
            step: scalar(0.0)
          }
          evalSync(...treeFlatten(st).leaves)
          return st
        }

        let eagerState = makeState()
        let compState = makeState()
        try {
          const eagerStats = measureSync({
            warmups: 4,
            runs: 25,
            fn () {
              const next = tidy(() => {
                const [loss, updated] = adamwStep(eagerState, trainX, targetY)
                evalSync(loss, ...treeFlatten(updated).leaves)
                return updated
              })
              disposeAll(treeFlatten(eagerState).leaves)
              eagerState = next
            }
          })
          const eagerStepsSec = 1000 / eagerStats.p50Ms
          rows.push(
            printRow({
              caseName: 'Eager Q4 LoRA valueAndGrad + AdamW',
              p50Ms: eagerStats.p50Ms,
              p95Ms: eagerStats.p95Ms,
              metric: `${eagerStepsSec.toFixed(0)} steps/s (1.00x)`,
              peakBytes: eagerStats.peakBytes,
              warmups: eagerStats.warmups,
              runs: eagerStats.runs
            })
          )

          const compStats = measureSync({
            warmups: 4,
            runs: 25,
            fn () {
              const next = tidy(() => {
                const [loss, updated] = compiledStep(compState, trainX, targetY)
                evalSync(loss, ...treeFlatten(updated).leaves)
                return updated
              })
              disposeAll(treeFlatten(compState).leaves)
              compState = next
            }
          })
          assert.equal(traceCount, 1, 'Expected compile() to trace LoRA AdamW step exactly once')
          const compStepsSec = 1000 / compStats.p50Ms
          const compSpeedup = eagerStats.p50Ms / compStats.p50Ms
          rows.push(
            printRow({
              caseName: 'compile() Q4 LoRA valueAndGrad + AdamW',
              p50Ms: compStats.p50Ms,
              p95Ms: compStats.p95Ms,
              metric: `${compStepsSec.toFixed(0)} steps/s (${compSpeedup.toFixed(2)}x)`,
              peakBytes: compStats.peakBytes,
              warmups: compStats.warmups,
              runs: compStats.runs
            })
          )
        } finally {
          disposeAll(treeFlatten(eagerState).leaves)
          disposeAll(treeFlatten(compState).leaves)
        }
      } finally {
        disposeAll([frozenBase.weights, frozenBase.scales, frozenBase.biases])
      }

      // 2. Composed MLX ops vs inline custom MSL fastMetalKernel ([512, 14336] float16 SwiGLU residual)
      const tokens = 512
      const ffnDim = 14336
      const totalElems = tokens * ffnDim
      const minTrafficBytes = 4 * totalElems * 2

      using gateT = randomNormal([tokens, ffnDim], { scale: 0.8, dtype: 'float16', key: keys[4] })
      using upT = randomNormal([tokens, ffnDim], { scale: 0.8, dtype: 'float16', key: keys[5] })
      using resT = randomNormal([tokens, ffnDim], { scale: 0.5, dtype: 'float16', key: keys[6] })
      evalSync(gateT, upT, resT)

      using fusedKernel = fastMetalKernel({
        name: 'bench_fused_swiglu_res_v08',
        inputNames: ['gate', 'up', 'residual'],
        outputNames: ['out'],
        header: `
          inline float fast_silu_f32(float x) {
            return x / (1.0f + metal::exp(-x));
          }
        `,
        source: `
          uint base = thread_position_in_grid.x * VEC;
          #pragma clang loop unroll(full)
          for (int k = 0; k < VEC; k++) {
            uint idx = base + k;
            if (idx < TOTAL) {
              float g = static_cast<float>(gate[idx]);
              float u = static_cast<float>(up[idx]);
              float r = static_cast<float>(residual[idx]);
              out[idx] = static_cast<T>(fast_silu_f32(g) * u + r);
            }
          }
        `
      })

      const vecWidth = 4
      const launchCfg = {
        outputShapes: [[tokens, ffnDim]],
        outputDtypes: ['float16'],
        grid: [Math.ceil(totalElems / vecWidth), 1, 1],
        threadgroup: [256, 1, 1],
        templateArgs: { T: 'float16', TOTAL: totalElems, VEC: vecWidth }
      }

      const composedStats = measureSync({
        warmups: 5,
        runs: 25,
        fn () {
          tidy(() => {
            const out = add(mul(silu(gateT), upT), resT)
            evalSync(out)
          })
        }
      })
      const composedGbs = (minTrafficBytes / 1e9) / (composedStats.p50Ms / 1000)
      rows.push(
        printRow({
          caseName: 'Composed SwiGLU+Res [512x14336] f16',
          p50Ms: composedStats.p50Ms,
          p95Ms: composedStats.p95Ms,
          metric: `${composedGbs.toFixed(1)} GB/s (1.00x)`,
          peakBytes: composedStats.peakBytes,
          warmups: composedStats.warmups,
          runs: composedStats.runs
        })
      )

      const customStats = measureSync({
        warmups: 5,
        runs: 25,
        fn () {
          tidy(() => {
            const [out] = fusedKernel.execute([gateT, upT, resT], launchCfg)
            evalSync(out)
          })
        }
      })
      const customGbs = (minTrafficBytes / 1e9) / (customStats.p50Ms / 1000)
      const customSpeedup = composedStats.p50Ms / customStats.p50Ms
      rows.push(
        printRow({
          caseName: 'Custom MSL fastMetalKernel [512x14336]',
          p50Ms: customStats.p50Ms,
          p95Ms: customStats.p95Ms,
          metric: `${customGbs.toFixed(1)} GB/s (${customSpeedup.toFixed(2)}x)`,
          peakBytes: customStats.peakBytes,
          warmups: customStats.warmups,
          runs: customStats.runs
        })
      )
    } finally {
      disposeAll(keys)
    }
  })

  console.log(`  Verified active Unified Memory delta: ${leakedBytes} B\n`)
  return rows
}

if (isMainModule(import.meta.url)) {
  await runStandalone(meta.id, run)
}
