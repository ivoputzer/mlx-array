import {
  tidy,
  disposeAll,
  evalSync,
  matmul,
  quantize,
  quantizedMatmul,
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
  id: '01-matmul-tflops',
  tags: ['01', 'matmul', 'gemm', 'tflops', 'qmm'],
  title: '01. GEMM & Quantized Matmul TFLOPS / Bandwidth Scaling'
}

export async function run () {
  const rows = []
  printSectionHeader(meta.title, 'warmups=4, runs=12, square GEMM 512->4096 + Q4/Q8 GEMM & GEMV')

  const sizes = [512, 1024, 2048, 4096]
  const dtypes = ['float32', 'float16', 'bfloat16']

  const { leakedBytes } = await withZeroLeakScope(meta.id, async () => {
    using rootKey = randomKey(20260801)
    const [kA, kB, kVec] = randomSplit(rootKey, 3)

    try {
      for (const n of sizes) {
        const flops = 2 * (n ** 3)
        const runs = n >= 4096 ? 10 : 14

        for (const dtype of dtypes) {
          using a = randomNormal([n, n], { scale: 0.05, dtype, key: kA })
          using b = randomNormal([n, n], { scale: 0.05, dtype, key: kB })
          evalSync(a, b)

          const stats = measureSync({
            warmups: 4,
            runs,
            fn () {
              tidy(() => {
                const out = matmul(a, b)
                evalSync(out)
              })
            }
          })
          const tflops = (flops / (stats.p50Ms / 1000)) / 1e12
          rows.push(
            printRow({
              caseName: `GEMM [${n}x${n}] ${dtype}`,
              p50Ms: stats.p50Ms,
              p95Ms: stats.p95Ms,
              metric: `${tflops.toFixed(2)} TFLOPS`,
              peakBytes: stats.peakBytes,
              warmups: stats.warmups,
              runs: stats.runs
            })
          )
        }
      }

      // Quantized Matmul (Q4_64 & Q8_64): both dense batch [2048, 4096] @ W_q^T (TFLOPS)
      // and single-token [1, 4096] @ W_q^T memory-bandwidth-bound GEMV (GB/s)
      const qDim = 4096
      const qBatch = 2048
      const groupSize = 64
      using wFp16 = randomNormal([qDim, qDim], { scale: 0.02, dtype: 'float16', key: kB })
      using xBatch = randomNormal([qBatch, qDim], { scale: 0.1, dtype: 'float16', key: kA })
      using xVec = randomNormal([1, qDim], { scale: 0.1, dtype: 'float16', key: kVec })
      evalSync(wFp16, xBatch, xVec)

      for (const bits of [4, 8]) {
        const q = tidy(() => {
          const res = quantize(wFp16, { groupSize, bits, mode: 'affine' })
          evalSync(res.weights, res.scales, res.biases)
          return res
        })

        try {
          const qOpts = { transpose: true, groupSize, bits, mode: 'affine' }
          const qBytes = q.weights.nbytes + q.scales.nbytes + q.biases.nbytes

          const gemmFlops = 2 * qBatch * qDim * qDim
          const gemmStats = measureSync({
            warmups: 4,
            runs: 12,
            fn () {
              tidy(() => {
                const out = quantizedMatmul(xBatch, q.weights, q.scales, q.biases, qOpts)
                evalSync(out)
              })
            }
          })
          const qTflops = (gemmFlops / (gemmStats.p50Ms / 1000)) / 1e12
          rows.push(
            printRow({
              caseName: `QMM [${qBatch}x${qDim}]x[${qDim}x${qDim}] Q${bits}_64`,
              p50Ms: gemmStats.p50Ms,
              p95Ms: gemmStats.p95Ms,
              metric: `${qTflops.toFixed(2)} TFLOPS`,
              peakBytes: gemmStats.peakBytes,
              warmups: gemmStats.warmups,
              runs: gemmStats.runs
            })
          )

          // Amortize 8 back-to-back GEMV dispatches inside one tidy() evalSync to measure steady-state DRAM BW
          const innerDispatches = 8
          const gemvTouched = qBytes + xVec.nbytes + qDim * 2
          const gemvStats = measureSync({
            warmups: 4,
            runs: 15,
            scale: innerDispatches,
            fn () {
              tidy(() => {
                let v = xVec
                for (let i = 0; i < innerDispatches; i++) {
                  v = quantizedMatmul(v, q.weights, q.scales, q.biases, qOpts)
                }
                evalSync(v)
              })
            }
          })
          const gbs = (gemvTouched / 1e9) / (gemvStats.p50Ms / 1000)
          rows.push(
            printRow({
              caseName: `QMV [1x${qDim}]x[${qDim}x${qDim}] Q${bits}_64`,
              p50Ms: gemvStats.p50Ms,
              p95Ms: gemvStats.p95Ms,
              metric: `${gbs.toFixed(1)} GB/s`,
              peakBytes: gemvStats.peakBytes,
              warmups: gemvStats.warmups,
              runs: gemvStats.runs
            })
          )
        } finally {
          disposeAll([q.weights, q.scales, q.biases])
        }
      }
    } finally {
      disposeAll([kA, kB, kVec])
    }
  })

  console.log(`  Verified active Unified Memory delta: ${leakedBytes} B\n`)
  return rows
}

if (isMainModule(import.meta.url)) {
  await runStandalone(meta.id, run)
}
