import {
  tidy,
  disposeAll,
  ones,
  evalSync,
  add,
  mul,
  reshape,
  transpose,
  matmul,
  silu,
  fastRmsNorm,
  fastRope,
  fastScaledDotProductAttention,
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
  id: '03-llm-decoder-prefill',
  tags: ['03', 'llm', 'decoder', 'prefill', 'gqa', 'transformer'],
  title: '03. GQA Transformer Decoder Layer (Decode 1-tok & Prefill 256-tok)'
}

export async function run () {
  const rows = []
  const dim = 4096
  const nHeads = 32
  const nKvHeads = 8
  const headDim = 128
  const kvDim = nKvHeads * headDim
  const ffnDim = 14336
  const groupSize = 64
  const kvCacheLen = 512
  const prefillLen = 256
  const modelLayers = 32

  printSectionHeader(
    meta.title,
    `dim=${dim}, GQA ${nHeads}Q/${nKvHeads}KVx${headDim}, FFN=${ffnDim}, ctx=${kvCacheLen}, prefill=${prefillLen}`
  )

  const modes = [
    { label: 'Q4_64', quantized: true, bits: 4, actDtype: 'float16' },
    { label: 'Q6_64', quantized: true, bits: 6, actDtype: 'float16' },
    { label: 'Q8_64', quantized: true, bits: 8, actDtype: 'float16' },
    { label: 'bfloat16', quantized: false, bits: 16, actDtype: 'bfloat16' }
  ]

  const { leakedBytes } = await withZeroLeakScope(meta.id, async () => {
    using rootKey = randomKey(20260803)
    const keys = randomSplit(rootKey, 10)

    try {
      for (const mode of modes) {
        const { label, quantized, bits, actDtype } = mode
        const allocated = []
        const track = t => {
          allocated.push(t)
          return t
        }

        const makeLinear = (outF, inF, key) => {
          if (quantized) {
            const q = tidy(() => {
              const w = randomNormal([outF, inF], { scale: 0.02, dtype: 'float16', key })
              const res = quantize(w, { groupSize, bits, mode: 'affine' })
              evalSync(res.weights, res.scales, res.biases)
              return res
            })
            allocated.push(q.weights, q.scales, q.biases)
            const qOpts = { transpose: true, groupSize, bits, mode: 'affine' }
            return {
              bytes: q.weights.nbytes + q.scales.nbytes + q.biases.nbytes,
              apply: x => quantizedMatmul(x, q.weights, q.scales, q.biases, qOpts)
            }
          }
          // Pre-transposed [inF, outF] bfloat16 projection for contiguous matmul
          const wT = track(
            tidy(() => {
              const w = randomNormal([inF, outF], { scale: 0.02, dtype: actDtype, key })
              evalSync(w)
              return w
            })
          )
          return {
            bytes: wT.nbytes,
            apply: x => matmul(x, wT)
          }
        }

        try {
          const wq = makeLinear(dim, dim, keys[0])
          const wk = makeLinear(kvDim, dim, keys[1])
          const wv = makeLinear(kvDim, dim, keys[2])
          const wo = makeLinear(dim, dim, keys[3])
          const wGate = makeLinear(ffnDim, dim, keys[4])
          const wUp = makeLinear(ffnDim, dim, keys[5])
          const wDown = makeLinear(dim, ffnDim, keys[6])

          const attnNormW = track(ones([dim], { dtype: actDtype }))
          const ffnNormW = track(ones([dim], { dtype: actDtype }))
          const kCache = track(randomNormal([1, nKvHeads, kvCacheLen, headDim], { scale: 0.05, dtype: actDtype, key: keys[7] }))
          const vCache = track(randomNormal([1, nKvHeads, kvCacheLen, headDim], { scale: 0.05, dtype: actDtype, key: keys[8] }))
          const xDecode = track(randomNormal([1, 1, dim], { scale: 0.1, dtype: actDtype, key: keys[9] }))
          const xPrefill = track(randomNormal([1, prefillLen, dim], { scale: 0.1, dtype: actDtype, key: keys[9] }))
          evalSync(attnNormW, ffnNormW, kCache, vCache, xDecode, xPrefill)

          const weightBytes =
            wq.bytes + wk.bytes + wv.bytes + wo.bytes + wGate.bytes + wUp.bytes + wDown.bytes +
            attnNormW.nbytes + ffnNormW.nbytes
          const decodeTouchedBytes = weightBytes + kCache.nbytes + vCache.nbytes + xDecode.nbytes * 2

          const forwardDecodeLayer = xIn => {
            const norm1 = fastRmsNorm(xIn, attnNormW, 1e-5)
            const q = fastRope(reshape(wq.apply(norm1), [1, nHeads, 1, headDim]), headDim, { offset: kvCacheLen - 1 })
            const kStep = fastRope(reshape(wk.apply(norm1), [1, nKvHeads, 1, headDim]), headDim, { offset: kvCacheLen - 1 })
            const vStep = reshape(wv.apply(norm1), [1, nKvHeads, 1, headDim])
            const attn = add(
              fastScaledDotProductAttention(q, kCache, vCache),
              mul(0, fastScaledDotProductAttention(q, kStep, vStep))
            )
            const h = add(xIn, wo.apply(reshape(attn, [1, 1, dim])))
            const norm2 = fastRmsNorm(h, ffnNormW, 1e-5)
            const ffn = wDown.apply(mul(silu(wGate.apply(norm2)), wUp.apply(norm2)))
            return add(h, ffn)
          }

          const pipelineLayers = 4
          const decodeStats = measureSync({
            warmups: 3,
            runs: 12,
            scale: pipelineLayers,
            fn () {
              tidy(() => {
                let h = xDecode
                for (let l = 0; l < pipelineLayers; l++) {
                  h = forwardDecodeLayer(h)
                }
                evalSync(h)
              })
            }
          })
          const decodeGbs = (decodeTouchedBytes / 1e9) / (decodeStats.p50Ms / 1000)
          const decode32LTokSec = (1000 / decodeStats.p50Ms) / modelLayers
          rows.push(
            printRow({
              caseName: `Decode 1-tok (${label}, 8B layer)`,
              p50Ms: decodeStats.p50Ms,
              p95Ms: decodeStats.p95Ms,
              metric: `${decode32LTokSec.toFixed(1)} tok/s | ${decodeGbs.toFixed(0)} GB/s`,
              peakBytes: decodeStats.peakBytes,
              warmups: decodeStats.warmups,
              runs: decodeStats.runs
            })
          )

          const prefillStats = measureSync({
            warmups: 3,
            runs: 10,
            fn () {
              tidy(() => {
                const norm1 = fastRmsNorm(xPrefill, attnNormW, 1e-5)
                const q = fastRope(
                  transpose(reshape(wq.apply(norm1), [1, prefillLen, nHeads, headDim]), [0, 2, 1, 3]),
                  headDim,
                  { offset: 0 }
                )
                const k = fastRope(
                  transpose(reshape(wk.apply(norm1), [1, prefillLen, nKvHeads, headDim]), [0, 2, 1, 3]),
                  headDim,
                  { offset: 0 }
                )
                const v = transpose(reshape(wv.apply(norm1), [1, prefillLen, nKvHeads, headDim]), [0, 2, 1, 3])
                const attn = fastScaledDotProductAttention(q, k, v, { maskMode: 'causal' })
                const attnOut = wo.apply(reshape(transpose(attn, [0, 2, 1, 3]), [1, prefillLen, dim]))
                const h = add(xPrefill, attnOut)
                const norm2 = fastRmsNorm(h, ffnNormW, 1e-5)
                const out = add(h, wDown.apply(mul(silu(wGate.apply(norm2)), wUp.apply(norm2))))
                evalSync(out)
              })
            }
          })
          const prefill32LTokSec = ((prefillLen * 1000) / prefillStats.p50Ms) / modelLayers
          rows.push(
            printRow({
              caseName: `Prefill ${prefillLen}-tok (${label}, 8B layer)`,
              p50Ms: prefillStats.p50Ms,
              p95Ms: prefillStats.p95Ms,
              metric: `${prefill32LTokSec.toFixed(0)} tok/s @ 32L`,
              peakBytes: prefillStats.peakBytes,
              warmups: prefillStats.warmups,
              runs: prefillStats.runs
            })
          )
        } finally {
          disposeAll(allocated)
        }
      }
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
