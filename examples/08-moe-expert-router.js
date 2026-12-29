import assert from 'node:assert/strict'
import { performance } from 'node:perf_hooks'
import {
  isMetalAvailable,
  deviceInfo,
  memorySnapshot,
  clearCache,
  formatBytes,
  tidy,
  disposeAll,
  array,
  arange,
  evalSync,
  add,
  sub,
  mul,
  div,
  equal,
  sum,
  mean,
  argmax,
  reshape,
  squeeze,
  expandDims,
  take,
  stack,
  matmul,
  softmax,
  topK,
  silu,
  argsort,
  quantize,
  quantizedMatmul,
  gatherQmm,
  stopGradient,
  valueAndGrad,
  randomKey,
  randomSplit,
  randomNormal
} from '../index.js'

const NUM_TOKENS = 64
const HIDDEN_DIM = 256
const FFN_DIM = 512
const NUM_EXPERTS = 8
const TOP_K = 2
const GROUP_SIZE = 64
const BITS = 4

function buildQuantizedExpertBank (outDim, inDim, keys) {
  const perExpert = []
  try {
    for (let e = 0; e < NUM_EXPERTS; e++) {
      const q = tidy(() => {
        const w = randomNormal([outDim, inDim], { scale: 0.06, dtype: 'float32', key: keys[e] })
        return quantize(w, { groupSize: GROUP_SIZE, bits: BITS, mode: 'affine' })
      })
      perExpert.push(q)
    }
    const weights = stack(perExpert.map(q => q.weights), 0)
    const scales = stack(perExpert.map(q => q.scales), 0)
    const biases = stack(perExpert.map(q => q.biases), 0)
    evalSync(weights, scales, biases)
    return { weights, scales, biases, perExpert }
  } catch (err) {
    for (const q of perExpert) disposeAll([q.weights, q.scales, q.biases])
    throw err
  }
}

function disposeExpertBank (bank) {
  if (!bank) return
  disposeAll([bank.weights, bank.scales, bank.biases])
  for (const q of bank.perExpert) {
    disposeAll([q.weights, q.scales, q.biases])
  }
}

function runMoeExpertRouterExample () {
  if (!isMetalAvailable()) {
    console.log('Skipping example: no Apple Silicon Metal GPU device accessible.')
    return
  }

  const info = deviceInfo()
  console.log('mlx-array Example 08: Sparse Mixture-of-Experts Top-2 Router (gatherQmm + Aux Load-Balance Loss)')
  console.log(`Device: ${info.deviceName} (${info.architecture}), Unified RAM: ${formatBytes(info.memorySize)}`)

  clearCache()
  const baselineActive = memorySnapshot().active

  {
    using rootKey = randomKey(202608)
    const keys = randomSplit(rootKey, 3 + NUM_EXPERTS * 3)
    let gateBank = null
    let upBank = null
    let downBank = null

    try {
      using tokensX = randomNormal([NUM_TOKENS, HIDDEN_DIM], { scale: 0.4, dtype: 'float32', key: keys[0] })
      using routerW = randomNormal([HIDDEN_DIM, NUM_EXPERTS], { scale: 0.15, dtype: 'float32', key: keys[1] })
      evalSync(tokensX, routerW)

      gateBank = buildQuantizedExpertBank(FFN_DIM, HIDDEN_DIM, keys.slice(3, 3 + NUM_EXPERTS))
      upBank = buildQuantizedExpertBank(FFN_DIM, HIDDEN_DIM, keys.slice(3 + NUM_EXPERTS, 3 + NUM_EXPERTS * 2))
      downBank = buildQuantizedExpertBank(HIDDEN_DIM, FFN_DIM, keys.slice(3 + NUM_EXPERTS * 2, 3 + NUM_EXPERTS * 3))

      const numSlots = NUM_TOKENS * TOP_K
      const slotTokenIdsRaw = new Int32Array(numSlots)
      for (let t = 0; t < NUM_TOKENS; t++) {
        for (let k = 0; k < TOP_K; k++) {
          slotTokenIdsRaw[t * TOP_K + k] = t
        }
      }
      using baseSlotTokenIds = array(slotTokenIdsRaw, [numSlots], { dtype: 'int32' })
      evalSync(baseSlotTokenIds)

      const qOptsSorted = { groupSize: GROUP_SIZE, bits: BITS, mode: 'affine', sortedIndices: true }

      // 1. Pure on-GPU sorted top-2 MoE SwiGLU dispatch via gatherQmm(..., { sortedIndices: true })
      const sparseMoeForward = (x, rW, rBias = null) =>
        tidy(() => {
          const logits = rBias ? add(matmul(x, rW), rBias) : matmul(x, rW)
          const probs = softmax(logits, { axis: -1 })
          const { values: rawTopWeights, indices: topExperts } = topK(probs, TOP_K)
          const normWeights = div(rawTopWeights, sum(rawTopWeights, { axis: -1, keepDims: true }))

          // Sort all (token, k) slots by expert ID so gatherQmm runs contiguous expert memory coalescing
          const flatExperts = reshape(topExperts, [numSlots])
          const order = argsort(flatExperts)
          const invOrder = argsort(order)
          const sortedExperts = take(flatExperts, order)
          const sortedTokens = take(baseSlotTokenIds, order)
          const xSorted = reshape(take(x, sortedTokens, { axis: 0 }), [numSlots, 1, HIDDEN_DIM])

          const gate = gatherQmm(xSorted, gateBank.weights, gateBank.scales, gateBank.biases, {
            ...qOptsSorted,
            rhsIndices: sortedExperts
          })
          const up = gatherQmm(xSorted, upBank.weights, upBank.scales, upBank.biases, {
            ...qOptsSorted,
            rhsIndices: sortedExperts
          })
          const hidden = mul(silu(gate), up)
          const downSorted = squeeze(
            gatherQmm(hidden, downBank.weights, downBank.scales, downBank.biases, {
              ...qOptsSorted,
              rhsIndices: sortedExperts
            }),
            1
          )

          const downUnsorted = reshape(take(downSorted, invOrder, { axis: 0 }), [NUM_TOKENS, TOP_K, HIDDEN_DIM])
          return {
            out: sum(mul(downUnsorted, expandDims(normWeights, -1)), { axis: 1 }),
            topExperts,
            normWeights
          }
        })

      // Warmup & time sparse sorted gatherQmm MoE FFN
      {
        const warm = sparseMoeForward(tokensX, routerW)
        evalSync(warm.out, warm.topExperts, warm.normWeights)
        disposeAll([warm.out, warm.topExperts, warm.normWeights])
      }
      const t0 = performance.now()
      const sparseRes = sparseMoeForward(tokensX, routerW)
      evalSync(sparseRes.out, sparseRes.topExperts, sparseRes.normWeights)
      const sparseMs = performance.now() - t0

      // 2. Verify exact numerical parity against dense per-expert quantizedMatmul reference
      let maxDiff = 0
      try {
        const sparseVals = sparseRes.out.toTypedArray()
        const routedExperts = sparseRes.topExperts.toArray()
        const routedWeights = sparseRes.normWeights.toArray()
        const refFlat = new Float32Array(NUM_TOKENS * HIDDEN_DIM)

        tidy(() => {
          for (let t = 0; t < NUM_TOKENS; t++) {
            const xTok = take(tokensX, [t], { axis: 0 })
            for (let k = 0; k < TOP_K; k++) {
              const e = routedExperts[t][k]
              const w = routedWeights[t][k]
              const gExp = gateBank.perExpert[e]
              const uExp = upBank.perExpert[e]
              const dExp = downBank.perExpert[e]
              const h = mul(
                silu(quantizedMatmul(xTok, gExp.weights, gExp.scales, gExp.biases)),
                quantizedMatmul(xTok, uExp.weights, uExp.scales, uExp.biases)
              )
              const y = quantizedMatmul(h, dExp.weights, dExp.scales, dExp.biases).toTypedArray()
              for (let d = 0; d < HIDDEN_DIM; d++) {
                refFlat[t * HIDDEN_DIM + d] += w * y[d]
              }
            }
          }
        })

        for (let i = 0; i < sparseVals.length; i++) {
          const diff = Math.abs(sparseVals[i] - refFlat[i])
          if (diff > maxDiff) maxDiff = diff
        }
      } finally {
        disposeAll([sparseRes.out, sparseRes.topExperts, sparseRes.normWeights])
      }

      console.log(
        `\nSparse top-${TOP_K}/${NUM_EXPERTS} Q4_64 SwiGLU MoE (${NUM_TOKENS} tokens x ${HIDDEN_DIM}d -> ${FFN_DIM}d): ${sparseMs.toFixed(2)} ms`
      )
      console.log(`Parity vs per-expert quantizedMatmul reference: max |sparse - ref| = ${maxDiff.toExponential(3)}`)
      assert.ok(maxDiff < 1e-3, `Expected MoE gatherQmm parity < 1e-3, got ${maxDiff}`)

      // 3. Switch-Transformer Load-Balancing Auxiliary Loss differentiated via valueAndGrad()
      // Start with a heavily skewed router bias where expert 0 hogs >60% of tokens; optimize toward uniform 1/8 load.
      let routerBias = array([2.2, 1.1, -0.5, -0.6, -0.5, -0.6, -0.5, -0.6], [NUM_EXPERTS], { dtype: 'float32' })
      evalSync(routerBias)

      try {
        const computeExpertFractions = bias =>
          tidy(() => {
            const probs = softmax(add(matmul(tokensX, routerW), bias), { axis: -1 })
            const top1 = argmax(probs, { axis: -1 })
            const ids = reshape(arange(0, NUM_EXPERTS, 1, { dtype: top1.dtype }), [1, NUM_EXPERTS])
            const oneHot = equal(expandDims(top1, -1), ids).astype('float32')
            return Array.from(mean(oneHot, { axis: 0 }).toTypedArray())
          })

        using auxLossAndGrad = valueAndGrad(bias => {
          const probs = softmax(add(matmul(tokensX, routerW), bias), { axis: -1 })
          const top1 = argmax(probs, { axis: -1 })
          const ids = reshape(arange(0, NUM_EXPERTS, 1, { dtype: top1.dtype }), [1, NUM_EXPERTS])
          const f = stopGradient(mean(equal(expandDims(top1, -1), ids).astype('float32'), { axis: 0 }))
          const pMean = mean(probs, { axis: 0 })
          return mul(NUM_EXPERTS, sum(mul(f, pMean)))
        })

        const initialFracs = computeExpertFractions(routerBias)
        const initialMaxLoad = Math.max(...initialFracs)
        let initialAuxLoss = 0
        let finalAuxLoss = 0
        const lr = 0.35
        const steps = 35

        for (let s = 0; s < steps; s++) {
          let stepLoss = 0
          const nextBias = tidy(() => {
            const [loss, gradBias] = auxLossAndGrad(routerBias)
            const updated = sub(routerBias, mul(lr, gradBias))
            evalSync(loss, updated)
            stepLoss = loss.item()
            return updated
          })
          routerBias.dispose()
          routerBias = nextBias
          if (s === 0) initialAuxLoss = stepLoss
          if (s === steps - 1) finalAuxLoss = stepLoss
        }

        const finalFracs = computeExpertFractions(routerBias)
        const finalMaxLoad = Math.max(...finalFracs)

        console.log(
          `Switch aux load-balance loss (${steps} valueAndGrad steps): ` +
          `${initialAuxLoss.toFixed(3)} -> ${finalAuxLoss.toFixed(3)} (optimal uniform = 1.000)`
        )
        console.log(
          `Max single-expert token share: ${(initialMaxLoad * 100).toFixed(1)}% -> ${(finalMaxLoad * 100).toFixed(1)}% ` +
          `(ideal 1/${NUM_EXPERTS} = ${(100 / NUM_EXPERTS).toFixed(1)}%)`
        )
        assert.ok(finalAuxLoss < initialAuxLoss, `Expected aux loss to decrease: ${initialAuxLoss} -> ${finalAuxLoss}`)
        assert.ok(finalMaxLoad < initialMaxLoad, `Expected max expert share to decrease: ${initialMaxLoad} -> ${finalMaxLoad}`)
      } finally {
        routerBias.dispose()
      }
    } finally {
      disposeExpertBank(gateBank)
      disposeExpertBank(upBank)
      disposeExpertBank(downBank)
      disposeAll(keys)
    }
  }

  clearCache()
  const leakedBytes = memorySnapshot().active - baselineActive
  console.log(`Active Unified Memory delta after disposal: ${leakedBytes} B`)
  assert.equal(leakedBytes, 0, `Expected 0 B active Unified Memory delta, got ${leakedBytes} B`)
}

runMoeExpertRouterExample()
