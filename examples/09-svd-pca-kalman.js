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
  eye,
  linspace,
  evalSync,
  add,
  sub,
  mul,
  square,
  sum,
  mean,
  slice,
  transpose,
  matmul,
  l2Normalize,
  cosineSimilarity,
  topK,
  linalgSvd,
  linalgCholesky,
  linalgSolve,
  randomKey,
  randomSplit,
  randomNormal
} from '../index.js'

const NUM_DOCS = 2000
const NUM_QUERIES = 32
const FULL_DIM = 768
const LATENT_TOPICS = 96
const PCA_DIM = 128
const RETRIEVAL_K = 5
const TARGET_OUT_DIM = 16

function runSvdPcaSolverExample () {
  if (!isMetalAvailable()) {
    console.log('Skipping example: no Apple Silicon Metal GPU device accessible.')
    return
  }

  const info = deviceInfo()
  console.log('mlx-array Example 09: SVD/PCA Embedding Compression (768 -> 128) & Cholesky Ridge Solver')
  console.log(`Device: ${info.deviceName} (${info.architecture}), Unified RAM: ${formatBytes(info.memorySize)}`)

  clearCache()
  const baselineActive = memorySnapshot().active

  {
    using rootKey = randomKey(202609)
    const keys = randomSplit(rootKey, 7)

    try {
      // 1. Synthesize a correlated [2000, 768] semantic embedding corpus + 32 queries from a 96-topic subspace
      const { corpus, queries } = tidy(() => {
        const topicSpectrum = linspace(3.0, 0.35, LATENT_TOPICS)
        const basis = randomNormal([LATENT_TOPICS, FULL_DIM], { scale: 1 / Math.sqrt(FULL_DIM), key: keys[0] })
        const docTopics = mul(randomNormal([NUM_DOCS, LATENT_TOPICS], { key: keys[1] }), topicSpectrum)
        const queryTopics = mul(randomNormal([NUM_QUERIES, LATENT_TOPICS], { key: keys[2] }), topicSpectrum)
        const docNoise = randomNormal([NUM_DOCS, FULL_DIM], { scale: 0.015, key: keys[3] })
        const queryNoise = randomNormal([NUM_QUERIES, FULL_DIM], { scale: 0.015, key: keys[4] })
        return {
          corpus: add(matmul(docTopics, basis), docNoise),
          queries: add(matmul(queryTopics, basis), queryNoise)
        }
      })
      using corpusFull = corpus
      using queriesFull = queries
      evalSync(corpusFull, queriesFull)

      // 2. SVD/PCA on mean-centered [2000, 768] corpus -> project 768D -> 128D (6x compression)
      const tSvd0 = performance.now()
      const pca = tidy(() => {
        const meanVec = mean(corpusFull, { axis: 0, keepDims: true })
        const centered = sub(corpusFull, meanVec)
        const { s, vt } = linalgSvd(centered, { computeUv: true })
        const varSpectrum = square(s)
        const totalVar = sum(varSpectrum)
        const retainedVar = sum(slice(varSpectrum, [0], [PCA_DIM]))
        const projBasis = transpose(slice(vt, [0, 0], [PCA_DIM, FULL_DIM])) // [768, 128]
        const compressedCorpus = matmul(centered, projBasis) // [2000, 128]
        const compressedQueries = matmul(sub(queriesFull, meanVec), projBasis) // [32, 128]
        return { meanVec, projBasis, compressedCorpus, compressedQueries, retainedVar, totalVar }
      })
      evalSync(pca.compressedCorpus, pca.compressedQueries, pca.retainedVar, pca.totalVar)
      const svdMs = performance.now() - tSvd0

      let varianceRatio = 0
      let recallAt5 = 0
      try {
        varianceRatio = pca.retainedVar.item() / pca.totalVar.item()

        // Compare top-5 cosine neighbors across 32 queries before vs after 6x PCA compression
        const { fullTopIds, pcaTopIds } = tidy(() => {
          const normFullCorpus = l2Normalize(corpusFull)
          const normFullQueries = l2Normalize(queriesFull)
          const normPcaCorpus = l2Normalize(pca.compressedCorpus)
          const normPcaQueries = l2Normalize(pca.compressedQueries)

          const fullScores = cosineSimilarity(normFullQueries, normFullCorpus, { normalized: true })
          const pcaScores = cosineSimilarity(normPcaQueries, normPcaCorpus, { normalized: true })
          return {
            fullTopIds: topK(fullScores, RETRIEVAL_K).indices.toArray(),
            pcaTopIds: topK(pcaScores, RETRIEVAL_K).indices.toArray()
          }
        })

        let hits = 0
        for (let q = 0; q < NUM_QUERIES; q++) {
          const refSet = new Set(fullTopIds[q])
          for (const id of pcaTopIds[q]) {
            if (refSet.has(id)) hits++
          }
        }
        recallAt5 = hits / (NUM_QUERIES * RETRIEVAL_K)

        console.log(
          `\nSVD/PCA [${NUM_DOCS}, ${FULL_DIM}] -> [${NUM_DOCS}, ${PCA_DIM}] (6.0x compression) in ${svdMs.toFixed(2)} ms`
        )
        console.log(
          `Footprint: ${formatBytes(corpusFull.nbytes)} -> ${formatBytes(pca.compressedCorpus.nbytes)} ` +
          `(${formatBytes(pca.compressedCorpus.nbytes / 2)} in float16) | ` +
          `Variance retained: ${(varianceRatio * 100).toFixed(2)}% | Recall@${RETRIEVAL_K}: ${(recallAt5 * 100).toFixed(1)}%`
        )
        assert.ok(varianceRatio > 0.90, `Expected >90% variance retained, got ${varianceRatio}`)
        assert.ok(recallAt5 >= 0.90, `Expected Recall@5 >= 90%, got ${recallAt5}`)

        // 3. Ridge-regularized normal equations (X^T X + lambda * I) W = X^T Y via linalgCholesky & linalgSolve
        const lambda = 1.5
        const solverCheck = tidy(() => {
          const trueWeights = randomNormal([PCA_DIM, TARGET_OUT_DIM], { scale: 0.25, key: keys[5] })
          const obsNoise = randomNormal([NUM_DOCS, TARGET_OUT_DIM], { scale: 0.02, key: keys[6] })
          const targetsY = add(matmul(pca.compressedCorpus, trueWeights), obsNoise)

          const xT = transpose(pca.compressedCorpus)
          const gramA = add(matmul(xT, pca.compressedCorpus), mul(lambda, eye(PCA_DIM)))
          const rhsB = matmul(xT, targetsY)

          const cholL = linalgCholesky(gramA)
          const cholRecon = matmul(cholL, transpose(cholL))
          const solvedW = linalgSolve(gramA, rhsB)
          const residual = sub(matmul(gramA, solvedW), rhsB)
          return {
            cholDiff: sub(cholRecon, gramA).toTypedArray(),
            resDiff: residual.toTypedArray()
          }
        })

        let maxCholErr = 0
        for (let i = 0; i < solverCheck.cholDiff.length; i++) {
          const d = Math.abs(solverCheck.cholDiff[i])
          if (d > maxCholErr) maxCholErr = d
        }
        let maxSolveErr = 0
        for (let i = 0; i < solverCheck.resDiff.length; i++) {
          const d = Math.abs(solverCheck.resDiff[i])
          if (d > maxSolveErr) maxSolveErr = d
        }

        console.log(
          `Cholesky & Ridge Solver ([${PCA_DIM}, ${PCA_DIM}] SPD): ` +
          `max |L @ L^T - A| = ${maxCholErr.toExponential(2)} | max |A @ W - B| = ${maxSolveErr.toExponential(2)}`
        )
        assert.ok(maxCholErr < 1e-2, `Expected Cholesky reconstruction error < 1e-2, got ${maxCholErr}`)
        assert.ok(maxSolveErr < 1e-2, `Expected linear solve residual < 1e-2, got ${maxSolveErr}`)
      } finally {
        disposeAll([
          pca.meanVec,
          pca.projBasis,
          pca.compressedCorpus,
          pca.compressedQueries,
          pca.retainedVar,
          pca.totalVar
        ])
      }
    } finally {
      disposeAll(keys)
    }
  }

  clearCache()
  const leakedBytes = memorySnapshot().active - baselineActive
  console.log(`Active Unified Memory delta after disposal: ${leakedBytes} B`)
  assert.equal(leakedBytes, 0, `Expected 0 B active Unified Memory delta, got ${leakedBytes} B`)
}

runSvdPcaSolverExample()
