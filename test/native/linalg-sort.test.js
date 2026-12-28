import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  isMetalAvailable,
  memorySnapshot,
  clearCache,
  tidy,
  asyncTidy,
  evalAsync,
  array,
  eye,
  zeros,
  transpose,
  slice,
  matmul,
  dot,
  add,
  mul
} from '../../index.js'
import {
  sort,
  argsort,
  argpartition,
  takeAlongAxis,
  cumsum,
  repeat,
  tile,
  pad,
  linalgQr,
  linalgSvd,
  linalgInv,
  linalgCholesky,
  linalgSolve,
  linalgCross
} from '../../lib/linalg.js'

function assertAllClose (actual, expected, atol = 1e-4) {
  assert.equal(actual.length, expected.length, `Length mismatch: ${actual.length} vs ${expected.length}`)
  for (let i = 0; i < actual.length; i++) {
    assert.equal(Number.isNaN(actual[i]), false, `Unexpected NaN at index ${i}`)
    assert.ok(
      Math.abs(actual[i] - expected[i]) <= atol,
      `Mismatch at index ${i}: actual=${actual[i]} vs expected=${expected[i]} (atol=${atol})`
    )
  }
}

function diagMatrixFromVector (sArr, rows, cols) {
  const vals = sArr.toTypedArray()
  const buf = new Float32Array(rows * cols)
  const k = Math.min(rows, cols, vals.length)
  for (let i = 0; i < k; i++) {
    buf[i * cols + i] = vals[i]
  }
  return array(buf, [rows, cols])
}

describe('native Apple Silicon Metal + Accelerate Unified Memory linalg & sorting ops', { skip: !isMetalAvailable() }, () => {
  it('confirms Metal GPU runtime is active on Apple Silicon', () => {
    assert.equal(isMetalAvailable(), true)
  })

  it('executes sort, argsort, argpartition, and takeAlongAxis across axes and flattened tensors', () => {
    using x = array([
      [30, 10, 40, 20],
      [-5, 15, 0, -20]
    ])

    // Axis -1 sort & argsort + takeAlongAxis roundtrip
    using sRow = sort(x)
    assert.deepEqual(sRow.toArray(), [
      [10, 20, 30, 40],
      [-20, -5, 0, 15]
    ])

    using idxRow = argsort(x, { axis: -1 })
    using gatheredRow = takeAlongAxis(x, idxRow, -1)
    assert.deepEqual(gatheredRow.toArray(), sRow.toArray())

    // Axis 0 sort & argsort
    using sCol = sort(x, 0)
    assert.deepEqual(sCol.toArray(), [
      [-5, 10, 0, -20],
      [30, 15, 40, 20]
    ])

    using idxCol = argsort(x, 0)
    using gatheredCol = takeAlongAxis(x, idxCol, { axis: 0 })
    assert.deepEqual(gatheredCol.toArray(), sCol.toArray())

    // Flattened sort & takeAlongAxis with axis: null
    using sFlat = sort(x, { axis: null })
    assert.deepEqual(sFlat.toArray(), [-20, -5, 0, 10, 15, 20, 30, 40])

    using idxFlat = argsort(x, null)
    using gatheredFlat = takeAlongAxis(x, idxFlat, { axis: null })
    assert.deepEqual(gatheredFlat.toArray(), sFlat.toArray())

    // takeAlongAxis with JS nested array and Int32Array coercion
    using picked = takeAlongAxis(x, [[3, 1], [0, 2]], { axis: 1 })
    assert.deepEqual(picked.toArray(), [
      [20, 10],
      [-5, 0]
    ])
    using pickedFlat = takeAlongAxis(x, new Int32Array([7, 0, 2]), null)
    assert.deepEqual(pickedFlat.toArray(), [-20, 30, 40])

    // argpartition invariant: elements before kth <= element[kth] <= elements after kth
    using raw = array([
      [9, 1, 7, 3, 5, 2, 8, 4, 6],
      [40, -10, 20, 0, -30, 50, 10, -20, 30]
    ])
    const kth = 4
    using partIdx = argpartition(raw, kth, { axis: -1 })
    using partitioned = takeAlongAxis(raw, partIdx, { axis: -1 })
    for (const row of partitioned.toArray()) {
      const pivot = row[kth]
      for (let i = 0; i < kth; i++) {
        assert.ok(row[i] <= pivot, `Expected row[${i}]=${row[i]} <= pivot=${pivot}`)
      }
      for (let i = kth + 1; i < row.length; i++) {
        assert.ok(row[i] >= pivot, `Expected row[${i}]=${row[i]} >= pivot=${pivot}`)
      }
    }
  })

  it('executes cumsum (flattened, per-axis, reverse, exclusive) and repeat / tile / pad (constant & edge)', () => {
    using mat = array([
      [1, 2, 3],
      [4, 5, 6]
    ], { dtype: 'int32' })

    // Flattened default cumsum
    using csFlat = cumsum(mat)
    assert.deepEqual(csFlat.toArray(), [1, 3, 6, 10, 15, 21])

    // Per-axis forward inclusive
    using csRow = cumsum(mat, { axis: 1 })
    assert.deepEqual(csRow.toArray(), [
      [1, 3, 6],
      [4, 9, 15]
    ])
    using csCol = cumsum(mat, 0)
    assert.deepEqual(csCol.toArray(), [
      [1, 2, 3],
      [5, 7, 9]
    ])

    // Exclusive forward (inclusive: false)
    using csExcl = cumsum(mat, { axis: -1, inclusive: false })
    assert.deepEqual(csExcl.toArray(), [
      [0, 1, 3],
      [0, 4, 9]
    ])

    // Reverse inclusive & reverse exclusive
    using csRevIncl = cumsum(mat, { axis: -1, reverse: true, inclusive: true })
    assert.deepEqual(csRevIncl.toArray(), [
      [6, 5, 3],
      [15, 11, 6]
    ])
    using csRevExcl = cumsum(mat, { axis: -1, reverse: true, inclusive: false })
    assert.deepEqual(csRevExcl.toArray(), [
      [5, 3, 0],
      [11, 6, 0]
    ])

    // repeat: flattened, axis 0, axis 1, and repeats=0
    using repFlat = repeat(mat, 2)
    assert.deepEqual(repFlat.toArray(), [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6])

    using repRow = repeat(mat, 2, { axis: 0 })
    assert.deepEqual(repRow.toArray(), [
      [1, 2, 3],
      [1, 2, 3],
      [4, 5, 6],
      [4, 5, 6]
    ])

    using repCol = repeat(mat, 2, 1)
    assert.deepEqual(repCol.toArray(), [
      [1, 1, 2, 2, 3, 3],
      [4, 4, 5, 5, 6, 6]
    ])

    using repZero = repeat(mat, 0, 1)
    assert.deepEqual(repZero.shape, [2, 0])

    // tile: single int, 2D reps, and 3D rank promotion
    using v = array([10, 20], { dtype: 'int32' })
    using tiled1 = tile(v, 3)
    assert.deepEqual(tiled1.toArray(), [10, 20, 10, 20, 10, 20])

    using tiled2 = tile(v, [2, 3])
    assert.deepEqual(tiled2.toArray(), [
      [10, 20, 10, 20, 10, 20],
      [10, 20, 10, 20, 10, 20]
    ])

    // pad: constant mode (default 0 & custom value) and edge mode
    using pConst = pad(mat, 1, { mode: 'constant', value: -9 })
    assert.deepEqual(pConst.toArray(), [
      [-9, -9, -9, -9, -9],
      [-9, 1, 2, 3, -9],
      [-9, 4, 5, 6, -9],
      [-9, -9, -9, -9, -9]
    ])

    using pAsym = pad(mat, [[1, 0], [0, 2]], { mode: 'constant', value: 99 })
    assert.deepEqual(pAsym.toArray(), [
      [99, 99, 99, 99, 99],
      [1, 2, 3, 99, 99],
      [4, 5, 6, 99, 99]
    ])

    using pEdge = pad(mat, [1, 2], { mode: 'edge' })
    assert.deepEqual(pEdge.toArray(), [
      [1, 1, 2, 3, 3, 3],
      [1, 1, 2, 3, 3, 3],
      [4, 4, 5, 6, 6, 6],
      [4, 4, 5, 6, 6, 6],
      [4, 4, 5, 6, 6, 6]
    ])
  })

  it('verifies CPU-stream LAPACK decompositions interoperate seamlessly with Metal GPU matmul in Unified Memory', () => {
    // 1. linalgInv: A @ inv(A) ≈ I and inv(A) @ A ≈ I
    using a = array([
      [4.0, 1.0, 2.0],
      [1.0, 5.0, 1.0],
      [2.0, 1.0, 6.0]
    ])
    using aInv = linalgInv(a)
    using id3 = eye(3)
    using prodRight = matmul(a, aInv)
    using prodLeft = matmul(aInv, a)
    assertAllClose(Array.from(prodRight.toTypedArray()), Array.from(id3.toTypedArray()), 1e-5)
    assertAllClose(Array.from(prodLeft.toTypedArray()), Array.from(id3.toTypedArray()), 1e-5)

    // 2. linalgQr: Q @ R ≈ A and Q^T @ Q ≈ I (rectangular 4x3 and square 3x3)
    using tall = array([
      [1.0, -2.0, 3.0],
      [4.0, 0.5, -1.0],
      [-2.0, 3.0, 2.0],
      [0.5, 1.5, -2.5]
    ])
    {
      const { q, r } = linalgQr(tall)
      using qMat = q
      using rMat = r
      assert.deepEqual(qMat.shape, [4, 3])
      assert.deepEqual(rMat.shape, [3, 3])
      using qrRecon = matmul(qMat, rMat)
      using qtq = matmul(transpose(qMat), qMat)
      assertAllClose(Array.from(qrRecon.toTypedArray()), Array.from(tall.toTypedArray()), 1e-5)
      assertAllClose(Array.from(qtq.toTypedArray()), Array.from(id3.toTypedArray()), 1e-5)
    }

    // 3. linalgSvd: U @ Sigma @ Vt ≈ A and computeUv: false matches S
    for (const matToDecompose of [a, tall]) {
      const [m, n] = matToDecompose.shape
      const { u, s, vt } = linalgSvd(matToDecompose)
      using uMat = u
      using sVec = s
      using vtMat = vt
      using sOnly = linalgSvd(matToDecompose, { computeUv: false })

      assert.deepEqual(uMat.shape, [m, m])
      assert.deepEqual(sVec.shape, [Math.min(m, n)])
      assert.deepEqual(vtMat.shape, [n, n])
      assertAllClose(Array.from(sOnly.toTypedArray()), Array.from(sVec.toTypedArray()), 1e-5)

      using sigma = diagMatrixFromVector(sVec, m, n)
      using us = matmul(uMat, sigma)
      using recon = matmul(us, vtMat)
      assertAllClose(Array.from(recon.toTypedArray()), Array.from(matToDecompose.toTypedArray()), 1e-4)
    }

    // 4. linalgCholesky: L @ L^T ≈ A (lower) and U^T @ U ≈ A (upper) on SPD matrix
    using spd = array([
      [9.0, 3.0, -3.0],
      [3.0, 5.0, 1.0],
      [-3.0, 1.0, 6.0]
    ])
    using cholL = linalgCholesky(spd)
    using reconL = matmul(cholL, transpose(cholL))
    assertAllClose(Array.from(reconL.toTypedArray()), Array.from(spd.toTypedArray()), 1e-5)

    using cholU = linalgCholesky(spd, { upper: true })
    using reconU = matmul(transpose(cholU), cholU)
    assertAllClose(Array.from(reconU.toTypedArray()), Array.from(spd.toTypedArray()), 1e-5)

    // 5. linalgSolve: A @ x ≈ b (1D vector RHS, 2D multi-RHS, and 3D batched)
    using rhsVec = array([7.0, -4.0, 11.0])
    using solVec = linalgSolve(a, rhsVec)
    using checkVec = matmul(a, solVec)
    assertAllClose(Array.from(checkVec.toTypedArray()), Array.from(rhsVec.toTypedArray()), 1e-5)

    using rhsMat = array([
      [7.0, 1.0],
      [-4.0, 2.0],
      [11.0, -3.0]
    ])
    using solMat = linalgSolve(a, rhsMat)
    using checkMat = matmul(a, solMat)
    assertAllClose(Array.from(checkMat.toTypedArray()), Array.from(rhsMat.toTypedArray()), 1e-5)

    // Wide 3x4 QR: Q [3, 3], R [3, 4], Q @ R ≈ wide
    using wide = transpose(tall)
    {
      const { q, r } = linalgQr(wide)
      using qMat = q
      using rMat = r
      assert.deepEqual(qMat.shape, [3, 3])
      assert.deepEqual(rMat.shape, [3, 4])
      using qrWide = matmul(qMat, rMat)
      assertAllClose(Array.from(qrWide.toTypedArray()), Array.from(wide.toTypedArray()), 1e-5)
    }

    // Float16 input auto-upcast to float32 LAPACK + batched 3D [2, 3, 3] solve & inv
    using a16 = a.astype('float16')
    using inv16 = linalgInv(a16)
    assert.equal(inv16.dtype, 'float32')
    using prod16 = matmul(a, inv16)
    assertAllClose(Array.from(prod16.toTypedArray()), Array.from(id3.toTypedArray()), 5e-3)

    using batchA = tile(a, [2, 1, 1])
    using batchRhs = array([
      [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
      [[-1.0, 0.5], [2.0, -2.0], [0.0, 3.0]]
    ])
    using batchSol = linalgSolve(batchA, batchRhs)
    assert.deepEqual(batchSol.shape, [2, 3, 2])
    using batchCheck = matmul(batchA, batchSol)
    assertAllClose(Array.from(batchCheck.toTypedArray()), Array.from(batchRhs.toTypedArray()), 1e-5)

    // 6. linalgCross: right-hand rule & orthogonality on Metal GPU stream
    using eX = array([1.0, 0.0, 0.0])
    using eY = array([0.0, 1.0, 0.0])
    using eZ = linalgCross(eX, eY)
    assertAllClose(Array.from(eZ.toTypedArray()), [0.0, 0.0, 1.0], 1e-6)

    using vA = array([2.5, -1.25, 3.75])
    using vB = array([-0.5, 4.0, 1.5])
    using vCross = linalgCross(vA, vB)
    using vAnti = linalgCross(vB, vA)
    assertAllClose([dot(vA, vCross).item()], [0.0], 1e-5)
    assertAllClose([dot(vB, vCross).item()], [0.0], 1e-5)
    assertAllClose(
      Array.from(vCross.toTypedArray()),
      Array.from(vAnti.toTypedArray()).map(v => -v),
      1e-5
    )

    // Axis 0 cross product on [3, 2] matrices
    using colVecsA = array([
      [1.0, 0.0],
      [0.0, 1.0],
      [0.0, 0.0]
    ])
    using colVecsB = array([
      [0.0, 0.0],
      [1.0, 0.0],
      [0.0, 1.0]
    ])
    using colCross = linalgCross(colVecsA, colVecsB, { axis: 0 })
    assert.deepEqual(colCross.shape, [3, 2])
    assertAllClose(Array.from(colCross.toTypedArray()), [
      0.0, 1.0,
      0.0, 0.0,
      1.0, 0.0
    ], 1e-6)
  })

  it('leaks 0 B of active Unified Memory across 200 tidy() iterations mixing GPU sort/pad and CPU LAPACK ops', () => {
    // Warm up both GPU and CPU LAPACK streams before measuring baseline active memory
    tidy(() => {
      const w = add(matmul(eye(16), eye(16)), eye(16))
      const { q, r } = linalgQr(w)
      const s = linalgSvd(w, { computeUv: false })
      const inv = linalgInv(w)
      const chol = linalgCholesky(w)
      const sol = linalgSolve(w, onesShape16())
      const sorted = sort(pad(tile(s, 2), 2, { value: 1.0 }))
      return add(matmul(q, r), add(inv, add(chol, slice(sorted, [0], [16])))).toTypedArray()[0] + sol.toTypedArray()[0]
    })
    clearCache()

    const baselineActive = memorySnapshot().active

    for (let step = 0; step < 200; step++) {
      tidy(() => {
        const base = eye(16)
        const spd = add(mul(base, 4.0), 0.25)
        const { q, r } = linalgQr(spd)
        const { u, s, vt } = linalgSvd(spd)
        const inv = linalgInv(spd)
        const chol = linalgCholesky(spd)
        const rhs = cumsum(repeat(array([1.0, 2.0, 3.0, 4.0]), 4))
        const sol = linalgSolve(spd, rhs)

        const idx = argsort(sol)
        const part = argpartition(sol, 8)
        const gathered = takeAlongAxis(sol, idx)
        const gathered2 = takeAlongAxis(sol, part)
        const padded = pad(tile(gathered, [2]), [2, 2], { mode: 'constant', value: 0.5 })
        const edgePadded = pad(gathered2, 2, { mode: 'edge' })

        const c1 = array([1.0, 2.0, 3.0])
        const c2 = array([4.0, 5.0, 6.0])
        const cr = linalgCross(c1, c2)

        const check = matmul(q, r)
        // Force evaluation across both streams on periodic steps so graphs actually execute
        if ((step & 15) === 15) {
          check.toTypedArray()
          u.toTypedArray()
          s.toTypedArray()
          vt.toTypedArray()
          inv.toTypedArray()
          chol.toTypedArray()
          padded.toTypedArray()
          edgePadded.toTypedArray()
          cr.toTypedArray()
        }
      })
    }

    clearCache()
    const afterActive = memorySnapshot().active
    assert.equal(
      afterActive,
      baselineActive,
      `Expected 0 B active Unified Memory leak after 200 tidy() steps, baseline=${baselineActive} B, got=${afterActive} B`
    )
  })

  it('supports asyncTidy() + evalAsync() across CPU LAPACK and Metal GPU pipelines', async () => {
    const out = await asyncTidy(async () => {
      const m = array([
        [4.0, 1.0],
        [1.0, 3.0]
      ])
      const { q, r } = linalgQr(m)
      const recon = matmul(q, r)
      const sorted = sort(recon, { axis: null })
      await evalAsync(sorted)
      return sorted
    })
    using finalSorted = out
    assertAllClose(Array.from(finalSorted.toTypedArray()), [1.0, 1.0, 3.0, 4.0], 1e-5)
  })
})

function onesShape16 () {
  return zeros([16])
}
