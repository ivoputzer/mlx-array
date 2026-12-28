import assert from 'node:assert/strict'
import { fuzz, skip, test } from 'yieldx'
import {
  MLXError,
  arange,
  array,
  broadcastTo,
  clearCache,
  concat,
  contiguous,
  einsum,
  expandDims,
  flatten,
  isMetalAvailable,
  memorySnapshot,
  putAlongAxis,
  reshape,
  slice,
  split,
  squeeze,
  stack,
  take,
  takeAlongAxis,
  tidy,
  transpose
} from '../../index.js'
import {
  FUZZ_BUDGETS,
  MASTER_FUZZ_SEED,
  assertMLXError,
  deriveSuitePrng,
  printFuzzBannerOnce,
  randomShape,
  shapeProduct
} from './_prng.js'

function makeSequentialFloatTensor (shape) {
  const size = shapeProduct(shape)
  if (shape.length === 0) {
    return array(1.5)
  }
  const data = new Float32Array(size)
  for (let i = 0; i < size; i++) {
    data[i] = ((i % 29) - 14) * 0.5
  }
  return array(data, shape)
}

function runSliceCase (rng) {
  const shape = randomShape(rng, { minRank: 0, maxRank: 5, maxDim: 5, allowZero: true })
  const rank = shape.length

  // Inject deliberate invalid slice parameters ~20% of the time
  if (rng.bool(0.2)) {
    tidy(() => {
      const src = makeSequentialFloatTensor(shape)
      const mode = rng.int(0, 2)
      if (mode === 0 && rank > 0) {
        const start = new Array(rank).fill(0)
        const stop = [...shape]
        const strides = new Array(rank).fill(1)
        strides[rng.int(0, rank - 1)] = 0
        assertMLXError(() => slice(src, start, stop, strides))
      } else if (mode === 1) {
        const tooLong = new Array(rank + 1).fill(0)
        assertMLXError(() => slice(src, tooLong, tooLong))
      } else {
        assertMLXError(() => slice(src, 'bad', [0]))
      }
    })
    return
  }

  tidy(() => {
    const src = makeSequentialFloatTensor(shape)
    const subLen = rank === 0 ? 0 : rng.int(0, rank)
    const start = new Array(subLen)
    const stop = new Array(subLen)
    const strides = new Array(subLen)
    for (let i = 0; i < subLen; i++) {
      const dim = shape[i]
      start[i] = rng.int(-dim - 2, dim + 2)
      stop[i] = rng.int(-dim - 2, dim + 2)
      strides[i] = rng.pick([-3, -2, -1, 1, 2, 3])
    }
    const view = slice(src, start, stop, rng.bool(0.8) ? strides : undefined)
    assert.equal(view.ndim, rank)
    const materialized = view.toTypedArray()
    assert.equal(materialized.length, view.size)
    const contig = contiguous(view)
    assert.deepEqual(Array.from(contig.toTypedArray()), Array.from(materialized))
  })
}

function runTransposeReshapeCase (rng) {
  const shape = randomShape(rng, { minRank: 0, maxRank: 5, maxDim: 4, allowZero: true })
  const rank = shape.length
  const total = shapeProduct(shape)

  tidy(() => {
    const src = makeSequentialFloatTensor(shape)

    if (rng.bool(0.18) && rank >= 2) {
      // Invalid duplicate axis in transpose
      const badPerm = new Array(rank).fill(0)
      assertMLXError(() => transpose(src, badPerm))
    } else {
      const axes = rank > 0 && rng.bool(0.75)
        ? rng.shuffle(Array.from({ length: rank }, (_, i) => (rng.bool(0.35) ? i - rank : i)))
        : undefined
      const tr = transpose(src, axes)
      assert.equal(tr.size, total)
      const trBuf = tr.toTypedArray()
      assert.equal(trBuf.length, total)

      // Reshape & flatten round-trip on non-contiguous transposed view
      if (total === 0) {
        const zeroTarget = [0, rng.int(1, 5)]
        const r0 = reshape(tr, zeroTarget)
        assert.deepEqual(r0.shape, zeroTarget)
        assert.equal(r0.toTypedArray().length, 0)
      } else if (rng.bool(0.7)) {
        const target = rng.bool(0.5) ? [-1] : [1, total]
        const rs = reshape(tr, target)
        assert.equal(rs.size, total)
        assert.equal(rs.toTypedArray().length, total)
      } else {
        // Deliberately mismatched reshape product
        assertMLXError(() => reshape(tr, [total + 1]))
      }
    }

    // Flatten, squeeze, expandDims checks
    if (rank >= 2 && rng.bool(0.25)) {
      const a0 = rng.int(0, rank - 1)
      const a1 = rng.int(0, rank - 1)
      if (a0 > a1) {
        assertMLXError(() => flatten(src, a0, a1))
      } else {
        const fl = flatten(src, a0 - rank, a1)
        assert.equal(fl.size, total)
      }
    } else {
      const expAxis = rng.int(-(rank + 1), rank)
      const expanded = expandDims(src, expAxis)
      assert.equal(expanded.ndim, rank + 1)
      const squeezed = squeeze(expanded, expAxis < 0 ? expAxis : expAxis)
      assert.deepEqual(squeezed.shape, shape)
    }
  })
}

function runBroadcastConcatSplitCase (rng) {
  const srcShape = randomShape(rng, { minRank: 0, maxRank: 4, maxDim: 4, allowZero: true })
  const extraLeading = rng.int(0, 5 - srcShape.length)
  const targetShape = new Array(extraLeading + srcShape.length)

  for (let i = 0; i < extraLeading; i++) {
    targetShape[i] = rng.bool(0.1) ? 0 : rng.int(1, 3)
  }

  let valid = true
  for (let i = 0; i < srcShape.length; i++) {
    const s = srcShape[i]
    if (s === 1 && rng.bool(0.75)) {
      targetShape[extraLeading + i] = rng.bool(0.1) ? 0 : rng.int(1, 4)
    } else if (rng.bool(0.2) && s !== 1) {
      targetShape[extraLeading + i] = s + 1
      valid = false
    } else {
      targetShape[extraLeading + i] = s
    }
  }

  tidy(() => {
    const src = makeSequentialFloatTensor(srcShape)
    if (!valid) {
      assertMLXError(() => broadcastTo(src, targetShape))
      return
    }
    const b = broadcastTo(src, targetShape)
    assert.deepEqual(b.shape, targetShape)
    assert.equal(b.toTypedArray().length, shapeProduct(targetShape))

    if (targetShape.length >= 1) {
      const ax = rng.int(-targetShape.length, targetShape.length - 1)
      const cat = concat([b, b], ax)
      assert.equal(cat.size, b.size * 2)
      const parts = split(cat, 2, ax)
      assert.equal(parts.length, 2)
      assert.deepEqual(parts[0].shape, targetShape)
    }
    const st = stack([b, b], rng.int(-(targetShape.length + 1), targetShape.length))
    assert.equal(st.size, b.size * 2)
  })
}

function runIndexingCase (rng) {
  const shape = randomShape(rng, { minRank: 1, maxRank: 4, maxDim: 5, allowZero: false })
  const rank = shape.length
  const axis = rng.int(-rank, rank - 1)
  const normAxis = axis < 0 ? axis + rank : axis
  const axisDim = shape[normAxis]

  tidy(() => {
    const src = makeSequentialFloatTensor(shape)

    if (rng.bool(0.2)) {
      // Float indices must deterministically throw MLXError
      const badIdx = array([0.5, 1.5], { dtype: 'float32' })
      assertMLXError(() => take(src, badIdx, axis))
      assertMLXError(() => takeAlongAxis(src, badIdx, axis))
      return
    }

    const k = rng.int(0, 4)
    const rawIdx = Array.from({ length: k }, () => rng.int(-axisDim, axisDim - 1))
    const idx1d = array(new Int32Array(rawIdx), [k], { dtype: 'int32' })
    const taken = take(src, idx1d, rng.bool(0.8) ? axis : undefined)
    assert.equal(taken.toTypedArray().length, taken.size)

    // takeAlongAxis & putAlongAxis matching input rank
    const idxShape = [...shape]
    idxShape[normAxis] = rng.int(1, 3)
    const idxCount = shapeProduct(idxShape)
    const idxBuf = new Int32Array(idxCount)
    const valBuf = new Float32Array(idxCount)
    for (let i = 0; i < idxCount; i++) {
      idxBuf[i] = rng.int(-axisDim, axisDim - 1)
      valBuf[i] = i + 0.25
    }
    const idxNd = array(idxBuf, idxShape, { dtype: 'int32' })
    const valsNd = array(valBuf, idxShape, { dtype: 'float32' })

    const gathered = takeAlongAxis(src, idxNd, axis)
    assert.deepEqual(gathered.shape, idxShape)
    assert.equal(gathered.toTypedArray().length, idxCount)

    const scattered = putAlongAxis(src, idxNd, valsNd, axis)
    assert.deepEqual(scattered.shape, shape)
    assert.equal(scattered.toTypedArray().length, src.size)
  })
}

function runEinsumCase (rng) {
  tidy(() => {
    const variant = rng.int(0, 5)
    if (variant === 0) {
      const n = rng.int(1, 5)
      const m = array(arange(0, n * n, 1).toTypedArray(), [n, n])
      const diag = einsum('ii->i', m)
      assert.deepEqual(diag.shape, [n])
      assert.equal(diag.toTypedArray().length, n)
    } else if (variant === 1) {
      const b = rng.int(1, 3)
      const m = rng.int(1, 4)
      const k = rng.int(1, 5)
      const n = rng.int(1, 4)
      const lhs = makeSequentialFloatTensor([b, m, k])
      const rhs = makeSequentialFloatTensor([b, k, n])
      const out = einsum('bmk,bkn->bmn', lhs, rhs)
      assert.deepEqual(out.shape, [b, m, n])
      assert.equal(out.toTypedArray().length, b * m * n)
    } else if (variant === 2) {
      const p = rng.int(0, 5)
      const q = rng.int(0, 5)
      const u = makeSequentialFloatTensor([p])
      const v = makeSequentialFloatTensor([q])
      const grid = einsum('i,j->ij', [u, v])
      assert.deepEqual(grid.shape, [p, q])
      assert.equal(grid.toTypedArray().length, p * q)
    } else if (variant === 3) {
      const b = rng.int(1, 2)
      const h = rng.int(1, 3)
      const l = rng.int(1, 4)
      const d = rng.int(1, 4)
      const q = makeSequentialFloatTensor([b, h, l, d])
      const k = makeSequentialFloatTensor([b, h, l, d])
      const scores = einsum('bhld,bhmd->bhlm', q, k)
      assert.deepEqual(scores.shape, [b, h, l, l])
      assert.equal(scores.toTypedArray().length, b * h * l * l)
    } else if (variant === 4) {
      // Mismatched contraction dimensions must throw MLXError cleanly
      const a = makeSequentialFloatTensor([2, 3])
      const b = makeSequentialFloatTensor([4, 2])
      assertMLXError(() => einsum('ij,jk->ik', a, b))
    } else {
      // Malformed subscripts must throw MLXError cleanly
      const a = makeSequentialFloatTensor([2, 2])
      assertMLXError(() => einsum('ij->xyz', a))
    }
  })
}

function * generateShapeCases (rng, total) {
  const kinds = ['slice', 'transpose-reshape', 'broadcast-concat', 'indexing', 'einsum']
  for (let i = 0; i < total; i++) {
    const kind = kinds[i % kinds.length]
    const caseSeed = rng.nextU32()
    yield { index: i, kind, caseSeed }
  }
}

export default async function * () {
  printFuzzBannerOnce()

  if (!isMetalAvailable()) {
    yield skip`01-shapes-views-broadcasting (Metal GPU unavailable)`(() => {})
    return
  }

  const suiteRng = deriveSuitePrng(0x51a9e001)
  clearCache()
  const baselineActive = memorySnapshot().active

  yield test`01-shapes-views-broadcasting (seed=0x${MASTER_FUZZ_SEED.toString(16)}, n=${FUZZ_BUDGETS.shapes})`(async function * () {
    yield * fuzz(
      generateShapeCases(suiteRng, FUZZ_BUDGETS.shapes),
      c => `#${c.index} ${c.kind} [0x${c.caseSeed.toString(16)}]`,
      c => {
        const rng = deriveSuitePrng(c.caseSeed)
        try {
          if (c.kind === 'slice') runSliceCase(rng)
          else if (c.kind === 'transpose-reshape') runTransposeReshapeCase(rng)
          else if (c.kind === 'broadcast-concat') runBroadcastConcatSplitCase(rng)
          else if (c.kind === 'indexing') runIndexingCase(rng)
          else runEinsumCase(rng)
        } catch (err) {
          if (err instanceof assert.AssertionError) throw err
          assert.ok(err instanceof MLXError, `Unexpected non-MLXError thrown: ${err?.stack ?? err}`)
          throw err
        }
      }
    )

    yield test`maintains 0 B active Unified Memory drift after shape/view fuzzing`(() => {
      clearCache()
      assert.equal(memorySnapshot().active, baselineActive)
    })
  })
}
