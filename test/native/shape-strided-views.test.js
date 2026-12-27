import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  isMetalAvailable,
  array,
  arange,
  reshape,
  flatten,
  squeeze,
  expandDims,
  transpose,
  broadcastTo,
  contiguous,
  slice,
  take,
  concat,
  stack,
  split
} from '../../index.js'

describe('native zero-copy shape ops, strided views & embedding indexing on Metal', { skip: !isMetalAvailable() }, () => {
  it('materializes strided 2D and 3D transpose views into dense row-major order on toTypedArray()', () => {
    // CRITICAL STRIDED READBACK TEST:
    // Raw memory holds [1, 2, 3, 4, 5, 6]. transpose() creates a zero-copy strided view
    // with strides=[1, 3]. Without row-major mlx_contiguous(allow_col_major=false),
    // memcpy would falsely return [1, 2, 3, 4, 5, 6] instead of [1, 4, 2, 5, 3, 6]!
    using mat = array([[1, 2, 3], [4, 5, 6]])
    using tr = mat.T

    assert.deepEqual(tr.shape, [3, 2])
    assert.deepEqual(Array.from(tr.toTypedArray()), [1, 4, 2, 5, 3, 6])
    assert.deepEqual(tr.toArray(), [
      [1, 4],
      [2, 5],
      [3, 6]
    ])

    // 3D HWC [2, 2, 3] -> CHW [3, 2, 2] vision layout transpose
    using hwc = arange(0, 12, 1, { dtype: 'float32' }).reshape([2, 2, 3])
    using chw = transpose(hwc, [2, 0, 1])
    assert.deepEqual(chw.shape, [3, 2, 2])
    assert.deepEqual(chw.toArray(), [
      [[0, 3], [6, 9]],
      [[1, 4], [7, 10]],
      [[2, 5], [8, 11]]
    ])
    assert.deepEqual(
      Array.from(chw.toTypedArray()),
      [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11]
    )
  })

  it('materializes strided slice views (stepped columns & negative indices) and zero-stride broadcastTo views', () => {
    using mat = arange(0, 24, 1, { dtype: 'int32' }).reshape([4, 6])

    // Every 2nd column (strides = [1, 2]) across rows 1..3
    using stepped = slice(mat, [1, 0], [3, 6], [1, 2])
    assert.deepEqual(stepped.shape, [2, 3])
    assert.deepEqual(stepped.toArray(), [
      [6, 8, 10],
      [12, 14, 16]
    ])
    assert.deepEqual(Array.from(stepped.toTypedArray()), [6, 8, 10, 12, 14, 16])

    // Negative stop index (drop last row and last 2 columns)
    using negSlice = mat.slice([0, 0], [-1, -2])
    assert.deepEqual(negSlice.shape, [3, 4])
    assert.deepEqual(negSlice.toArray(), [
      [0, 1, 2, 3],
      [6, 7, 8, 9],
      [12, 13, 14, 15]
    ])

    // Zero-stride broadcastTo [3, 1] -> [3, 4]
    using col = array([[10], [20], [30]], { dtype: 'int32' })
    using bcast = broadcastTo(col, [3, 4])
    assert.deepEqual(bcast.shape, [3, 4])
    assert.deepEqual(
      Array.from(bcast.toTypedArray()),
      [10, 10, 10, 10, 20, 20, 20, 20, 30, 30, 30, 30]
    )

    using contig = contiguous(stepped)
    assert.deepEqual(contig.toArray(), [[6, 8, 10], [12, 14, 16]])
  })

  it('executes reshape (-1), flatten, expandDims, and squeeze chainably on GPU', () => {
    using base = arange(1, 13, 1, { dtype: 'float32' })
    using shaped = reshape(base, [-1, 3])
    assert.deepEqual(shaped.shape, [4, 3])

    using expanded = expandDims(shaped, [0, -1])
    assert.deepEqual(expanded.shape, [1, 4, 3, 1])

    using squeezed = squeeze(expanded)
    assert.deepEqual(squeezed.shape, [4, 3])

    using flat = flatten(expanded, 1, 2)
    assert.deepEqual(flat.shape, [1, 12, 1])
    assert.deepEqual(flat.squeeze().toArray(), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
  })

  it('gathers embedding rows and batched token embeddings via take()', () => {
    // 5-token vocabulary, embedding dim = 4
    using vocab = array([
      [0.1, 0.2, 0.3, 0.4],
      [1.1, 1.2, 1.3, 1.4],
      [2.1, 2.2, 2.3, 2.4],
      [3.1, 3.2, 3.3, 3.4],
      [4.1, 4.2, 4.3, 4.4]
    ])

    using tokenIds = array(new Int32Array([3, 0, 3]))
    using gathered = take(vocab, tokenIds, { axis: 0 })
    assert.deepEqual(gathered.shape, [3, 4])

    const rows = gathered.toArray()
    assert.ok(Math.abs(rows[0][0] - 3.1) < 1e-5)
    assert.ok(Math.abs(rows[1][0] - 0.1) < 1e-5)
    assert.ok(Math.abs(rows[2][3] - 3.4) < 1e-5)

    // 2D token batch [2, 2] -> [2, 2, 4] directly from JS array
    using batchEmbeddings = vocab.take([[4, 1], [2, 0]], { axis: 0 })
    assert.deepEqual(batchEmbeddings.shape, [2, 2, 4])
    assert.ok(Math.abs(batchEmbeddings.toArray()[0][0][0] - 4.1) < 1e-5)
    assert.ok(Math.abs(batchEmbeddings.toArray()[1][1][3] - 0.4) < 1e-5)
  })

  it('round-trips concat, stack, and split across axis 0, 1, and -1', () => {
    using a = array([[1, 2], [3, 4]], { dtype: 'int32' })
    using b = array([[5, 6], [7, 8]], { dtype: 'int32' })

    using cat0 = concat([a, b], { axis: 0 })
    assert.deepEqual(cat0.shape, [4, 2])
    assert.deepEqual(cat0.toArray(), [[1, 2], [3, 4], [5, 6], [7, 8]])

    using cat1 = concat([a, b], { axis: -1 })
    assert.deepEqual(cat1.shape, [2, 4])
    assert.deepEqual(cat1.toArray(), [[1, 2, 5, 6], [3, 4, 7, 8]])

    const [s0, s1] = split(cat0, 2, { axis: 0 })
    try {
      assert.deepEqual(s0.toArray(), [[1, 2], [3, 4]])
      assert.deepEqual(s1.toArray(), [[5, 6], [7, 8]])
    } finally {
      s0.dispose()
      s1.dispose()
    }

    const [p0, p1, p2] = split(cat1, [1, 3], { axis: 1 })
    try {
      assert.deepEqual(p0.toArray(), [[1], [3]])
      assert.deepEqual(p1.toArray(), [[2, 5], [4, 7]])
      assert.deepEqual(p2.toArray(), [[6], [8]])
    } finally {
      p0.dispose()
      p1.dispose()
      p2.dispose()
    }

    using st = stack([a, b], { axis: 0 })
    assert.deepEqual(st.shape, [2, 2, 2])
    assert.deepEqual(st.toArray(), [
      [[1, 2], [3, 4]],
      [[5, 6], [7, 8]]
    ])
  })
})
