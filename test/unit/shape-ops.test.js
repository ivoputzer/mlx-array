import { describe, it, mock, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import driver from '../../driver.js'
import {
  MLXError,
  ERR_CODES,
  zeros,
  ones,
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

function installShapeOpsMock () {
  const handles = new Map()
  const calls = []
  let nextId = 1

  const make = (shape, dtypeCode = 10) => {
    const h = { id: nextId++ }
    handles.set(h, { alive: true, shape: Array.from(shape), dtypeCode })
    return h
  }

  const live = h => {
    const e = handles.get(h)
    if (!e || !e.alive) {
      const err = new Error('Disposed')
      err.code = 'MLX_ERR_DISPOSED'
      throw err
    }
    return e
  }

  mock.method(driver, 'freeArray', h => {
    const e = handles.get(h)
    if (!e || !e.alive) return false
    e.alive = false
    return true
  })
  mock.method(driver, 'arrayShape', h => [...live(h).shape])
  mock.method(driver, 'arrayDtype', h => live(h).dtypeCode)
  mock.method(driver, 'arraySize', h => live(h).shape.reduce((a, b) => a * b, 1))
  mock.method(driver, 'arrayItemsize', () => 4)
  mock.method(driver, 'arrayNbytes', h => live(h).shape.reduce((a, b) => a * b, 1) * 4)

  mock.method(driver, 'fromTypedArray', (_view, shapeInt32, _srcCode, targetCode) => {
    return make(shapeInt32, targetCode)
  })
  mock.method(driver, 'zeros', (shapeInt32, code) => make(shapeInt32, code))
  mock.method(driver, 'ones', (shapeInt32, code) => make(shapeInt32, code))

  mock.method(driver, 'reshape', (h, shapeInt32) => {
    live(h)
    const s = Array.from(shapeInt32)
    calls.push({ op: 'reshape', shape: s })
    return make(s, live(h).dtypeCode)
  })

  mock.method(driver, 'flatten', (h, startAxis, endAxis) => {
    const src = live(h).shape
    calls.push({ op: 'flatten', startAxis, endAxis })
    if (src.length === 0) return make([1])
    const flatDim = src.slice(startAxis, endAxis + 1).reduce((a, b) => a * b, 1)
    return make([...src.slice(0, startAxis), flatDim, ...src.slice(endAxis + 1)])
  })

  mock.method(driver, 'squeeze', (h, axes) => {
    const src = live(h).shape
    const axList = axes ? Array.from(axes) : null
    calls.push({ op: 'squeeze', axes: axList })
    const out = axList
      ? src.filter((_, i) => !axList.includes(i))
      : src.filter(d => d !== 1)
    return make(out)
  })

  mock.method(driver, 'expandDims', (h, axes) => {
    const src = [...live(h).shape]
    const axList = Array.from(axes).sort((a, b) => a - b)
    calls.push({ op: 'expandDims', axes: Array.from(axes) })
    for (const ax of axList) src.splice(ax, 0, 1)
    return make(src)
  })

  mock.method(driver, 'transpose', (h, axes) => {
    const src = live(h).shape
    const axList = axes ? Array.from(axes) : null
    calls.push({ op: 'transpose', axes: axList })
    const out = axList ? axList.map(i => src[i]) : [...src].reverse()
    return make(out)
  })

  mock.method(driver, 'broadcastTo', (h, shapeInt32) => {
    live(h)
    const s = Array.from(shapeInt32)
    calls.push({ op: 'broadcastTo', shape: s })
    return make(s)
  })

  mock.method(driver, 'contiguous', h => {
    const src = live(h)
    calls.push({ op: 'contiguous' })
    return make(src.shape, src.dtypeCode)
  })

  mock.method(driver, 'slice', (h, start, stop, strides) => {
    live(h)
    calls.push({
      op: 'slice',
      start: Array.from(start),
      stop: Array.from(stop),
      strides: Array.from(strides)
    })
    return make([1])
  })

  mock.method(driver, 'take', (h, idxH, axis) => {
    const src = live(h)
    const idx = live(idxH)
    calls.push({ op: 'take', axis, idxShape: idx.shape })
    if (axis === null) return make(idx.shape, src.dtypeCode)
    return make([...src.shape.slice(0, axis), ...idx.shape, ...src.shape.slice(axis + 1)], src.dtypeCode)
  })

  mock.method(driver, 'concat', (list, axis) => {
    for (const h of list) live(h)
    calls.push({ op: 'concat', count: list.length, axis })
    const base = [...live(list[0]).shape]
    if (axis === null) {
      const total = list.reduce((sum, h) => sum + live(h).shape.reduce((a, b) => a * b, 1), 0)
      return make([total])
    }
    base[axis] = list.reduce((sum, h) => sum + live(h).shape[axis], 0)
    return make(base)
  })

  mock.method(driver, 'stack', (list, axis) => {
    for (const h of list) live(h)
    calls.push({ op: 'stack', count: list.length, axis })
    const base = [...live(list[0]).shape]
    base.splice(axis, 0, list.length)
    return make(base)
  })

  mock.method(driver, 'splitEqual', (h, sections, axis) => {
    const base = [...live(h).shape]
    calls.push({ op: 'splitEqual', sections, axis })
    base[axis] = base[axis] / sections
    return Array.from({ length: sections }, () => make(base))
  })

  mock.method(driver, 'splitSections', (h, indices, axis) => {
    const base = [...live(h).shape]
    const idxList = Array.from(indices)
    calls.push({ op: 'splitSections', indices: idxList, axis })
    return Array.from({ length: idxList.length + 1 }, () => make(base))
  })

  return { handles, calls }
}

describe('shape, view & indexing validation unit tests (mocked driver)', () => {
  afterEach(() => {
    mock.restoreAll()
  })

  it('infers single -1 dimension in reshape and rejects multiple -1s or non-divisible sizes', () => {
    const { calls } = installShapeOpsMock()
    using x = zeros([12])

    using r1 = reshape(x, [-1, 4])
    assert.deepEqual(r1.shape, [3, 4])
    assert.deepEqual(calls[calls.length - 1].shape, [3, 4])

    using r2 = x.reshape([2, -1, 3])
    assert.deepEqual(r2.shape, [2, 2, 3])

    for (const bad of [[-1, -1], [-1, 5], [-2, 6], [3, 5], [-1, 0], '3x4']) {
      assert.throws(
        () => reshape(x, bad),
        err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
      )
    }
  })

  it('normalizes negative axes and rejects out-of-bounds or duplicate axes', () => {
    const { calls } = installShapeOpsMock()
    using t3 = zeros([2, 1, 4])

    using sq = squeeze(t3, -2)
    assert.deepEqual(sq.shape, [2, 4])
    assert.deepEqual(calls[calls.length - 1].axes, [1])

    // Squeezing axis of size !== 1 throws MLX_ERR_SHAPE_MISMATCH
    assert.throws(
      () => squeeze(t3, 0),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )

    // Out-of-bounds axes on 3D tensor (valid: -3..2)
    for (const badAxis of [3, -4, 1.5, NaN]) {
      assert.throws(
        () => squeeze(t3, badAxis),
        err => err instanceof MLXError && err.code === ERR_CODES.OUT_OF_BOUNDS
      )
      assert.throws(
        () => flatten(t3, 0, badAxis),
        err => err instanceof MLXError && err.code === ERR_CODES.OUT_OF_BOUNDS
      )
    }

    // flatten startAxis > endAxis
    assert.throws(
      () => flatten(t3, 2, 1),
      err => err instanceof MLXError && err.code === ERR_CODES.OUT_OF_BOUNDS
    )

    // expandDims valid range on 3D is -4..3
    using ex = expandDims(t3, -1)
    assert.deepEqual(ex.shape, [2, 1, 4, 1])
    assert.throws(
      () => expandDims(t3, 4),
      err => err instanceof MLXError && err.code === ERR_CODES.OUT_OF_BOUNDS
    )
    assert.throws(
      () => expandDims(t3, [0, 0]),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )

    // transpose permutation checks + .T getter
    using tr = transpose(t3, [2, 0, -2])
    assert.deepEqual(tr.shape, [4, 2, 1])
    using trGetter = t3.T
    assert.deepEqual(trGetter.shape, [4, 1, 2])

    assert.throws(
      () => transpose(t3, [0, 1]),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => transpose(t3, [0, 1, 1]),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
  })

  it('validates right-to-left broadcastTo compatibility and pads partial slice bounds', () => {
    const { calls } = installShapeOpsMock()
    using col = zeros([3, 1])

    using b = broadcastTo(col, [2, 3, 4])
    assert.deepEqual(b.shape, [2, 3, 4])

    assert.throws(
      () => broadcastTo(col, [3]),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => broadcastTo(zeros([3, 2]), [3, 4]),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )

    using c = contiguous(col)
    assert.deepEqual(c.shape, [3, 1])

    using mat = zeros([4, 6])
    using sl = slice(mat, [1], [3])
    assert.ok(sl)
    assert.deepEqual(calls[calls.length - 1], {
      op: 'slice',
      start: [1, 0],
      stop: [3, 6],
      strides: [1, 1]
    })

    assert.throws(
      () => slice(mat, [0, 0], [2, 2], [1, 0]),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => slice(mat, [0, 0, 0], [1, 1, 1]),
      err => err instanceof MLXError && err.code === ERR_CODES.OUT_OF_BOUNDS
    )
  })

  it('auto-disposes temporary index tensors in take() and validates concat, stack, and split contracts', () => {
    const { handles } = installShapeOpsMock()
    using vocab = zeros([100, 16])

    const liveBefore = [...handles.values()].filter(e => e.alive).length
    using rows = take(vocab, new Int32Array([3, 0, 7]), { axis: 0 })
    const liveAfter = [...handles.values()].filter(e => e.alive).length

    assert.deepEqual(rows.shape, [3, 16])
    // Only `rows` (+1) should remain alive; temporary index tensor must be disposed
    assert.equal(liveAfter, liveBefore + 1)

    using badFloatIdx = ones([2], { dtype: 'float32' })
    assert.throws(
      () => take(vocab, badFloatIdx, { axis: 0 }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE
    )

    // concat & stack validation
    assert.throws(
      () => concat([]),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => stack([]),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )

    using a = zeros([2, 4])
    using b = zeros([3, 4])
    using badCol = zeros([2, 5])

    using cat = concat([a, b], { axis: 0 })
    assert.deepEqual(cat.shape, [5, 4])
    assert.throws(
      () => concat([a, badCol], { axis: 0 }),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )

    using a2 = zeros([2, 4])
    using st = stack([a, a2], { axis: -1 })
    assert.deepEqual(st.shape, [2, 4, 2])
    assert.throws(
      () => stack([a, b], { axis: 0 }),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )

    // split equal & uneven rejection
    const parts = split(zeros([6, 4]), 3, { axis: 0 })
    assert.equal(parts.length, 3)
    assert.deepEqual(parts[0].shape, [2, 4])
    parts.forEach(p => p.dispose())

    assert.throws(
      () => split(zeros([6, 4]), 4, { axis: 0 }),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => split(zeros([6, 4]), 0, { axis: 0 }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )

    const secParts = split(zeros([6, 4]), [2, -1], { axis: 0 })
    assert.equal(secParts.length, 3)
    secParts.forEach(p => p.dispose())
  })
})
