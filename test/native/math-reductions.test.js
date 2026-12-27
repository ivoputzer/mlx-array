import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import * as mx from '../../index.js'

const {
  MLXError,
  ERR_CODES,
  isMetalAvailable,
  array,
  zeros,
  add,
  sub,
  mul,
  div,
  pow,
  minimum,
  maximum,
  equal,
  notEqual,
  less,
  lessEqual,
  greater,
  greaterEqual,
  neg,
  abs,
  sqrt,
  rsqrt,
  square,
  exp,
  log,
  sin,
  cos,
  where,
  clip,
  sum,
  mean,
  min,
  max,
  variance,
  std,
  norm,
  argmax,
  argmin
} = mx

function assertAllClose (actual, expected, atol = 1e-5) {
  assert.equal(actual.length, expected.length, `Length mismatch: ${actual.length} vs ${expected.length}`)
  for (let i = 0; i < actual.length; i++) {
    if (Number.isNaN(expected[i])) {
      assert.ok(Number.isNaN(actual[i]), `Expected NaN at index ${i}, got ${actual[i]}`)
    } else if (!Number.isFinite(expected[i])) {
      assert.equal(actual[i], expected[i], `Expected ${expected[i]} at index ${i}, got ${actual[i]}`)
    } else {
      assert.ok(
        Math.abs(actual[i] - expected[i]) <= atol,
        `Mismatch at index ${i}: actual=${actual[i]} vs expected=${expected[i]} (atol=${atol})`
      )
    }
  }
}

describe('native Metal elementwise math, broadcasting, masking & reductions', { skip: !isMetalAvailable() }, () => {
  it('broadcasts [3, 4] with [4] and [3, 1], and traps incompatible [3, 4] + [3] cleanly without exit(-1)', () => {
    using mat = array([
      [1, 2, 3, 4],
      [5, 6, 7, 8],
      [9, 10, 11, 12]
    ])
    using row = array([10, 20, 30, 40])
    using col = array([[100], [200], [300]])

    using plusRow = add(mat, row)
    assert.deepEqual(plusRow.shape, [3, 4])
    assert.deepEqual(plusRow.toArray(), [
      [11, 22, 33, 44],
      [15, 26, 37, 48],
      [19, 30, 41, 52]
    ])

    using plusCol = add(mat, col)
    assert.deepEqual(plusCol.shape, [3, 4])
    assert.deepEqual(plusCol.toArray(), [
      [101, 102, 103, 104],
      [205, 206, 207, 208],
      [309, 310, 311, 312]
    ])

    // Incompatible shapes [3, 4] + [3]: must surface captured MLX C++ error via Bridge_OnMLXError!
    using badVec = zeros([3])
    assert.throws(
      () => add(mat, badVec),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
  })

  it('matches JS Math.* numerical reference within 1e-5 across unary & binary math kernels', () => {
    const xs = [0.25, 0.5, 1.0, 2.0, 4.0]
    using a = array(xs)

    assertAllClose(Array.from(neg(a).toTypedArray()), xs.map(x => -x))
    assertAllClose(Array.from(abs(neg(a)).toTypedArray()), xs)
    assertAllClose(Array.from(sqrt(a).toTypedArray()), xs.map(x => Math.sqrt(x)))
    assertAllClose(Array.from(rsqrt(a).toTypedArray()), xs.map(x => 1 / Math.sqrt(x)))
    assertAllClose(Array.from(square(a).toTypedArray()), xs.map(x => x * x))
    assertAllClose(Array.from(exp(a).toTypedArray()), xs.map(x => Math.exp(x)), 2e-5)
    assertAllClose(Array.from(log(a).toTypedArray()), xs.map(x => Math.log(x)))
    assertAllClose(Array.from(sin(a).toTypedArray()), xs.map(x => Math.sin(x)))
    assertAllClose(Array.from(cos(a).toTypedArray()), xs.map(x => Math.cos(x)))
    assertAllClose(Array.from(pow(a, 3).toTypedArray()), xs.map(x => x ** 3))
    assertAllClose(Array.from(div(sub(mul(a, 4), 1), 2).toTypedArray()), xs.map(x => (x * 4 - 1) / 2))
  })

  it('executes elementwise comparisons, where() masking, clip(), and IEEE edge values (NaN/Infinity/-0.0)', () => {
    using a = array([1, 2, 3, 4])
    using b = array([2, 2, 1, 5])

    assert.deepEqual(equal(a, b).toArray(), [false, true, false, false])
    assert.deepEqual(notEqual(a, b).toArray(), [true, false, true, true])
    assert.deepEqual(less(a, b).toArray(), [true, false, false, true])
    assert.deepEqual(lessEqual(a, b).toArray(), [true, true, false, true])
    assert.deepEqual(greater(a, b).toArray(), [false, false, true, false])
    assert.deepEqual(greaterEqual(a, b).toArray(), [false, true, true, false])

    using mask = greaterEqual(a, 3)
    using masked = where(mask, a, -100)
    assert.deepEqual(masked.toArray(), [-100, -100, 3, 4])

    using raw = array([-5, -0.0, 0.5, 2.5, Infinity, -Infinity])
    assertAllClose(Array.from(clip(raw, 0, 1).toTypedArray()), [0, 0, 0.5, 1, 1, 0])
    assertAllClose(Array.from(clip(raw, 0, null).toTypedArray()), [0, 0, 0.5, 2.5, Infinity, 0])
    assertAllClose(Array.from(clip(raw, null, 1).toTypedArray()), [-5, 0, 0.5, 1, 1, -Infinity])

    using withNan = array([1.0, NaN, -Infinity, Infinity])
    using other = array([2.0, 5.0, 0.0, 10.0])
    const maxRes = Array.from(maximum(withNan, other).toTypedArray())
    const minRes = Array.from(minimum(withNan, other).toTypedArray())
    assert.equal(maxRes[0], 2.0)
    assert.ok(Number.isNaN(maxRes[1]))
    assert.equal(maxRes[2], 0.0)
    assert.equal(maxRes[3], Infinity)
    assert.equal(minRes[0], 1.0)
    assert.ok(Number.isNaN(minRes[1]))
    assert.equal(minRes[2], -Infinity)
    assert.equal(minRes[3], 10.0)
  })

  it('reduces across full tensor, single axes (0, 1, -1), multi-axis [1, 2], and keepDims true/false', () => {
    using mat = array([
      [1, 2, 3],
      [4, 5, 6]
    ])

    // Full scalar reductions
    assert.equal(sum(mat).item(), 21)
    assert.equal(mean(mat).item(), 3.5)
    assert.equal(min(mat).item(), 1)
    assert.equal(max(mat).item(), 6)

    // Single axis reductions + keepDims
    assert.deepEqual(sum(mat, { axis: 0 }).toArray(), [5, 7, 9])
    assert.deepEqual(sum(mat, { axis: 1 }).toArray(), [6, 15])
    assert.deepEqual(sum(mat, { axis: -1, keepDims: true }).toArray(), [[6], [15]])
    assert.deepEqual(mean(mat, { axis: 0, keepDims: true }).toArray(), [[2.5, 3.5, 4.5]])

    // Multi-axis reduction on 3D [2, 2, 3]
    using t3 = mat.reshape([1, 2, 3]).broadcastTo([2, 2, 3])
    using collapsed = sum(t3, { axis: [1, 2] })
    assert.deepEqual(collapsed.shape, [2])
    assert.deepEqual(collapsed.toArray(), [21, 21])

    // Variance, std, and L2 / L1 norm
    using vec = array([3, 4])
    assertAllClose([norm(vec).item()], [5.0])
    assertAllClose([norm(vec, { ord: 1 }).item()], [7.0])

    using statsVec = array([2, 4, 4, 4, 5, 5, 7, 9])
    assertAllClose([variance(statsVec).item()], [4.0])
    assertAllClose([mx.var(statsVec).item()], [4.0])
    assertAllClose([std(statsVec).item()], [2.0])
  })

  it('computes argmax and argmin accurately on negative numbers and ties', () => {
    using scores = array([
      [-10.5, -2.0, -2.0, -5.0],
      [0.1, 0.9, 0.4, 0.9]
    ])

    using rowMaxIdx = argmax(scores, { axis: -1 })
    using rowMinIdx = argmin(scores, { axis: -1 })
    assert.deepEqual(Array.from(rowMaxIdx.toTypedArray()), [1, 1])
    assert.deepEqual(Array.from(rowMinIdx.toTypedArray()), [0, 0])

    using keptMax = argmax(scores, { axis: 1, keepDims: true })
    assert.deepEqual(keptMax.shape, [2, 1])

    using flatMin = argmin(scores)
    assert.equal(flatMin.item(), 0)
  })
})
