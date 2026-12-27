import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  DType,
  MLXError,
  ERR_CODES,
  isMetalAvailable,
  memorySnapshot,
  clearCache,
  tidy,
  array,
  scalar,
  zeros,
  ones,
  full,
  arange,
  linspace,
  eye
} from '../../index.js'

const EXPECTED_ITEMSIZES = {
  bool: 1,
  uint8: 1,
  uint16: 2,
  uint32: 4,
  int8: 1,
  int16: 2,
  int32: 4,
  int64: 8,
  float16: 2,
  bfloat16: 2,
  float32: 4
}

describe('native tensor creation & memory lifecycle on Apple Silicon Metal', { skip: !isMetalAvailable() }, () => {
  it('constructs tensors across all 11 supported DTypes with exact shape, size, itemsize, and nbytes', () => {
    for (const [dtype, expectedItemsize] of Object.entries(EXPECTED_ITEMSIZES)) {
      using z = zeros([3, 4], { dtype })
      assert.deepEqual(z.shape, [3, 4])
      assert.equal(z.ndim, 2)
      assert.equal(z.size, 12)
      assert.equal(z.dtype, dtype)
      assert.equal(z.itemsize, expectedItemsize)
      assert.equal(z.nbytes, 12 * expectedItemsize)
    }

    using bArr = array([[true, false], [false, true]])
    assert.equal(bArr.dtype, DType.bool)
    assert.equal(bArr.nbytes, 4)

    using i64Arr = array(new BigInt64Array([1n, -2n, 9007199254740993n]), [3])
    assert.equal(i64Arr.dtype, DType.int64)
    assert.equal(i64Arr.nbytes, 24)

    using f16Arr = array([0.5, -1.25, 2.0, 4.0], [2, 2], { dtype: 'float16' })
    assert.equal(f16Arr.dtype, DType.float16)
    assert.equal(f16Arr.nbytes, 8)

    using bf16Arr = array([0.5, -1.25, 2.0, 4.0], [2, 2], { dtype: 'bfloat16' })
    assert.equal(bf16Arr.dtype, DType.bfloat16)
    assert.equal(bf16Arr.nbytes, 8)
  })

  it('supports 0D scalars and 0-element empty tensors cleanly', () => {
    using s = scalar(3.14, { dtype: 'float32' })
    assert.deepEqual(s.shape, [])
    assert.equal(s.ndim, 0)
    assert.equal(s.size, 1)
    assert.equal(s.nbytes, 4)

    using emptyZeros = zeros([0, 128])
    assert.deepEqual(emptyZeros.shape, [0, 128])
    assert.equal(emptyZeros.ndim, 2)
    assert.equal(emptyZeros.size, 0)
    assert.equal(emptyZeros.nbytes, 0)

    using emptyFromTa = array(new Float32Array(0), [0, 4])
    assert.deepEqual(emptyFromTa.shape, [0, 4])
    assert.equal(emptyFromTa.size, 0)
    assert.equal(emptyFromTa.nbytes, 0)
  })

  it('creates ones, full, arange, linspace, and eye tensors with expected metadata', () => {
    using o = ones([2, 5], { dtype: 'int16' })
    assert.deepEqual(o.shape, [2, 5])
    assert.equal(o.dtype, 'int16')
    assert.equal(o.nbytes, 20)

    using f = full([4, 3], 42, { dtype: 'int32' })
    assert.deepEqual(f.shape, [4, 3])
    assert.equal(f.dtype, 'int32')

    using r = arange(0, 10, 2, { dtype: 'int32' })
    assert.deepEqual(r.shape, [5])
    assert.equal(r.dtype, 'int32')

    using l = linspace(0, 1, 25, { dtype: 'float32' })
    assert.deepEqual(l.shape, [25])
    assert.equal(l.nbytes, 100)

    using e = eye(4, 6, 0, { dtype: 'float16' })
    assert.deepEqual(e.shape, [4, 6])
    assert.equal(e.dtype, 'float16')
  })

  it('tombstones disposed tensors and never leaks active Unified Memory across 5,000 allocations', () => {
    const t = array(new Float32Array(16), [4, 4])
    assert.equal(t.dispose(), true)
    assert.equal(t.dispose(), false)
    assert.throws(
      () => t.shape,
      err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
    )

    // Warm up allocator once, then capture baseline active memory
    const warm = array(new Float32Array(256 * 256), [256, 256])
    warm.dispose()
    clearCache()

    const baselineActive = memorySnapshot().active
    const backing = new Float32Array(256 * 256) // 256 KB per tensor -> 1.25 GB total churn

    for (let i = 0; i < 5000; i++) {
      tidy(() => {
        const a = array(backing, [256, 256])
        const b = zeros([256, 256])
        assert.equal(a.nbytes, 262144)
        assert.equal(b.nbytes, 262144)
      })
    }

    clearCache()
    const afterActive = memorySnapshot().active
    assert.equal(
      afterActive,
      baselineActive,
      `Expected active Unified Memory to return to ${baselineActive} B, got ${afterActive} B`
    )
  })
})
