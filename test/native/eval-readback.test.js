import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  isMetalAvailable,
  array,
  scalar,
  zeros,
  ones,
  arange,
  linspace,
  eye,
  evalSync,
  evalAsync
} from '../../index.js'

describe('native Metal evaluation & contiguous TypedArray readback', { skip: !isMetalAvailable() }, () => {
  it('round-trips exact values across bool, 8/16/32-bit signed & unsigned ints, int64 BigInt, and float32', () => {
    using b = array([[true, false, true], [false, true, false]])
    assert.deepEqual(Array.from(b.toTypedArray()), [1, 0, 1, 0, 1, 0])
    assert.deepEqual(b.toArray(), [[true, false, true], [false, true, false]])

    using u8 = array(new Uint8Array([0, 128, 255]), [3])
    assert.ok(u8.toTypedArray() instanceof Uint8Array)
    assert.deepEqual(Array.from(u8.toTypedArray()), [0, 128, 255])

    using i8 = array(new Int8Array([-128, 0, 127]), [3])
    assert.ok(i8.toTypedArray() instanceof Int8Array)
    assert.deepEqual(Array.from(i8.toTypedArray()), [-128, 0, 127])

    using u16 = array(new Uint16Array([0, 32768, 65535]), [3])
    assert.ok(u16.toTypedArray() instanceof Uint16Array)
    assert.deepEqual(Array.from(u16.toTypedArray()), [0, 32768, 65535])

    using i16 = array(new Int16Array([-32768, 0, 32767]), [3])
    assert.ok(i16.toTypedArray() instanceof Int16Array)
    assert.deepEqual(Array.from(i16.toTypedArray()), [-32768, 0, 32767])

    using i32 = array(new Int32Array([-2147483648, -1, 0, 42, 2147483647]), [5])
    assert.ok(i32.toTypedArray() instanceof Int32Array)
    assert.deepEqual(Array.from(i32.toTypedArray()), [-2147483648, -1, 0, 42, 2147483647])

    using u32 = array(new Uint32Array([0, 1, 4294967295]), [3])
    assert.ok(u32.toTypedArray() instanceof Uint32Array)
    assert.deepEqual(Array.from(u32.toTypedArray()), [0, 1, 4294967295])

    // Large 64-bit integers well outside JS Number.MAX_SAFE_INTEGER
    const bigVals = [-9223372036854775807n, -9007199254740993n, 0n, 9007199254740993n, 9223372036854775806n]
    using i64 = array(new BigInt64Array(bigVals), [5])
    assert.ok(i64.toTypedArray() instanceof BigInt64Array)
    assert.deepEqual(Array.from(i64.toTypedArray()), bigVals)
    assert.deepEqual(i64.toArray(), bigVals)

    using sBig = scalar(9007199254740999n)
    assert.equal(sBig.item(), 9007199254740999n)

    using f32 = array(new Float32Array([0.25, -1.5, 3.75, 100.0]), [2, 2])
    assert.ok(f32.toTypedArray() instanceof Float32Array)
    assert.deepEqual(f32.toArray(), [[0.25, -1.5], [3.75, 100.0]])
  })

  it('casts float16 and bfloat16 tensors on Metal GPU cleanly via toFloat32Array(), toArray(), and item()', () => {
    using f16 = array([0.5, -1.25, 3.0], [3], { dtype: 'float16' })
    const rawF16 = f16.toTypedArray()
    assert.ok(rawF16 instanceof Uint16Array)
    assert.equal(rawF16.length, 3)
    assert.deepEqual(Array.from(f16.toFloat32Array()), [0.5, -1.25, 3.0])
    assert.deepEqual(f16.toArray(), [0.5, -1.25, 3.0])

    // Raw 16-bit Uint16Array bit preservation round-trip
    using f16FromRaw = array(rawF16, [3], { dtype: 'float16' })
    assert.deepEqual(Array.from(f16FromRaw.toFloat32Array()), [0.5, -1.25, 3.0])

    using bf16 = array([0.5, -1.25, 3.0], [3], { dtype: 'bfloat16' })
    const rawBf16 = bf16.toTypedArray()
    assert.ok(rawBf16 instanceof Uint16Array)
    assert.deepEqual(Array.from(bf16.toFloat32Array()), [0.5, -1.25, 3.0])
    assert.deepEqual(bf16.toArray(), [0.5, -1.25, 3.0])

    using bf16Scalar = scalar(-2.5, { dtype: 'bfloat16' })
    assert.equal(bf16Scalar.item(), -2.5)
  })

  it('evaluates lazy generators (arange, linspace, eye, zeros, ones) accurately via evalSync and readback', () => {
    using r = arange(0, 10, 2, { dtype: 'int32' })
    using l = linspace(0, 1, 5)
    using idMat = eye(3)
    evalSync(r, l, idMat)

    assert.deepEqual(r.toArray(), [0, 2, 4, 6, 8])
    assert.deepEqual(l.toArray(), [0, 0.25, 0.5, 0.75, 1])
    assert.deepEqual(idMat.toArray(), [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1]
    ])

    using empty = zeros([0, 8])
    assert.equal(empty.toTypedArray().length, 0)
    assert.deepEqual(empty.toArray(), [])
  })

  it('isolates Unified Memory buffers from input and output TypedArray mutations', () => {
    const src = new Float32Array([10, 20, 30, 40])
    using a = array(src, [4])

    // Mutate caller's input buffer BEFORE evaluating/reading back `a`
    src[0] = 9999
    src[3] = -9999

    const out1 = a.toTypedArray()
    assert.deepEqual(Array.from(out1), [10, 20, 30, 40])

    // Mutate caller's output buffer and confirm `a` remains intact
    out1[1] = 8888
    const out2 = a.toTypedArray()
    assert.deepEqual(Array.from(out2), [10, 20, 30, 40])
  })

  it('survives immediate in-flight .dispose() while evalAsync executes on libuv worker thread', async () => {
    const lazyExpr = linspace(0, 1000, 1_000_000).astype('float16').astype('float32')
    const p = evalAsync(lazyExpr)
    // Dispose JS handle immediately while background worker holds MLX refcount
    assert.equal(lazyExpr.dispose(), true)
    await assert.doesNotReject(() => p)
  })

  it('runs concurrent Promise.all(evalAsync) workloads without blocking V8 event loop ticks', async () => {
    using t1 = linspace(0, 100, 500_000).astype('float16').astype('float32')
    using t2 = ones([512, 512], { dtype: 'float16' }).astype('float32')
    using t3 = arange(0, 500_000, 1, { dtype: 'float32' })

    let eventLoopTicks = 0
    let keepTicking = true
    const pump = () => {
      if (!keepTicking) return
      eventLoopTicks++
      setImmediate(pump)
    }
    setImmediate(pump)

    try {
      await Promise.all([
        evalAsync(t1),
        evalAsync(t2),
        evalAsync(t3)
      ])
    } finally {
      keepTicking = false
    }

    assert.ok(eventLoopTicks > 0, 'Expected V8 event loop to tick while evalAsync ran off-thread')
    assert.equal(t1.toTypedArray()[0], 0)
    assert.equal(t2.toTypedArray()[0], 1)
    assert.equal(t3.toTypedArray()[42], 42)
  })
})
