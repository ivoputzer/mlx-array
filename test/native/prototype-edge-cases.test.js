import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import util from 'node:util'
import {
  isMetalAvailable,
  memorySnapshot,
  clearCache,
  tidy,
  array,
  zeros,
  cosineSimilarity,
  prepareImageTensor,
  upsampleNearest2d,
  fft2,
  grad
} from '../../index.js'

const hasMetal = isMetalAvailable()

describe('v0.6 native Apple Silicon Metal GPU prototype methods & edge cases', { skip: !hasMetal }, () => {
  it('executes chainable MLXArray.prototype methods, inspect, and TypedArray coercions on Metal GPU with 0 B leak', () => {
    clearCache()
    const baseActive = memorySnapshot().active

    tidy(() => {
      const a = array(new Float16Array([1, 2, 3, 4]), [2, 2])
      assert.equal(a.dtype, 'float16')
      assert.match(util.inspect(a), /MLXArray\(shape=\[2, 2\], dtype=float16\)/)

      const out = a
        .astype('float32')
        .add(1)
        .sub(0.5)
        .mul(2)
        .div(2)
        .pow(1)
        .abs()
        .sqrt()
        .square()
        .T
        .contiguous()
        .clip(0, 10)
      assert.deepEqual(out.shape, [2, 2])
      assert.equal(out.sum().ndim, 0)
      assert.equal(out.mean().ndim, 0)
      assert.equal(out.min().ndim, 0)
      assert.equal(out.max().ndim, 0)
    })

    clearCache()
    assert.equal(memorySnapshot().active, baseActive)
  })

  it('executes prepareImageTensor (RGBA Uint8ClampedArray & layouts), 2D-vs-1D cosineSimilarity, upsample scale=1, fft2, and nested grad unwind on Metal', () => {
    clearCache()
    const baseActive = memorySnapshot().active

    tidy(() => {
      const rgba = new Uint8ClampedArray([
        255, 0, 0, 255,
        0, 255, 0, 255,
        0, 0, 255, 255,
        255, 255, 255, 255
      ])
      const chw = prepareImageTensor(rgba, { width: 2, height: 2, channels: 3, layout: 'CHW', mean: null, std: null })
      assert.deepEqual(chw.shape, [3, 2, 2])

      const hwc = prepareImageTensor(rgba, { width: 2, height: 2, channels: 4, layout: 'HWC', mean: null, std: null })
      assert.deepEqual(hwc.shape, [2, 2, 4])

      const queries = array([[1, 0], [0, 1]])
      const vec = array([1, 0])
      const sim = cosineSimilarity(queries, vec)
      assert.deepEqual(sim.shape, [2])
      assert.ok(Math.abs(sim.toFloat32Array()[0] - 1) < 1e-5)

      const img = zeros([1, 2, 2, 3])
      const up1 = upsampleNearest2d(img, { scaleFactor: 1 })
      assert.deepEqual(up1.shape, [1, 2, 2, 3])
    })

    const img2d = array([[1, 2], [3, 4]])
    const freq = fft2({ real: img2d })
    img2d.dispose()
    freq.real.dispose()
    assert.equal(freq.dispose(), true)
    assert.equal(freq.dispose(), false)

    const customErr = new RangeError('nested native autograd abort')
    const x = array(2.0)
    using outer = grad(v => grad(() => { throw customErr })(v))
    assert.throws(() => outer(x), err => err === customErr)
    x.dispose()

    clearCache()
    assert.equal(memorySnapshot().active, baseActive)
  })
})
