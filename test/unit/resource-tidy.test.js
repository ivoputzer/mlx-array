import { describe, it, mock, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import driver from '../../driver.js'
import { DTYPE_ITEMSIZE, DTYPE_TO_CODE } from '../../lib/dtype.js'
import {
  MLXResource,
  MLXArray,
  MLXError,
  ERR_CODES,
  tidy,
  keep,
  zeros,
  ones
} from '../../index.js'

const CODE_TO_ITEMSIZE = Object.fromEntries(
  Object.entries(DTYPE_TO_CODE).map(([name, code]) => [code, DTYPE_ITEMSIZE[name]])
)

function installMockArrayDriver () {
  const store = new Map()
  let nextId = 1

  const makeHandle = (shape, dtypeCode) => {
    const dims = Array.from(shape)
    const size = dims.reduce((a, b) => a * b, 1)
    const itemsize = CODE_TO_ITEMSIZE[dtypeCode] ?? 4
    const handle = { id: nextId++ }
    store.set(handle, {
      alive: true,
      shape: dims,
      dtypeCode,
      size,
      itemsize,
      nbytes: size * itemsize
    })
    return handle
  }

  const getEntry = handle => {
    const entry = store.get(handle)
    if (!entry) {
      const err = new Error('Invalid resource')
      err.code = 'MLX_ERR_INVALID_RESOURCE'
      throw err
    }
    if (!entry.alive) {
      const err = new Error('Disposed resource')
      err.code = 'MLX_ERR_DISPOSED'
      throw err
    }
    return entry
  }

  const freeSpy = mock.method(driver, 'freeArray', handle => {
    const entry = store.get(handle)
    if (!entry || !entry.alive) return false
    entry.alive = false
    return true
  })

  mock.method(driver, 'arrayShape', h => [...getEntry(h).shape])
  mock.method(driver, 'arrayDtype', h => getEntry(h).dtypeCode)
  mock.method(driver, 'arraySize', h => getEntry(h).size)
  mock.method(driver, 'arrayItemsize', h => getEntry(h).itemsize)
  mock.method(driver, 'arrayNbytes', h => getEntry(h).nbytes)
  mock.method(driver, 'zeros', (shape, code) => makeHandle(shape, code))
  mock.method(driver, 'ones', (shape, code) => makeHandle(shape, code))

  return { store, freeSpy }
}

describe('MLXResource, MLXArray lifecycle & tidy() scoping (mocked driver)', () => {
  afterEach(() => {
    mock.restoreAll()
  })

  it('rejects null/undefined pointers in MLXResource and supports idempotent dispose + using', () => {
    const { freeSpy } = installMockArrayDriver()

    assert.throws(
      () => new MLXResource(null),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE
    )
    assert.throws(
      () => new MLXArray(undefined),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE
    )

    let blockTensor
    {
      using t = zeros([2, 3])
      blockTensor = t
      assert.equal(t.available, true)
      assert.deepEqual(t.shape, [2, 3])
      assert.equal(t.ndim, 2)
      assert.equal(t.size, 6)
      assert.equal(t.itemsize, 4)
      assert.equal(t.nbytes, 24)
      assert.equal(t.dtype, 'float32')
      assert.equal(t.toString(), 'MLXArray(shape=[2, 3], dtype=float32)')
    }

    assert.equal(blockTensor.available, false)
    assert.equal(blockTensor.dispose(), false)
    assert.equal(freeSpy.mock.callCount(), 1)
    assert.equal(blockTensor.toString(), 'MLXArray(<disposed>)')
  })

  it('throws MLX_ERR_DISPOSED when reading metadata getters on a disposed MLXArray', () => {
    installMockArrayDriver()
    const a = ones([4, 8])
    assert.equal(a.dispose(), true)

    for (const getter of ['shape', 'ndim', 'dtype', 'size', 'itemsize', 'nbytes']) {
      assert.throws(
        () => a[getter],
        err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED,
        `Expected .${getter} on disposed MLXArray to throw MLX_ERR_DISPOSED`
      )
    }
  })

  it('disposes intermediate tensors inside tidy() while preserving direct returned tensor', () => {
    const { freeSpy } = installMockArrayDriver()
    let i1, i2, i3

    const out = tidy(() => {
      i1 = zeros([4])
      i2 = ones([4])
      i3 = zeros([4])
      return ones([2, 2])
    })

    assert.equal(i1.available, false)
    assert.equal(i2.available, false)
    assert.equal(i3.available, false)
    assert.equal(out.available, true)
    assert.equal(freeSpy.mock.callCount(), 3)

    out.dispose()
    assert.equal(freeSpy.mock.callCount(), 4)
  })

  it('preserves tensors returned inside nested objects, arrays, Maps, Sets, and circular containers', () => {
    installMockArrayDriver()
    let leakedCandidate

    const bundle = tidy(() => {
      const logits = zeros([2, 10])
      const a = ones([2, 4])
      const b = zeros([2, 4])
      const map = new Map([['k', ones([1])]])
      const set = new Set([zeros([1])])
      leakedCandidate = ones([99])

      const res = { logits, hidden: [a, b], map, set }
      res.self = res // circular plain object reference safety
      return res
    })

    assert.equal(leakedCandidate.available, false)
    assert.equal(bundle.logits.available, true)
    assert.equal(bundle.hidden[0].available, true)
    assert.equal(bundle.hidden[1].available, true)
    assert.equal(bundle.map.get('k').available, true)
    const [setItem] = bundle.set
    assert.equal(setItem.available, true)

    bundle.logits.dispose()
    bundle.hidden[0].dispose()
    bundle.hidden[1].dispose()
    bundle.map.get('k').dispose()
    setItem.dispose()
  })

  it('promotes inner tidy() return values to outer tidy() scope and disposes outer intermediates', () => {
    installMockArrayDriver()
    let innerTemp, innerEscaped, outerTemp

    const finalOut = tidy(() => {
      outerTemp = zeros([8])
      innerEscaped = tidy(() => {
        innerTemp = ones([8])
        return zeros([4])
      })
      assert.equal(innerTemp.available, false)
      assert.equal(innerEscaped.available, true)
      return ones([2])
    })

    // innerEscaped was NOT returned from the outer tidy, so outer tidy must dispose it!
    assert.equal(outerTemp.available, false)
    assert.equal(innerEscaped.available, false)
    assert.equal(finalOut.available, true)
    finalOut.dispose()
  })

  it('protects keep() tensors from disposal inside tidy()', () => {
    installMockArrayDriver()
    let keptTensor, tempTensor

    const returned = tidy(() => {
      keptTensor = keep(zeros([3, 3]))
      tempTensor = ones([3, 3])
      return zeros([1])
    })

    assert.equal(tempTensor.available, false)
    assert.equal(keptTensor.available, true)
    assert.equal(returned.available, true)

    keptTensor.dispose()
    returned.dispose()

    assert.throws(
      () => keep({}),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE
    )
  })

  it('disposes all tensors created inside tidy() when callback throws or returns a Promise', () => {
    const { freeSpy } = installMockArrayDriver()
    let createdBeforeThrow

    assert.throws(
      () => tidy(() => {
        createdBeforeThrow = zeros([4])
        throw new Error('boom')
      }),
      /boom/
    )
    assert.equal(createdBeforeThrow.available, false)
    assert.equal(freeSpy.mock.callCount(), 1)

    let createdInAsync
    assert.throws(
      () => tidy(async () => {
        createdInAsync = ones([4])
        return createdInAsync
      }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.equal(createdInAsync.available, false)
    assert.equal(freeSpy.mock.callCount(), 2)
  })
})
