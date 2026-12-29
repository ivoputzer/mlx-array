import { mock } from 'node:test'
import driver from '../../driver.js'
import { DTYPE_TO_CODE } from '../../lib/dtype.js'

const BINARY_DRIVER_OPS = [
  'add', 'sub', 'mul', 'div', 'pow', 'minimum', 'maximum',
  'equal', 'notEqual', 'less', 'lessEqual', 'greater', 'greaterEqual', 'atan2'
]

const UNARY_DRIVER_OPS = [
  'neg', 'abs', 'sqrt', 'rsqrt', 'square', 'exp', 'log', 'log1p', 'expm1',
  'sin', 'cos', 'floor', 'ceil', 'sign', 'isnan', 'isinf', 'isfinite', 'round',
  'sigmoid', 'tanh', 'erf', 'contiguous'
]

export function installCoreDriverMocks (defaultShape = [2, 2]) {
  const freed = new Set()
  let nextId = 1
  const makeHandle = (shape = defaultShape, dtypeCode = DTYPE_TO_CODE.float32, data = null) => ({
    id: nextId++,
    shape,
    dtypeCode,
    data
  })

  mock.method(driver, 'freeArray', h => {
    if (freed.has(h)) return false
    freed.add(h)
    return true
  })
  mock.method(driver, 'cloneArrayRef', h => makeHandle(h.shape, h.dtypeCode, h.data))
  mock.method(driver, 'arrayShape', h => [...h.shape])
  mock.method(driver, 'arrayDtype', h => h.dtypeCode)
  mock.method(driver, 'arraySize', h => h.shape.reduce((a, b) => a * b, 1))
  mock.method(driver, 'arrayItemsize', () => 4)
  mock.method(driver, 'arrayNbytes', h => h.shape.reduce((a, b) => a * b, 1) * 4)
  mock.method(driver, 'astype', (h, code) => makeHandle(h.shape, code, h.data))
  mock.method(driver, 'fromTypedArray', (view, shapeInt32, _srcCode, targetCode) =>
    makeHandle(Array.from(shapeInt32), targetCode, view)
  )
  mock.method(driver, 'fromScalarBool', (v, code) => makeHandle([], code, Uint8Array.of(v ? 1 : 0)))
  mock.method(driver, 'fromScalarInt', (v, code) => makeHandle([], code, Int32Array.of(v)))
  mock.method(driver, 'fromScalarFloat', (v, code) => makeHandle([], code, Float32Array.of(v)))
  mock.method(driver, 'zeros', (shapeInt32, code) => makeHandle(Array.from(shapeInt32), code))
  mock.method(driver, 'ones', (shapeInt32, code) => makeHandle(Array.from(shapeInt32), code))
  mock.method(driver, 'full', (shapeInt32, _valRef, code) => makeHandle(Array.from(shapeInt32), code))
  mock.method(driver, 'arange', (_start, stop, _step, code) => makeHandle([stop], code))
  mock.method(driver, 'linspace', (_start, _stop, num, code) => makeHandle([num], code))
  mock.method(driver, 'eye', (n, m, _k, code) => makeHandle([n, m], code))
  mock.method(driver, 'allocateAlignedBuffer', len => ({ buffer: new ArrayBuffer(len), isPageAligned: true }))
  mock.method(driver, 'fromBufferZeroCopy', (_view, shapeInt32, code) => ({
    handle: makeHandle(Array.from(shapeInt32), code),
    isZeroCopy: true
  }))

  mock.method(driver, 'reshape', (_r, shapeInt32) => makeHandle(Array.from(shapeInt32)))
  mock.method(driver, 'transpose', (h, axes) => {
    const perm = axes ? Array.from(axes) : h.shape.map((_, i) => h.shape.length - 1 - i)
    return makeHandle(perm.map(i => h.shape[i]), h.dtypeCode)
  })
  mock.method(driver, 'broadcastTo', (_h, shapeInt32) => makeHandle(Array.from(shapeInt32)))

  for (const key of BINARY_DRIVER_OPS) {
    mock.method(driver, key, (a, b) => makeHandle(a.shape.length >= b.shape.length ? a.shape : b.shape, a.dtypeCode))
  }
  for (const key of UNARY_DRIVER_OPS) {
    mock.method(driver, key, h => makeHandle(h.shape, h.dtypeCode))
  }
  mock.method(driver, 'where', (_c, x, y) => makeHandle(x.shape.length ? x.shape : y.shape, y.dtypeCode))
  mock.method(driver, 'clip', h => makeHandle(h.shape, h.dtypeCode))

  return {
    freed,
    makeHandle,
    allocId: () => nextId++
  }
}
