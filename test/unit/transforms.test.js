import { describe, it, mock, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import driver from '../../driver.js'
import { DTYPE_TO_CODE } from '../../lib/dtype.js'
import {
  MLXError,
  ERR_CODES,
  zeros,
  ones,
  scalar,
  add,
  mul,
  sum,
  tidy
} from '../../index.js'
import {
  treeFlatten,
  treeUnflatten,
  treeMap,
  stopGradient,
  vjp,
  jvp,
  valueAndGrad,
  grad,
  checkpoint,
  compile,
  enableCompile,
  disableCompile,
  setCompileMode
} from '../../lib/transforms.js'

function installTransformsMock () {
  const handles = new Map()
  const vagClosures = new Map()
  const ckptClosures = new Map()
  const calls = []
  let nextId = 1

  const make = (shape, dtypeCode = DTYPE_TO_CODE.float32) => {
    const h = { id: nextId++ }
    handles.set(h, { alive: true, shape: [...shape], dtypeCode })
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

  const countAlive = () => [...handles.values()].filter(e => e.alive).length
  const countAliveVag = () => [...vagClosures.values()].filter(c => c.alive).length
  const countAliveCkpt = () => [...ckptClosures.values()].filter(c => c.alive).length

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

  mock.method(driver, 'zeros', (s, c) => make(Array.from(s), c))
  mock.method(driver, 'ones', (s, c) => make(Array.from(s), c))
  mock.method(driver, 'fromScalarFloat', (_v, c) => make([], c))
  mock.method(driver, 'fromScalarInt', (_v, c) => make([], c))
  mock.method(driver, 'fromScalarBool', (_v, c) => make([], c))

  mock.method(driver, 'stopGradient', h => {
    const e = live(h)
    calls.push({ op: 'stopGradient', shape: [...e.shape] })
    return make(e.shape, e.dtypeCode)
  })

  mock.method(driver, 'cloneArrayRef', h => {
    const e = live(h)
    return make(e.shape, e.dtypeCode)
  })

  mock.method(driver, 'reshape', (h, s) => {
    const e = live(h)
    const total = e.shape.reduce((a, b) => a * b, 1)
    const arr = Array.from(s)
    const negIdx = arr.indexOf(-1)
    if (negIdx !== -1) {
      const known = arr.reduce((a, b, idx) => (idx === negIdx ? a : a * b), 1)
      arr[negIdx] = total / known
    }
    return make(arr, e.dtypeCode)
  })

  for (const binOp of ['add', 'mul']) {
    mock.method(driver, binOp, (aH, bH) => {
      const aE = live(aH)
      const bE = live(bH)
      const outShape = aE.shape.length >= bE.shape.length ? aE.shape : bE.shape
      return make(outShape, aE.dtypeCode)
    })
  }

  mock.method(driver, 'sum', (aH, axes, keepDims) => {
    const aE = live(aH)
    if (!axes) return make(keepDims ? aE.shape.map(() => 1) : [], aE.dtypeCode)
    const set = new Set(Array.from(axes))
    const outShape = []
    for (let i = 0; i < aE.shape.length; i++) {
      if (set.has(i)) {
        if (keepDims) outShape.push(1)
      } else {
        outShape.push(aE.shape[i])
      }
    }
    return make(outShape, aE.dtypeCode)
  })

  // Simulate C Trampoline_InvokeJS: wrap tracer copies, invoke traceFn, copy outputs & free temp clones!
  const invokeSimulatedTrace = (traceFn, inputHandles) => {
    const tracerHandles = inputHandles.map(h => {
      const e = live(h)
      return make(e.shape, e.dtypeCode)
    })
    const clonedOutHandles = traceFn(tracerHandles)
    const finalOutputs = clonedOutHandles.map(ch => {
      const ce = live(ch)
      const outH = make(ce.shape, ce.dtypeCode)
      ce.alive = false // mirrors C DestroyArrayResource on temporary cloned handles
      return outH
    })
    return finalOutputs
  }

  mock.method(driver, 'vjp', (traceFn, primalHandles, cotanHandles) => {
    for (const h of cotanHandles) live(h)
    const outputs = invokeSimulatedTrace(traceFn, primalHandles)
    const vjps = primalHandles.map(pH => {
      const pE = live(pH)
      return make(pE.shape, pE.dtypeCode)
    })
    calls.push({ op: 'vjp', numPrimals: primalHandles.length, numOutputs: outputs.length })
    return { outputs, vjps }
  })

  mock.method(driver, 'jvp', (traceFn, primalHandles, tangentHandles) => {
    for (const h of tangentHandles) live(h)
    const outputs = invokeSimulatedTrace(traceFn, primalHandles)
    const jvps = outputs.map(oH => {
      const oE = live(oH)
      return make(oE.shape, oE.dtypeCode)
    })
    calls.push({ op: 'jvp', numPrimals: primalHandles.length, numOutputs: outputs.length })
    return { outputs, jvps }
  })

  mock.method(driver, 'valueAndGradNew', (traceFn, argnumsInt32) => {
    const vh = { vagId: nextId++ }
    vagClosures.set(vh, {
      alive: true,
      traceFn,
      argnums: Array.from(argnumsInt32)
    })
    calls.push({ op: 'valueAndGradNew', argnums: Array.from(argnumsInt32) })
    return vh
  })

  mock.method(driver, 'valueAndGradApply', (vh, inputHandles) => {
    const entry = vagClosures.get(vh)
    if (!entry || !entry.alive) {
      const err = new Error('Disposed valueAndGrad')
      err.code = 'MLX_ERR_DISPOSED'
      throw err
    }
    const values = invokeSimulatedTrace(entry.traceFn, inputHandles)
    const sortedArgs = [...entry.argnums].sort((a, b) => a - b)
    const grads = sortedArgs.map(idx => {
      const inE = live(inputHandles[idx])
      return make(inE.shape, inE.dtypeCode)
    })
    calls.push({ op: 'valueAndGradApply', inCount: inputHandles.length, gradCount: grads.length })
    return { values, grads }
  })

  mock.method(driver, 'freeValueAndGrad', vh => {
    const entry = vagClosures.get(vh)
    if (!entry || !entry.alive) return false
    entry.alive = false
    calls.push({ op: 'freeValueAndGrad' })
    return true
  })

  mock.method(driver, 'checkpointNew', traceFn => {
    const ch = { ckptId: nextId++ }
    ckptClosures.set(ch, { alive: true, kind: 'checkpoint', traceFn })
    calls.push({ op: 'checkpointNew' })
    return ch
  })

  mock.method(driver, 'compileNew', (traceFn, shapeless) => {
    const ch = { compileId: nextId++ }
    ckptClosures.set(ch, {
      alive: true,
      kind: 'compile',
      shapeless,
      traceFn,
      tapes: new Map()
    })
    calls.push({ op: 'compileNew', shapeless })
    return ch
  })

  mock.method(driver, 'enableCompile', () => {
    calls.push({ op: 'enableCompile' })
  })

  mock.method(driver, 'disableCompile', () => {
    calls.push({ op: 'disableCompile' })
  })

  mock.method(driver, 'setCompileMode', modeCode => {
    calls.push({ op: 'setCompileMode', modeCode })
  })

  mock.method(driver, 'closureApply', (ch, inputHandles) => {
    const entry = ckptClosures.get(ch)
    if (!entry || !entry.alive) {
      const err = new Error('Disposed closure')
      err.code = 'MLX_ERR_DISPOSED'
      throw err
    }
    if (entry.kind === 'compile') {
      const sig = entry.shapeless
        ? inputHandles.map(h => `${live(h).dtypeCode}:${live(h).shape.length}`).join('|')
        : inputHandles.map(h => `${live(h).dtypeCode}:${live(h).shape.join('x')}`).join('|')
      let tapeSpecs = entry.tapes.get(sig)
      if (!tapeSpecs) {
        const tracedOuts = invokeSimulatedTrace(entry.traceFn, inputHandles)
        tapeSpecs = tracedOuts.map((outH, idx) => {
          const outE = live(outH)
          const matchInIdx = inputHandles.findIndex(inH => {
            const inE = live(inH)
            return inE.dtypeCode === outE.dtypeCode &&
              inE.shape.length === outE.shape.length &&
              inE.shape.every((d, k) => d === outE.shape[k])
          })
          return {
            shape: [...outE.shape],
            dtypeCode: outE.dtypeCode,
            fromInputIdx: entry.shapeless ? matchInIdx : -1,
            outIdx: idx
          }
        })
        entry.tapes.set(sig, tapeSpecs)
        calls.push({ op: 'closureApply', kind: 'compile_trace', inCount: inputHandles.length, outCount: tracedOuts.length })
        return tracedOuts
      }
      // Simulate C++ CompileCache hit WITHOUT invoking JS traceFn!
      const replayed = tapeSpecs.map(spec => {
        const outShape = spec.fromInputIdx >= 0
          ? [...live(inputHandles[spec.fromInputIdx]).shape]
          : spec.shape
        return make(outShape, spec.dtypeCode)
      })
      calls.push({ op: 'closureApply', kind: 'compile_replay', inCount: inputHandles.length, outCount: replayed.length })
      return replayed
    }
    const outputs = invokeSimulatedTrace(entry.traceFn, inputHandles)
    calls.push({ op: 'closureApply', inCount: inputHandles.length, outCount: outputs.length })
    return outputs
  })

  mock.method(driver, 'freeClosure', ch => {
    const entry = ckptClosures.get(ch)
    if (!entry || !entry.alive) return false
    entry.alive = false
    calls.push({ op: 'freeClosure' })
    return true
  })

  return { handles, calls, countAlive, countAliveVag, countAliveCkpt }
}

describe('v0.4-m1 autograd, parameter trees & function transforms unit tests (mocked driver)', () => {
  afterEach(() => {
    mock.restoreAll()
  })

  it('flattens, unflattens, and maps arbitrarily nested parameter trees while rejecting circular or mismatched trees', () => {
    installTransformsMock()

    using a = zeros([4, 2])
    using b = ones([2, 4])
    using c = scalar(1.5)

    const params = {
      lora: { a, b },
      heads: [c],
      meta: { rank: 2, label: 'q_proj', mask: new Uint8Array([1, 0]) }
    }

    const { leaves, treedef } = treeFlatten(params)
    assert.equal(leaves.length, 3)
    assert.equal(treedef.numLeaves, 3)
    assert.equal(leaves[0], a)
    assert.equal(leaves[1], b)
    assert.equal(leaves[2], c)

    const rebuilt = treeUnflatten(treedef, leaves)
    assert.equal(rebuilt.lora.a, a)
    assert.equal(rebuilt.lora.b, b)
    assert.equal(rebuilt.heads[0], c)
    assert.equal(rebuilt.meta.rank, 2)
    assert.equal(rebuilt.meta.label, 'q_proj')

    // Multi-tree treeMap
    const mapped = treeMap((x, y) => add(x, y), params, rebuilt)
    assert.deepEqual(mapped.lora.a.shape, [4, 2])
    assert.deepEqual(mapped.lora.b.shape, [2, 4])
    assert.deepEqual(mapped.heads[0].shape, [])
    assert.equal(mapped.meta.rank, 2)
    mapped.lora.a.dispose()
    mapped.lora.b.dispose()
    mapped.heads[0].dispose()

    // Single-tree treeMap
    const singleMapped = treeMap(x => x.stopGradient(), { w: a })
    assert.deepEqual(singleMapped.w.shape, [4, 2])
    singleMapped.w.dispose()

    // Circular tree detection & error contracts
    const cyc = { a }
    cyc.self = cyc
    assert.throws(() => treeFlatten(cyc), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    const cycArr = [a]
    cycArr.push(cycArr)
    assert.throws(() => treeFlatten(cycArr), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => treeUnflatten({}, [a]), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => treeUnflatten(treedef, [a, b]), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => treeMap('bad', params), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => treeMap(x => x, { a }, { b }), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
  })

  it('routes stopGradient, vjp, and jvp (unary & array forms) with zero leaked trace handles and strict validation', () => {
    const { calls, countAlive } = installTransformsMock()

    using x = zeros([2, 3])
    using y = ones([2, 3])
    using v = ones([2, 3])
    const base = countAlive()

    using sg = stopGradient(x)
    assert.deepEqual(sg.shape, [2, 3])
    assert.equal(calls[calls.length - 1].op, 'stopGradient')

    // Unary vjp & jvp
    const [vjpOut, vjpGrad] = vjp(t => mul(t, y), x, v)
    assert.deepEqual(vjpOut.shape, [2, 3])
    assert.deepEqual(vjpGrad.shape, [2, 3])
    vjpOut.dispose()
    vjpGrad.dispose()

    const [jvpOut, jvpTan] = jvp(t => add(t, y), x, v)
    assert.deepEqual(jvpOut.shape, [2, 3])
    assert.deepEqual(jvpTan.shape, [2, 3])
    jvpOut.dispose()
    jvpTan.dispose()
    assert.equal(countAlive(), base + 1, 'unary vjp/jvp must leak zero trace intermediates')

    // Array vjp & jvp
    const [outsV, gradsV] = vjp((a, b) => [add(a, b), mul(a, b)], [x, y], [v, v])
    assert.equal(outsV.length, 2)
    assert.equal(gradsV.length, 2)
    for (const t of [...outsV, ...gradsV]) t.dispose()

    const [outsJ, tansJ] = jvp((a, b) => add(a, b), [x, y], [v, v])
    assert.equal(outsJ.length, 1)
    assert.equal(tansJ.length, 1)
    for (const t of [...outsJ, ...tansJ]) t.dispose()
    assert.equal(countAlive(), base + 1)

    // Validation errors
    using intT = zeros([2, 3], { dtype: 'int32' })
    using wrongShape = ones([3, 2])
    assert.throws(() => vjp('bad', x, v), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => jvp('bad', x, v), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => vjp(t => t, x, [v]), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => jvp(t => t, x, [v]), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => vjp(t => t, [], []), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => jvp(t => t, [x], [v, v]), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => jvp(t => t, x, wrongShape), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => vjp(t => t, x, wrongShape), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => vjp(t => [t, t], [x], [v]), err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH)
    assert.throws(() => vjp(t => t, intT, v), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE)
    assert.throws(() => vjp(() => 123, x, v), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE)
    assert.throws(() => vjp(() => [x], x, v), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE)
  })

  it('supports parameter trees, reversed multi-argnums, 0D scalar loss check, hasAux, and using disposal in valueAndGrad & grad', () => {
    const { countAlive, countAliveVag } = installTransformsMock()

    using loraA = zeros([8, 4])
    using loraB = ones([4, 8])
    using batchX = ones([2, 8])
    using tokenIds = zeros([2], { dtype: 'int32' }) // non-differentiated integer input allowed!
    const base = countAlive()

    // 1. Parameter tree + non-differentiated integer/float args + reusable cached handle inside tidy()
    const stepFn = valueAndGrad((params, x, ids) => {
      assert.equal(ids.dtype, 'int32')
      return sum(mul(x, add(params.loraA.reshape([1, -1]).sum(), params.loraB.sum())))
    })
    assert.equal(stepFn.disposed, false)
    assert.equal(stepFn.available, true)

    tidy(() => {
      const [loss, grads] = stepFn({ loraA, loraB }, batchX, tokenIds)
      assert.deepEqual(loss.shape, [])
      assert.deepEqual(grads.loraA.shape, [8, 4])
      assert.deepEqual(grads.loraB.shape, [4, 8])
    })
    assert.equal(stepFn.disposed, false, 'tidy() must NEVER auto-dispose valueAndGrad runner')
    assert.equal(countAlive(), base, 'tidy() must dispose returned loss and tree grads cleanly')
    assert.equal(countAliveVag(), 1)
    assert.equal(stepFn.dispose(), true)
    assert.equal(stepFn.dispose(), false)
    assert.equal(stepFn.disposed, true)
    assert.equal(countAliveVag(), 0)
    assert.throws(() => stepFn({ loraA, loraB }, batchX, tokenIds), err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED)

    // 2. Reversed multi-argnums [1, 0] preserves caller's requested gradient order
    {
      using multiGrad = grad((a, b) => add(sum(a), sum(b)), [1, 0])
      const [dB, dA] = multiGrad(loraA, batchX)
      assert.deepEqual(dB.shape, [2, 8])
      assert.deepEqual(dA.shape, [8, 4])
      dB.dispose()
      dA.dispose()
    }
    assert.equal(countAliveVag(), 0, 'using exit must dispose grad closure')
    assert.equal(countAlive(), base)

    // 3. hasAux: true on both valueAndGrad and grad (verifying grad disposes internal loss handle!)
    {
      using vagAux = valueAndGrad((p, x) => [sum(p.w), { pred: mul(x, 2), step: 1 }], { hasAux: true })
      const [[loss, aux], g] = vagAux({ w: loraA }, batchX)
      assert.deepEqual(loss.shape, [])
      assert.deepEqual(aux.pred.shape, [2, 8])
      assert.equal(aux.step, 1)
      assert.deepEqual(g.w.shape, [8, 4])
      loss.dispose()
      aux.pred.dispose()
      g.w.dispose()

      using gradAux = grad((p, x) => [sum(p.w), { pred: mul(x, 3) }], { argnums: 0, hasAux: true })
      const [gOnly, auxOnly] = gradAux({ w: loraA }, batchX)
      assert.deepEqual(gOnly.w.shape, [8, 4])
      assert.deepEqual(auxOnly.pred.shape, [2, 8])
      gOnly.w.dispose()
      auxOnly.pred.dispose()
    }
    assert.equal(countAlive(), base, 'grad() must never leak internal scalar loss handle')

    // 4. Error validation: non-0D loss, bad hasAux return, empty param tree, out-of-bounds/duplicate argnums
    using nonScalarGrad = grad(x => x) // returns [2, 8] instead of []!
    assert.throws(
      () => nonScalarGrad(batchX),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )

    using badAuxGrad = valueAndGrad(x => sum(x), { hasAux: true })
    assert.throws(
      () => badAuxGrad(batchX),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )

    using defaultGrad = grad(x => sum(x))
    assert.throws(() => defaultGrad(), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => defaultGrad({ empty: true }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE)
    assert.throws(() => defaultGrad(tokenIds), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_DTYPE)

    using oobGrad = grad(x => sum(x), 2)
    assert.throws(() => oobGrad(batchX), err => err instanceof MLXError && err.code === ERR_CODES.OUT_OF_BOUNDS)

    using dupGrad = grad((a, b) => add(sum(a), sum(b)), [0, -2])
    assert.throws(() => dupGrad(loraA, batchX), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)

    assert.throws(() => grad('not-fn'), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => valueAndGrad(x => sum(x), []), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => valueAndGrad(x => sum(x), 1.5), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    assert.throws(() => valueAndGrad(x => sum(x), { hasAux: 'yes' }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
  })

  it('manages checkpoint(fn) caching, static-arg calls, tree outputs, and using disposal cleanly', () => {
    const { calls, countAlive, countAliveCkpt } = installTransformsMock()

    using x = ones([4, 8])
    using w = zeros([8, 8])
    const base = countAlive()

    {
      using ckpt = checkpoint((inp, weight) => ({ h: add(inp, weight.sum()) }))
      const out1 = ckpt(x, w)
      const out2 = ckpt(x, w)
      assert.deepEqual(out1.h.shape, [4, 8])
      assert.deepEqual(out2.h.shape, [4, 8])
      assert.equal(countAliveCkpt(), 1, 'pure-tensor signature should reuse 1 cached checkpoint closure')
      out1.h.dispose()
      out2.h.dispose()

      // Non-tensor static argument path frees scoped closure immediately
      using ckptWithStatic = checkpoint((inp, scale) => mul(inp, scale))
      using s1 = ckptWithStatic(x, 2.0)
      using s2 = ckptWithStatic(x, 5.0)
      assert.deepEqual(s1.shape, [4, 8])
      assert.deepEqual(s2.shape, [4, 8])
      assert.ok(calls.some(c => c.op === 'checkpointNew'))
    }

    assert.equal(countAliveCkpt(), 0)
    assert.equal(countAlive(), base)

    const disposedCkpt = checkpoint(t => t)
    assert.equal(disposedCkpt.dispose(), true)
    assert.equal(disposedCkpt.dispose(), false)
    assert.throws(() => disposedCkpt(x), err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED)
    assert.throws(() => checkpoint('bad'), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
    using emptyArgCkpt = checkpoint(() => x)
    assert.throws(() => emptyArgCkpt(42), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE)
    using badRetCkpt = checkpoint(() => 42)
    assert.throws(() => badRetCkpt(x), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE)
  })

  it('caches outDef skeletons across C++ CompileCache replays, evicts failed first traces, and handles compile modes & disposal', () => {
    const { calls, countAlive, countAliveCkpt } = installTransformsMock()

    using loraA = zeros([8, 4])
    using loraB = ones([4, 8])
    using x4 = ones([4, 8])
    using x9 = ones([9, 8])
    using x17 = ones([17, 8])
    const base = countAlive()

    try {
      // 1. Fixed-shape C++ tape replay reconstructs [loss, { loraA, loraB }] without re-entering JS traceFn
      let traceCount = 0
      const compiledStep = compile((params, x) => {
        traceCount++
        const loss = sum(x)
        return [loss, { loraA: add(params.loraA, 1), loraB: mul(params.loraB, 2), tag: 'ok' }]
      })

      for (let i = 0; i < 4; i++) {
        tidy(() => {
          const [loss, nextP] = compiledStep({ loraA, loraB }, x4)
          assert.deepEqual(loss.shape, [])
          assert.deepEqual(nextP.loraA.shape, [8, 4])
          assert.deepEqual(nextP.loraB.shape, [4, 8])
          assert.equal(nextP.tag, 'ok')
        })
      }
      assert.equal(traceCount, 1, 'C++ tape replay must reuse cached outDef with traceCount === 1')
      assert.equal(compiledStep.disposed, false, 'tidy() must never auto-dispose compiledFn')
      assert.equal(countAlive(), base, 'tidy() must dispose all replayed output leaves')

      // New batch shape [9, 8] triggers 1 re-trace, then returning to [4, 8] replays from cache!
      tidy(() => {
        const [loss9, next9] = compiledStep({ loraA, loraB }, x9)
        assert.deepEqual(loss9.shape, [])
        assert.deepEqual(next9.loraA.shape, [8, 4])
      })
      assert.equal(traceCount, 2)
      tidy(() => {
        const [loss4Again] = compiledStep({ loraA, loraB }, x4)
        assert.deepEqual(loss4Again.shape, [])
      })
      assert.equal(traceCount, 2, 'returning to previously-traced shape must hit C++ CompileCache')

      // 2. Compile mode switches ('no_fuse', 'no_simplify', 'disabled', 'enabled') & multi-handle disposal
      setCompileMode('no_fuse')
      tidy(() => {
        compiledStep({ loraA, loraB }, x4)
      })
      assert.equal(traceCount, 3, 'switching compile mode must compile under a dedicated cache key')
      assert.equal(countAliveCkpt(), 2)

      disableCompile()
      tidy(() => {
        compiledStep({ loraA, loraB }, x4)
        compiledStep({ loraA, loraB }, x4)
      })
      assert.equal(traceCount, 5, 'disableCompile() must dynamically bypass compiled cache eagerly')

      setCompileMode('no_simplify')
      enableCompile()
      tidy(() => {
        compiledStep({ loraA, loraB }, x4)
      })
      assert.equal(traceCount, 5, 're-enabling compile hits existing enabled closure cache')

      // Dispose frees EVERY cached ClosureResource across modes and is idempotent
      assert.equal(compiledStep.dispose(), true)
      assert.equal(compiledStep.dispose(), false)
      assert.equal(compiledStep.disposed, true)
      assert.equal(countAliveCkpt(), 0, 'compiledStep.dispose() must free all cached ClosureResources')
      assert.throws(() => compiledStep({ loraA, loraB }, x4), err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED)

      // 3. { shapeless: true } replays across B = 4, 9, 17 with traceCount === 1
      let shapelessTraces = 0
      {
        using shapelessFn = compile(x => {
          shapelessTraces++
          return add(x, 1)
        }, { shapeless: true })

        for (const bx of [x4, x9, x17, x4]) {
          using y = shapelessFn(bx)
          assert.deepEqual(y.shape, bx.shape)
        }
        assert.equal(shapelessTraces, 1)
      }
      assert.equal(countAliveCkpt(), 0)

      // 4. First-trace throw evicts & frees failed cache entry so subsequent call traces cleanly
      let shouldFail = true
      let retryTraces = 0
      {
        using flakyCompiled = compile(x => {
          retryTraces++
          if (shouldFail) throw new RangeError('boom on first trace')
          return mul(x, 2)
        })

        assert.throws(
          () => flakyCompiled(x4),
          err => err instanceof RangeError && err.message === 'boom on first trace'
        )
        assert.equal(countAliveCkpt(), 0, 'failed first trace must evict and free its ClosureResource immediately')

        shouldFail = false
        using recovered = flakyCompiled(x4)
        assert.deepEqual(recovered.shape, [4, 8])
        assert.equal(retryTraces, 2)
      }

      // 5. Primitive vs non-primitive static arguments & validation contracts
      {
        let staticTraces = 0
        using withPrimStatic = compile((x, cfg) => {
          staticTraces++
          return mul(x, cfg.scale)
        })
        using a1 = withPrimStatic(x4, { scale: 2, flag: true, tag: null, big: 1n, u: undefined, negZero: -0 })
        using a2 = withPrimStatic(x4, { scale: 2, flag: true, tag: null, big: 1n, u: undefined, negZero: -0 })
        assert.equal(staticTraces, 1, 'matching primitive statics reuse compiled closure')
        using a3 = withPrimStatic(x4, { scale: 3, flag: true, tag: null, big: 1n, u: undefined, negZero: 0 })
        assert.equal(staticTraces, 2, 'changed primitive static compiles distinct constant graph')
        assert.deepEqual(a1.shape, [4, 8])
        assert.deepEqual(a2.shape, [4, 8])
        assert.deepEqual(a3.shape, [4, 8])

        // Unserializable static object falls back to scoped uncached closure freed immediately
        using withObjStatic = compile((x, buf) => {
          assert.equal(buf.byteLength, 2)
          return add(x, 1)
        })
        using b1 = withObjStatic(x4, new Uint8Array([1, 2]))
        assert.deepEqual(b1.shape, [4, 8])
      }
      assert.equal(countAliveCkpt(), 0)
      assert.equal(countAlive(), base)

      assert.throws(() => compile('not-fn'), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => compile(x => x, 'bad'), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => compile(x => x, { shapeless: 1 }), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => setCompileMode('turbo'), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
      assert.throws(() => setCompileMode(3), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG)
      using noInCompiled = compile(() => x4)
      assert.throws(() => noInCompiled(123), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE)
      using noOutCompiled = compile(() => ({ ok: true }))
      assert.throws(() => noOutCompiled(x4), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE)
      disableCompile()
      assert.throws(() => noOutCompiled(x4), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE)
      enableCompile()
      assert.ok(calls.some(c => c.op === 'setCompileMode'))
    } finally {
      enableCompile()
    }
  })
})
