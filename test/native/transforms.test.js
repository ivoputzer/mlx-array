import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  MLXError,
  ERR_CODES,
  isMetalAvailable,
  memorySnapshot,
  clearCache,
  tidy,
  disposeAll,
  evalSync,
  evalAsync,
  array,
  scalar,
  zeros,
  randomKey,
  randomSplit,
  randomNormal,
  add,
  sub,
  mul,
  div,
  pow,
  sqrt,
  sin,
  cos,
  square,
  sum,
  mean,
  matmul,
  dot,
  silu,
  gelu,
  quantize,
  quantizedMatmul,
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
} from '../../index.js'

function assertAllClose (actual, expected, atol = 1e-4, label = '') {
  assert.equal(actual.length, expected.length, `${label} length mismatch`)
  for (let i = 0; i < actual.length; i++) {
    assert.equal(Number.isNaN(actual[i]), false, `${label} unexpected NaN at index ${i}`)
    const diff = Math.abs(actual[i] - expected[i])
    assert.ok(
      diff <= atol,
      `${label} mismatch at index ${i}: actual=${actual[i]} vs expected=${expected[i]} (diff=${diff}, atol=${atol})`
    )
  }
}

describe('native Apple Silicon Metal autograd, parameter trees & function transforms (v0.4-m1)', { skip: !isMetalAvailable() }, () => {
  it('matches analytical gradients across grad, valueAndGrad, higher-order grad(grad), stopGradient, trees, and hasAux', () => {
    // 1. Analytical scalar + vector + higher-order second derivative grad(grad(x^3)) = 6x
    using xScalar = scalar(2.0)
    using dCube1 = grad(x => mul(x, mul(x, x)))
    using dCube2 = grad(x => dCube1(x))
    using g1 = dCube1(xScalar)
    using g2 = dCube2(xScalar)
    assertAllClose([g1.item()], [12.0], 1e-5, 'd/dx(x^3) at x=2')
    assertAllClose([g2.item()], [12.0], 1e-5, 'd^2/dx^2(x^3) at x=2')

    // Closed-over outer constant tensor must NOT be disposed when returned from traced function!
    using outerConst = scalar(7.5)
    {
      using constGradFn = grad(() => outerConst)
      using zeroG = constGradFn(xScalar)
      assert.equal(zeroG.item(), 0.0)
    }
    assert.equal(outerConst.available, true, 'closed-over outer tensor must remain alive after trace')
    assert.equal(outerConst.item(), 7.5)

    // 2. Multi-arg argnums [0, 1] and reversed [1, 0] + stopGradient freezing a branch
    using w = array([[1.0, 2.0], [3.0, 4.0]])
    using x = array([[0.5, -1.0], [2.0, 1.5]])
    using frozenBias = array([10.0, -20.0])

    // f(w, x, b) = sum((x @ w + stopGradient(b))^2)
    // Let r = x @ w + b; df/dw = 2 * x^T @ r; df/dx = 2 * r @ w^T; df/db = 0 (blocked by stopGradient!)
    using vagMulti = valueAndGrad((wArg, xArg, bArg) => {
      const pred = add(matmul(xArg, wArg), stopGradient(bArg))
      return sum(square(pred))
    }, { argnums: [0, 1, 2] })

    const [lossVal, [dW, dX, dB]] = vagMulti(w, x, frozenBias)
    try {
      using refPred = add(matmul(x, w), frozenBias)
      using refDw = mul(2.0, matmul(x.T, refPred))
      using refDx = mul(2.0, matmul(refPred, w.T))
      assertAllClose([lossVal.item()], [sum(square(refPred)).item()], 1e-4, 'loss parity')
      assertAllClose(Array.from(dW.toTypedArray()), Array.from(refDw.toTypedArray()), 1e-4, 'dW parity')
      assertAllClose(Array.from(dX.toTypedArray()), Array.from(refDx.toTypedArray()), 1e-4, 'dX parity')
      assertAllClose(Array.from(dB.toTypedArray()), [0.0, 0.0], 0, 'stopGradient dB === 0')

      // Reversed argnums [1, 0]
      using revGrad = grad((wArg, xArg) => sum(square(add(matmul(xArg, wArg), frozenBias))), [1, 0])
      const [revDx, revDw] = revGrad(w, x)
      try {
        assertAllClose(Array.from(revDx.toTypedArray()), Array.from(refDx.toTypedArray()), 1e-4)
        assertAllClose(Array.from(revDw.toTypedArray()), Array.from(refDw.toTypedArray()), 1e-4)
      } finally {
        revDx.dispose()
        revDw.dispose()
      }
    } finally {
      lossVal.dispose()
      dW.dispose()
      dX.dispose()
      dB.dispose()
    }

    // 3. Nested parameter tree { loraA, loraB } + { hasAux: true } over a frozen 4-bit quantizedMatmul base
    using rootKey = randomKey(401)
    const [kBase, kA, kB, kIn, kTarget] = randomSplit(rootKey, 5)
    try {
      using baseFloat = randomNormal([16, 64], { scale: 0.1, key: kBase })
      const qBase = quantize(baseFloat, { groupSize: 64, bits: 4, mode: 'affine' })
      using loraA = randomNormal([64, 4], { scale: 0.05, key: kA })
      using loraB = randomNormal([4, 16], { scale: 0.05, key: kB })
      using inp = randomNormal([3, 64], { scale: 0.5, key: kIn })
      using target = randomNormal([3, 16], { scale: 0.5, key: kTarget })

      try {
        using loraVag = valueAndGrad((params, xBatch, yBatch) => {
          const baseOut = quantizedMatmul(xBatch, qBase.weights, qBase.scales, qBase.biases)
          const delta = matmul(matmul(xBatch, params.loraA), params.loraB)
          const pred = add(baseOut, delta)
          const diff = sub(pred, yBatch)
          return [mean(square(diff)), { pred, residualL1: mean(diff) }]
        }, { argnums: 0, hasAux: true })

        const [[loss, aux], grads] = loraVag({ loraA, loraB }, inp, target)
        try {
          // Analytical MSE gradients for delta = (X @ A) @ B:
          // dL/dPred = (2 / N) * (pred - target), N = 3 * 16 = 48
          // dL/dA = X^T @ (dL/dPred @ B^T), dL/dB = (X @ A)^T @ dL/dPred
          using dPred = mul(2.0 / (3 * 16), sub(aux.pred, target))
          using refDa = matmul(inp.T, matmul(dPred, loraB.T))
          using refDb = matmul(matmul(inp, loraA).T, dPred)

          assert.equal(loss.ndim, 0)
          assert.deepEqual(aux.pred.shape, [3, 16])
          assert.equal(aux.residualL1.ndim, 0)
          assertAllClose(Array.from(grads.loraA.toTypedArray()), Array.from(refDa.toTypedArray()), 1e-4, 'LoRA dA parity')
          assertAllClose(Array.from(grads.loraB.toTypedArray()), Array.from(refDb.toTypedArray()), 1e-4, 'LoRA dB parity')
        } finally {
          loss.dispose()
          aux.pred.dispose()
          aux.residualL1.dispose()
          grads.loraA.dispose()
          grads.loraB.dispose()
        }
      } finally {
        qBase.weights.dispose()
        qBase.scales.dispose()
        qBase.biases.dispose()
      }
    } finally {
      for (const k of [kBase, kA, kB, kIn, kTarget]) k.dispose()
    }
  })

  it('verifies forward-mode jvp vs reverse-mode vjp directional derivative duality <v, J*u> === <J^T*v, u>', () => {
    using x = array([0.4, -0.7, 1.1, 0.2])
    using y = array([1.2, 0.5, -0.3, 0.8])
    using uX = array([0.3, -0.2, 0.5, -0.4])
    using uY = array([-0.1, 0.6, 0.2, 0.3])
    using vOut1 = array([0.7, -0.5, 0.2, 0.9])
    using vOut2 = array([-0.3, 0.4, -0.8, 0.1])

    // Nonlinear multi-input, multi-output map: [sin(x * y) + x^2, cos(x - y) * y]
    const nonlinearFn = (a, b) => [
      add(sin(mul(a, b)), square(a)),
      mul(cos(sub(a, b)), b)
    ]

    const [outsVjp, [gX, gY]] = vjp(nonlinearFn, [x, y], [vOut1, vOut2])
    const [outsJvp, [tOut1, tOut2]] = jvp(nonlinearFn, [x, y], [uX, uY])

    try {
      assertAllClose(Array.from(outsVjp[0].toTypedArray()), Array.from(outsJvp[0].toTypedArray()), 1e-6)
      assertAllClose(Array.from(outsVjp[1].toTypedArray()), Array.from(outsJvp[1].toTypedArray()), 1e-6)

      // Duality identity: <v1, t1> + <v2, t2> === <gX, uX> + <gY, uY>
      const lhs = dot(vOut1, tOut1).item() + dot(vOut2, tOut2).item()
      const rhs = dot(gX, uX).item() + dot(gY, uY).item()
      assertAllClose([lhs], [rhs], 1e-5, 'JVP / VJP adjoint duality')
    } finally {
      for (const t of [...outsVjp, gX, gY, ...outsJvp, tOut1, tOut2]) t.dispose()
    }
  })

  it('verifies checkpoint(fn) MLP gradient parity and off-thread evalAsync detach destructor safety', async () => {
    using key = randomKey(402)
    const [k1, k2, k3, kx] = randomSplit(key, 4)
    try {
      using w1 = randomNormal([8, 16], { scale: 0.2, key: k1 })
      using w2 = randomNormal([16, 16], { scale: 0.2, key: k2 })
      using w3 = randomNormal([16, 4], { scale: 0.2, key: k3 })
      using x = randomNormal([4, 8], { scale: 0.5, key: kx })

      const mlpBlock = (h, a, b, c) => matmul(silu(matmul(silu(matmul(h, a)), b)), c)
      using ckptMlp = checkpoint(mlpBlock)

      using refGradFn = valueAndGrad((params, inp) => mean(square(mlpBlock(inp, params.w1, params.w2, params.w3))))
      using ckptGradFn = valueAndGrad((params, inp) => mean(square(ckptMlp(inp, params.w1, params.w2, params.w3))))

      const [refLoss, refG] = refGradFn({ w1, w2, w3 }, x)
      const [ckptLoss, ckptG] = ckptGradFn({ w1, w2, w3 }, x)
      try {
        assertAllClose([ckptLoss.item()], [refLoss.item()], 1e-5, 'checkpoint forward loss parity')
        assertAllClose(Array.from(ckptG.w1.toTypedArray()), Array.from(refG.w1.toTypedArray()), 1e-5, 'checkpoint dW1 parity')
        assertAllClose(Array.from(ckptG.w2.toTypedArray()), Array.from(refG.w2.toTypedArray()), 1e-5, 'checkpoint dW2 parity')
        assertAllClose(Array.from(ckptG.w3.toTypedArray()), Array.from(refG.w3.toTypedArray()), 1e-5, 'checkpoint dW3 parity')
      } finally {
        refLoss.dispose()
        ckptLoss.dispose()
        refG.w1.dispose()
        refG.w2.dispose()
        refG.w3.dispose()
        ckptG.w1.dispose()
        ckptG.w2.dispose()
        ckptG.w3.dispose()
      }

      // Off-thread evalAsync detach test: dispose outer checkpoint wrapper BEFORE evalAsync finishes,
      // so the last C++ CustomTransforms reference drops on the libuv worker thread during arr.detach()!
      const tempCkpt = checkpoint((inp, a) => silu(matmul(inp, a)))
      using lazyCkptOut = tempCkpt(x, w1)
      tempCkpt.dispose()
      await evalAsync(lazyCkptOut)
      assert.deepEqual(lazyCkptOut.shape, [4, 16])

      // Subsequent main-thread transform call drains any deferred off-thread ClosurePayload cleanly
      using afterAsync = grad(t => sum(t))(x)
      assert.deepEqual(afterAsync.shape, [4, 8])
    } finally {
      for (const k of [k1, k2, k3, kx]) k.dispose()
    }
  })

  it('unwinds JS exceptions thrown inside grad, vjp, and checkpoint across C++ frames with exact identity and 0 B leak', () => {
    using x = array([1.0, 2.0, 3.0])
    evalSync(x)
    clearCache()
    const baseMem = memorySnapshot().active

    const exactBoom = new TypeError('user callback exploded mid-trace')

    // 1. Direct throw inside valueAndGrad
    using badVag = valueAndGrad(t => {
      const tmp = mul(t, 3.0) // intermediate created before throw must be cleaned by inner trace tidy()!
      assert.equal(tmp.available, true)
      throw exactBoom
    })
    assert.throws(
      () => badVag(x),
      err => err === exactBoom && err.message === 'user callback exploded mid-trace'
    )

    // 2. Throw inside nested checkpoint -> grad
    const nestedErr = new MLXError(ERR_CODES.INVALID_ARG, 'nested checkpoint validation error')
    using badCkpt = checkpoint(t => {
      const tmp = sin(t)
      assert.equal(tmp.available, true)
      throw nestedErr
    })
    using outerGrad = grad(t => sum(badCkpt(t)))
    assert.throws(
      () => outerGrad(x),
      err => err === nestedErr && err.code === ERR_CODES.INVALID_ARG
    )

    // 3. Throw inside vjp
    assert.throws(
      () => vjp(() => { throw exactBoom }, x, x),
      err => err === exactBoom
    )

    clearCache()
    assert.equal(memorySnapshot().active - baseMem, 0, 'JS exception unwinding across C++ must leak 0 B')

    // Runtime remains 100% healthy for subsequent autograd calls
    using healthyGrad = grad(t => sum(square(t)))(x)
    assertAllClose(Array.from(healthyGrad.toTypedArray()), [2.0, 4.0, 6.0], 1e-5)
  })

  it('runs a 500-step LoRA SGD inner loop inside tidy() with >95% loss reduction and 0 B active Unified Memory delta', () => {
    using rootKey = randomKey(403)
    const [kW, kTrueA, kTrueB, kInitA, kInitB, kX] = randomSplit(rootKey, 6)

    let frozenQ = null
    let params = null
    let trainX = null
    let targetY = null

    try {
      using baseFloat = randomNormal([16, 64], { scale: 0.1, key: kW })
      frozenQ = quantize(baseFloat, { groupSize: 64, bits: 4, mode: 'affine' })
      using trueA = randomNormal([64, 4], { scale: 0.2, key: kTrueA })
      using trueB = randomNormal([4, 16], { scale: 0.2, key: kTrueB })

      trainX = randomNormal([16, 64], { scale: 0.5, key: kX })
      targetY = tidy(() => {
        const base = quantizedMatmul(trainX, frozenQ.weights, frozenQ.scales, frozenQ.biases)
        return add(base, matmul(matmul(trainX, trueA), trueB))
      })

      params = {
        loraA: randomNormal([64, 4], { scale: 0.02, key: kInitA }),
        loraB: randomNormal([4, 16], { scale: 0.02, key: kInitB })
      }
      evalSync(frozenQ.weights, frozenQ.scales, frozenQ.biases, trainX, targetY, params.loraA, params.loraB)

      using stepLossAndGrad = valueAndGrad((p, xBatch, yBatch) => {
        const baseOut = quantizedMatmul(xBatch, frozenQ.weights, frozenQ.scales, frozenQ.biases)
        const pred = add(baseOut, matmul(matmul(xBatch, p.loraA), p.loraB))
        return mean(square(sub(pred, yBatch)))
      })

      const lr = 0.25

      // Warmup step before recording baseline active memory
      let initialLoss = 0
      {
        const next = tidy(() => {
          const [loss, grads] = stepLossAndGrad(params, trainX, targetY)
          initialLoss = loss.item()
          const updated = treeMap((p, g) => sub(p, mul(lr, g)), params, grads)
          evalSync(updated.loraA, updated.loraB)
          return updated
        })
        params.loraA.dispose()
        params.loraB.dispose()
        params = next
      }

      clearCache()
      const baselineActive = memorySnapshot().active

      let finalLoss = initialLoss
      for (let step = 0; step < 500; step++) {
        const next = tidy(() => {
          const [loss, grads] = stepLossAndGrad(params, trainX, targetY)
          if (step === 499) {
            finalLoss = loss.item()
          }
          const updated = treeMap((p, g) => sub(p, mul(lr, g)), params, grads)
          evalSync(updated.loraA, updated.loraB)
          return updated
        })
        params.loraA.dispose()
        params.loraB.dispose()
        params = next
      }

      assert.ok(
        finalLoss < initialLoss * 0.05,
        `Expected >95% MSE reduction over 500 LoRA SGD steps, initial=${initialLoss}, final=${finalLoss}`
      )

      clearCache()
      const afterActive = memorySnapshot().active
      assert.equal(
        afterActive - baselineActive,
        0,
        `Expected 0 B active Unified Memory delta over 500 training steps, got ${afterActive - baselineActive} B`
      )
    } finally {
      for (const k of [kW, kTrueA, kTrueB, kInitA, kInitB, kX]) k.dispose()
      if (frozenQ) {
        frozenQ.weights.dispose()
        frozenQ.scales.dispose()
        frozenQ.biases.dispose()
      }
      if (params) {
        params.loraA.dispose()
        params.loraB.dispose()
      }
      if (trainX) trainX.dispose()
      if (targetY) targetY.dispose()
    }
  })

  it('fuses activation chains with compile(), replays C++ tapes (traceCount === 1), toggles compile modes, and evicts failed first traces', () => {
    using key = randomKey(404)
    const [k1, k2] = randomSplit(key, 2)
    try {
      using x16 = randomNormal([16, 64], { scale: 0.8, key: k1 })
      using x8 = randomNormal([8, 64], { scale: 0.8, key: k2 })
      evalSync(x16, x8)
      clearCache()
      const baseMem = memorySnapshot().active

      const eagerChain = t => tidy(() => ({
        act: add(mul(silu(t), gelu(t, { approx: 'tanh' })), cos(t)),
        energy: mean(square(t))
      }))

      let traceCount = 0
      using compiledChain = compile(t => {
        traceCount++
        return {
          act: add(mul(silu(t), gelu(t, { approx: 'tanh' })), cos(t)),
          energy: mean(square(t))
        }
      })

      const refObj16 = eagerChain(x16)
      using ref16 = refObj16.act
      using refEnergy16 = refObj16.energy
      const ref16Vals = Array.from(ref16.toTypedArray())
      const ref16EnergyVal = refEnergy16.item()

      // 5 consecutive calls on [16, 64] -> traced ONCE, replayed 4x directly from C++ CompileCache!
      for (let i = 0; i < 5; i++) {
        const res = compiledChain(x16)
        try {
          assertAllClose(Array.from(res.act.toTypedArray()), ref16Vals, 1e-5, `compiled activation replay #${i}`)
          assertAllClose([res.energy.item()], [ref16EnergyVal], 1e-5, `compiled scalar energy replay #${i}`)
        } finally {
          res.act.dispose()
          res.energy.dispose()
        }
      }
      assert.equal(traceCount, 1, 'Expected traceCount === 1 across 5 matching-shape Metal executions')

      // Shape change [8, 64] re-traces once, and returning to [16, 64] hits C++ cache without re-tracing
      {
        const res8 = compiledChain(x8)
        const ref8 = eagerChain(x8)
        try {
          assertAllClose(Array.from(res8.act.toTypedArray()), Array.from(ref8.act.toTypedArray()), 1e-5)
        } finally {
          res8.act.dispose()
          res8.energy.dispose()
          ref8.act.dispose()
          ref8.energy.dispose()
        }
        assert.equal(traceCount, 2)

        const res16Back = compiledChain(x16)
        try {
          assertAllClose(Array.from(res16Back.act.toTypedArray()), ref16Vals, 1e-5)
        } finally {
          res16Back.act.dispose()
          res16Back.energy.dispose()
        }
        assert.equal(traceCount, 2, 'Returning to [16, 64] must hit C++ CompileCache without re-tracing')
      }

      // Dynamic disableCompile / setCompileMode / enableCompile parity
      try {
        disableCompile()
        const eagerViaDisabled = compiledChain(x16)
        try {
          assertAllClose(Array.from(eagerViaDisabled.act.toTypedArray()), ref16Vals, 1e-5)
        } finally {
          eagerViaDisabled.act.dispose()
          eagerViaDisabled.energy.dispose()
        }
        assert.equal(traceCount, 3, 'disableCompile() must dynamically run fn eagerly')

        for (const mode of ['no_fuse', 'no_simplify']) {
          setCompileMode(mode)
          const modeRes = compiledChain(x16)
          try {
            assertAllClose(Array.from(modeRes.act.toTypedArray()), ref16Vals, 1e-5, `mode=${mode}`)
          } finally {
            modeRes.act.dispose()
            modeRes.energy.dispose()
          }
        }
      } finally {
        enableCompile()
      }

      // Throwing on first trace unwinds exact JS Error, evicts failed cache entry, and recovers cleanly
      let failFirst = true
      const firstTraceBoom = new EvalError('first compile trace aborted')
      using recoverable = compile(t => {
        const tmp = sin(t)
        if (failFirst) {
          assert.equal(tmp.available, true)
          throw firstTraceBoom
        }
        return mul(tmp, 2.0)
      })
      assert.throws(
        () => recoverable(x8),
        err => err === firstTraceBoom
      )
      failFirst = false
      using recoveredOut = recoverable(x8)
      using expectedRecovered = tidy(() => mul(sin(x8), 2.0))
      assertAllClose(Array.from(recoveredOut.toTypedArray()), Array.from(expectedRecovered.toTypedArray()), 1e-5)

      ref16.dispose()
      refEnergy16.dispose()
      recoveredOut.dispose()
      expectedRecovered.dispose()
      compiledChain.dispose()
      recoverable.dispose()

      clearCache()
      assert.equal(memorySnapshot().active - baseMem, 0, 'compile() lifecycle & error eviction must leak 0 B')
    } finally {
      enableCompile()
      k1.dispose()
      k2.dispose()
    }
  })

  it('executes compile(fn, { shapeless: true }) across varying batch sizes B = 4, 9, 17 with traceCount === 1 and 0 B leak', () => {
    using key = randomKey(405)
    const keys = randomSplit(key, 5)
    try {
      using w = randomNormal([32, 16], { scale: 0.25, key: keys[0] })
      using bias = randomNormal([1, 16], { scale: 0.1, key: keys[1] })
      using b4 = randomNormal([4, 32], { scale: 0.5, key: keys[2] })
      using b9 = randomNormal([9, 32], { scale: 0.5, key: keys[3] })
      using b17 = randomNormal([17, 32], { scale: 0.5, key: keys[4] })
      evalSync(w, bias, b4, b9, b17)

      clearCache()
      const baseMem = memorySnapshot().active

      let traceCount = 0
      const forwardOp = (x, weight, b) => silu(add(matmul(x, weight), b))

      {
        using shapelessProj = compile((x, weight, b) => {
          traceCount++
          return forwardOp(x, weight, b)
        }, { shapeless: true })

        for (const batch of [b4, b9, b17, b4, b9]) {
          using out = shapelessProj(batch, w, bias)
          using ref = tidy(() => forwardOp(batch, w, bias))
          assert.deepEqual(out.shape, [batch.shape[0], 16])
          assertAllClose(
            Array.from(out.toTypedArray()),
            Array.from(ref.toTypedArray()),
            1e-5,
            `shapeless batch B=${batch.shape[0]}`
          )
        }
        assert.equal(traceCount, 1, 'shapeless: true must trace once across B = 4, 9, 17')
      }

      clearCache()
      assert.equal(memorySnapshot().active - baseMem, 0, 'shapeless compile() must leak 0 B')
    } finally {
      for (const k of keys) k.dispose()
    }
  })

  it('fuses valueAndGrad + functional AdamW state tree inside compile() with traceCount === 1, eager parity within 1e-4, and 0 B leak', () => {
    using rootKey = randomKey(406)
    const [kW, kTrueA, kTrueB, kInitA, kInitB, kX] = randomSplit(rootKey, 6)

    let frozenQ = null
    let trainX = null
    let targetY = null
    let compiledState = null
    let eagerState = null

    const disposeAdamState = st => {
      if (!st) return
      disposeAll([
        st.params.loraA,
        st.params.loraB,
        st.m.loraA,
        st.m.loraB,
        st.v.loraA,
        st.v.loraB,
        st.step
      ])
    }

    try {
      using baseFloat = randomNormal([16, 64], { scale: 0.1, key: kW })
      frozenQ = quantize(baseFloat, { groupSize: 64, bits: 4, mode: 'affine' })
      using trueA = randomNormal([64, 4], { scale: 0.25, key: kTrueA })
      using trueB = randomNormal([4, 16], { scale: 0.25, key: kTrueB })

      trainX = randomNormal([16, 64], { scale: 0.5, key: kX })
      targetY = tidy(() => {
        const base = quantizedMatmul(trainX, frozenQ.weights, frozenQ.scales, frozenQ.biases)
        return add(base, matmul(matmul(trainX, trueA), trueB))
      })

      using initA = randomNormal([64, 4], { scale: 0.05, key: kInitA })
      using initB = randomNormal([4, 16], { scale: 0.05, key: kInitB })
      evalSync(frozenQ.weights, frozenQ.scales, frozenQ.biases, trainX, targetY, initA, initB)

      const cloneInitialState = () => ({
        params: {
          loraA: add(initA, 0.0),
          loraB: add(initB, 0.0)
        },
        m: {
          loraA: zeros([64, 4]),
          loraB: zeros([4, 16])
        },
        v: {
          loraA: zeros([64, 4]),
          loraB: zeros([4, 16])
        },
        step: scalar(0.0)
      })

      compiledState = cloneInitialState()
      eagerState = cloneInitialState()
      evalSync(
        compiledState.params.loraA, compiledState.params.loraB,
        compiledState.m.loraA, compiledState.m.loraB,
        compiledState.v.loraA, compiledState.v.loraB, compiledState.step,
        eagerState.params.loraA, eagerState.params.loraB,
        eagerState.m.loraA, eagerState.m.loraB,
        eagerState.v.loraA, eagerState.v.loraB, eagerState.step
      )

      using lossAndGrad = valueAndGrad((p, xBatch, yBatch) => {
        const baseOut = quantizedMatmul(xBatch, frozenQ.weights, frozenQ.scales, frozenQ.biases)
        const pred = add(baseOut, matmul(matmul(xBatch, p.loraA), p.loraB))
        return mean(square(sub(pred, yBatch)))
      })

      const lr = 0.008
      const beta1 = 0.9
      const beta2 = 0.999
      const eps = 1e-8
      const weightDecay = 0.01

      const adamwStepImpl = (state, xBatch, yBatch) => {
        const [loss, grads] = lossAndGrad(state.params, xBatch, yBatch)
        const nextStep = add(state.step, 1.0)
        const nextM = treeMap((m, g) => add(mul(beta1, m), mul(1.0 - beta1, g)), state.m, grads)
        const nextV = treeMap((v, g) => add(mul(beta2, v), mul(1.0 - beta2, square(g))), state.v, grads)
        const bc1 = sub(1.0, pow(beta1, nextStep))
        const bc2 = sub(1.0, pow(beta2, nextStep))
        const nextParams = treeMap((p, m, v) => {
          const mHat = div(m, bc1)
          const vHat = div(v, bc2)
          const decayed = mul(1.0 - lr * weightDecay, p)
          return sub(decayed, mul(lr, div(mHat, add(sqrt(vHat), eps))))
        }, state.params, nextM, nextV)
        return [loss, { params: nextParams, m: nextM, v: nextV, step: nextStep }]
      }

      let traceCount = 0
      using compiledAdamW = compile((state, xBatch, yBatch) => {
        traceCount++
        return adamwStepImpl(state, xBatch, yBatch)
      })

      // Step 1 warmup (triggers the single compile trace) before recording active memory baseline
      const compiledLosses = []
      const eagerLosses = []

      const runOneStep = (stepRunner, currentSt, lossArr) => {
        const nextSt = tidy(() => {
          const [loss, updated] = stepRunner(currentSt, trainX, targetY)
          evalSync(
            loss,
            updated.params.loraA,
            updated.params.loraB,
            updated.m.loraA,
            updated.m.loraB,
            updated.v.loraA,
            updated.v.loraB,
            updated.step
          )
          lossArr.push(loss.item())
          return updated
        })
        disposeAdamState(currentSt)
        return nextSt
      }

      compiledState = runOneStep(compiledAdamW, compiledState, compiledLosses)
      eagerState = runOneStep(adamwStepImpl, eagerState, eagerLosses)
      assert.equal(traceCount, 1)

      clearCache()
      const baselineActive = memorySnapshot().active

      // Remaining 49 iterations (total 50 iterations)
      for (let i = 1; i < 50; i++) {
        compiledState = runOneStep(compiledAdamW, compiledState, compiledLosses)
        eagerState = runOneStep(adamwStepImpl, eagerState, eagerLosses)
      }

      assert.equal(traceCount, 1, 'Expected traceCount === 1 across all 50 compiled AdamW steps')

      // Monotonic loss reduction across every step on full-batch deterministic quadratic/LoRA objective
      for (let i = 1; i < compiledLosses.length; i++) {
        assert.ok(
          compiledLosses[i] < compiledLosses[i - 1],
          `Expected monotonic AdamW loss reduction at step ${i}: ${compiledLosses[i]} vs ${compiledLosses[i - 1]}`
        )
      }
      assert.ok(
        compiledLosses[49] < compiledLosses[0] * 0.2,
        `Expected >80% monotonic loss reduction over 50 compiled AdamW steps: ${compiledLosses[0]} -> ${compiledLosses[49]}`
      )

      // Exact numerical parity between compiled and eager AdamW across all 50 losses and final weights
      assertAllClose(compiledLosses, eagerLosses, 1e-4, 'compiled vs eager AdamW 50-step loss trajectory')
      assertAllClose(
        Array.from(compiledState.params.loraA.toTypedArray()),
        Array.from(eagerState.params.loraA.toTypedArray()),
        1e-4,
        'compiled vs eager AdamW final loraA'
      )
      assertAllClose(
        Array.from(compiledState.params.loraB.toTypedArray()),
        Array.from(eagerState.params.loraB.toTypedArray()),
        1e-4,
        'compiled vs eager AdamW final loraB'
      )

      clearCache()
      const afterActive = memorySnapshot().active
      assert.equal(
        afterActive - baselineActive,
        0,
        `Expected 0 B active Unified Memory delta across compiled AdamW loop, got ${afterActive - baselineActive} B`
      )
    } finally {
      for (const k of [kW, kTrueA, kTrueB, kInitA, kInitB, kX]) k.dispose()
      if (frozenQ) {
        disposeAll([frozenQ.weights, frozenQ.scales, frozenQ.biases])
      }
      if (trainX) trainX.dispose()
      if (targetY) targetY.dispose()
      disposeAdamState(compiledState)
      disposeAdamState(eagerState)
    }
  })
})
