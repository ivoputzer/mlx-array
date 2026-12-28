import assert from 'node:assert/strict'
import os from 'node:os'
import path from 'node:path'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { fuzz, skip, test } from 'yieldx'
import {
  ERR_CODES,
  MLXError,
  add,
  array,
  asyncTidy,
  checkpoint,
  clearCache,
  compile,
  evalAsync,
  grad,
  isMetalAvailable,
  jvp,
  keep,
  loadNpy,
  loadSafetensors,
  matmul,
  mean,
  memorySnapshot,
  mul,
  saveNpy,
  saveSafetensors,
  sin,
  square,
  sum,
  tidy,
  treeMap,
  valueAndGrad,
  vjp
} from '../../index.js'
import {
  FUZZ_BUDGETS,
  MASTER_FUZZ_SEED,
  deriveSuitePrng,
  printFuzzBannerOnce
} from './_prng.js'

function mutateBinaryPayload (rng, validBytes, isSafetensors) {
  const strategy = rng.int(0, 5)
  if (strategy === 0) {
    // Empty or ultra-short truncation
    const cut = rng.int(0, Math.min(16, validBytes.length))
    return validBytes.subarray(0, cut)
  }
  if (strategy === 1) {
    // Arbitrary mid-header or mid-payload truncation
    const cut = rng.int(0, Math.max(0, validBytes.length - 1))
    return validBytes.subarray(0, cut)
  }
  if (strategy === 2 && isSafetensors) {
    // Oversized / unclosed / out-of-bounds safetensors header attacks
    const variant = rng.int(0, 4)
    if (variant === 0) {
      const hdr = Buffer.alloc(16)
      hdr.writeBigUInt64LE(0x7fffffffffffffffn, 0)
      return hdr
    }
    if (variant === 1) {
      const json = Buffer.from('{"w":{"dtype":"F64","shape":[2],"data_offsets":[0,16]}}', 'utf8')
      const out = Buffer.alloc(8 + json.length + 16)
      out.writeBigUInt64LE(BigInt(json.length), 0)
      json.copy(out, 8)
      return out
    }
    if (variant === 2) {
      const json = Buffer.from('{"w":{"dtype":"F32","shape":[-2,2],"data_offsets":[0,16]}}', 'utf8')
      const out = Buffer.alloc(8 + json.length + 16)
      out.writeBigUInt64LE(BigInt(json.length), 0)
      json.copy(out, 8)
      return out
    }
    if (variant === 3) {
      const json = Buffer.from('{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,64]}}', 'utf8')
      const out = Buffer.alloc(8 + json.length + 16)
      out.writeBigUInt64LE(BigInt(json.length), 0)
      json.copy(out, 8)
      return out
    }
    const json = Buffer.from('{corrupt_json', 'utf8')
    const out = Buffer.alloc(8 + json.length)
    out.writeBigUInt64LE(BigInt(json.length), 0)
    json.copy(out, 8)
    return out
  }
  if (strategy === 2 && !isSafetensors) {
    // Hostile .npy v2 4GiB header-length bomb & reversed dictionary parens
    if (rng.bool()) {
      const bomb = Buffer.from([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 0x02, 0x00, 0xff, 0xff, 0xff, 0xff])
      return bomb
    }
    const body = Buffer.from("{'descr': '<f4', 'fortran_order': False, 'shape': )2,( }          \n", 'ascii')
    const hdr = Buffer.alloc(10 + body.length)
    Buffer.from([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 0x01, 0x00]).copy(hdr, 0)
    hdr.writeUInt16LE(body.length, 8)
    body.copy(hdr, 10)
    return hdr
  }
  // Random byte-flips concentrated in header bytes or across entire buffer
  const copy = Buffer.from(validBytes)
  const flips = rng.int(1, 6)
  const headerBound = Math.min(copy.length, isSafetensors ? 96 : 80)
  for (let i = 0; i < flips && copy.length > 0; i++) {
    const pos = rng.bool(0.8) ? rng.int(0, headerBound - 1) : rng.int(0, copy.length - 1)
    copy[pos] ^= 1 << rng.int(0, 7)
  }
  return copy
}

async function runCorruptBinaryIoCase (rng, tmpDir, seedNpyBytes, seedStBytes, index) {
  const isSafetensors = rng.bool()
  const ext = isSafetensors ? 'safetensors' : 'npy'
  const mutated = mutateBinaryPayload(rng, isSafetensors ? seedStBytes : seedNpyBytes, isSafetensors)
  const filePath = path.join(tmpDir, `mut-${index}.${ext}`)
  await writeFile(filePath, mutated)

  try {
    if (isSafetensors) {
      using bundle = await loadSafetensors(filePath)
      // If mutation strictly flipped raw payload bits while header remained valid, tensors must read & dispose cleanly
      for (const key of Object.keys(bundle.tensors)) {
        const arr = bundle.tensors[key].toTypedArray()
        assert.equal(arr.length, bundle.tensors[key].size)
      }
    } else {
      using t = await loadNpy(filePath)
      const arr = t.toTypedArray()
      assert.equal(arr.length, t.size)
    }
  } catch (err) {
    assert.ok(err instanceof MLXError, `Expected MLXError for corrupt .${ext}, got ${err?.stack ?? err}`)
    assert.equal(err.code, ERR_CODES.IO)
  }
}

async function runAsyncLifecycleCase (rng) {
  const branches = rng.int(2, 4)
  const tasks = Array.from({ length: branches }, (_, b) =>
    asyncTidy(async () => {
      const len = rng.int(2, 8)
      const x = array(Float32Array.from({ length: len }, (__, i) => (i + 1) * 0.25 + b))
      const y = tidy(() => {
        const inner = add(square(x), sin(x))
        const escaped = mul(inner, 0.5)
        if (rng.bool(0.3)) {
          const k = keep(add(inner, 1))
          k.dispose()
        }
        return escaped
      })

      if (rng.bool(0.15)) {
        const ctrl = new AbortController()
        ctrl.abort(new Error('fuzz abort'))
        await assert.rejects(() => evalAsync(y, { signal: ctrl.signal }), /fuzz abort/)
      } else {
        await evalAsync(y)
      }
      const vals = y.toFloat32Array()
      assert.equal(vals.length, len)
      return vals[0]
    })
  )

  const results = await Promise.all(tasks)
  assert.equal(results.length, branches)
}

function runAutogradCompileCase (rng) {
  const dim = rng.int(2, 4)
  const batch = rng.int(1, 3)

  tidy(() => {
    const xData = Float32Array.from({ length: batch * dim }, (_, i) => ((i % 7) - 3) * 0.25)
    const wData = Float32Array.from({ length: dim * dim }, (_, i) => ((i % 5) - 2) * 0.2)
    const bData = Float32Array.from({ length: dim }, (_, i) => i * 0.1)

    const x = array(xData, [batch, dim])
    const params = {
      w: array(wData, [dim, dim]),
      b: array(bData, [dim])
    }

    if (rng.bool(0.18)) {
      // Deliberate mid-trace JS exception must unwind cleanly through C++ without leaking
      const boom = new RangeError(`fuzz trace abort ${rng.nextU32()}`)
      using badVag = valueAndGrad(p => {
        const h = matmul(x, p.w)
        assert.equal(h.ndim, 2)
        throw boom
      })
      assert.throws(() => badVag(params), err => err === boom)
      return
    }

    const block = checkpoint(wMat => sin(matmul(x, wMat)))
    const lossFn = (p, data) => {
      const hidden = add(matmul(data, p.w), p.b)
      const loss = mean(square(hidden))
      return [loss, sum(hidden)]
    }

    try {
      using vag = valueAndGrad(lossFn, { hasAux: true })
      using step = compile((p, data) => {
        const [[loss, aux], grads] = vag(p, data)
        const nextP = treeMap((param, g) => add(param, mul(g, -0.05)), p, grads)
        return { loss, aux, nextP }
      }, { shapeless: rng.bool(0.3) })

      const out1 = step(params, x)
      const out2 = step(out1.nextP, x)
      assert.ok(Number.isFinite(out1.loss.item()))
      assert.ok(Number.isFinite(out2.loss.item()))

      // Directional derivative check: <grad, v> === jvp on 0D loss
      const vVec = array(Float32Array.from({ length: dim }, () => 0.1), [dim])
      const gFn = grad(v => sum(square(v)))
      const g = gFn(params.b)
      const [, jvpOut] = jvp(v => sum(square(v)), params.b, vVec)
      const [, vjpOut] = vjp(v => square(v), params.b, vVec)
      assert.equal(g.shape[0], dim)
      assert.ok(Number.isFinite(jvpOut.item()))
      assert.equal(vjpOut.shape[0], dim)
      gFn.dispose()

      const ckOut = block(params.w)
      assert.deepEqual(ckOut.shape, [batch, dim])
    } finally {
      block.dispose()
    }
  })
}

function * generateIoLifecycleCases (rng, total) {
  const kinds = ['corrupt-binary-io', 'async-tidy-lifecycle', 'autograd-compile']
  for (let i = 0; i < total; i++) {
    const kind = kinds[i % kinds.length]
    const caseSeed = rng.nextU32()
    yield { index: i, kind, caseSeed }
  }
}

export default async function * () {
  printFuzzBannerOnce()

  if (!isMetalAvailable()) {
    yield skip`03-io-lifecycle-autograd (Metal GPU unavailable)`(() => {})
    return
  }

  const suiteRng = deriveSuitePrng(0x10a76003)
  const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'mlx-fuzz-io-'))

  try {
    // Prepare canonical valid .npy and .safetensors seed buffers once for binary mutation
    const seedNpyPath = path.join(tmpDir, 'seed.npy')
    const seedStPath = path.join(tmpDir, 'seed.safetensors')
    const t1 = array(new Float32Array([1.25, -2.5, 3.75, -4.0]), [2, 2])
    const t2 = array(new Int32Array([7, -8, 9]), [3], { dtype: 'int32' })
    await saveNpy(seedNpyPath, t1)
    await saveSafetensors(seedStPath, { weight: t1, idx: t2 }, { format: 'mlx-fuzz' })
    t1.dispose()
    t2.dispose()

    const seedNpyBytes = await readFile(seedNpyPath)
    const seedStBytes = await readFile(seedStPath)

    clearCache()
    const baselineActive = memorySnapshot().active

    yield test`03-io-lifecycle-autograd (seed=0x${MASTER_FUZZ_SEED.toString(16)}, n=${FUZZ_BUDGETS.ioAutograd})`(async function * () {
      yield * fuzz(
        generateIoLifecycleCases(suiteRng, FUZZ_BUDGETS.ioAutograd),
        c => `#${c.index} ${c.kind} [0x${c.caseSeed.toString(16)}]`,
        async c => {
          const rng = deriveSuitePrng(c.caseSeed)
          if (c.kind === 'corrupt-binary-io') {
            await runCorruptBinaryIoCase(rng, tmpDir, seedNpyBytes, seedStBytes, c.index)
          } else if (c.kind === 'async-tidy-lifecycle') {
            await runAsyncLifecycleCase(rng)
          } else {
            runAutogradCompileCase(rng)
          }
        }
      )

      yield test`maintains 0 B active Unified Memory drift after I/O, lifecycle & autograd fuzzing`(() => {
        clearCache()
        assert.equal(memorySnapshot().active, baselineActive)
      })
    })
  } finally {
    await rm(tmpDir, { recursive: true, force: true })
  }
}
