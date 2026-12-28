import { describe, it, mock, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import driver from '../../driver.js'
import { DTYPE_TO_CODE } from '../../lib/dtype.js'
import {
  MLXError,
  ERR_CODES,
  zeros,
  ones,
  createAlignedBuffer,
  createAlignedFloat32Array,
  evalSync,
  concat,
  stack,
  round,
  sum,
  softmax,
  fastRope,
  fastRmsNorm,
  fastMetalKernel,
  quantizedMatmul,
  gatherQmm,
  randomKey,
  randomSplit,
  randomUniform,
  rfft,
  fft2,
  conv1d,
  conv2d,
  convTranspose1d,
  convTranspose2d,
  upsampleNearest2d,
  einsum,
  repeat,
  pad,
  saveNpy,
  loadNpy,
  saveSafetensors,
  loadSafetensors,
  treeFlatten,
  treeUnflatten,
  treeMap
} from '../../index.js'

function installSecurityUnitMock () {
  const handles = new Map()
  const kernels = new Map()
  let nextId = 1

  const make = (shape, dtypeCode = DTYPE_TO_CODE.float32) => {
    const h = { arrId: nextId++ }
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
  mock.method(driver, 'randomKey', () => make([2], DTYPE_TO_CODE.uint32))

  mock.method(driver, 'fastMetalKernelNew', (_name, inNames, outNames) => {
    const kh = { kernelId: nextId++ }
    kernels.set(kh, { alive: true, inCount: inNames.length, outCount: outNames.length })
    return kh
  })
  mock.method(driver, 'freeMetalKernel', kh => {
    const k = kernels.get(kh)
    if (!k || !k.alive) return false
    k.alive = false
    return true
  })

  return { make, handles, kernels }
}

describe('v0.5 security & memory-safety audit unit tests (mocked driver & static supply-chain checks)', () => {
  afterEach(() => {
    mock.restoreAll()
  })

  it('rejects embedded NUL bytes (\\0) across all file paths, tensor/metadata keys, einsum subscripts, and MSL sources', async () => {
    installSecurityUnitMock()
    using t = zeros([2, 2])

    await assert.rejects(
      () => loadNpy('/tmp/safe.npy\0../../etc/passwd'),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    await assert.rejects(
      () => saveNpy('/tmp/safe.npy\0evil', t),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    await assert.rejects(
      () => loadSafetensors('/tmp/model.safetensors\0/../../etc/hosts'),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    await assert.rejects(
      () => saveSafetensors('/tmp/out.safetensors\0evil', { w: t }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    await assert.rejects(
      () => saveSafetensors('/tmp/out.safetensors', { 'w\0trunc': t }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    await assert.rejects(
      () => saveSafetensors('/tmp/out.safetensors', { w: t }, { 'k\0evil': 'v' }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    await assert.rejects(
      () => saveSafetensors('/tmp/out.safetensors', { w: t }, { k: 'val\0trunc' }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )

    assert.throws(
      () => einsum('ij,jk->ik\0evil', t, t),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => fastMetalKernel({
        name: 'k\0bad',
        inputNames: ['x'],
        outputNames: ['y'],
        source: 'y[0] = x[0];'
      }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => fastMetalKernel({
        name: 'valid_name',
        inputNames: ['x'],
        outputNames: ['y'],
        source: 'y[0] = x[0];\0/* hidden */'
      }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => fastMetalKernel({
        name: 'valid_name',
        inputNames: ['x'],
        outputNames: ['y'],
        header: 'inline float f() { return 1.0f; }\0evil',
        source: 'y[0] = x[0];'
      }),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
  })

  it('enforces integer overflow, max-rank (64), 4 GiB aligned buffer, randomSplit, and convolution spatial bounds', () => {
    installSecurityUnitMock()

    // 1. Host aligned buffer > 4 GiB & Float32 length * 4 overflow
    assert.throws(
      () => createAlignedBuffer(4 * 1024 * 1024 * 1024 + 16384),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => createAlignedBuffer(Number.MAX_SAFE_INTEGER),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => createAlignedFloat32Array(1024 * 1024 * 1024 + 1),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )
    assert.throws(
      () => createAlignedFloat32Array(Number.MAX_SAFE_INTEGER),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )

    // 2. Rank > 64 & safe-integer product overflow in normalizeShape / reshape
    const rank65 = new Array(65).fill(1)
    assert.throws(
      () => zeros(rank65),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => zeros([0x7fffffff, 0x7fffffff]),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    using small = zeros([1])
    assert.throws(
      () => small.reshape(rank65),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => small.reshape([0x7fffffff, 0x7fffffff]),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )

    // 3. randomSplit upper bound (65536)
    using key = randomKey(1)
    assert.throws(
      () => randomSplit(key, 65537),
      err => err instanceof MLXError && err.code === ERR_CODES.INVALID_ARG
    )

    // 4. Convolution, transposed convolution, upsampling, repeat, and pad int32 output overflows
    using x1d = zeros([1, 65536, 4])
    using w1d = zeros([4, 3, 4])
    assert.throws(
      () => conv1d(x1d, w1d, { dilation: 0x7fffffff }),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => convTranspose1d(x1d, w1d, { stride: 65536 }),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )

    using x2d = zeros([1, 65536, 4, 4])
    using w2d = zeros([4, 3, 3, 4])
    assert.throws(
      () => conv2d(x2d, w2d, { dilation: 0x7fffffff }),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => convTranspose2d(x2d, w2d, { stride: 65536 }),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => upsampleNearest2d(x2d, { scaleFactor: 65536 }),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => repeat(x1d, 65536, { axis: 1 }),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
    assert.throws(
      () => pad(x1d, [[0, 0], [0x7fffffff, 1], [0, 0]]),
      err => err instanceof MLXError && err.code === ERR_CODES.SHAPE_MISMATCH
    )
  })

  it('blocks TOCTOU use-after-free when re-entrant JS option/element getters call .dispose() mid-flight', async () => {
    installSecurityUnitMock()

    // 1. Option getters disposing input MLXArray mid-validation -> deterministic MLX_ERR_DISPOSED
    {
      const x = zeros([2, 4])
      assert.throws(
        () => softmax(x, { get axis () { x.dispose(); return -1 } }),
        err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
      )
    }
    {
      const x = zeros([2, 4])
      assert.throws(
        () => round(x, { get decimals () { x.dispose(); return 2 } }),
        err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
      )
    }
    {
      const x = zeros([2, 4])
      assert.throws(
        () => sum(x, { get keepDims () { x.dispose(); return false } }),
        err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
      )
    }
    {
      const x = zeros([1, 2, 4, 8])
      assert.throws(
        () => fastRope(x, 8, { get scale () { x.dispose(); return 1.0 } }),
        err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
      )
    }
    {
      const x = zeros([2, 8])
      const w = ones([8])
      assert.throws(
        () => fastRmsNorm(x, w, { get eps () { w.dispose(); return 1e-5 } }),
        err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
      )
      x.dispose()
    }
    {
      const x = zeros([1, 8, 8, 4])
      const w = zeros([4, 3, 3, 4])
      assert.throws(
        () => conv2d(x, w, { get stride () { x.dispose(); return 1 } }),
        err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
      )
      w.dispose()
    }
    {
      const x = zeros([2, 64])
      const qw = zeros([16, 8], { dtype: 'uint32' })
      const qs = ones([16, 1])
      const qb = zeros([16, 1])
      assert.throws(
        () => quantizedMatmul(x, qw, qs, qb, { get transpose () { x.dispose(); return true } }),
        err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
      )
      qw.dispose()
      qs.dispose()
      qb.dispose()
    }
    {
      const x = zeros([2, 64])
      const qw = zeros([4, 16, 8], { dtype: 'uint32' })
      const qs = ones([4, 16, 1])
      const qb = zeros([4, 16, 1])
      assert.throws(
        () => gatherQmm(x, qw, qs, qb, { get sortedIndices () { qw.dispose(); return false } }),
        err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
      )
      x.dispose()
      qs.dispose()
      qb.dispose()
    }
    {
      const k = randomKey(7)
      assert.throws(
        () => randomUniform([4], { key: k, get high () { k.dispose(); return 1.0 } }),
        err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
      )
    }
    {
      const x = zeros([8])
      assert.throws(
        () => rfft(x, { get norm () { x.dispose(); return 'backward' } }),
        err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
      )
    }
    {
      const x = zeros([4, 4])
      assert.throws(
        () => fft2(x, { get norm () { x.dispose(); return 'ortho' } }),
        err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
      )
    }

    // 2. Array element getters disposing earlier tensor in evalSync / concat / stack / einsum / saveSafetensors
    {
      const t0 = zeros([2, 2])
      using t1 = ones([2, 2])
      const evilArr = [t0]
      Object.defineProperty(evilArr, 1, {
        get () {
          t0.dispose()
          return t1
        },
        enumerable: true
      })
      evilArr.length = 2
      assert.throws(
        () => evalSync(evilArr),
        err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
      )
    }
    {
      const t0 = zeros([2, 2])
      using t1 = ones([2, 2])
      assert.throws(
        () => concat([t0, t1], { get axis () { t0.dispose(); return 0 } }),
        err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
      )
    }
    {
      const t0 = zeros([2, 2])
      using t1 = ones([2, 2])
      assert.throws(
        () => stack([t0, t1], { get axis () { t0.dispose(); return 0 } }),
        err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
      )
    }
    {
      const t0 = zeros([2, 2])
      using t1 = ones([2, 2])
      const evilOps = [t0]
      Object.defineProperty(evilOps, 1, {
        get () {
          t0.dispose()
          return t1
        },
        enumerable: true
      })
      evilOps.length = 2
      assert.throws(
        () => einsum('ij,jk->ik', evilOps),
        err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
      )
    }
    {
      const t0 = zeros([2, 2])
      const evilMeta = {}
      Object.defineProperty(evilMeta, 'author', {
        get () {
          t0.dispose()
          return 'mallory'
        },
        enumerable: true
      })
      await assert.rejects(
        () => saveSafetensors('/tmp/never-written.safetensors', { w: t0 }, evilMeta),
        err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
      )
    }

    // 3. MLXMetalKernel.execute config getter disposing kernel or input tensor mid-flight
    {
      const kernel = fastMetalKernel({
        name: 'toctou_k',
        inputNames: ['x'],
        outputNames: ['y'],
        source: 'y[0] = x[0];'
      })
      using x = zeros([4])
      assert.throws(
        () => kernel.execute([x], {
          outputShapes: [[4]],
          outputDtypes: ['float32'],
          get grid () {
            kernel.dispose()
            return [4, 1, 1]
          },
          threadgroup: [4, 1, 1]
        }),
        err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
      )
    }
    {
      using kernel = fastMetalKernel({
        name: 'toctou_in',
        inputNames: ['x'],
        outputNames: ['y'],
        source: 'y[0] = x[0];'
      })
      const x = zeros([4])
      assert.throws(
        () => kernel.execute([x], {
          outputShapes: [[4]],
          outputDtypes: ['float32'],
          grid: [4, 1, 1],
          get threadgroup () {
            x.dispose()
            return [4, 1, 1]
          }
        }),
        err => err instanceof MLXError && err.code === ERR_CODES.DISPOSED
      )
    }
  })

  it('prevents __proto__, constructor, and prototype pollution in loadSafetensors and parameter trees', async () => {
    const { make } = installSecurityUnitMock()

    // 1. Simulated native driver returning "__proto__" own properties on tensors and metadata
    const dunderProto = '__' + 'proto__'
    mock.method(driver, 'loadSafetensors', (_filePath, cb) => {
      const rawTensors = {}
      const rawMeta = {}
      Object.defineProperty(rawTensors, dunderProto, {
        value: make([2, 2]),
        enumerable: true,
        configurable: true,
        writable: true
      })
      rawTensors.normal = make([2])
      Object.defineProperty(rawMeta, dunderProto, {
        value: 'polluted_proto_meta',
        enumerable: true,
        configurable: true,
        writable: true
      })
      rawMeta.constructor = 'safe_ctor_str'
      rawMeta.prototype = 'safe_proto_str'
      cb(null, { tensors: rawTensors, metadata: rawMeta })
    })

    {
      using bundle = await loadSafetensors('/tmp/untrusted.safetensors')
      assert.equal(({}).polluted, undefined)
      assert.equal(Object.getPrototypeOf(bundle.tensors), null)
      assert.equal(Object.getPrototypeOf(bundle.metadata), Object.prototype)
      assert.equal(Object.hasOwn(bundle.metadata, dunderProto), true)
      assert.equal(bundle.metadata[dunderProto], 'polluted_proto_meta')
      assert.equal(bundle.metadata.constructor, 'safe_ctor_str')
      assert.equal(bundle.metadata.prototype, 'safe_proto_str')
      assert.deepEqual(bundle.tensors[dunderProto].shape, [2, 2])
      assert.deepEqual(bundle.tensors.normal.shape, [2])
    }

    // 2. Parameter tree treeFlatten -> treeUnflatten & treeMap with own "__proto__" key
    using a = zeros([2, 2])
    using b = ones([2, 2])
    const hostileTree = JSON.parse('{"__proto__": {"injected": true}, "safe": 1}')
    hostileTree[dunderProto].leaf = a
    hostileTree.other = b

    const { leaves, treedef } = treeFlatten(hostileTree)
    assert.equal(leaves.length, 2)

    const unflattened = treeUnflatten(treedef, leaves)
    assert.equal(({}).injected, undefined, 'Object.prototype must never be polluted')
    assert.equal(unflattened.injected, undefined, 'reconstructed object prototype must remain Object.prototype')
    assert.equal(Object.getPrototypeOf(unflattened), Object.prototype)
    assert.equal(Object.hasOwn(unflattened, dunderProto), true)
    assert.equal(unflattened[dunderProto].leaf, a)
    assert.equal(unflattened.other, b)

    const mapped = treeMap(leaf => leaf, hostileTree)
    assert.equal(Object.getPrototypeOf(mapped), Object.prototype)
    assert.equal(Object.hasOwn(mapped, dunderProto), true)
    assert.equal(mapped.injected, undefined)
  })

  it('verifies build script, CMake compiler hardening, CI least-privilege permissions, and tarball exclusion invariants', async () => {
    const [buildJs, cmakeTxt, cdYaml, pkgJson, gitignore] = await Promise.all([
      readFile(new URL('../../scripts/build.js', import.meta.url), 'utf8'),
      readFile(new URL('../../CMakeLists.txt', import.meta.url), 'utf8'),
      readFile(new URL('../../.github/workflows/cd.yml', import.meta.url), 'utf8'),
      readFile(new URL('../../package.json', import.meta.url), 'utf8'),
      readFile(new URL('../../.gitignore', import.meta.url), 'utf8')
    ])

    // Build script uses execFileSync/spawnSync array arguments only (never exec/execSync or shell: true)
    assert.doesNotMatch(buildJs, /\bexecSync\b|\bexec\s*\(/)
    assert.doesNotMatch(buildJs, /shell\s*:\s*true/)
    assert.match(buildJs, /isSafeLauncherValue/)

    // CMakeLists.txt enables stack protector and format-security warnings on mlx_node_addon
    assert.match(cmakeTxt, /-fstack-protector-strong/)
    assert.match(cmakeTxt, /-Wformat-security/)

    // Workflow defaults to contents: read and avoids inline ${{ ... }} interpolation inside run: blocks
    assert.match(cdYaml, /^permissions:\n\s+contents:\s*read/m)
    const runBlocks = cdYaml.split(/^\s*run:\s*\|/m).slice(1)
    for (const block of runBlocks) {
      const lines = block.split('\n')
      for (const line of lines) {
        if (/^\s{0,8}-\s+(?:name|uses|if):/.test(line)) break
        assert.doesNotMatch(line, /\$\{\{/, `Unexpected inline expression interpolation in cd.yml run script: ${line}`)
      }
    }

    // .gitignore lists both lcov.info and coverage/, and package.json keeps SECURITY.md & test/ off tarball
    assert.match(gitignore, /^lcov\.info$/m)
    assert.match(gitignore, /^coverage\/$/m)
    const pkg = JSON.parse(pkgJson)
    assert.ok(!pkg.files.includes('SECURITY.md'))
    assert.ok(!pkg.files.includes('test/'))
    assert.ok(!pkg.files.includes('examples/'))
  })
})
