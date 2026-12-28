import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { readdirSync } from 'node:fs'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import driver from '../../driver.js'
import { DTYPE_TO_CODE } from '../../lib/dtype.js'
import {
  MLXError,
  ERR_CODES,
  MLXArray,
  isMetalAvailable,
  memorySnapshot,
  clearCache,
  evalSync,
  array,
  zeros,
  sum,
  mul,
  randomKey,
  fastMetalKernel,
  saveNpy,
  loadNpy,
  saveSafetensors,
  loadSafetensors,
  grad,
  compile
} from '../../index.js'

const hasMetal = isMetalAvailable()

function countOpenFds () {
  try {
    return readdirSync('/dev/fd').length
  } catch {
    return -1
  }
}

function buildRawSafetensorsBuffer (headerObj, payloadBytes) {
  const jsonBuf = Buffer.from(JSON.stringify(headerObj), 'utf8')
  const lenBuf = Buffer.alloc(8)
  lenBuf.writeBigUInt64LE(BigInt(jsonBuf.byteLength), 0)
  return Buffer.concat([lenBuf, jsonBuf, payloadBytes])
}

function buildRawNpyV1Buffer (headerDictStr, payloadBytes) {
  const magicAndVer = Buffer.from([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 0x01, 0x00])
  const rawHdr = Buffer.from(headerDictStr, 'latin1')
  const totalUnpadded = 10 + rawHdr.byteLength + 1
  const padSpaces = (16 - (totalUnpadded % 16)) % 16
  const paddedHdr = Buffer.concat([
    rawHdr,
    Buffer.alloc(padSpaces, 0x20),
    Buffer.from([0x0a])
  ])
  const lenBuf = Buffer.alloc(2)
  lenBuf.writeUInt16LE(paddedHdr.byteLength, 0)
  return Buffer.concat([magicAndVer, lenBuf, paddedHdr, payloadBytes])
}

describe('v0.5 native C11 / N-API adversarial security & memory-safety audit', { skip: !hasMetal }, () => {
  it('rejects embedded NUL bytes (\\0) directly at every C driver string boundary', async () => {
    using x = array([1.0, 2.0, 3.0, 4.0], [2, 2])
    using padVal = array(0.0)

    assert.throws(
      () => driver.loadNpy('/tmp/safe.npy\0../../etc/passwd', () => {}),
      err => err.code === 'MLX_ERR_INVALID_ARG'
    )
    assert.throws(
      () => driver.saveNpy('/tmp/safe.npy\0evil', x.ref, () => {}),
      err => err.code === 'MLX_ERR_INVALID_ARG'
    )
    assert.throws(
      () => driver.loadSafetensors('/tmp/safe.safetensors\0evil', () => {}),
      err => err.code === 'MLX_ERR_INVALID_ARG'
    )
    assert.throws(
      () => driver.saveSafetensors('/tmp/safe.safetensors\0evil', ['w'], [x.ref], [], [], () => {}),
      err => err.code === 'MLX_ERR_INVALID_ARG'
    )
    assert.throws(
      () => driver.saveSafetensors('/tmp/safe.safetensors', ['w\0evil'], [x.ref], [], [], () => {}),
      err => err.code === 'MLX_ERR_INVALID_ARG'
    )
    assert.throws(
      () => driver.saveSafetensors('/tmp/safe.safetensors', ['w'], [x.ref], ['k\0evil'], ['v'], () => {}),
      err => err.code === 'MLX_ERR_INVALID_ARG'
    )
    assert.throws(
      () => driver.saveSafetensors('/tmp/safe.safetensors', ['w'], [x.ref], ['k'], ['v\0evil'], () => {}),
      err => err.code === 'MLX_ERR_INVALID_ARG'
    )
    assert.throws(
      () => driver.einsum('ij,jk->ik\0evil', [x.ref, x.ref]),
      err => err.code === 'MLX_ERR_INVALID_ARG'
    )
    assert.throws(
      () => driver.stftPad(x.ref, 0, 1, 1, 'reflect\0evil'),
      err => err.code === 'MLX_ERR_INVALID_ARG'
    )
    assert.throws(
      () => driver.pad(x.ref, new Int32Array([0]), new Int32Array([1]), new Int32Array([1]), padVal.ref, 'constant\0evil'),
      err => err.code === 'MLX_ERR_INVALID_ARG'
    )
    assert.throws(
      () => driver.fastScaledDotProductAttention(x.ref, x.ref, x.ref, 1.0, 'causal\0evil', null),
      err => err.code === 'MLX_ERR_INVALID_ARG'
    )
    assert.throws(
      () => driver.quantize(x.ref, 64, 4, 'affine\0evil'),
      err => err.code === 'MLX_ERR_INVALID_ARG'
    )
    assert.throws(
      () => driver.fastMetalKernelNew('k\0evil', ['x'], ['y'], 'y[0] = x[0];', '', true, false),
      err => err.code === 'MLX_ERR_INVALID_ARG'
    )
    assert.throws(
      () => driver.fastMetalKernelNew('k_ok', ['x\0evil'], ['y'], 'y[0] = x[0];', '', true, false),
      err => err.code === 'MLX_ERR_INVALID_ARG'
    )
    assert.throws(
      () => driver.fastMetalKernelNew('k_ok', ['x'], ['y'], 'y[0] = x[0];\0evil', '', true, false),
      err => err.code === 'MLX_ERR_INVALID_ARG'
    )
  })

  it('guards native C allocateAlignedBuffer, ExtractShapeInt32, conv, tile, repeat, pad, and randomSplit against integer overflows', () => {
    // 1. Direct C allocateAlignedBuffer overflow / >4 GiB cap
    assert.throws(
      () => driver.allocateAlignedBuffer(Number.MAX_SAFE_INTEGER),
      err => err.code === 'MLX_ERR_INVALID_ARG'
    )
    assert.throws(
      () => driver.allocateAlignedBuffer(4 * 1024 * 1024 * 1024 + 1),
      err => err.code === 'MLX_ERR_INVALID_ARG'
    )

    // 2. Direct C ExtractShapeInt32 max rank > 64 & byte-size overflow
    assert.throws(
      () => driver.zeros(new Int32Array(65).fill(1), DTYPE_TO_CODE.float32),
      err => err.code === 'MLX_ERR_SHAPE_MISMATCH'
    )
    assert.throws(
      () => driver.zeros(new Int32Array([0x7fffffff, 0x7fffffff]), DTYPE_TO_CODE.float32),
      err => err.code === 'MLX_ERR_SHAPE_MISMATCH'
    )

    // 3. Direct C conv / convTranspose / repeat / tile / pad / randomSplit overflow guards
    using x1d = zeros([1, 65536, 1])
    using w1d = zeros([1, 3, 1])
    using padZero = array(0.0)
    assert.throws(
      () => driver.conv1d(x1d.ref, w1d.ref, 1, 0, 0x7fffffff, 1),
      err => err.code === 'MLX_ERR_SHAPE_MISMATCH'
    )
    assert.throws(
      () => driver.convTranspose1d(x1d.ref, w1d.ref, 65536, 0, 1, 0, 1),
      err => err.code === 'MLX_ERR_SHAPE_MISMATCH'
    )
    assert.throws(
      () => driver.stftPad(x1d.ref, 1, 0x7fffffff, 100, 'constant'),
      err => err.code === 'MLX_ERR_SHAPE_MISMATCH'
    )
    assert.throws(
      () => driver.repeat(x1d.ref, 65536, 1),
      err => err.code === 'MLX_ERR_SHAPE_MISMATCH'
    )
    assert.throws(
      () => driver.tile(x1d.ref, new Int32Array([1, 65536, 1])),
      err => err.code === 'MLX_ERR_SHAPE_MISMATCH'
    )
    assert.throws(
      () => driver.pad(x1d.ref, new Int32Array([1]), new Int32Array([0x7fffffff]), new Int32Array([10]), padZero.ref, 'constant'),
      err => err.code === 'MLX_ERR_SHAPE_MISMATCH'
    )

    using key = randomKey(99)
    assert.throws(
      () => driver.randomSplit(key.ref, 65537),
      err => err.code === 'MLX_ERR_INVALID_ARG'
    )
  })

  it('prevents C-level TOCTOU use-after-free when napi_get_element getters dispose MetalKernel, ValueAndGrad, or Closure handles', () => {
    using x = array([1.0, 2.0, 3.0, 4.0], [4])
    evalSync(x)
    clearCache()
    const baseMem = memorySnapshot().active

    // 1. Direct C fastMetalKernelApply where outputShapes[0] getter disposes MetalKernelResource mid-call!
    {
      const kHandle = driver.fastMetalKernelNew(
        'c_toctou_kernel',
        ['x'],
        ['y'],
        'uint i = thread_position_in_grid.x; if (i < 4) y[i] = x[i];',
        '',
        true,
        false
      )
      const evilShapes = []
      Object.defineProperty(evilShapes, 0, {
        get () {
          driver.freeMetalKernel(kHandle)
          return new Int32Array([4])
        },
        enumerable: true
      })
      evilShapes.length = 1

      assert.throws(
        () => driver.fastMetalKernelApply(
          kHandle,
          [x.ref],
          evilShapes,
          new Int32Array([DTYPE_TO_CODE.float32]),
          new Int32Array([4, 1, 1]),
          new Int32Array([4, 1, 1]),
          [],
          null,
          false
        ),
        err => err.code === 'MLX_ERR_DISPOSED'
      )
    }

    // 2. Direct C valueAndGradApply where inputs[0] getter disposes ValueAndGradResource mid-call!
    {
      const vagHandle = driver.valueAndGradNew(
        rawIn => [driver.cloneArrayRef(rawIn[0])],
        new Int32Array([0])
      )
      const evilInputs = []
      Object.defineProperty(evilInputs, 0, {
        get () {
          driver.freeValueAndGrad(vagHandle)
          return x.ref
        },
        enumerable: true
      })
      evilInputs.length = 1

      assert.throws(
        () => driver.valueAndGradApply(vagHandle, evilInputs),
        err => err.code === 'MLX_ERR_DISPOSED'
      )
    }

    // 3. Direct C closureApply where inputs[0] getter disposes ClosureResource (compileNew & checkpointNew) mid-call!
    for (const makeClosure of [
      () => driver.checkpointNew(rawIn => [driver.cloneArrayRef(rawIn[0])]),
      () => driver.compileNew(rawIn => [driver.cloneArrayRef(rawIn[0])], false)
    ]) {
      const cHandle = makeClosure()
      const evilInputs = []
      Object.defineProperty(evilInputs, 0, {
        get () {
          driver.freeClosure(cHandle)
          return x.ref
        },
        enumerable: true
      })
      evilInputs.length = 1

      assert.throws(
        () => driver.closureApply(cHandle, evilInputs),
        err => err.code === 'MLX_ERR_DISPOSED'
      )
    }

    clearCache()
    assert.equal(memorySnapshot().active - baseMem, 0)
  })

  it('rejects cross-magic external handle confusion across ArrayResource, MetalKernelResource, ClosureResource, and ValueAndGradResource', () => {
    using arr = array([1.0, 2.0])
    using kernel = fastMetalKernel({
      name: 'magic_test_k',
      inputNames: ['x'],
      outputNames: ['y'],
      source: 'y[0] = x[0];'
    })
    const ckptHandle = driver.checkpointNew(rawIn => [driver.cloneArrayRef(rawIn[0])])
    const vagHandle = driver.valueAndGradNew(rawIn => [driver.cloneArrayRef(rawIn[0])], new Int32Array([0]))

    try {
      // Array handle passed to Kernel / Closure / ValueAndGrad APIs
      assert.throws(() => driver.freeMetalKernel(arr.ref), err => err.code === 'MLX_ERR_INVALID_RESOURCE')
      assert.throws(() => driver.freeClosure(arr.ref), err => err.code === 'MLX_ERR_INVALID_RESOURCE')
      assert.throws(() => driver.freeValueAndGrad(arr.ref), err => err.code === 'MLX_ERR_INVALID_RESOURCE')
      assert.throws(() => driver.closureApply(arr.ref, [arr.ref]), err => err.code === 'MLX_ERR_INVALID_RESOURCE')
      assert.throws(() => driver.valueAndGradApply(arr.ref, [arr.ref]), err => err.code === 'MLX_ERR_INVALID_RESOURCE')

      // Kernel handle passed to Array / Closure / ValueAndGrad APIs
      assert.throws(() => driver.freeArray(kernel.ref), err => err.code === 'MLX_ERR_INVALID_RESOURCE')
      assert.throws(() => driver.arrayShape(kernel.ref), err => err.code === 'MLX_ERR_INVALID_RESOURCE')
      assert.throws(() => driver.freeClosure(kernel.ref), err => err.code === 'MLX_ERR_INVALID_RESOURCE')
      assert.throws(() => driver.freeValueAndGrad(kernel.ref), err => err.code === 'MLX_ERR_INVALID_RESOURCE')
      const forgedArr = new MLXArray(kernel.ref)
      assert.throws(() => forgedArr.shape, err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE)
      assert.throws(() => forgedArr.dispose(), err => err instanceof MLXError && err.code === ERR_CODES.INVALID_RESOURCE)

      // Closure & ValueAndGrad handles swapped with each other and with Array / Kernel
      assert.throws(() => driver.freeArray(ckptHandle), err => err.code === 'MLX_ERR_INVALID_RESOURCE')
      assert.throws(() => driver.freeMetalKernel(ckptHandle), err => err.code === 'MLX_ERR_INVALID_RESOURCE')
      assert.throws(() => driver.freeValueAndGrad(ckptHandle), err => err.code === 'MLX_ERR_INVALID_RESOURCE')
      assert.throws(() => driver.valueAndGradApply(ckptHandle, [arr.ref]), err => err.code === 'MLX_ERR_INVALID_RESOURCE')

      assert.throws(() => driver.freeArray(vagHandle), err => err.code === 'MLX_ERR_INVALID_RESOURCE')
      assert.throws(() => driver.freeMetalKernel(vagHandle), err => err.code === 'MLX_ERR_INVALID_RESOURCE')
      assert.throws(() => driver.freeClosure(vagHandle), err => err.code === 'MLX_ERR_INVALID_RESOURCE')
      assert.throws(() => driver.closureApply(vagHandle, [arr.ref]), err => err.code === 'MLX_ERR_INVALID_RESOURCE')

      // All 4 genuine handles remain completely uncorrupted!
      assert.deepEqual(arr.shape, [2])
      assert.equal(kernel.available, true)
    } finally {
      assert.equal(driver.freeClosure(ckptHandle), true)
      assert.equal(driver.freeValueAndGrad(vagHandle), true)
    }
  })

  it('loads real .safetensors files containing "__proto__", "constructor", and "prototype" keys safely with 0 B leak and defends grad/compile trees', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'mlx-sec-proto-'))
    const stPath = join(dir, 'proto-test.safetensors')

    try {
      clearCache()
      const baseMem = memorySnapshot().active

      // Craft a valid binary .safetensors file on disk with "__proto__", "constructor", and "prototype" tensor & metadata keys!
      const payload = Buffer.alloc(12 * 4)
      const view = new Float32Array(payload.buffer, payload.byteOffset, 12)
      for (let i = 0; i < 12; i++) view[i] = i + 1

      // Build JSON string manually because JS object literal { __proto__: ... } sets prototype instead of own key!
      const rawJson = JSON.stringify({
        __metadata__: {
          model: 'test',
          constructor: 'meta_ctor',
          prototype: 'meta_proto'
        },
        constructor: { dtype: 'F32', shape: [2, 2], data_offsets: [16, 32] },
        prototype: { dtype: 'F32', shape: [2, 2], data_offsets: [32, 48] }
      }).replace(
        '"__metadata__":{',
        '"__metadata__":{"__proto__":"meta_dunder_proto",'
      ).replace(
        /^\{"__metadata__"/,
        '{"__proto__":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"__metadata__"'
      )

      const jsonBuf = Buffer.from(rawJson, 'utf8')
      const lenBuf = Buffer.alloc(8)
      lenBuf.writeBigUInt64LE(BigInt(jsonBuf.byteLength), 0)
      await writeFile(stPath, Buffer.concat([lenBuf, jsonBuf, payload]))

      const dunderProto = '__' + 'proto__'
      {
        using bundle = await loadSafetensors(stPath)

        // Global Object.prototype and bundle prototypes are 100% untouched
        assert.equal(({}).dtype, undefined)
        assert.equal(({}).polluted, undefined)
        assert.equal(Object.getPrototypeOf(bundle.tensors), null)
        assert.equal(Object.getPrototypeOf(bundle.metadata), Object.prototype)

        // Metadata "__proto__" is an own enumerable string property
        assert.equal(Object.hasOwn(bundle.metadata, dunderProto), true)
        assert.equal(bundle.metadata[dunderProto], 'meta_dunder_proto')
        assert.equal(bundle.metadata.constructor, 'meta_ctor')
        assert.equal(bundle.metadata.prototype, 'meta_proto')

        // Tensor "__proto__" is a live MLXArray and disposes deterministically on `using` exit!
        assert.deepEqual(Array.from(bundle.tensors[dunderProto].toTypedArray()), [1, 2, 3, 4])
        assert.deepEqual(Array.from(bundle.tensors.constructor.toTypedArray()), [5, 6, 7, 8])
        assert.deepEqual(Array.from(bundle.tensors.prototype.toTypedArray()), [9, 10, 11, 12])
      }

      // Real Metal GPU autograd + compile over a parameter tree containing an own "__proto__" key
      {
        using w1 = array([2.0, 3.0])
        using w2 = array([4.0, 5.0])
        const params = {}
        Object.defineProperty(params, dunderProto, {
          value: w1,
          writable: true,
          enumerable: true,
          configurable: true
        })
        params.regular = w2

        using gradFn = grad(p => sum(mul(p[dunderProto], p.regular)))
        using compiledGrad = compile(gradFn)
        const g = compiledGrad(params)
        try {
          assert.equal(Object.getPrototypeOf(g), Object.prototype)
          assert.equal(Object.hasOwn(g, dunderProto), true)
          assert.deepEqual(Array.from(g[dunderProto].toTypedArray()), [4.0, 5.0])
          assert.deepEqual(Array.from(g.regular.toTypedArray()), [2.0, 3.0])
        } finally {
          g[dunderProto].dispose()
          g.regular.dispose()
        }
      }

      clearCache()
      assert.equal(memorySnapshot().active - baseMem, 0, 'Expected 0 B leaked Unified Memory after "__proto__" bundle & grad disposal')
    } finally {
      await rm(dir, { recursive: true, force: true })
    }
  })

  it('rejects hostile/corrupt .safetensors & .npy payloads and directory paths with MLX_ERR_IO, 0 leaked fds, and 0 B memory leak', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'mlx-sec-io-'))
    const subDir = join(dir, 'subdir')
    await mkdir(subDir)

    try {
      using sample = array([1.0, 2.0, 3.0, 4.0], [2, 2])
      evalSync(sample)
      clearCache()
      const baseMem = memorySnapshot().active
      const baseFds = countOpenFds()

      // 1. Directory path & non-existent parent directory rejections
      await assert.rejects(() => loadNpy(subDir), err => err instanceof MLXError && err.code === ERR_CODES.IO)
      await assert.rejects(() => loadSafetensors(subDir), err => err instanceof MLXError && err.code === ERR_CODES.IO)
      await assert.rejects(() => saveNpy(subDir, sample), err => err instanceof MLXError && err.code === ERR_CODES.IO)
      await assert.rejects(() => saveSafetensors(subDir, { w: sample }), err => err instanceof MLXError && err.code === ERR_CODES.IO)
      await assert.rejects(
        () => saveNpy(join(dir, 'missing_parent', 'x.npy'), sample),
        err => err instanceof MLXError && err.code === ERR_CODES.IO
      )
      await assert.rejects(
        () => saveSafetensors(join(dir, 'missing_parent', 'x.safetensors'), { w: sample }),
        err => err instanceof MLXError && err.code === ERR_CODES.IO
      )

      // 2. Hostile .npy fixtures
      const npyCases = [
        ['empty.npy', Buffer.alloc(0)],
        ['trunc5.npy', Buffer.from([0x93, 0x4e, 0x55, 0x4d, 0x50])],
        ['bad_magic.npy', Buffer.from('NOT_A_NUMPY_FILE_AT_ALL_1234567890')],
        ['bad_ver.npy', Buffer.from([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 0x09, 0x00, 0x20, 0x00])],
        // 12-byte v2 4 GiB header_len allocation bomb (0xFFFFFFFF)!
        ['v2_4gb_bomb.npy', Buffer.from([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 0x02, 0x00, 0xff, 0xff, 0xff, 0xff])],
        // Reversed ')' before '(' to test upstream size_t substr(st, ed - st) underflow guard
        ['reversed_parens.npy', buildRawNpyV1Buffer("{'descr': '<f4', 'fortran_order': False, 'shape': )4,(}", Buffer.alloc(16))],
        // Unsupported float64 ('<f8') and uint64 ('<u8') dtypes
        ['float64.npy', buildRawNpyV1Buffer("{'descr': '<f8', 'fortran_order': False, 'shape': (2,)}", Buffer.alloc(16))],
        ['uint64.npy', buildRawNpyV1Buffer("{'descr': '<u8', 'fortran_order': False, 'shape': (2,)}", Buffer.alloc(16))],
        // Truncated payload body (claims 16 floats = 64 B, provides only 4 B)
        ['trunc_body.npy', buildRawNpyV1Buffer("{'descr': '<f4', 'fortran_order': False, 'shape': (16,)}", Buffer.alloc(4))]
      ]

      for (const [name, buf] of npyCases) {
        const p = join(dir, name)
        await writeFile(p, buf)
        await assert.rejects(
          () => loadNpy(p),
          err => err instanceof MLXError && err.code === ERR_CODES.IO,
          `Expected loadNpy(${name}) to reject with MLX_ERR_IO`
        )
      }

      // 3. Hostile .safetensors fixtures
      const hugeLenBuf = Buffer.alloc(16)
      hugeLenBuf.writeBigUInt64LE(0xffffffffffffffffn, 0)

      const truncHeaderBuf = Buffer.alloc(12)
      truncHeaderBuf.writeBigUInt64LE(500n, 0)

      const stCases = [
        ['empty.safetensors', Buffer.alloc(0)],
        ['trunc4.safetensors', Buffer.from([1, 2, 3, 4])],
        ['u64_max_len.safetensors', hugeLenBuf],
        ['trunc_json.safetensors', truncHeaderBuf],
        ['bad_json.safetensors', (() => {
          const b = Buffer.from('{not valid json!!', 'utf8')
          const l = Buffer.alloc(8)
          l.writeBigUInt64LE(BigInt(b.byteLength), 0)
          return Buffer.concat([l, b])
        })()],
        ['array_root.safetensors', buildRawSafetensorsBuffer([1, 2, 3], Buffer.alloc(0))],
        ['oob_offsets.safetensors', buildRawSafetensorsBuffer(
          { w: { dtype: 'F32', shape: [2, 2], data_offsets: [0, 16] } },
          Buffer.alloc(4)
        )],
        ['inverted_offsets.safetensors', buildRawSafetensorsBuffer(
          { w: { dtype: 'F32', shape: [1], data_offsets: [8, 4] } },
          Buffer.alloc(16)
        )],
        ['neg_shape.safetensors', buildRawSafetensorsBuffer(
          { w: { dtype: 'F32', shape: [-1, 4], data_offsets: [0, 0] } },
          Buffer.alloc(16)
        )],
        // 2^64 multiplication wrap-around: 4294967296 * 1073741824 * 4 === 0 (mod 2^64)!
        ['mul_wrap_2pow64.safetensors', buildRawSafetensorsBuffer(
          { w: { dtype: 'F32', shape: [1073741824, 1073741824, 4], data_offsets: [0, 0] } },
          Buffer.alloc(0)
        )],
        // Unsupported U64 dtype in .safetensors
        ['uint64_dtype.safetensors', buildRawSafetensorsBuffer(
          { w: { dtype: 'U64', shape: [2], data_offsets: [0, 16] } },
          Buffer.alloc(16)
        )]
      ]

      for (const [name, buf] of stCases) {
        const p = join(dir, name)
        await writeFile(p, buf)
        await assert.rejects(
          () => loadSafetensors(p),
          err => err instanceof MLXError && err.code === ERR_CODES.IO,
          `Expected loadSafetensors(${name}) to reject with MLX_ERR_IO`
        )
      }

      // Verify 0 leaked file descriptors and 0 B leaked Unified Memory across all 20+ hostile loads!
      if (baseFds > 0) {
        const afterFds = countOpenFds()
        assert.ok(
          afterFds <= baseFds + 1,
          `Expected 0 leaked file descriptors across hostile I/O cases (before=${baseFds}, after=${afterFds})`
        )
      }

      clearCache()
      assert.equal(memorySnapshot().active - baseMem, 0, 'Hostile binary file rejections must leak 0 B Unified Memory')
    } finally {
      await rm(dir, { recursive: true, force: true })
    }
  })
})
