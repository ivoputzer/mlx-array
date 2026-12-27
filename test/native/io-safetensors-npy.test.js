import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtemp, rm, unlink, writeFile } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import {
  MLXError,
  ERR_CODES,
  isMetalAvailable,
  array,
  arange,
  loadNpy,
  saveNpy,
  loadSafetensors,
  saveSafetensors
} from '../../index.js'

describe('native Safetensors & NPY disk I/O round-trip and corrupt-file safety', { skip: !isMetalAvailable() }, () => {
  it('round-trips .npy files across float32, float16, int32, uint8, and transposed non-contiguous views', async () => {
    const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'mlx-array-npy-'))
    try {
      // 1. float32
      const f32Path = path.join(tmpDir, 'f32.npy')
      using f32 = array([[1.25, -2.5], [3.75, 0.0]])
      await saveNpy(f32Path, f32)
      using f32Loaded = await loadNpy(f32Path)
      assert.equal(f32Loaded.dtype, 'float32')
      assert.deepEqual(f32Loaded.shape, [2, 2])
      assert.deepEqual(f32Loaded.toArray(), [[1.25, -2.5], [3.75, 0.0]])

      // 2. float16
      const f16Path = path.join(tmpDir, 'f16.npy')
      using f16 = array([0.5, -1.25, 4.0], [3], { dtype: 'float16' })
      await saveNpy(f16Path, f16)
      using f16Loaded = await loadNpy(f16Path)
      assert.equal(f16Loaded.dtype, 'float16')
      assert.deepEqual(Array.from(f16Loaded.toFloat32Array()), [0.5, -1.25, 4.0])

      // 3. int32 & uint8
      const i32Path = path.join(tmpDir, 'i32.npy')
      using i32 = array(new Int32Array([-100, 0, 42, 99999]), [2, 2])
      await saveNpy(i32Path, i32)
      using i32Loaded = await loadNpy(i32Path)
      assert.equal(i32Loaded.dtype, 'int32')
      assert.deepEqual(i32Loaded.toArray(), [[-100, 0], [42, 99999]])

      const u8Path = path.join(tmpDir, 'u8.npy')
      using u8 = array(new Uint8Array([0, 127, 255]), [3])
      await saveNpy(u8Path, u8)
      using u8Loaded = await loadNpy(u8Path)
      assert.equal(u8Loaded.dtype, 'uint8')
      assert.deepEqual(Array.from(u8Loaded.toTypedArray()), [0, 127, 255])

      // 4. Non-contiguous strided transposed view
      const trPath = path.join(tmpDir, 'transposed.npy')
      using base = arange(1, 7, 1, { dtype: 'float32' }).reshape([2, 3])
      using stridedView = base.T // shape [3, 2], strides [1, 3]
      await saveNpy(trPath, stridedView)
      using trLoaded = await loadNpy(trPath)
      assert.deepEqual(trLoaded.shape, [3, 2])
      assert.deepEqual(trLoaded.toArray(), [[1, 4], [2, 5], [3, 6]])
    } finally {
      await rm(tmpDir, { recursive: true, force: true })
    }
  })

  it('round-trips .safetensors with mixed dtypes, strided views, metadata, and using auto-disposal', async () => {
    const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'mlx-array-st-'))
    const stFile = path.join(tmpDir, 'kv-cache.safetensors')

    try {
      using kBase = array([[0.5, -1.0, 1.5], [2.0, -2.5, 3.0]], { dtype: 'float16' })
      using kCache = kBase.T // strided [3, 2] float16 view
      using vCache = array([[1.0, 0.25], [-0.5, 2.0], [0.75, -1.5]], { dtype: 'float16' })
      using tokenIds = array(new Int32Array([101, 2054, 999, 102]), [4])
      using pooledEmb = array([0.125, -0.5, 0.75, 0.25], [4], { dtype: 'float32' })

      await saveSafetensors(
        stFile,
        {
          'layers.0.keys': kCache,
          'layers.0.values': vCache,
          token_ids: tokenIds,
          embedding: pooledEmb
        },
        {
          model: 'Qwen3.5',
          paddingCounts: '0,2'
        }
      )

      let refs = []
      {
        using bundle = await loadSafetensors(stFile)
        // Unlink file immediately while bundle is still live to prove fd is already closed!
        await unlink(stFile)

        assert.deepEqual(bundle.metadata, {
          model: 'Qwen3.5',
          paddingCounts: '0,2'
        })

        const { tensors } = bundle
        refs = Object.values(tensors)
        assert.equal(refs.length, 4)

        assert.equal(tensors['layers.0.keys'].dtype, 'float16')
        assert.deepEqual(tensors['layers.0.keys'].shape, [3, 2])
        assert.deepEqual(tensors['layers.0.keys'].toArray(), [[0.5, 2.0], [-1.0, -2.5], [1.5, 3.0]])

        assert.equal(tensors['layers.0.values'].dtype, 'float16')
        assert.deepEqual(tensors['layers.0.values'].toArray(), [[1.0, 0.25], [-0.5, 2.0], [0.75, -1.5]])

        assert.equal(tensors.token_ids.dtype, 'int32')
        assert.deepEqual(tensors.token_ids.toArray(), [101, 2054, 999, 102])

        assert.equal(tensors.embedding.dtype, 'float32')
        assert.deepEqual(tensors.embedding.toArray(), [0.125, -0.5, 0.75, 0.25])
      }

      // Every tensor in the bundle must be disposed upon exiting the `using` block!
      for (const t of refs) {
        assert.equal(t.available, false)
      }
    } finally {
      await rm(tmpDir, { recursive: true, force: true })
    }
  })

  it('rejects missing and corrupt .safetensors / .npy files cleanly with MLX_ERR_IO', async () => {
    const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'mlx-array-corrupt-'))
    try {
      // Missing files
      await assert.rejects(
        () => loadSafetensors(path.join(tmpDir, 'nonexistent.safetensors')),
        err => err instanceof MLXError && err.code === ERR_CODES.IO
      )
      await assert.rejects(
        () => loadNpy(path.join(tmpDir, 'nonexistent.npy')),
        err => err instanceof MLXError && err.code === ERR_CODES.IO
      )

      // Corrupt files
      const badSt = path.join(tmpDir, 'corrupt.safetensors')
      const badNpy = path.join(tmpDir, 'corrupt.npy')
      await writeFile(badSt, Buffer.from('not a safetensor header at all'))
      await writeFile(badNpy, Buffer.from('not an npy magic header'))

      await assert.rejects(
        () => loadSafetensors(badSt),
        err => err instanceof MLXError && err.code === ERR_CODES.IO
      )
      await assert.rejects(
        () => loadNpy(badNpy),
        err => err instanceof MLXError && err.code === ERR_CODES.IO
      )

      // Unwritable target directory
      using x = array([1, 2, 3])
      await assert.rejects(
        () => saveNpy(path.join(tmpDir, 'missing-subdir', 'out.npy'), x),
        err => err instanceof MLXError && err.code === ERR_CODES.IO
      )
      await assert.rejects(
        () => saveSafetensors(path.join(tmpDir, 'missing-subdir', 'out.safetensors'), { x }),
        err => err instanceof MLXError && err.code === ERR_CODES.IO
      )
    } finally {
      await rm(tmpDir, { recursive: true, force: true })
    }
  })
})
