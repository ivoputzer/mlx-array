import { describe, it, before, after } from 'node:test'
import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { mkdtemp, rm } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import {
  array,
  clearCache,
  conv1d,
  conv2d,
  convTranspose1d,
  convTranspose2d,
  dequantize,
  einsum,
  eye,
  fastRmsNorm,
  fastRope,
  fastScaledDotProductAttention,
  fft2,
  gatherQmm,
  groupNorm,
  ifft2,
  irfft,
  isMetalAvailable,
  linalgCholesky,
  linalgInv,
  linalgQr,
  linalgSolve,
  linalgSvd,
  loadNpy,
  loadSafetensors,
  matmul,
  mean,
  memorySnapshot,
  quantize,
  quantizedMatmul,
  rfft,
  saveNpy,
  saveSafetensors,
  silu,
  slice,
  square,
  stftMagnitude,
  sub,
  tanh,
  tidy,
  transpose,
  tril,
  valueAndGrad
} from '../../index.js'

const ORACLE_SCRIPT = fileURLToPath(new URL('./oracle.py', import.meta.url))

function probeOracleRunner () {
  // 1. Direct python3 with numpy (+ optional mlx.core)
  const directPy = spawnSync(
    'python3',
    ['-c', 'import json, numpy as np; mx_ver = None\ntry:\n import mlx.core as mx; mx_ver = mx.__version__\nexcept Exception:\n pass\nprint(json.dumps({"numpy": np.__version__, "mlx": mx_ver}))'],
    { encoding: 'utf8', timeout: 15000 }
  )
  if (directPy.status === 0) {
    try {
      const info = JSON.parse(directPy.stdout.trim())
      return {
        available: true,
        cmd: 'python3',
        argsPrefix: [],
        numpyVersion: info.numpy,
        mlxVersion: info.mlx
      }
    } catch {
      // fall through to uv probe
    }
  }

  // 2. uv run --with numpy --with mlx python3 (or --with numpy fallback)
  for (const withMlx of [true, false]) {
    const uvArgs = withMlx
      ? ['run', '--with', 'numpy', '--with', 'mlx', 'python3']
      : ['run', '--with', 'numpy', 'python3']
    const probe = spawnSync(
      'uv',
      [
        ...uvArgs,
        '-c',
        'import json, numpy as np; mx_ver = None\ntry:\n import mlx.core as mx; mx_ver = mx.__version__\nexcept Exception:\n pass\nprint(json.dumps({"numpy": np.__version__, "mlx": mx_ver}))'
      ],
      { encoding: 'utf8', timeout: 120000 }
    )
    if (probe.status === 0) {
      try {
        const lines = probe.stdout.trim().split('\n')
        const info = JSON.parse(lines[lines.length - 1])
        return {
          available: true,
          cmd: 'uv',
          argsPrefix: uvArgs,
          numpyVersion: info.numpy,
          mlxVersion: info.mlx
        }
      } catch {
        // continue fallback
      }
    }
  }

  return {
    available: false,
    reason: 'Neither python3+numpy nor uv+numpy is accessible in this environment'
  }
}

function makeDeterministicFloat32 (length, seedOffset = 1, scale = 0.5) {
  let state = (0x9e3779b9 ^ (seedOffset * 0x85ebca6b)) >>> 0
  const out = new Float32Array(length)
  for (let i = 0; i < length; i++) {
    state = (state + 0x6d2b79f5) >>> 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    const u = ((t ^ (t >>> 14)) >>> 0) / 4294967296
    out[i] = (u * 2 - 1) * scale
  }
  return out
}

function makeSpdMatrixFloat32 (n, seedOffset = 101) {
  const raw = makeDeterministicFloat32(n * n, seedOffset, 0.6)
  const spd = new Float32Array(n * n)
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let acc = i === j ? 2.5 : 0.0
      for (let k = 0; k < n; k++) {
        acc += raw[i * n + k] * raw[j * n + k]
      }
      spd[i * n + j] = acc
    }
  }
  return spd
}

const parityReport = []

function assertAllClose (label, actualTensor, expectedTensor, { atol = 1e-5, rtol = 1e-4 } = {}) {
  assert.deepEqual(
    actualTensor.shape,
    expectedTensor.shape,
    `${label}: shape mismatch [${actualTensor.shape}] vs [${expectedTensor.shape}]`
  )
  const actual = actualTensor.toFloat32Array()
  const expected = expectedTensor.toFloat32Array()
  assert.equal(actual.length, expected.length)

  let maxAbs = 0
  let maxRel = 0
  for (let i = 0; i < actual.length; i++) {
    const a = actual[i]
    const e = expected[i]
    assert.ok(Number.isFinite(a), `${label}[${i}] is non-finite: ${a}`)
    const diff = Math.abs(a - e)
    const rel = Math.abs(e) > atol ? diff / Math.abs(e) : 0
    if (diff > maxAbs) maxAbs = diff
    if (rel > maxRel) maxRel = rel
    const tol = atol + rtol * Math.abs(e)
    assert.ok(
      diff <= tol,
      `${label}[${i}] exceeded tolerance: actual=${a}, expected=${e}, |diff|=${diff} > tol=${tol} (atol=${atol}, rtol=${rtol})`
    )
  }

  parityReport.push({ label, maxAbs, maxRel, atol, rtol })
}

const hasMetal = isMetalAvailable()
const oracleRunner = hasMetal
  ? probeOracleRunner()
  : { available: false, reason: 'Apple Silicon Metal GPU is unavailable' }

describe('v0.7 cross-engine differential numerical parity (NumPy & Python mlx.core via .safetensors/.npy)', () => {
  let workDir = null
  let inputsBundle = null
  let numpyRefs = null
  let mlxRefs = null
  let baselineActive = 0

  before(async () => {
    if (!hasMetal || !oracleRunner.available) return

    clearCache()
    baselineActive = memorySnapshot().active
    workDir = await mkdtemp(path.join(os.tmpdir(), 'mlx-parity-'))

    const inputsPath = path.join(workDir, 'inputs.safetensors')
    const npyInputPath = path.join(workDir, 'input_sample.npy')

    // Build deterministic binary inputs across all operator families inside tidy() -> disk
    const tensorsToSave = {
      a_base: array(makeDeterministicFloat32(5 * 6 * 4, 1, 1.0), [5, 6, 4]),
      b_base: array(makeDeterministicFloat32(5 * 7 * 6, 2, 1.0), [5, 7, 6]),
      a_base_f16: array(makeDeterministicFloat32(5 * 6 * 4, 3, 1.0), [5, 6, 4], { dtype: 'float16' }),
      b_base_f16: array(makeDeterministicFloat32(5 * 7 * 6, 4, 1.0), [5, 7, 6], { dtype: 'float16' }),
      a_base_bf16: array(makeDeterministicFloat32(5 * 6 * 4, 5, 1.0), [5, 6, 4], { dtype: 'bfloat16' }),
      b_base_bf16: array(makeDeterministicFloat32(5 * 7 * 6, 6, 1.0), [5, 7, 6], { dtype: 'bfloat16' }),
      einsum_q: array(makeDeterministicFloat32(2 * 3 * 4 * 8, 7, 0.7), [2, 3, 4, 8]),
      einsum_k: array(makeDeterministicFloat32(2 * 3 * 5 * 8, 8, 0.7), [2, 3, 5, 8]),
      einsum_u: array(makeDeterministicFloat32(6, 9, 1.5), [6]),
      einsum_v: array(makeDeterministicFloat32(5, 10, 1.5), [5]),

      c1_x: array(makeDeterministicFloat32(2 * 11 * 4, 11, 0.8), [2, 11, 4]),
      c1_w: array(makeDeterministicFloat32(6 * 3 * 2, 12, 0.5), [6, 3, 2]),
      c1_b: array(makeDeterministicFloat32(6, 13, 0.3), [6]),
      c2_x: array(makeDeterministicFloat32(2 * 7 * 8 * 4, 14, 0.8), [2, 7, 8, 4]),
      c2_w: array(makeDeterministicFloat32(6 * 3 * 3 * 2, 15, 0.5), [6, 3, 3, 2]),
      c2_b: array(makeDeterministicFloat32(6, 16, 0.3), [6]),
      ct1_x: array(makeDeterministicFloat32(2 * 6 * 4, 17, 0.8), [2, 6, 4]),
      ct1_w_iok: array(makeDeterministicFloat32(4 * 3 * 3, 18, 0.5), [4, 3, 3]),
      ct1_b: array(makeDeterministicFloat32(6, 19, 0.3), [6]),
      ct2_x: array(makeDeterministicFloat32(2 * 4 * 5 * 4, 20, 0.8), [2, 4, 5, 4]),
      ct2_w_iohw: array(makeDeterministicFloat32(4 * 2 * 3 * 3, 21, 0.5), [4, 2, 3, 3]),
      ct2_b: array(makeDeterministicFloat32(4, 22, 0.3), [4]),
      gn_x_nchw: array(makeDeterministicFloat32(2 * 8 * 5 * 6, 23, 1.2), [2, 8, 5, 6]),
      gn_w: array(makeDeterministicFloat32(8, 24, 0.9), [8]),
      gn_b: array(makeDeterministicFloat32(8, 25, 0.2), [8]),

      fft1_x: array(makeDeterministicFloat32(3 * 16, 26, 1.0), [3, 16]),
      fft2_img: array(makeDeterministicFloat32(6 * 10, 27, 1.0), [6, 10]),
      stft_pcm_1d: array(makeDeterministicFloat32(128, 28, 0.9), [128]),
      stft_pcm_2d: array(makeDeterministicFloat32(2 * 128, 29, 0.9), [2, 128]),

      la_rect: array(makeDeterministicFloat32(5 * 4, 30, 1.1), [5, 4]),
      la_spd: array(makeSpdMatrixFloat32(4, 31), [4, 4]),
      la_rhs_1d: array(makeDeterministicFloat32(4, 32, 1.0), [4]),
      la_rhs_2d: array(makeDeterministicFloat32(4 * 3, 33, 1.0), [4, 3]),
      la_spd_3d: array(
        Float32Array.from([...makeSpdMatrixFloat32(4, 34), ...makeSpdMatrixFloat32(4, 35)]),
        [2, 4, 4]
      ),
      la_rhs_3d: array(makeDeterministicFloat32(2 * 4 * 2, 36, 1.0), [2, 4, 2]),

      mlx_rms_x: array(makeDeterministicFloat32(2 * 5 * 32, 40, 1.0), [2, 5, 32]),
      mlx_rms_w: array(makeDeterministicFloat32(32, 41, 0.8), [32]),
      mlx_rope_x: array(makeDeterministicFloat32(2 * 4 * 6 * 16, 42, 1.0), [2, 4, 6, 16]),
      mlx_rope_offsets: array(new Int32Array([2, 7]), [2], { dtype: 'int32' }),
      mlx_sdpa_q: array(makeDeterministicFloat32(2 * 8 * 12 * 32, 43, 0.5), [2, 8, 12, 32]),
      mlx_sdpa_k: array(makeDeterministicFloat32(2 * 2 * 12 * 32, 44, 0.5), [2, 2, 12, 32]),
      mlx_sdpa_v: array(makeDeterministicFloat32(2 * 2 * 12 * 32, 45, 0.5), [2, 2, 12, 32]),
      mlx_sdpa_mask: array(makeDeterministicFloat32(1 * 1 * 12 * 12, 46, 0.4), [1, 1, 12, 12]),
      mlx_q_x: array(makeDeterministicFloat32(3 * 64, 47, 0.6), [3, 64]),
      mlx_q_w: array(makeDeterministicFloat32(8 * 64, 48, 0.6), [8, 64]),
      mlx_moe_x: array(makeDeterministicFloat32(5 * 1 * 1 * 64, 49, 0.6), [5, 1, 1, 64]),
      mlx_moe_w: array(makeDeterministicFloat32(4 * 8 * 64, 50, 0.6), [4, 8, 64]),
      mlx_moe_idx: array(new Uint32Array([0, 2, 1, 3, 2, 0, 3, 1, 0, 1]), [5, 2], { dtype: 'uint32' }),
      mlx_ag_x: array(makeDeterministicFloat32(4 * 8, 51, 0.7), [4, 8]),
      mlx_ag_w1: array(makeDeterministicFloat32(8 * 6, 52, 0.5), [8, 6]),
      mlx_ag_w2: array(makeDeterministicFloat32(6 * 3, 53, 0.5), [6, 3]),
      mlx_ag_y: array(makeDeterministicFloat32(4 * 3, 54, 0.7), [4, 3])
    }

    const npySample = array(makeDeterministicFloat32(3 * 5, 60, 1.5), [3, 5])
    try {
      await saveSafetensors(inputsPath, tensorsToSave, { suite: 'mlx-array-v0.7-parity' })
      await saveNpy(npyInputPath, npySample)
    } finally {
      npySample.dispose()
      for (const t of Object.values(tensorsToSave)) t.dispose()
    }

    const res = spawnSync(
      oracleRunner.cmd,
      [...oracleRunner.argsPrefix, ORACLE_SCRIPT, workDir],
      { encoding: 'utf8', timeout: 120000 }
    )
    if (res.status !== 0) {
      throw new Error(`Python oracle.py failed (exit ${res.status}):\n${res.stderr || res.stdout}`)
    }

    inputsBundle = await loadSafetensors(inputsPath)
    numpyRefs = await loadSafetensors(path.join(workDir, 'refs_numpy.safetensors'))
    if (oracleRunner.mlxVersion) {
      mlxRefs = await loadSafetensors(path.join(workDir, 'refs_mlx.safetensors'))
    }
  })

  after(async () => {
    inputsBundle?.dispose()
    numpyRefs?.dispose()
    mlxRefs?.dispose()

    if (parityReport.length > 0) {
      const summaryLines = parityReport.map(
        r => `  ${r.label.padEnd(36)} maxAbs=${r.maxAbs.toExponential(2)}  maxRel=${r.maxRel.toExponential(2)}`
      )
      process.stdout.write(
        `\n[parity] Differential oracle summary (NumPy ${oracleRunner.numpyVersion}` +
        `${oracleRunner.mlxVersion ? `, Python MLX ${oracleRunner.mlxVersion}` : ''}):\n` +
        `${summaryLines.join('\n')}\n`
      )
    }

    if (workDir) {
      await rm(workDir, { recursive: true, force: true })
    }
    if (hasMetal && oracleRunner.available) {
      clearCache()
      assert.equal(memorySnapshot().active, baselineActive, 'Differential parity suite leaked active Unified Memory')
    }
  })

  it('matches NumPy on non-contiguous strided transpose + slice + matmul & einsum (float32, float16, bfloat16) and .npy binary exchange', async t => {
    if (!hasMetal || !oracleRunner.available) {
      t.skip(oracleRunner.reason)
      return
    }

    const inp = inputsBundle.tensors
    const ref = numpyRefs.tensors

    tidy(() => {
      const aView = slice(transpose(inp.a_base, [2, 0, 1]), [0, 1, 0], [4, 5, 6], [2, 1, 2])
      const bView = slice(transpose(inp.b_base, [0, 2, 1]), [1, 0, 1], [5, 6, 7], [2, 2, 2])
      assertAllClose('numpy:strided_matmul_f32', matmul(aView, bView), ref.strided_matmul_f32)
      assertAllClose('numpy:einsum_bmm_f32', einsum('bik,bkj->bij', aView, bView), ref.einsum_bmm_f32)

      const aF16 = slice(transpose(inp.a_base_f16, [2, 0, 1]), [0, 1, 0], [4, 5, 6], [2, 1, 2])
      const bF16 = slice(transpose(inp.b_base_f16, [0, 2, 1]), [1, 0, 1], [5, 6, 7], [2, 2, 2])
      assertAllClose('numpy:strided_matmul_f16', matmul(aF16, bF16), ref.strided_matmul_f16, { atol: 2e-2, rtol: 2e-2 })

      const aBf16 = slice(transpose(inp.a_base_bf16, [2, 0, 1]), [0, 1, 0], [4, 5, 6], [2, 1, 2])
      const bBf16 = slice(transpose(inp.b_base_bf16, [0, 2, 1]), [1, 0, 1], [5, 6, 7], [2, 2, 2])
      assertAllClose('numpy:strided_matmul_bf16', matmul(aBf16, bBf16), ref.strided_matmul_bf16, { atol: 2e-2, rtol: 2e-2 })

      assertAllClose('numpy:einsum_attn_f32', einsum('bhld,bhmd->bhlm', inp.einsum_q, inp.einsum_k), ref.einsum_attn_f32)
      assertAllClose('numpy:einsum_outer_f32', einsum('i,j->ij', inp.einsum_u, inp.einsum_v), ref.einsum_outer_f32)
    })

    using npyIn = await loadNpy(path.join(workDir, 'input_sample.npy'))
    using npyRef = await loadNpy(path.join(workDir, 'oracle_sample.npy'))
    tidy(() => {
      assertAllClose('numpy:npy_tanh_f32', tanh(npyIn), npyRef)
    })
  })

  it('matches NumPy on grouped conv1d, conv2d, convTranspose1d (IOK), convTranspose2d (IOHW) & groupNorm (NHWC/NCHW)', t => {
    if (!hasMetal || !oracleRunner.available) {
      t.skip(oracleRunner.reason)
      return
    }

    const inp = inputsBundle.tensors
    const ref = numpyRefs.tensors

    tidy(() => {
      const y1Nlc = conv1d(inp.c1_x, inp.c1_w, {
        stride: 2,
        padding: 1,
        dilation: 2,
        groups: 2,
        bias: inp.c1_b,
        layout: 'NLC'
      })
      assertAllClose('numpy:conv1d_nlc_g2', y1Nlc, ref.conv1d_nlc)

      const x1Ncl = transpose(inp.c1_x, [0, 2, 1])
      const y1Ncl = conv1d(x1Ncl, inp.c1_w, {
        stride: 2,
        padding: 1,
        dilation: 2,
        groups: 2,
        bias: inp.c1_b,
        layout: 'NCL'
      })
      assertAllClose('numpy:conv1d_ncl_g2', y1Ncl, ref.conv1d_ncl)

      const y2 = conv2d(inp.c2_x, inp.c2_w, {
        stride: [2, 1],
        padding: [1, 2],
        dilation: [2, 1],
        groups: 2,
        bias: inp.c2_b,
        layout: 'NHWC'
      })
      assertAllClose('numpy:conv2d_nhwc_g2', y2, ref.conv2d_nhwc)

      const yt1 = convTranspose1d(inp.ct1_x, inp.ct1_w_iok, {
        stride: 2,
        padding: 1,
        dilation: 1,
        outputPadding: 1,
        groups: 2,
        weightLayout: 'IOK',
        bias: inp.ct1_b,
        layout: 'NLC'
      })
      assertAllClose('numpy:convTranspose1d_iok_g2', yt1, ref.conv_t1d_iok_nlc)

      const yt2Nhwc = convTranspose2d(inp.ct2_x, inp.ct2_w_iohw, {
        stride: [2, 2],
        padding: [1, 1],
        dilation: [1, 1],
        outputPadding: [1, 0],
        groups: 2,
        weightLayout: 'IOHW',
        bias: inp.ct2_b,
        layout: 'NHWC'
      })
      assertAllClose('numpy:convTranspose2d_iohw_nhwc_g2', yt2Nhwc, ref.conv_t2d_iohw_nhwc)

      const xt2Nchw = transpose(inp.ct2_x, [0, 3, 1, 2])
      const yt2Nchw = convTranspose2d(xt2Nchw, inp.ct2_w_iohw, {
        stride: [2, 2],
        padding: [1, 1],
        dilation: [1, 1],
        outputPadding: [1, 0],
        groups: 2,
        weightLayout: 'IOHW',
        bias: inp.ct2_b,
        layout: 'NCHW'
      })
      assertAllClose('numpy:convTranspose2d_iohw_nchw_g2', yt2Nchw, ref.conv_t2d_iohw_nchw)

      const gnNchw = groupNorm(inp.gn_x_nchw, inp.gn_w, inp.gn_b, { numGroups: 4, eps: 1e-5, layout: 'NCHW' })
      assertAllClose('numpy:groupNorm_nchw', gnNchw, ref.group_norm_nchw)

      const gnInNhwc = transpose(inp.gn_x_nchw, [0, 2, 3, 1])
      const gnNhwc = groupNorm(gnInNhwc, inp.gn_w, inp.gn_b, { numGroups: 4, eps: 1e-5, layout: 'NHWC' })
      assertAllClose('numpy:groupNorm_nhwc', gnNhwc, ref.group_norm_nhwc)

      const gnF16 = groupNorm(
        gnInNhwc.astype('float16'),
        inp.gn_w.astype('float16'),
        inp.gn_b.astype('float16'),
        { numGroups: 4, eps: 1e-5, layout: 'NHWC' }
      )
      assertAllClose('numpy:groupNorm_nhwc_f16', gnF16, ref.group_norm_nhwc_f16, { atol: 2e-2, rtol: 2e-2 })
    })
  })

  it('matches NumPy on rfft/irfft, fft2/ifft2, and 1D/2D stftMagnitude', t => {
    if (!hasMetal || !oracleRunner.available) {
      t.skip(oracleRunner.reason)
      return
    }

    const inp = inputsBundle.tensors
    const ref = numpyRefs.tensors

    tidy(() => {
      const f1 = rfft(inp.fft1_x, { axis: -1, norm: 'ortho' })
      assertAllClose('numpy:rfft_real', f1.real, ref.rfft_real)
      assertAllClose('numpy:rfft_imag', f1.imag, ref.rfft_imag)
      const rec1 = irfft(f1, { n: inp.fft1_x.shape[1], axis: -1, norm: 'ortho' })
      assertAllClose('numpy:irfft_rec', rec1, ref.irfft_rec)

      const f2 = fft2(inp.fft2_img, { axes: [-2, -1], norm: 'ortho' })
      assertAllClose('numpy:fft2_real', f2.real, ref.fft2_real)
      assertAllClose('numpy:fft2_imag', f2.imag, ref.fft2_imag)
      const rec2 = ifft2(f2, { axes: [-2, -1], norm: 'ortho' })
      assertAllClose('numpy:ifft2_real', rec2.real, ref.ifft2_real)
      assertAllClose('numpy:ifft2_imag', rec2.imag, ref.ifft2_imag)

      const stft1 = stftMagnitude(inp.stft_pcm_1d, {
        nFft: 32,
        hopLength: 16,
        winLength: 24,
        center: 'reflect',
        power: false
      })
      assertAllClose('numpy:stftMagnitude_1d', stft1, ref.stft_mag_1d)

      const stft2 = stftMagnitude(inp.stft_pcm_2d, {
        nFft: 32,
        hopLength: 16,
        winLength: 24,
        center: 'reflect',
        power: true
      })
      assertAllClose('numpy:stftMagnitude_2d_power', stft2, ref.stft_pow_2d)
    })
  })

  it('matches NumPy on linalgQr, linalgSvd, linalgInv, linalgCholesky, and 1D/2D/3D linalgSolve', t => {
    if (!hasMetal || !oracleRunner.available) {
      t.skip(oracleRunner.reason)
      return
    }

    const inp = inputsBundle.tensors
    const ref = numpyRefs.tensors

    tidy(() => {
      const { q, r } = linalgQr(inp.la_rect)
      assertAllClose('numpy:qr_reconstruction', matmul(q, r), inp.la_rect)
      assertAllClose('numpy:qr_orthonormality', matmul(transpose(q), q), eye(4))
      assertAllClose('numpy:qr_r_strictly_upper', tril(r, -1), array(new Float32Array(16), [4, 4]))
      assertAllClose('numpy:qr_abs_q', q.abs(), ref.qr_abs_q)
      assertAllClose('numpy:qr_abs_r', r.abs(), ref.qr_abs_r)

      const sOnly = linalgSvd(inp.la_rect, { computeUv: false })
      assertAllClose('numpy:svd_singular_values', sOnly, ref.svd_s)

      assertAllClose('numpy:linalgInv', linalgInv(inp.la_spd), ref.inv_spd)
      assertAllClose('numpy:linalgCholesky_lower', linalgCholesky(inp.la_spd, { upper: false }), ref.chol_lower)
      assertAllClose('numpy:linalgCholesky_upper', linalgCholesky(inp.la_spd, { upper: true }), ref.chol_upper)

      assertAllClose('numpy:linalgSolve_1d', linalgSolve(inp.la_spd, inp.la_rhs_1d), ref.solve_1d)
      assertAllClose('numpy:linalgSolve_2d', linalgSolve(inp.la_spd, inp.la_rhs_2d), ref.solve_2d)
      assertAllClose('numpy:linalgSolve_3d_batched', linalgSolve(inp.la_spd_3d, inp.la_rhs_3d), ref.solve_3d)
    })
  })

  it('matches upstream Python mlx.core on fastRmsNorm, fastRope, GQA SDPA, 4-bit/6-bit QMM, MoE gatherQmm, and valueAndGrad', t => {
    if (!hasMetal || !oracleRunner.available) {
      t.skip(oracleRunner.reason)
      return
    }
    if (!mlxRefs) {
      t.skip('Python mlx.core is not installed in the detected Python oracle environment')
      return
    }

    const inp = inputsBundle.tensors
    const ref = mlxRefs.tensors

    tidy(() => {
      assertAllClose('mlx:fastRmsNorm_f32', fastRmsNorm(inp.mlx_rms_x, inp.mlx_rms_w, 1e-5), ref.rms_f32)
      assertAllClose(
        'mlx:fastRmsNorm_f16',
        fastRmsNorm(inp.mlx_rms_x.astype('float16'), inp.mlx_rms_w.astype('float16'), 1e-5),
        ref.rms_f16,
        { atol: 2e-2, rtol: 2e-2 }
      )

      assertAllClose(
        'mlx:fastRope_nontrad',
        fastRope(inp.mlx_rope_x, 16, { traditional: false, base: 10000, scale: 1.0, offset: 3 }),
        ref.rope_nontrad
      )
      assertAllClose(
        'mlx:fastRope_trad_vec_offset',
        fastRope(inp.mlx_rope_x, 16, { traditional: true, base: 10000, scale: 1.0, offset: inp.mlx_rope_offsets }),
        ref.rope_trad_vec
      )

      const scale = 1 / Math.sqrt(32)
      assertAllClose(
        'mlx:sdpa_gqa_causal',
        fastScaledDotProductAttention(inp.mlx_sdpa_q, inp.mlx_sdpa_k, inp.mlx_sdpa_v, { scale, maskMode: 'causal' }),
        ref.sdpa_gqa_causal
      )
      assertAllClose(
        'mlx:sdpa_gqa_additive_mask',
        fastScaledDotProductAttention(inp.mlx_sdpa_q, inp.mlx_sdpa_k, inp.mlx_sdpa_v, { scale, mask: inp.mlx_sdpa_mask }),
        ref.sdpa_gqa_additive
      )

      const q4 = quantize(inp.mlx_q_w, { groupSize: 64, bits: 4 })
      assertAllClose(
        'mlx:dequantize_4bit',
        dequantize(q4.weights, q4.scales, q4.biases, { groupSize: 64, bits: 4, dtype: 'float32' }),
        ref.qmm_4bit_dq
      )
      assertAllClose(
        'mlx:quantizedMatmul_4bit',
        quantizedMatmul(inp.mlx_q_x, q4.weights, q4.scales, q4.biases, { groupSize: 64, bits: 4, transpose: true }),
        ref.qmm_4bit_out
      )

      const q6 = quantize(inp.mlx_q_w, { groupSize: 64, bits: 6 })
      assertAllClose(
        'mlx:dequantize_6bit',
        dequantize(q6.weights, q6.scales, q6.biases, { groupSize: 64, bits: 6, dtype: 'float32' }),
        ref.qmm_6bit_dq
      )
      assertAllClose(
        'mlx:quantizedMatmul_6bit',
        quantizedMatmul(inp.mlx_q_x, q6.weights, q6.scales, q6.biases, { groupSize: 64, bits: 6, transpose: true }),
        ref.qmm_6bit_out
      )

      const moeQ = quantize(inp.mlx_moe_w, { groupSize: 64, bits: 4 })
      assertAllClose(
        'mlx:gatherQmm_moe_top2',
        gatherQmm(inp.mlx_moe_x, moeQ.weights, moeQ.scales, moeQ.biases, {
          rhsIndices: inp.mlx_moe_idx,
          groupSize: 64,
          bits: 4,
          transpose: true
        }),
        ref.gather_qmm_out
      )

      using vag = valueAndGrad((params, xIn, target) => {
        const pred = matmul(silu(matmul(xIn, params.w1)), params.w2)
        return mean(square(sub(pred, target)))
      })
      const [loss, grads] = vag({ w1: inp.mlx_ag_w1, w2: inp.mlx_ag_w2 }, inp.mlx_ag_x, inp.mlx_ag_y)
      assertAllClose('mlx:valueAndGrad_loss', loss, ref.ag_loss)
      assertAllClose('mlx:valueAndGrad_grad_w1', grads.w1, ref.ag_grad_w1)
      assertAllClose('mlx:valueAndGrad_grad_w2', grads.w2, ref.ag_grad_w2)
    })
  })
})
