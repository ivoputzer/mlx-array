#!/usr/bin/env python3
"""
Binary-exact cross-engine numerical oracle for mlx-array (v0.7).

Reads raw tensor inputs from `<workdir>/inputs.safetensors` and `<workdir>/input_sample.npy`,
computes reference outputs using independent pure-NumPy implementations (and upstream Python
`mlx.core` when installed), and writes `<workdir>/refs_numpy.safetensors`,
`<workdir>/oracle_sample.npy`, and (if `mlx.core` is available) `<workdir>/refs_mlx.safetensors`.

Zero JSON float serialization is used for tensor data.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from typing import Dict, Tuple

import numpy as np


ST_TO_NUMPY_DTYPE = {
    "BOOL": np.dtype("?"),
    "U8": np.dtype("u1"),
    "I8": np.dtype("i1"),
    "U16": np.dtype("<u2"),
    "I16": np.dtype("<i2"),
    "U32": np.dtype("<u4"),
    "I32": np.dtype("<i4"),
    "I64": np.dtype("<i8"),
    "F16": np.dtype("<f2"),
    "F32": np.dtype("<f4"),
}

NUMPY_TO_ST_DTYPE = {
    np.dtype("?"): "BOOL",
    np.dtype("u1"): "U8",
    np.dtype("i1"): "I8",
    np.dtype("<u2"): "U16",
    np.dtype("<i2"): "I16",
    np.dtype("<u4"): "U32",
    np.dtype("<i4"): "I32",
    np.dtype("<i8"): "I64",
    np.dtype("<f2"): "F16",
    np.dtype("<f4"): "F32",
}


def bf16_bytes_to_f32(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view("<f4").reshape(shape).copy()


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view("<u4")
    # Round-to-nearest-even from float32 -> bfloat16
    rounding_bias = ((u32 >> 16) & 1) + 0x7FFF
    bf16_u16 = ((u32 + rounding_bias) >> 16).astype("<u2")
    nan_mask = np.isnan(f32)
    if np.any(nan_mask):
        bf16_u16[nan_mask] = 0x7FC0
    return bf16_u16


def load_safetensors_numpy(file_path: str) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    with open(file_path, "rb") as f:
        data = f.read()
    header_len = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    payload = memoryview(data)[8 + header_len :]

    tensors: Dict[str, np.ndarray] = {}
    dtypes: Dict[str, str] = {}
    for key, entry in header.items():
        if key == "__metadata__":
            continue
        st_dtype = entry["dtype"]
        shape = tuple(entry["shape"])
        start, end = entry["data_offsets"]
        chunk = bytes(payload[start:end])
        dtypes[key] = st_dtype
        if st_dtype == "BF16":
            tensors[key] = bf16_bytes_to_f32(chunk, shape)
        else:
            np_dt = ST_TO_NUMPY_DTYPE[st_dtype]
            tensors[key] = np.frombuffer(chunk, dtype=np_dt).reshape(shape).copy()
    return tensors, dtypes


def save_safetensors_numpy(
    file_path: str,
    tensors: Dict[str, np.ndarray],
    bf16_keys: set[str] | None = None,
    metadata: Dict[str, str] | None = None,
) -> None:
    bf16_keys = bf16_keys or set()
    header: Dict[str, object] = {}
    if metadata:
        header["__metadata__"] = metadata

    chunks = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        if name in bf16_keys:
            bf16_raw = f32_to_bf16_u16(arr).tobytes()
            st_dtype = "BF16"
            raw_bytes = bf16_raw
        else:
            dt = arr.dtype.newbyteorder("<") if arr.dtype.itemsize > 1 else arr.dtype
            if dt == np.dtype("<f8"):
                arr = arr.astype("<f4")
                dt = np.dtype("<f4")
            st_dtype = NUMPY_TO_ST_DTYPE[dt]
            raw_bytes = arr.astype(dt, copy=False).tobytes()

        end = offset + len(raw_bytes)
        header[name] = {
            "dtype": st_dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw_bytes)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad

    with open(file_path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


def ref_conv1d_nlc(
    x: np.ndarray,
    w_oki: np.ndarray,
    bias: np.ndarray | None,
    stride: int,
    padding: int,
    dilation: int,
    groups: int,
) -> np.ndarray:
    n_batch, in_l, c_in = x.shape
    c_out, k_size, c_in_per_g = w_oki.shape
    c_out_per_g = c_out // groups
    x_pad = np.pad(x, ((0, 0), (padding, padding), (0, 0)), mode="constant")
    eff_k = 1 + (k_size - 1) * dilation
    out_l = (in_l + 2 * padding - eff_k) // stride + 1
    out = np.zeros((n_batch, out_l, c_out), dtype=np.float64)

    for g in range(groups):
        ci0 = g * c_in_per_g
        co0 = g * c_out_per_g
        wg = w_oki[co0 : co0 + c_out_per_g]  # [c_out/g, K, c_in/g]
        for ol in range(out_l):
            base = ol * stride
            patch = x_pad[:, base : base + k_size * dilation : dilation, ci0 : ci0 + c_in_per_g]
            # patch: [N, K, c_in/g], wg: [c_out/g, K, c_in/g]
            out[:, ol, co0 : co0 + c_out_per_g] = np.einsum(
                "nki,oki->no", patch.astype(np.float64), wg.astype(np.float64)
            )

    if bias is not None:
        out += bias.astype(np.float64)[None, None, :]
    return out.astype(np.float32)


def ref_conv2d_nhwc(
    x: np.ndarray,
    w_ohwi: np.ndarray,
    bias: np.ndarray | None,
    stride: Tuple[int, int],
    padding: Tuple[int, int],
    dilation: Tuple[int, int],
    groups: int,
) -> np.ndarray:
    n_batch, in_h, in_w, c_in = x.shape
    c_out, kh, kw, c_in_per_g = w_ohwi.shape
    c_out_per_g = c_out // groups
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    x_pad = np.pad(x, ((0, 0), (ph, ph), (pw, pw), (0, 0)), mode="constant")
    eff_kh = 1 + (kh - 1) * dh
    eff_kw = 1 + (kw - 1) * dw
    out_h = (in_h + 2 * ph - eff_kh) // sh + 1
    out_w = (in_w + 2 * pw - eff_kw) // sw + 1
    out = np.zeros((n_batch, out_h, out_w, c_out), dtype=np.float64)

    for g in range(groups):
        ci0 = g * c_in_per_g
        co0 = g * c_out_per_g
        wg = w_ohwi[co0 : co0 + c_out_per_g].astype(np.float64)
        for oh in range(out_h):
            bh = oh * sh
            for ow in range(out_w):
                bw = ow * sw
                patch = x_pad[
                    :,
                    bh : bh + kh * dh : dh,
                    bw : bw + kw * dw : dw,
                    ci0 : ci0 + c_in_per_g,
                ].astype(np.float64)
                out[:, oh, ow, co0 : co0 + c_out_per_g] = np.einsum("nhwi,ohwi->no", patch, wg)

    if bias is not None:
        out += bias.astype(np.float64)[None, None, None, :]
    return out.astype(np.float32)


def ref_conv_transpose1d_iok_nlc(
    x: np.ndarray,
    w_iok: np.ndarray,
    bias: np.ndarray | None,
    stride: int,
    padding: int,
    dilation: int,
    output_padding: int,
    groups: int,
) -> np.ndarray:
    n_batch, in_l, c_in = x.shape
    _, c_out_per_g, k_size = w_iok.shape
    c_in_per_g = c_in // groups
    c_out = c_out_per_g * groups
    out_l = (in_l - 1) * stride - 2 * padding + dilation * (k_size - 1) + output_padding + 1
    out = np.zeros((n_batch, out_l, c_out), dtype=np.float64)

    x64 = x.astype(np.float64)
    w64 = w_iok.astype(np.float64)
    for g in range(groups):
        ci0 = g * c_in_per_g
        co0 = g * c_out_per_g
        for t in range(in_l):
            for k in range(k_size):
                ol = t * stride - padding + k * dilation
                if 0 <= ol < out_l:
                    # x64[:, t, ci0:ci0+c_in_per_g] @ w64[ci0:ci0+c_in_per_g, :, k]
                    out[:, ol, co0 : co0 + c_out_per_g] += (
                        x64[:, t, ci0 : ci0 + c_in_per_g] @ w64[ci0 : ci0 + c_in_per_g, :, k]
                    )

    if bias is not None:
        out += bias.astype(np.float64)[None, None, :]
    return out.astype(np.float32)


def ref_conv_transpose2d_iohw_nhwc(
    x: np.ndarray,
    w_iohw: np.ndarray,
    bias: np.ndarray | None,
    stride: Tuple[int, int],
    padding: Tuple[int, int],
    dilation: Tuple[int, int],
    output_padding: Tuple[int, int],
    groups: int,
) -> np.ndarray:
    n_batch, in_h, in_w, c_in = x.shape
    _, c_out_per_g, kh, kw = w_iohw.shape
    c_in_per_g = c_in // groups
    c_out = c_out_per_g * groups
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    oph, opw = output_padding
    out_h = (in_h - 1) * sh - 2 * ph + dh * (kh - 1) + oph + 1
    out_w = (in_w - 1) * sw - 2 * pw + dw * (kw - 1) + opw + 1
    out = np.zeros((n_batch, out_h, out_w, c_out), dtype=np.float64)

    x64 = x.astype(np.float64)
    w64 = w_iohw.astype(np.float64)
    for g in range(groups):
        ci0 = g * c_in_per_g
        co0 = g * c_out_per_g
        for ih in range(in_h):
            for kh_i in range(kh):
                oh = ih * sh - ph + kh_i * dh
                if not (0 <= oh < out_h):
                    continue
                for iw in range(in_w):
                    for kw_i in range(kw):
                        ow = iw * sw - pw + kw_i * dw
                        if 0 <= ow < out_w:
                            out[:, oh, ow, co0 : co0 + c_out_per_g] += (
                                x64[:, ih, iw, ci0 : ci0 + c_in_per_g]
                                @ w64[ci0 : ci0 + c_in_per_g, :, kh_i, kw_i]
                            )

    if bias is not None:
        out += bias.astype(np.float64)[None, None, None, :]
    return out.astype(np.float32)


def ref_group_norm_nchw(
    x_nchw: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    num_groups: int,
    eps: float,
) -> np.ndarray:
    n_batch, channels, h, w = x_nchw.shape
    x64 = x_nchw.astype(np.float64).reshape(n_batch, num_groups, channels // num_groups, h, w)
    mean = x64.mean(axis=(2, 3, 4), keepdims=True)
    var = x64.var(axis=(2, 3, 4), keepdims=True)
    normed = ((x64 - mean) / np.sqrt(var + eps)).reshape(n_batch, channels, h, w)
    out = normed * weight.astype(np.float64)[None, :, None, None] + bias.astype(np.float64)[None, :, None, None]
    return out.astype(np.float32)


def ref_stft_magnitude(
    pcm: np.ndarray,
    n_fft: int,
    hop_length: int,
    win_length: int,
    power: bool,
) -> np.ndarray:
    pad_w = n_fft // 2
    if pcm.ndim == 1:
        padded = np.pad(pcm.astype(np.float32), (pad_w, pad_w), mode="reflect")
    else:
        padded = np.pad(pcm.astype(np.float32), ((0, 0), (pad_w, pad_w)), mode="reflect")

    idx = np.arange(win_length, dtype=np.float32)
    win = (0.5 - 0.5 * np.cos((2.0 * np.pi / win_length) * idx)).astype(np.float32)
    if n_fft > win_length:
        pl = (n_fft - win_length) // 2
        pr = n_fft - win_length - pl
        win = np.pad(win, (pl, pr), mode="constant")

    total = padded.shape[-1]
    num_frames = (total - n_fft) // hop_length + 1
    if pcm.ndim == 1:
        frames = np.stack([padded[i * hop_length : i * hop_length + n_fft] for i in range(num_frames)], axis=0)
    else:
        frames = np.stack(
            [padded[:, i * hop_length : i * hop_length + n_fft] for i in range(num_frames)],
            axis=1,
        )

    windowed = frames * win
    spec = np.fft.rfft(windowed, n=n_fft, axis=-1)
    mag_sq = (np.real(spec) ** 2 + np.imag(spec) ** 2).astype(np.float32)
    return mag_sq if power else np.sqrt(mag_sq).astype(np.float32)


def compute_numpy_references(inp: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], set[str]]:
    refs: Dict[str, np.ndarray] = {}
    bf16_keys: set[str] = set()

    # 1. Strided transpose + slice + matmul & einsum (float32, float16, bfloat16)
    a_base = inp["a_base"]  # [5, 6, 4]
    b_base = inp["b_base"]  # [5, 7, 6]
    a_view = np.transpose(a_base, (2, 0, 1))[0:4:2, 1:5:1, 0:6:2]  # [2, 4, 3]
    b_view = np.transpose(b_base, (0, 2, 1))[1:5:2, 0:6:2, 1:7:2]  # [2, 3, 3]
    refs["strided_matmul_f32"] = np.matmul(a_view, b_view).astype(np.float32)
    refs["einsum_bmm_f32"] = np.einsum("bik,bkj->bij", a_view, b_view).astype(np.float32)

    a_f16_v = np.transpose(inp["a_base_f16"], (2, 0, 1))[0:4:2, 1:5:1, 0:6:2]
    b_f16_v = np.transpose(inp["b_base_f16"], (0, 2, 1))[1:5:2, 0:6:2, 1:7:2]
    refs["strided_matmul_f16"] = np.matmul(a_f16_v.astype(np.float32), b_f16_v.astype(np.float32)).astype(np.float16)

    a_bf16_v = np.transpose(inp["a_base_bf16"], (2, 0, 1))[0:4:2, 1:5:1, 0:6:2]
    b_bf16_v = np.transpose(inp["b_base_bf16"], (0, 2, 1))[1:5:2, 0:6:2, 1:7:2]
    refs["strided_matmul_bf16"] = np.matmul(a_bf16_v, b_bf16_v).astype(np.float32)
    bf16_keys.add("strided_matmul_bf16")

    refs["einsum_attn_f32"] = np.einsum("bhld,bhmd->bhlm", inp["einsum_q"], inp["einsum_k"]).astype(np.float32)
    refs["einsum_outer_f32"] = np.einsum("i,j->ij", inp["einsum_u"], inp["einsum_v"]).astype(np.float32)

    # 2. Convolutions (conv1d, conv2d, grouped convTranspose1d 'IOK', grouped convTranspose2d 'IOHW') & groupNorm
    refs["conv1d_nlc"] = ref_conv1d_nlc(
        inp["c1_x"], inp["c1_w"], inp["c1_b"], stride=2, padding=1, dilation=2, groups=2
    )
    refs["conv1d_ncl"] = np.transpose(refs["conv1d_nlc"], (0, 2, 1)).copy()

    refs["conv2d_nhwc"] = ref_conv2d_nhwc(
        inp["c2_x"], inp["c2_w"], inp["c2_b"], stride=(2, 1), padding=(1, 2), dilation=(2, 1), groups=2
    )

    refs["conv_t1d_iok_nlc"] = ref_conv_transpose1d_iok_nlc(
        inp["ct1_x"],
        inp["ct1_w_iok"],
        inp["ct1_b"],
        stride=2,
        padding=1,
        dilation=1,
        output_padding=1,
        groups=2,
    )

    ct2_nhwc = ref_conv_transpose2d_iohw_nhwc(
        inp["ct2_x"],
        inp["ct2_w_iohw"],
        inp["ct2_b"],
        stride=(2, 2),
        padding=(1, 1),
        dilation=(1, 1),
        output_padding=(1, 0),
        groups=2,
    )
    refs["conv_t2d_iohw_nhwc"] = ct2_nhwc
    refs["conv_t2d_iohw_nchw"] = np.transpose(ct2_nhwc, (0, 3, 1, 2)).copy()

    gn_nchw = ref_group_norm_nchw(inp["gn_x_nchw"], inp["gn_w"], inp["gn_b"], num_groups=4, eps=1e-5)
    refs["group_norm_nchw"] = gn_nchw
    refs["group_norm_nhwc"] = np.transpose(gn_nchw, (0, 2, 3, 1)).copy()
    refs["group_norm_nhwc_f16"] = refs["group_norm_nhwc"].astype(np.float16)

    # 3. Spectral FFT / IFFT / 2D FFT / STFT Magnitude
    rfft_spec = np.fft.rfft(inp["fft1_x"], axis=-1, norm="ortho")
    refs["rfft_real"] = np.real(rfft_spec).astype(np.float32)
    refs["rfft_imag"] = np.imag(rfft_spec).astype(np.float32)
    refs["irfft_rec"] = np.fft.irfft(rfft_spec, n=inp["fft1_x"].shape[-1], axis=-1, norm="ortho").astype(np.float32)

    fft2_spec = np.fft.fft2(inp["fft2_img"], axes=(-2, -1), norm="ortho")
    refs["fft2_real"] = np.real(fft2_spec).astype(np.float32)
    refs["fft2_imag"] = np.imag(fft2_spec).astype(np.float32)
    ifft2_rec = np.fft.ifft2(fft2_spec, axes=(-2, -1), norm="ortho")
    refs["ifft2_real"] = np.real(ifft2_rec).astype(np.float32)
    refs["ifft2_imag"] = np.imag(ifft2_rec).astype(np.float32)

    refs["stft_mag_1d"] = ref_stft_magnitude(inp["stft_pcm_1d"], n_fft=32, hop_length=16, win_length=24, power=False)
    refs["stft_pow_2d"] = ref_stft_magnitude(inp["stft_pcm_2d"], n_fft=32, hop_length=16, win_length=24, power=True)

    # 4. Dense Linear Algebra (QR, SVD singular values, Inv, Cholesky lower/upper, Solve 1D/2D/3D)
    q_mat, r_mat = np.linalg.qr(inp["la_rect"].astype(np.float64), mode="reduced")
    refs["qr_abs_q"] = np.abs(q_mat).astype(np.float32)
    refs["qr_abs_r"] = np.abs(r_mat).astype(np.float32)
    refs["svd_s"] = np.linalg.svd(inp["la_rect"].astype(np.float64), compute_uv=False).astype(np.float32)
    refs["inv_spd"] = np.linalg.inv(inp["la_spd"].astype(np.float64)).astype(np.float32)
    chol_l = np.linalg.cholesky(inp["la_spd"].astype(np.float64))
    refs["chol_lower"] = chol_l.astype(np.float32)
    refs["chol_upper"] = chol_l.T.astype(np.float32)
    refs["solve_1d"] = np.linalg.solve(inp["la_spd"].astype(np.float64), inp["la_rhs_1d"].astype(np.float64)).astype(np.float32)
    refs["solve_2d"] = np.linalg.solve(inp["la_spd"].astype(np.float64), inp["la_rhs_2d"].astype(np.float64)).astype(np.float32)
    refs["solve_3d"] = np.linalg.solve(inp["la_spd_3d"].astype(np.float64), inp["la_rhs_3d"].astype(np.float64)).astype(np.float32)

    return refs, bf16_keys


def compute_mlx_references(inputs_st_path: str, refs_mlx_st_path: str) -> bool:
    try:
        import mlx.core as mx
    except Exception:
        return False

    inp = mx.load(inputs_st_path)
    out: Dict[str, mx.array] = {}

    # 1. fast.rms_norm (float32 & float16)
    out["rms_f32"] = mx.fast.rms_norm(inp["mlx_rms_x"], inp["mlx_rms_w"], 1e-5)
    out["rms_f16"] = mx.fast.rms_norm(
        inp["mlx_rms_x"].astype(mx.float16),
        inp["mlx_rms_w"].astype(mx.float16),
        1e-5,
    )

    # 2. fast.rope (non-traditional scalar offset & traditional tensor offset)
    out["rope_nontrad"] = mx.fast.rope(
        inp["mlx_rope_x"],
        16,
        traditional=False,
        base=10000.0,
        scale=1.0,
        offset=3,
    )
    out["rope_trad_vec"] = mx.fast.rope(
        inp["mlx_rope_x"],
        16,
        traditional=True,
        base=10000.0,
        scale=1.0,
        offset=inp["mlx_rope_offsets"],
    )

    # 3. Causal GQA fast.scaled_dot_product_attention (H_q=8, H_kv=2, D=32) & additive mask SDPA
    scale = 1.0 / (32.0 ** 0.5)
    out["sdpa_gqa_causal"] = mx.fast.scaled_dot_product_attention(
        inp["mlx_sdpa_q"],
        inp["mlx_sdpa_k"],
        inp["mlx_sdpa_v"],
        scale=scale,
        mask="causal",
    )
    out["sdpa_gqa_additive"] = mx.fast.scaled_dot_product_attention(
        inp["mlx_sdpa_q"],
        inp["mlx_sdpa_k"],
        inp["mlx_sdpa_v"],
        scale=scale,
        mask=inp["mlx_sdpa_mask"],
    )

    # 4. 4-bit & 6-bit affine quantize + dequantize + quantized_matmul
    wq4, s4, b4 = mx.quantize(inp["mlx_q_w"], group_size=64, bits=4)
    out["qmm_4bit_dq"] = mx.dequantize(wq4, s4, b4, group_size=64, bits=4, dtype=mx.float32)
    out["qmm_4bit_out"] = mx.quantized_matmul(
        inp["mlx_q_x"], wq4, s4, b4, transpose=True, group_size=64, bits=4
    )

    wq6, s6, b6 = mx.quantize(inp["mlx_q_w"], group_size=64, bits=6)
    out["qmm_6bit_dq"] = mx.dequantize(wq6, s6, b6, group_size=64, bits=6, dtype=mx.float32)
    out["qmm_6bit_out"] = mx.quantized_matmul(
        inp["mlx_q_x"], wq6, s6, b6, transpose=True, group_size=64, bits=6
    )

    # 5. MoE gather_qmm (4 experts, top-2 routed tokens)
    ewq, es, eb = mx.quantize(inp["mlx_moe_w"], group_size=64, bits=4)
    out["gather_qmm_out"] = mx.gather_qmm(
        inp["mlx_moe_x"],
        ewq,
        es,
        eb,
        rhs_indices=inp["mlx_moe_idx"],
        transpose=True,
        group_size=64,
        bits=4,
    )

    # 6. value_and_grad through 2-layer SiLU MLP loss
    def loss_fn(params, x_in, target):
        w1, w2 = params
        h = mx.matmul(x_in, w1)
        act = h * mx.sigmoid(h)
        pred = mx.matmul(act, w2)
        diff = pred - target
        return mx.mean(diff * diff)

    vag = mx.value_and_grad(loss_fn)
    loss_val, (gw1, gw2) = vag((inp["mlx_ag_w1"], inp["mlx_ag_w2"]), inp["mlx_ag_x"], inp["mlx_ag_y"])
    out["ag_loss"] = loss_val
    out["ag_grad_w1"] = gw1
    out["ag_grad_w2"] = gw2

    mx.eval(*out.values())
    mx.save_safetensors(refs_mlx_st_path, out, metadata={"engine": f"mlx-{mx.__version__}"})
    return True


def main() -> int:
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: oracle.py <workdir>\n")
        return 2

    workdir = sys.argv[1]
    inputs_st = os.path.join(workdir, "inputs.safetensors")
    input_npy = os.path.join(workdir, "input_sample.npy")
    refs_np_st = os.path.join(workdir, "refs_numpy.safetensors")
    output_npy = os.path.join(workdir, "oracle_sample.npy")
    refs_mlx_st = os.path.join(workdir, "refs_mlx.safetensors")

    inp, _ = load_safetensors_numpy(inputs_st)
    refs_np, bf16_keys = compute_numpy_references(inp)
    save_safetensors_numpy(
        refs_np_st,
        refs_np,
        bf16_keys=bf16_keys,
        metadata={"numpy_version": np.__version__},
    )

    # Direct .npy binary round-trip transform check
    sample_arr = np.load(input_npy)
    np.save(output_npy, np.tanh(sample_arr.astype(np.float64)).astype(np.float32))

    has_mlx = compute_mlx_references(inputs_st, refs_mlx_st)
    status = {
        "numpy": np.__version__,
        "mlx": has_mlx,
    }
    sys.stdout.write(json.dumps(status) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
