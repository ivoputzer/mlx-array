# mlx-array Examples

Zero-dependency, runnable Apple Silicon Metal GPU showcases built on `mlx-array`. Every example checks `isMetalAvailable()` gracefully, runs inside `tidy()` / `asyncTidy()`, asserts internal numerical & format invariants via `node:assert/strict`, and verifies `0 B` active Unified Memory leaked after `clearCache()`.

Run all 9 examples end-to-end as an automated integration suite via:

```bash
npm run test:examples
```

## Requirements

- Apple Silicon Mac with Metal GPU support
- Built `mlx-array` native addon in the repo root (`mlx.node` + `default.metallib`)
- Node.js `>= 24.0.0` with ESM and Explicit Resource Management (`using`) support

## Examples (`01`–`09`)

### 1. `01-safetensors-rag.js` — Non-blocking Safetensors RAG Search

Generates a 50,000 × 768 `float16` L2-normalized embedding corpus on Metal GPU, writes it via `saveSafetensors`, memory-maps it back with `using bundle = await loadSafetensors(...)`, and benchmarks `asyncTidy` + `evalAsync` cosine similarity + `topK` retrieval while measuring Node.js event-loop timer jitter (`<1 ms`).

```bash
node examples/01-safetensors-rag.js
```

Demonstrates: `randomNormal`, `l2Normalize`, `saveSafetensors`, `loadSafetensors`, `asyncTidy`, `evalAsync`, `cosineSimilarity`, `topK`, event-loop responsiveness, and leak-free cleanup.

---

### 2. `02-lora-surgeon.js` — LoRA Adapter Inspector & Weight Merger

Creates temporary `base.safetensors` (`float16` projection weights) and `adapter.safetensors` (`lora_a`, `lora_b`, string metadata with `lora_rank` / `lora_alpha`), inspects shapes/dtypes/bytes/metadata, merges `float16(W + (lora_alpha / lora_rank) * (B @ A))` on Metal GPU inside `tidy()`, saves `merged.safetensors`, and reloads it to verify numerical parity and metadata round-trip.

```bash
node examples/02-lora-surgeon.js
```

Demonstrates: `loadSafetensors`, `saveSafetensors`, `matmul`, `tidy`, `evalSync`, `using` disposal, and zero-leak verification.

---

### 3. `03-whisper-mel-dsp.js` — Whisper 80-Bin Log-Mel Spectrogram

Synthesizes a 30 s 16 kHz PCM16 RIFF/WAVE signal with known tones (440 Hz, 1000 Hz, 2500 Hz) — or reads a real 16 kHz PCM `.wav` file — parses the WAV container with `DataView`, builds an 80-bin Whisper Mel filterbank (`[201, 80]`), and computes the full Log-Mel spectrogram on Metal GPU inside `tidy()`, reporting throughput (`× real-time`) and peak Mel frequency bins.

```bash
# Built-in 30 s multi-tone WAV synthesis
node examples/03-whisper-mel-dsp.js

# Optional custom 16 kHz PCM16 WAV file
node examples/03-whisper-mel-dsp.js /path/to/audio-16k.wav
```

Demonstrates: `stftMagnitude`, `matmul`, `maximum`, `log`, `tidy`, `evalSync`, and zero-leak verification.

---

### 4. `04-qwen3-minimal.js` — Minimal 4-Bit Quantized Transformer (<250 Lines)

Pure-JS, zero-dependency 4-bit quantized Transformer (`Qwen2.5` / `Qwen3` / `Llama` architecture) prefill and streaming token generator with GQA, RoPE, optional QKV bias, optional Qwen3 `q_norm` / `k_norm`, SwiGLU MLP, tied or untied `lm_head`, explicit KV-cache tensor disposal per decode step, and minimal HF `tokenizer.json` byte-level BPE encode/decode.

```bash
# Default synthetic mode: 4-layer random Q4_64 model streaming 32 tokens
node examples/04-qwen3-minimal.js --synthetic

# Real MLX 4-bit quantized model directory (single or sharded safetensors)
node examples/04-qwen3-minimal.js /path/to/mlx-qwen3-4bit \
  --prompt "The meaning of Apple Silicon is" \
  --max-tokens 64 \
  --temp 0
```

Demonstrates: `quantize`, `dequantize`, `quantizedMatmul`, `fastRmsNorm`, `fastRope`, `fastScaledDotProductAttention`, `silu`, `sampleLogits`, `loadSafetensors`, `take`, `concat`, `disposeAll`, and zero-leak verification.

---

### 5. `05-custom-metal-kernel.js` — Inline Custom Apple Metal Shading Language (MSL) Kernel

Compiles a reusable templated Metal compute shader (`out = silu(gate) * up + residual`) directly from JS template strings via `using kernel = fastMetalKernel(...)`, verifies `float16` numerical parity on a `[512, 14336]` Llama/Qwen SwiGLU tensor (`7.34M` elements), benchmarks single-pass fused Unified Memory bandwidth (`GB/s`) against composed `add(mul(silu(gate), up), residual)`, and verifies `0 B` active Unified Memory delta.

```bash
node examples/05-custom-metal-kernel.js
```

Demonstrates: `fastMetalKernel`, `MLXMetalKernel`, `templateArgs`, custom MSL `header` + `thread_position_in_grid`, `tidy`, `evalSync`, `using` kernel disposal, and zero-leak verification.

---

### 6. `06-autograd-lora-train.js` — Pure-JS 4-Bit LoRA Fine-Tuning (`valueAndGrad` + `compile` + Functional AdamW)

Fine-tunes rank-8 `float32` LoRA adapters (`lora_a`, `lora_b`) on top of a frozen 4-bit affine-quantized (`Q4_64`) base projection using `valueAndGrad()` + `compile()` + a pure functional AdamW state tree (`{ params, m, v, step }`), benchmarks eager vs. `compile()` training step throughput (`steps/s` with `traceCount === 1`), saves & reloads the trained adapter via `saveSafetensors` / `loadSafetensors`, and verifies `0 B` leaked Unified Memory.

```bash
node examples/06-autograd-lora-train.js
```

Demonstrates: `valueAndGrad`, `compile`, `treeFlatten`, `treeMap`, `quantize`, `quantizedMatmul`, `saveSafetensors`, `loadSafetensors`, `tidy`, `disposeAll`, and zero-leak verification.

---

### 7. `07-vae-image-decoder.js` — Latent Image VAE Upsampler & 2D FFT Spectral Filter (PPM/BMP)

Decodes a `[1, 16, 16, 64]` spatial latent tensor through a 3-stage VAE decoder (`groupNorm` + `silu` + `conv2d` residual blocks, `upsampleNearest2d`, and `convTranspose2d` `2×` upsampling stages) into a `[128, 128, 3]` RGB image, applies a 2D frequency-domain `fft2` -> Gaussian ring high-boost filter -> `ifft2` pass across all RGB planes, quantizes to `uint8`, writes and validates uncompressed binary `.ppm` (`P6`) and 24-bit `.bmp` images, and asserts `0 B` leaked Unified Memory.

```bash
node examples/07-vae-image-decoder.js
```

Demonstrates: `groupNorm`, `conv2d`, `convTranspose2d`, `upsampleNearest2d`, `fft2`, `ifft2`, `sigmoid`, `silu`, `clip`, `round`, zero-dep `.ppm`/`.bmp` export, and zero-leak verification.

---

### 8. `08-moe-expert-router.js` — Mixture-of-Experts Top-K Token Router (`gatherQmm` + Aux Load-Balance Loss)

Implements a `Qwen3-MoE` / `DeepSeek`-style sparse Mixture-of-Experts FFN (`8` 4-bit quantized SwiGLU experts, top-2 softmax router with `topK` + on-GPU `argsort` sorted token dispatch via `gatherQmm(..., { sortedIndices: true })`), verifies exact numerical parity against dense per-expert `quantizedMatmul` routing, and optimizes the Switch-Transformer auxiliary load-balancing loss via `valueAndGrad` + `stopGradient` to rebalance an overloaded expert router with `0 B` leaked Unified Memory.

```bash
node examples/08-moe-expert-router.js
```

Demonstrates: `gatherQmm` (`sortedIndices: true`), `quantize`, `quantizedMatmul`, `topK`, `argsort`, `take`, `stack`, `softmax`, `stopGradient`, `valueAndGrad`, and zero-leak verification.

---

### 9. `09-svd-pca-kalman.js` — SVD/PCA Embedding Compression (`768 -> 128`) & Cholesky Ridge Solver

Compresses a correlated `[2000, 768]` semantic embedding corpus down to `128` dimensions (`6×` compression, `12×` in `float16`) via `linalgSvd` PCA projection while verifying `>90%` explained variance and `>=90%` `Recall@5` retrieval parity across 32 queries, then solves and verifies a ridge-regularized normal system $(X^\top X + \lambda I) W = X^\top Y$ via `linalgCholesky` and `linalgSolve` with `0 B` leaked Unified Memory.

```bash
node examples/09-svd-pca-kalman.js
```

Demonstrates: `linalgSvd`, `linalgCholesky`, `linalgSolve`, `l2Normalize`, `cosineSimilarity`, `topK`, `eye`, `linspace`, `tidy`, and zero-leak verification.
