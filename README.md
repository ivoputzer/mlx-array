# `mlx-core`
[![cd](https://img.shields.io/github/actions/workflow/status/ivoputzer/mlx-core/cd.yml?style=flat-square&label=cd)](https://github.com/ivoputzer/mlx-core/actions/workflows/cd.yml)
[![dependencies](https://img.shields.io/badge/dependencies-0-blue.svg?style=flat-square&colorB=44CC11)](package.json)
[![linter](https://img.shields.io/badge/style-neostandard-brightgreen.svg?style=flat-square)](https://github.com/neostandard/neostandard)
[![coverage](https://img.shields.io/coverallsCoverage/github/ivoputzer/mlx-core?branch=main&style=flat-square)](https://coveralls.io/github/ivoputzer/mlx-core?branch=main)
[![platform](https://img.shields.io/badge/platform-darwin--arm64-blue.svg?style=flat-square)](https://github.com/ml-explore/mlx)
[![node](https://img.shields.io/badge/node-24%2B-blue.svg?style=flat-square)](https://nodejs.org/docs/latest-v24.x/api)
[![version](https://img.shields.io/npm/v/mlx-core.svg?style=flat-square&colorB=007EC6)](https://www.npmjs.com/package/mlx-core)
[![license](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square&colorB=007EC6)](https://spdx.org/licenses/MIT)

Zero-dependency Apple Silicon (`darwin-arm64`) tensor and matrix math for Node.js, statically linking Apple's **MLX** Metal GPU runtime into a C11 Node-API (`N-API v8`) addon. Designed for local LLM/MoE inference, RAG vector search, vision/diffusion VAEs, spectral audio DSP, and LoRA fine-tuning directly in Unified Memory.

- **Zero dependencies, self-contained binary**: pure ESM (`"dependencies": {}`) shipping a statically linked `mlx.node` + `default.metallib`—no Python, Xcode, or shared dylibs required at install time.
- **Full MLX Metal surface**: fused GQA SDPA, RoPE, RMS/Layer/GroupNorm, 1–8 bit affine & microscaling `quantizedMatmul` + MoE `gatherQmm`, `rfft`/`fft2`/`stftMagnitude`, 1D/2D & transposed convolutions, Accelerate LAPACK `linalg*`, `valueAndGrad` + `compile()`, inline `.metal` shaders (`fastMetalKernel`), and `.safetensors`/`.npy` I/O.
- **Deterministic Unified Memory**: Node 24+ `using` (`[Symbol.dispose]`), lexical `tidy()` and `AsyncLocalStorage`-isolated `asyncTidy()`, 16 KB page-aligned zero-copy ingest, and off-thread `evalAsync({ signal })`.
- **Process-safe C boundary**: lazy Metal initialization (safe to import on headless CI) and thread-local C++ exception trapping that surfaces every shape, dtype, shader, or file fault as a typed `MLXError` (`MLX_ERR_*`).

## Requirements & Install

- **Platform**: macOS `>= 14.0` on Apple Silicon (`darwin-arm64`: M1 / M2 / M3 / M4 / M5)
- **Runtime**: Node.js `>= 24.0.0` (`"engines": { "node": ">=24.0.0" }`)

```bash
npm install mlx-core
```

## Quickstart

```js
import {
  randomKey, randomSplit, randomNormal, l2Normalize, cosineSimilarity,
  topK, silu, add, mul, compile, tidy, asyncTidy, evalAsync
} from 'mlx-core'

using root = randomKey(42)
const [kCorpus, kQuery] = randomSplit(root, 2)

// 1. Explicit Resource Management (`using`) + automatic intermediate cleanup (`tidy`)
using corpus = tidy(() => l2Normalize(randomNormal([50_000, 768], { key: kCorpus })).astype('float16'))
using query = tidy(() => l2Normalize(randomNormal([768], { key: kQuery })).astype('float16'))
kCorpus.dispose(); kQuery.dispose()

// 2. Graph compilation (`compile`) fuses multi-op chains into a single Metal dispatch
using fusedGating = compile((x, gate) => add(x, mul(silu(gate), x)))

// 3. Non-blocking GPU execution (`asyncTidy` + `evalAsync`) keeps the V8 event loop free
const topDocs = await asyncTidy(async () => {
  const refined = fusedGating(query, query)
  const { values, indices } = topK(cosineSimilarity(refined, corpus, { normalized: true }), 5)
  await evalAsync(values, indices)
  return { ids: Array.from(indices.toTypedArray()), scores: Array.from(values.toFloat32Array()) }
})
console.log(topDocs)
```

Domain modules can also be imported via typed ESM subpaths: `'mlx-core/fast'`, `'mlx-core/linalg'`, `'mlx-core/fft'`, `'mlx-core/conv'`, `'mlx-core/random'`, `'mlx-core/quant'`, `'mlx-core/io'`, `'mlx-core/memory'`, `'mlx-core/transforms'`, and `'mlx-core/driver'`.

## Apple Silicon Benchmarks

Measured via `npm run bench` ([methodology & full 36-case report](./bench/README.md)) on an **Apple M4 Pro** (24 GB Unified RAM, Node `v26.15.0`, `0 B` leaked across all runs):

| Workload | Implementation | p50 | Throughput / Speedup |
| :--- | :--- | ---: | ---: |
| **RAG Search** (`100,000 × 768`, `topK = 5`) | V8 `Float32Array` CPU loop | `46.38 ms` | `6.6 GB/s` (`1.0×`) |
| **RAG Search** (`100,000 × 768`, `topK = 5`) | `mlx-core` Metal `float32` / `float16` | **`2.01 / 1.58 ms`** | **`153.0 / 97.4 GB/s` (`23.1×` / `29.4×`)** |
| **16 KB Zero-Copy Ingest** (`16,384 × 768` `f32`) | `fromBufferZeroCopy` vs `array` copy | **`0.212 ms`** | **`4.5×` faster** (`vs 0.952 ms`) |
| **Dense GEMM** (`[4096, 4096] @ [4096, 4096]`) | `float16` / `bfloat16` / `float32` | **`23.34 / 26.38 ms`** | **`5.89 / 5.21 TFLOPS`** |
| **8B GQA Transformer Decode** (`1` tok, `ctx = 512`) | `Q4_64` / `Q8_64` / `bfloat16` | **`1.76 / 2.10 / 3.83 ms/L`** | **`17.8 / 14.8 / 8.2 tok/s @ 32L`** (up to `115 GB/s`) |
| **8B GQA Transformer Prefill** (`256` tok causal) | `Q4_64` / `Q6_64` / `bfloat16` | **`26.00 / 23.91 / 24.96 ms/L`** | **`308 / 335 / 320 tok/s @ 32L`** |
| **Whisper Audio STFT** (`30 s` @ `16 kHz`, `nFft = 400`) | `stftMagnitude` (`float32`) | **`2.51 ms`** | **`11,936× real-time`** |
| **2D Complex FFT** (`[1024, 1024]` `float32`) | `fft2` + `ifft2` round-trip | **`1.63 ms`** | **`643.9 MPix/s`** |
| **Compiled LoRA Training** (`valueAndGrad` + AdamW) | `compile()` vs eager autograd | **`0.931 ms/step`** | **`1,074 steps/s` (`3.46×`)** |
| **Custom Metal Shader** (`[512, 14336]` `f16` SwiGLU) | `fastMetalKernel` vs composed ops | **`1.06 ms`** | **`55.5 GB/s` (`1.38×`, `-33%` peak RAM)** |

## Documentation & Runnable Examples

Full API reference lives in **[`doc/`](./doc/README.md)**; self-contained zero-dependency showcases live in **[`examples/`](./examples/README.md)** (`npm run test:examples`):

| Reference Manual (`doc/`) | Domain Examples (`examples/`) |
| :--- | :--- |
| [01 — Architecture & Unified Memory](./doc/01-architecture-and-memory.md) | [01 — Safetensors Mmap RAG & Event-Loop Latency](./examples/01-safetensors-rag.js) |
| [02 — Tensors, Math & Strided Views](./doc/02-tensors-math-and-views.md) | [02 — LoRA Adapter Inspector & Weight Merger](./examples/02-lora-surgeon.js) |
| [03 — Transformers, Quantization & Sampling](./doc/03-transformers-quantization-and-sampling.md) | [03 — Whisper 80-Bin Log-Mel Spectrogram](./examples/03-whisper-mel-dsp.js) |
| [04 — Vision, Audio DSP, RAG & Linear Algebra](./doc/04-vision-audio-dsp-and-linalg.md) | [04 — Minimal 4-Bit Qwen3 / Llama Generator](./examples/04-qwen3-minimal.js) |
| [05 — Autograd, `compile()` & Custom Metal Kernels](./doc/05-autograd-compile-and-metal-kernels.md) | [05 — Inline Custom Metal Shading Language Kernel](./examples/05-custom-metal-kernel.js) |
| [06 — Disk I/O, `MLXError` Codes & Building](./doc/06-io-errors-and-building.md) | [06 — Pure-JS 4-Bit LoRA Fine-Tuning (`compile` + AdamW)](./examples/06-autograd-lora-train.js) |
| [Benchmark Suite & Hardware Report](./bench/README.md) | [07 — Spatial VAE Image Decoder & 2D FFT Filter (PPM/BMP)](./examples/07-vae-image-decoder.js) |
| [Security Policy & Threat Model](./SECURITY.md) | [08 — Sparse MoE Top-2 Router (`gatherQmm` + Aux Loss)](./examples/08-moe-expert-router.js) |
| | [09 — SVD/PCA Embedding Compression & Cholesky Solver](./examples/09-svd-pca-kalman.js) |

## Contributing & Building from Source

```bash
# Go Lite — download prebuilt edge binaries (no C++/Metal compile)
npm install && npm run setup:lite && npm test

# Go Full — build mlx.node + default.metallib locally (CMake >= 3.25, Xcode + MetalToolchain)
npm install && npm run build && npm run lint && npm run typecheck && npm test
```

## License

[MIT](./LICENSE) and [NOTICE](./NOTICE) for third-party attributions covering statically linked MLX components.
