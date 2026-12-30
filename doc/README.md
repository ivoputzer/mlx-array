# `mlx-core` Reference Manual

Complete API and systems architecture reference for `mlx-core` (`v1.1.0`), covering all 176 public exports, focused ESM domain subpaths, 11 Apple Silicon Metal `DType`s, Unified Memory lifecycle primitives, and standardized `MLXError` codes.

---

## ESM Subpath Entrypoints

Every public symbol is exported from the root `'mlx-core'` package and also grouped into typed domain subpaths (`NodeNext`-compatible `.d.ts` declarations included):

| Import Specifier | Domain Scope | Key Runtime & Type Exports |
| :--- | :--- | :--- |
| `'mlx-core'` | Complete public surface (`176` exports) | `MLXArray`, `array`, `zeros`, `tidy`, `asyncTidy`, `evalAsync`, plus all domain exports below |
| `'mlx-core/fast'` | Activations, fused Transformer kernels & custom `.metal` shaders | `fastRmsNorm`, `fastLayerNorm`, `groupNorm`, `fastRope`, `fastScaledDotProductAttention`, `sigmoid`..`gelu`, `tril`/`triu`, `fastMetalKernel`, `MLXMetalKernel` |
| `'mlx-core/linalg'` | Sorting, structural scatter/padding, `einsum` & LAPACK decompositions | `sort`, `argsort`, `argpartition`, `takeAlongAxis`, `putAlongAxis`, `cumsum`, `cumprod`, `einsum`, `repeat`, `tile`, `pad`, `linalgQr`, `linalgSvd`, `linalgInv`, `linalgCholesky`, `linalgSolve`, `linalgCross` |
| `'mlx-core/fft'` | 1D/2D FFT & Whisper strided STFT spectrograms | `rfft`, `rfftMagnitude`, `irfft`, `fft2`, `ifft2`, `hannWindow`, `stftMagnitude`, `type ComplexSpectrumPair` |
| `'mlx-core/conv'` | 1D/2D convolutions, transposed convolutions & spatial upsampling | `conv1d`, `conv2d`, `convTranspose1d`, `convTranspose2d`, `upsampleNearest2d` |
| `'mlx-core/random'` | Stateless Threefry GPU PRNG & on-GPU LLM token sampling | `randomSeed`, `randomKey`, `randomSplit`, `randomUniform`, `randomNormal`, `randomBernoulli`, `randomRandint`, `randomCategorical`, `sampleLogits` |
| `'mlx-core/quant'` | 1–8 bit affine & microscaling quantization + MoE routed matmul | `quantize`, `dequantize`, `quantizedMatmul`, `gatherQmm` |
| `'mlx-core/io'` | Atomic & memory-mapped `.safetensors` / `.npy` disk I/O | `loadSafetensors`, `saveSafetensors`, `SafetensorsBundle`, `loadNpy`, `saveNpy`, `disposeAll` |
| `'mlx-core/memory'` | Metal device introspection & Unified Memory allocator controls | `isMetalAvailable`, `deviceInfo`, `memorySnapshot`, `clearCache`, `resetPeakMemory`, `setCacheLimit`, `setMemoryLimit`, `formatBytes`, `formatMemory` |
| `'mlx-core/transforms'` | Parameter trees, reverse/forward autograd, checkpointing & `compile()` | `treeFlatten`, `treeUnflatten`, `treeMap`, `stopGradient`, `vjp`, `jvp`, `valueAndGrad`, `grad`, `checkpoint`, `compile`, `enableCompile`, `disableCompile`, `setCompileMode` |
| `'mlx-core/driver'` | Low-level N-API v8 binding proxy over `./mlx.node` | `default` (`MLXDriver`) |

---

## Chapters

| Chapter | Scope | Key Exports |
| :--- | :--- | :--- |
| **[01 — Architecture & Unified Memory](./01-architecture-and-memory.md)** | Unified Memory buffer layout, lazy graph fusion, sync vs. non-blocking async evaluation, deterministic disposal, 16 KB page-aligned zero-copy ingest, allocator telemetry | `MLXResource`, `MLXArray`, `using`, `tidy`, `asyncTidy`, `keep`, `disposeAll`, `evalSync`, `evalAsync`, `createAlignedBuffer`, `createAlignedFloat32Array`, `fromBufferZeroCopy`, `isMetalAvailable`, `deviceInfo`, `memorySnapshot`, `clearCache`, `resetPeakMemory`, `setCacheLimit`, `setMemoryLimit`, `formatBytes`, `formatMemory`, `isMLXArray`, `version` |
| **[02 — Tensors, Math & Strided Views](./02-tensors-math-and-views.md)** | Tensor creation, `DType` coercion & readback, zero-copy views, indexing/scatter, broadcasting, elementwise math, IEEE-754 predicates, reductions, sorting, `einsum` | `DType`, `array`, `scalar`, `zeros`, `ones`, `full`, `arange`, `linspace`, `eye`, `astype`, `reshape`, `flatten`, `squeeze`, `expandDims`, `transpose`, `broadcastTo`, `contiguous`, `slice`, `take`, `takeAlongAxis`, `putAlongAxis`, `concat`, `stack`, `split`, `repeat`, `tile`, `pad`, `tril`, `triu`, `add`..`clip`, `isnan`/`isinf`/`isfinite`, `sum`..`argmin`, `sort`, `argsort`, `argpartition`, `topK`, `cumsum`, `cumprod`, `einsum` |
| **[03 — Transformers, Quantization & Sampling](./03-transformers-quantization-and-sampling.md)** | Fused Transformer normalization, RoPE, causal & GQA SDPA, activations, 1–8 bit affine & microscaling quantization, MoE routed matmul, Threefry PRNG, on-GPU token sampling | `fastRmsNorm`, `fastLayerNorm`, `groupNorm`, `fastRope`, `fastScaledDotProductAttention`, `sigmoid`, `tanh`, `erf`, `relu`, `silu`, `gelu`, `softmax`, `logSoftmax`, `quantize`, `dequantize`, `quantizedMatmul`, `gatherQmm`, `randomSeed`, `randomKey`, `randomSplit`, `randomUniform`, `randomNormal`, `randomBernoulli`, `randomRandint`, `randomCategorical`, `sampleLogits` |
| **[04 — Vision, Audio DSP, RAG & Linear Algebra](./04-vision-audio-dsp-and-linalg.md)** | Vision pixel preprocessing, 1D/2D & transposed convolutions, spatial upsampling, 1D/2D FFT & Whisper STFT, RAG vector search, Accelerate LAPACK decompositions | `prepareImageTensor`, `conv1d`, `conv2d`, `convTranspose1d`, `convTranspose2d`, `upsampleNearest2d`, `rfft`, `rfftMagnitude`, `irfft`, `fft2`, `ifft2`, `hannWindow`, `stftMagnitude`, `matmul`, `dot`, `l2Normalize`, `cosineSimilarity`, `meanPool`, `clsPool`, `linalgQr`, `linalgSvd`, `linalgInv`, `linalgCholesky`, `linalgSolve`, `linalgCross` |
| **[05 — Autograd, Graph Compilation & Metal Kernels](./05-autograd-compile-and-metal-kernels.md)** | Reverse & forward autograd, nested parameter trees, activation checkpointing, `compile()` kernel fusion, inline Apple Metal Shading Language (`.metal`) shaders | `valueAndGrad`, `grad`, `vjp`, `jvp`, `checkpoint`, `stopGradient`, `treeFlatten`, `treeUnflatten`, `treeMap`, `compile`, `enableCompile`, `disableCompile`, `setCompileMode`, `fastMetalKernel`, `MLXMetalKernel` |
| **[06 — Disk I/O, Error Handling & Building](./06-io-errors-and-building.md)** | Memory-mapped `.safetensors` & `.npy` serialization, complete `MLXError` / `ERR_CODES` table, Go-Lite prebuilt setup vs. Go-Full CMake/Ninja native build, headless CI behavior | `loadSafetensors`, `saveSafetensors`, `SafetensorsBundle`, `loadNpy`, `saveNpy`, `MLXError`, `ERR_CODES` |

---

## Quick Navigation by Task

- **4-Bit / 6-Bit / 8-Bit LLM & MoE Inference**
  - Fused projections & MoE routing: [`quantize`, `quantizedMatmul`, `gatherQmm`](./03-transformers-quantization-and-sampling.md#affine--microscaling-quantization)
  - Fused normalization, RoPE & GQA attention: [`fastRmsNorm`, `fastRope`, `fastScaledDotProductAttention`](./03-transformers-quantization-and-sampling.md#fused-transformer-kernels)
  - On-GPU temperature / `topK` / `minP` / `topP` token sampling: [`sampleLogits`](./03-transformers-quantization-and-sampling.md#on-gpu-llm-token-sampling-samplelogits)
  - Runnable examples: [`examples/04-qwen3-minimal.js`](../examples/04-qwen3-minimal.js), [`examples/08-moe-expert-router.js`](../examples/08-moe-expert-router.js)

- **Embeddings, Semantic Search & RAG**
  - Normalization, batched similarity & top-K retrieval: [`l2Normalize`, `cosineSimilarity`, `topK`, `meanPool`, `clsPool`](./04-vision-audio-dsp-and-linalg.md#embeddings--semantic-retrieval-rag)
  - Zero-copy 16 KB page-aligned ingest & non-blocking queries: [`createAlignedFloat32Array`, `fromBufferZeroCopy`, `asyncTidy`, `evalAsync`](./01-architecture-and-memory.md#16-kb-page-aligned-zero-copy-ingest)
  - SVD/PCA dimensionality compression (`768 -> 128`): [`linalgSvd`](./04-vision-audio-dsp-and-linalg.md#linear-algebra-decompositions-linalg)
  - Runnable examples: [`examples/01-safetensors-rag.js`](../examples/01-safetensors-rag.js), [`examples/09-svd-pca-kalman.js`](../examples/09-svd-pca-kalman.js)

- **Audio DSP & Speech Front-Ends (Whisper / Vocoders)**
  - Real 1D FFT & strided STFT spectrograms: [`rfft`, `irfft`, `rfftMagnitude`, `hannWindow`, `stftMagnitude`](./04-vision-audio-dsp-and-linalg.md#spectral-audio-dsp--2d-fft)
  - 1D & transposed 1D convolutions (`NLC` / `NCL`, PyTorch `IOK`): [`conv1d`, `convTranspose1d`](./04-vision-audio-dsp-and-linalg.md#1d--2d-convolutions-and-transposed-convolutions)
  - Runnable example: [`examples/03-whisper-mel-dsp.js`](../examples/03-whisper-mel-dsp.js)

- **Vision Encoders & Latent Diffusion VAEs**
  - Fused pixel normalization & channel layout conversion: [`prepareImageTensor`](./04-vision-audio-dsp-and-linalg.md#vision-preprocessing-prepareimagetensor)
  - Spatial decoder blocks & 2D frequency filtering: [`groupNorm`](./03-transformers-quantization-and-sampling.md#group-normalization-groupnorm), [`conv2d`, `convTranspose2d`, `upsampleNearest2d`, `fft2`, `ifft2`](./04-vision-audio-dsp-and-linalg.md#1d--2d-convolutions-and-transposed-convolutions)
  - Runnable example: [`examples/07-vae-image-decoder.js`](../examples/07-vae-image-decoder.js)

- **LoRA Fine-Tuning & Graph Compilation**
  - Structured parameter-tree gradients & fused Metal tape replay: [`valueAndGrad`, `grad`, `treeMap`, `compile`](./05-autograd-compile-and-metal-kernels.md)
  - `.safetensors` adapter merging & persistence: [`loadSafetensors`, `saveSafetensors`](./06-io-errors-and-building.md#safetensors-serialization)
  - Runnable examples: [`examples/02-lora-surgeon.js`](../examples/02-lora-surgeon.js), [`examples/06-autograd-lora-train.js`](../examples/06-autograd-lora-train.js)

- **Custom Apple Metal Compute Shaders**
  - Inline `.metal` kernels from JS strings with template specialization: [`fastMetalKernel`, `MLXMetalKernel`](./05-autograd-compile-and-metal-kernels.md#inline-custom-metal-kernels-fastmetalkernel)
  - Runnable example: [`examples/05-custom-metal-kernel.js`](../examples/05-custom-metal-kernel.js)

---

## Companion Suites in This Repository

- **[`examples/`](../examples/README.md)** — 9 self-contained domain programs (`npm run test:examples`), each verifying correctness invariants and `0 B` leaked Unified Memory.
- **[`bench/`](../bench/README.md)** — 5-suite / 36-case Apple Silicon Metal GPU benchmark harness (`npm run bench`).
