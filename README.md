# `mlx-array`
[![cd](https://img.shields.io/github/actions/workflow/status/ivoputzer/mlx-array/cd.yml?style=flat-square&label=cd)](https://github.com/ivoputzer/mlx-array/actions/workflows/cd.yml)
[![dependencies](https://img.shields.io/badge/dependencies-0-blue.svg?style=flat-square&colorB=44CC11)](package.json)
[![linter](https://img.shields.io/badge/style-neostandard-brightgreen.svg?style=flat-square)](https://github.com/neostandard/neostandard)
[![coverage](https://img.shields.io/coverallsCoverage/github/ivoputzer/mlx-array?branch=main&style=flat-square)](https://coveralls.io/github/ivoputzer/mlx-array?branch=main)
[![platform](https://img.shields.io/badge/platform-darwin--arm64-blue.svg?style=flat-square)](https://github.com/ml-explore/mlx)
[![node](https://img.shields.io/badge/node-24%2B-blue.svg?style=flat-square)](https://nodejs.org/docs/latest-v24.x/api)
[![version](https://img.shields.io/npm/v/mlx-array.svg?style=flat-square&colorB=007EC6)](https://www.npmjs.com/package/mlx-array)
[![license](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square&colorB=007EC6)](https://spdx.org/licenses/MIT)

Zero-dependency, Apple-Silicon-native (`darwin-arm64`) tensor and matrix math for **Node.js**, bridging V8 JavaScript and Apple's **MLX** Metal GPU engine via an ultra-thin C Node-API (`N-API v8`) addon.

- **Zero runtime dependencies** (`"dependencies": {}`), pure ESM, built for Node.js `>= 24.0.0` on Apple Silicon (`M1` / `M2` / `M3` / `M4` / `M5`).
- **Focused AI, LLM & media surface**: implements the high-leverage Apple Silicon primitives needed for **Autograd & Compiled Graph Fusion** (`valueAndGrad`, `grad`, `vjp`, `jvp`, `checkpoint`, `compile`, `treeMap`), **4-Bit Quantized Transformer & MoE Inference** (`fastRmsNorm`, `fastRope`, `fastScaledDotProductAttention`, `quantizedMatmul`, `gatherQmm`, on-GPU `sampleLogits`), **Inline Custom Apple Metal Kernels** (`fastMetalKernel` / `MLXMetalKernel`), **Semantic Embeddings & RAG**, **Spatial Vision, Diffusion VAEs & Spectral Audio DSP** (`prepareImageTensor`, `groupNorm`, `conv1d`/`conv2d`, `convTranspose1d`/`convTranspose2d`, `upsampleNearest2d`, `einsum`, `rfft`/`irfft`, `fft2`/`ifft2`, `stftMagnitude`), **Accelerate LAPACK Linear Algebra**, and **Safetensors / NPY Disk I/O**.
- **Deterministic Unified Memory lifecycle**: first-class Node 24+ `using` (`[Symbol.dispose]`), synchronous `tidy()` and `AsyncLocalStorage`-isolated `asyncTidy()` intermediate graph scoping, tombstoned destructors, and V8 external memory pressure accounting.
- **Never crashes the Node process**: lazy Metal device initialization (`import 'mlx-array'` succeeds even on headless/sandboxed CI without a GPU) and thread-local `mlx-c` exception trapping turning every invalid shape, dtype, or path into a typed `MLXError` (`err.code = 'MLX_ERR_*'`).

---

## Requirements & Installation

- **OS / Architecture**: macOS 14.0+ on Apple Silicon (`darwin-arm64`)
- **Node.js**: `>= 24.0.0`

```bash
npm install mlx-array
```

---

## Quickstart (`using` + `tidy`)

```js
import { array, matmul, transpose, softmax, tidy } from 'mlx-array'

// 1. Explicit Resource Management (Node 24+ `using`)
// Automatically releases Unified Memory when `a`, `b`, and `c` leave scope.
using a = array([1, 2, 3, 4], [2, 2])
using b = array([5, 6, 7, 8], [2, 2])
using c = matmul(a, b)

console.log(c.shape)         // [ 2, 2 ]
console.log(c.toTypedArray()) // Float32Array(4) [ 19, 22, 43, 50 ]

// 2. Automatic Intermediate Cleanup (`tidy`)
// Disposes `transpose(b)` and `scores` automatically, keeping ONLY `probs` alive!
using probs = tidy(() => {
  const scores = matmul(a, transpose(b))
  return softmax(scores, { axis: -1 })
})

console.log(probs.toArray())
```

---

## Plain-English Mental Model of Tensors

At the hardware level in Apple Silicon Unified Memory, **every `MLXArray` is just a flat 1D buffer of numbers** (like a `Float32Array`), paired with three tiny pieces of metadata:

1. **`dtype` (Element Data Type)**: How many bytes each element occupies (`'float32'` = 4 B, `'float16'` / `'bfloat16'` = 2 B, `'int32'` = 4 B, `'int64'` = 8 B, `'uint8'` = 1 B, `'bool'` = 1 B).
2. **`shape` (Dimensions)**: How that flat buffer is indexed as nested boxes:
   - `[]` (0D Scalar): a single value, e.g. similarity score `0.94` (`size = 1`).
   - `[768]` (1D Vector): one 768-float embedding (`size = 768`).
   - `[50, 768]` (2D Matrix — Rows × Columns): a batch of 50 embeddings, each 768 floats wide (`size = 38,400`).
   - `[224, 224, 3]` (3D Tensor): one RGB image — 224 height × 224 width × 3 color channels.
   - `[1, 3, 224, 224]` (4D Tensor): a batch of 1 RGB image in `NCHW` encoder layout.
3. **`strides` & Zero-Copy Views**:
   - Calling `transpose(matrix)` or `slice(matrix, ...)` **does not copy memory**—MLX creates an `O(1)` metadata view over the same Unified Memory buffer with updated `strides`.
   - Whenever you read bytes back into V8 (`arr.toTypedArray()`, `arr.toFloat32Array()`, `arr.toArray()`, or `saveSafetensors`), `mlx-array` automatically materializes dense row-major order first so transposed and sliced views always read back accurately.
4. **Lazy Evaluation & Kernel Fusion**:
   - Calling `add(a, b)` or `softmax(scores)` records a lightweight computation graph node without dispatching to the GPU yet.
   - Execution happens only when you observe results: `evalSync(x)`, `await evalAsync(x)` (off the V8 event loop!), `.toTypedArray()`, `.toFloat32Array()`, `.toArray()`, `.item()`, or `saveSafetensors` / `saveNpy`. MLX fuses chained operations into minimal Metal command dispatches.
5. **Broadcasting & `axis` Reductions**:
   - **Broadcasting** aligns shapes from **right to left**; dimensions are compatible when equal or when one of them is `1` (e.g. dividing `[50, 768]` embeddings by `[50, 1]` norms stretches across all 768 columns virtually with zero RAM copy).
   - **`axis`** chooses which dimension a reduction collapses: on `[50, 768]`, `sum(x, { axis: 0 })` collapses the 50 rows vertically into `[768]`, whereas `sum(x, { axis: -1, keepDims: true })` collapses the 768 columns horizontally per row into `[50, 1]`.

---

## Apple Silicon Benchmarks (V8 CPU vs. MLX Metal GPU)

Measured via `npm run bench` (full methodology and 36-case suite in [`bench/README.md`](./bench/README.md); runnable domain showcases `01`–`09` in [`examples/README.md`](./examples/README.md)) on an **Apple M4 Pro** (`applegpu_g16s`, 24 GB Unified Memory):

| Workload | Implementation | p50 Latency | Throughput | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| **RAG Retrieval** (`1` query × `100,000` docs, `dim = 768`, `topK = 5`) | Pure V8 `Float32Array` loop | `46.38 ms` | `6.6 GB/s` | `1.0×` |
| **RAG Retrieval** (`1` query × `100,000` docs, `dim = 768`, `topK = 5`) | `mlx-array` Metal (`float32`) | **`2.01 ms`** | **`153.0 GB/s`** (`498 q/s`) | **`23.1×`** |
| **RAG Retrieval** (`1` query × `100,000` docs, `dim = 768`, `topK = 5`) | `mlx-array` Metal (`float16`) | **`1.58 ms`** | `97.4 GB/s` (**`633 q/s`**) | **`29.4×`** |
| **16 KB Zero-Copy Ingest** (`16,384 × 768` `float32`, `50.3 MB`) | `fromBufferZeroCopy` vs `array` copy | **`0.212 ms`** | vs `0.952 ms` copy | **`4.5×`** |
| **Matrix Multiply** (`[4096, 4096] @ [4096, 4096]`) | `mlx-array` Metal (`float16` / `bfloat16`) | **`23.34 ms`** | **`5.89 TFLOPS`** | — |
| **4-Bit LLM Decoder Layer — Decode** (`dim = 4096`, GQA `32Q/8KV×128`, SwiGLU `14336`, `Q4_64`, `ctx = 512`) | `mlx-array` Metal (`quantizedMatmul` + `fastRope` + `fastSDPA`) | **`1.76 ms/layer`** | **`71 GB/s`** (`~17.8 tok/s` @ 32L 8B) | — |
| **4-Bit LLM Decoder Layer — Prefill** (`256` tokens causal GQA, `dim = 4096`, `FFN = 14336`, `Q4_64`) | `mlx-array` Metal (`quantizedMatmul` + `fastRope` + causal `fastSDPA`) | **`26.00 ms/layer`** | **`~308 tok/s`** @ 32L 8B | — |
| **Whisper Audio DSP** (`30 s` 16 kHz `stftMagnitude`, `nFft = 400`, `hop = 160`) | `mlx-array` Metal (`float32`) | **`2.51 ms`** | **`11,936× real-time`** | — |
| **Compiled LoRA Training Step** (`valueAndGrad` + functional AdamW, Q4 base `[1024, 1024]`) | `compile()` vs eager autograd | **`0.931 ms/step`** | **`1,074 steps/s`** (vs `311/s`) | **`3.46×`** |
| **Custom Metal Shader** (`[512, 14336]` `float16` fused SwiGLU + residual) | `fastMetalKernel` vs composed ops | **`1.06 ms`** | **`55.5 GB/s`** (vs `40.2 GB/s`) | **`1.38×`** |

> **Why does `float16` RAG show `97.4 GB/s` vs. `float32`'s `153.0 GB/s` while running faster (`1.58 ms` vs. `2.01 ms`)?**
> A `float16` corpus transfers **half the bytes** per query (`153.6 MB` vs. `307.2 MB`), delivering **`633 queries/sec`** vs. **`498 queries/sec`** in `float32` while cutting Unified Memory usage by 50%.

---

## Real-World Recipes

### 1. In-Memory Semantic Search / RAG (`l2Normalize` + `cosineSimilarity` + `topK`)

```js
import { array, evalAsync, l2Normalize, cosineSimilarity, topK, tidy } from 'mlx-array'

// Pre-normalize your document corpus once (e.g. 100,000 embeddings of width 768)
// Cast to float16 to cut Unified Memory footprint and bandwidth in half!
using rawCorpus = array(corpusFloat32Buffer, [100_000, 768])
using corpus = tidy(() => l2Normalize(rawCorpus).astype('float16'))

// Non-blocking async search: builds the lazy graph synchronously inside `tidy()`,
// then executes on Metal off the V8 event loop via `evalAsync()`!
async function searchAsync (queryFloat32, k = 5) {
  const { values, indices } = tidy(() => {
    const q = l2Normalize(array(queryFloat32, [768])).astype('float16')
    const scores = cosineSimilarity(q, corpus, { normalized: true })
    return topK(scores, k) // Guaranteed strictly descending!
  })
  using topValues = values
  using topIndices = indices

  await evalAsync(topValues, topIndices)

  return {
    ids: topIndices.toTypedArray(),    // Int32Array(5)
    scores: topValues.toFloat32Array() // Float32Array(5) — GPU-cast from float16
  }
}
```

> **Zero-Copy Tip for Large Corpora**: Use `createAlignedFloat32Array(100_000 * 768)` and `fromBufferZeroCopy(buf, [100_000, 768])` to allocate 16 KB page-aligned memory that binds directly to an `MTLBuffer` without copying (`tensor.isZeroCopy === true`).

### 2. Mean-Pooled Embeddings with Padding Mask (`meanPool` + `l2Normalize`)

```js
import { array, meanPool, l2Normalize, tidy } from 'mlx-array'

// hiddenStates: [Batch=2, SeqLen=5, HiddenDim=4]
// attentionMask: 1 = real token, 0 = right-padded token (ignored even if pad slots hold garbage/NaN)
using embeddings = tidy(() => {
  const hidden = array(hiddenFloat32, [2, 5, 4])
  const mask = array([
    [1, 1, 1, 1, 0],
    [1, 1, 0, 0, 0]
  ])
  return l2Normalize(meanPool(hidden, mask))
})

console.log(embeddings.shape) // [ 2, 4 ]
```

### 3. VLM Image Preprocessing on Metal GPU (`prepareImageTensor`)

```js
import { prepareImageTensor } from 'mlx-array'

// Raw RGBA pixel buffer (Uint8Array of length 224 * 224 * 4) from Canvas / Sharp / WebCodecs.
// Strips alpha (RGBA -> RGB), scales / 255, applies (x - mean) / std, and transposes to [1, 3, H, W] on GPU:
using pixelValues = prepareImageTensor(rgbaUint8Buffer, {
  width: 224,
  height: 224,
  channels: 3,
  mean: [0.48145466, 0.4578275, 0.40821073], // CLIP normalization
  std: [0.26862954, 0.26130258, 0.27577711],
  layout: 'NCHW',
  dtype: 'float16'
})

console.log(pixelValues.shape) // [ 1, 3, 224, 224 ]
```

### 4. Inspecting & Slicing `.safetensors` KV Caches / LoRA Adapters

```js
import { loadSafetensors, saveSafetensors, slice } from 'mlx-array'

// `using` automatically disposes EVERY tensor loaded in the bundle when the block exits!
{
  using bundle = await loadSafetensors('~/models/kv-cache.safetensors')
  console.log(bundle.metadata) // { model: 'Qwen3.5', ... }

  const keys = bundle.tensors['layers.0.keys'] // e.g. shape [1, 8, 512, 128], dtype 'float16'
  using trimmedKeys = slice(keys, [0, 0, 0, 0], [1, 8, 256, 128])

  await saveSafetensors(
    './trimmed-kv.safetensors',
    { 'layers.0.keys': trimmedKeys },
    { ...bundle.metadata, seqLen: '256' }
  )
}
```

### 5. 4-Bit Quantized GQA Attention & On-GPU Nucleus Sampling (`quantizedMatmul` + `fastRope` + `fastScaledDotProductAttention` + `sampleLogits`)

```js
import {
  fastRmsNorm,
  fastRope,
  fastScaledDotProductAttention,
  quantizedMatmul,
  randomKey,
  sampleLogits,
  tidy
} from 'mlx-array'

// Fused 4-bit GQA attention + on-GPU top-k / top-p / min-p token sampling (zero CPU readback until final token ID!)
using key = randomKey(42n)
using nextToken = tidy(() => {
  const h = fastRmsNorm(hiddenStates, attnNormWeight, 1e-5)
  const q = fastRope(qProj4Bit(h), 128, { offset: cacheOffset }) // [1, 32, L, 128]
  const k = fastRope(kProj4Bit(h), 128, { offset: cacheOffset }) // [1, 8, L, 128]
  const v = vProj4Bit(h)                                         // [1, 8, L, 128]
  const attn = fastScaledDotProductAttention(q, k, v, { maskMode: 'causal' })
  const logits = quantizedMatmul(outHidden(attn), lmHead.weights, lmHead.scales, lmHead.biases)
  return sampleLogits(logits, { temperature: 0.7, topK: 50, topP: 0.9, minP: 0.05, key })
})
```

### 6. Whisper-Style Audio STFT Spectrogram on Metal GPU (`stftMagnitude`)

```js
import { stftMagnitude } from 'mlx-array'

// 1 second of 16 kHz mono PCM Float32Array -> centered 400-pt Hann STFT power spectrogram [101, 201]
using spec = stftMagnitude(pcm16kHzFloat32, {
  nFft: 400,
  hopLength: 160,
  center: true,
  padMode: 'reflect',
  power: true
})

console.log(spec.shape) // [ 101, 201 ]
```

### 7. Inline Custom Apple Metal Kernels (`fastMetalKernel`)

```js
import { array, fastMetalKernel, tidy } from 'mlx-array'

// Compile a reusable Apple Metal Shading Language (.metal) kernel from JS template strings.
// `using` disposes the compiled kernel closure at scope exit, while `tidy()` scopes output tensors!
using swigluResidual = fastMetalKernel({
  name: 'fused_swiglu_residual',
  inputNames: ['gate', 'up', 'residual'],
  outputNames: ['out'],
  header: 'inline float fast_silu(float x) { return x / (1.0f + metal::exp(-x)); }',
  source: `
    uint idx = thread_position_in_grid.x;
    if (idx < N) {
      float val = fast_silu(static_cast<float>(gate[idx])) * static_cast<float>(up[idx]) + static_cast<float>(residual[idx]);
      out[idx] = static_cast<T>(val);
    }
  `
})

using out = tidy(() => {
  const [y] = swigluResidual.execute([gate, up, residual], {
    outputShapes: [gate.shape],
    outputDtypes: ['float16'],
    grid: [gate.size, 1, 1],
    threadgroup: [256, 1, 1],
    templateArgs: { T: 'float16', N: gate.size }
  })
  return y
})
```

### 8. Pure-JS 4-Bit LoRA Autograd & Compiled Graph Fusion (`valueAndGrad` + `compile` + `treeMap`)

```js
import {
  add, sub, mul, square, mean, matmul,
  quantizedMatmul, treeMap, valueAndGrad, compile, evalSync, tidy
} from 'mlx-array'

// Differentiate wrt nested `{ loraA, loraB }` parameter tree while frozen 4-bit weights stay untouched!
using lossAndGrad = valueAndGrad((params, xBatch, yBatch) => {
  const base = quantizedMatmul(xBatch, frozenQ4.weights, frozenQ4.scales, frozenQ4.biases)
  const pred = add(base, mul(2.0, matmul(matmul(xBatch, params.loraA), params.loraB)))
  return mean(square(sub(pred, yBatch)))
})

// Fuse forward pass + reverse-mode VJP backward pass + parameter update into compiled Metal kernels:
using trainStep = compile((params, xBatch, yBatch) => {
  const [loss, grads] = lossAndGrad(params, xBatch, yBatch)
  const nextParams = treeMap((p, g) => sub(p, mul(0.05, g)), params, grads)
  return [loss, nextParams]
})

const [loss, nextParams] = tidy(() => {
  const [l, updated] = trainStep(params, xBatch, yBatch)
  evalSync(l, updated.loraA, updated.loraB)
  return [l, updated]
})
```

---

## API Overview

| Category | Exports |
| :--- | :--- |
| **Core & Types** | `MLXResource`, `MLXArray`, `MLXMetalKernel`, `SafetensorsBundle`, `MLXError`, `ERR_CODES`, `DType`, `version` |
| **Lifecycle & Memory** | `tidy`, `asyncTidy`, `keep`, `disposeAll`, `isMLXArray`, `isMetalAvailable`, `deviceInfo`, `memorySnapshot`, `clearCache`, `resetPeakMemory`, `setCacheLimit`, `setMemoryLimit`, `formatBytes`, `formatMemory` |
| **Creation & Zero-Copy** | `array`, `scalar`, `zeros`, `ones`, `full`, `arange`, `linspace`, `eye`, `createAlignedBuffer`, `createAlignedFloat32Array`, `fromBufferZeroCopy` |
| **Evaluation & Casting** | `evalSync`, `evalAsync` (supports `{ signal }`), `astype` |
| **Shape, Structural & Sorting** | `reshape`, `flatten`, `squeeze`, `expandDims`, `transpose` (plus `.T`), `broadcastTo`, `contiguous`, `slice`, `take`, `takeAlongAxis`, `putAlongAxis`, `concat`, `stack`, `split`, `repeat`, `tile`, `pad`, `sort`, `argsort`, `argpartition`, `cumsum`, `cumprod`, `einsum`, `tril`, `triu` |
| **Elementwise & Activations** | `add`, `sub`, `mul`, `div`, `pow`, `atan2`, `minimum`, `maximum`, `equal`, `notEqual`, `less`, `lessEqual`, `greater`, `greaterEqual`, `neg`, `abs`, `sqrt`, `rsqrt`, `square`, `exp`, `expm1`, `log`, `log1p`, `sin`, `cos`, `floor`, `ceil`, `round`, `sign`, `isnan`, `isinf`, `isfinite`, `erf`, `tanh`, `sigmoid`, `relu`, `silu`, `gelu`, `where`, `clip` |
| **Reductions** | `sum`, `mean`, `min`, `max`, `logsumexp`, `variance` (aliased as `var`), `std`, `norm`, `argmax`, `argmin` |
| **Fused Transformer, MoE & Custom Metal** | `fastRmsNorm`, `fastLayerNorm`, `fastRope`, `fastScaledDotProductAttention`, `groupNorm`, `fastMetalKernel`, `quantize`, `dequantize`, `quantizedMatmul`, `gatherQmm` |
| **Autograd, Trees & Graph Compilation** | `valueAndGrad`, `grad`, `vjp`, `jvp`, `stopGradient` (plus `.stopGradient()`), `checkpoint`, `compile`, `enableCompile`, `disableCompile`, `setCompileMode`, `treeFlatten`, `treeUnflatten`, `treeMap` |
| **PRNG & Token Samplers** | `randomSeed`, `randomKey`, `randomSplit`, `randomUniform`, `randomNormal`, `randomBernoulli`, `randomRandint`, `randomCategorical`, `sampleLogits` |
| **Embeddings, Vision & Audio DSP** | `matmul`, `dot`, `softmax`, `logSoftmax`, `topK`, `l2Normalize`, `cosineSimilarity`, `meanPool`, `clsPool`, `prepareImageTensor`, `rfft`, `rfftMagnitude`, `irfft`, `fft2`, `ifft2`, `hannWindow`, `stftMagnitude`, `conv1d`, `conv2d`, `convTranspose1d`, `convTranspose2d`, `upsampleNearest2d` |
| **Matrix Decompositions (`linalg`)** | `linalgQr`, `linalgSvd`, `linalgInv`, `linalgCholesky`, `linalgSolve`, `linalgCross` |
| **Disk I/O** | `loadSafetensors`, `saveSafetensors`, `loadNpy`, `saveNpy` |

### Supported `DType`s

| `DType` | Item Size | V8 `toTypedArray()` Return | Universal Float Readback |
| :--- | :---: | :--- | :--- |
| `'bool'` | 1 B | `Uint8Array` (`0` / `1`) | `.toFloat32Array()` / `.toArray()` (`boolean[]`) |
| `'uint8'` / `'int8'` | 1 B | `Uint8Array` / `Int8Array` | `.toFloat32Array()` |
| `'uint16'` / `'int16'` | 2 B | `Uint16Array` / `Int16Array` | `.toFloat32Array()` |
| `'uint32'` / `'int32'` | 4 B | `Uint32Array` / `Int32Array` | `.toFloat32Array()` |
| `'int64'` | 8 B | `BigInt64Array` | `.toFloat32Array()` |
| `'float16'` / `'bfloat16'` | 2 B | `Uint16Array` (raw 16-bit bits) | **`.toFloat32Array()`** (GPU cast) |
| `'float32'` *(default)* | 4 B | `Float32Array` | `.toFloat32Array()` |

> **Note on `float64`**: Apple Silicon Metal GPUs do not support 64-bit floats. Passing a `Float64Array` throws `MLXError` (`MLX_ERR_FLOAT64_UNSUPPORTED`) unless you explicitly request downcasting via `array(f64, shape, { dtype: 'float32' })`.

### Standardized Error Codes (`MLXError.prototype.code`)

- `MLX_ERR_NO_METAL_DEVICE` — No Apple Silicon Metal GPU device accessible in the current environment.
- `MLX_ERR_DISPOSED` — Attempted to read or operate on an `MLXArray` after `.dispose()` / `using` exit.
- `MLX_ERR_INVALID_RESOURCE` — Non-`MLXArray` value passed where a tensor handle is required.
- `MLX_ERR_INVALID_ARG` — Invalid scalar, axis option, or configuration parameter.
- `MLX_ERR_INVALID_DTYPE` / `MLX_ERR_FLOAT64_UNSUPPORTED` — Unknown dtype or uncast `Float64Array`.
- `MLX_ERR_SHAPE_MISMATCH` — Element count mismatch, ragged nested array, non-broadcastable shapes, or invalid `matmul` inner dimensions.
- `MLX_ERR_OUT_OF_BOUNDS` — Out-of-range `axis`, `slice` bounds, or `topK` `k`.
- `MLX_ERR_EVAL_FAILED` — Native Metal / `mlx-c` execution failure during `evalSync` or `evalAsync`.
- `MLX_ERR_IO` — Missing file, corrupt `.safetensors` / `.npy` header, or unwritable destination path.

---

## Contributing & Building from Source

- **JS-only ("Go Lite")**: Download the latest prebuilt `mlx.node` + `default.metallib` from the `edge` release without compiling C++/Metal:
  ```bash
  npm install
  npm run setup:lite
  npm test
  ```
- **Full Native Build ("Go Full")**: Requires CMake `>= 3.25` and Xcode Command Line Tools + Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`):
  ```bash
  npm install
  npm run build
  npm run lint
  npm test
  ```

## License

[MIT](./LICENSE) and [NOTICE](./NOTICE) for third-party attributions covering statically linked MLX components.
