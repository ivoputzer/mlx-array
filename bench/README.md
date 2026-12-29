# mlx-array Benchmark Suite

Reproducible Apple Silicon Metal GPU & Unified Memory benchmarks for `mlx-array`, covering dense/quantized GEMM, 100k-document RAG retrieval, zero-copy 16 KB page-aligned buffer ingest, 8B-scale GQA Transformer decode & causal prefill, Whisper audio STFT, 2D complex FFT, VAE spatial decoding, `compile()` autograd graph fusion, and inline custom Metal Shading Language (`fastMetalKernel`) shaders.

## Running Benchmarks

```bash
# Run all 5 benchmark suites (36 cases)
npm run bench

# Filter by suite number, name, or tag (e.g. matmul, rag, llm, dsp, vae, compile, metal)
node bench/run.js llm
node bench/run.js matmul compile

# Or run any individual suite standalone
node bench/01-matmul-tflops.js
node bench/02-rag-vector-search.js
node bench/03-llm-decoder-prefill.js
node bench/04-dsp-vision-conv.js
node bench/05-compile-autograd-metal.js
```

## Methodology

1. **Explicit Metal Command-Buffer Synchronization**: Every timed sample executes inside a deterministic `tidy()` scope and synchronizes via `evalSync(...)` before stopping the `performance.now()` clock, measuring real end-to-end GPU kernel execution rather than lazy graph construction.
2. **Warmup & Tail-Latency Percentiles**: Each case runs dedicated warmup iterations (`warmups = 3–5`) to compile Metal Pipeline State Objects (PSOs) and warm the MLX buffer cache, resets peak memory (`resetPeakMemory()`), and reports both **`p50` (median)** and **`p95`** wall-clock latency across `10–25` timed runs.
3. **Strict `0 B` Unified Memory Leak Invariant**: Every suite wraps execution in `withZeroLeakScope()`, which calls `clearCache()` (draining in-flight `MTLCommandBuffer` completion handlers on `g_gpu_stream` and `g_cpu_stream` before purging the allocator cache) and asserts `memorySnapshot().active - baselineActive === 0`.

---

## Reference Measurements — Apple M4 Pro (24 GB Unified RAM)

- **Hardware**: Apple M4 Pro (`applegpu_g16s`, 12 logical CPU cores, 24 GB Unified Memory)
- **OS / Runtime**: macOS (`Darwin 25.6.0`, `darwin-arm64`) | Node.js `v26.15.0` | `mlx-array v0.8.0`

### 01. GEMM & Quantized Matmul (`bench/01-matmul-tflops.js`)

| Case | p50 (ms) | p95 (ms) | Throughput | Peak RAM | Leak |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `GEMM [512x512] float32` | 0.832 | 1.30 | 0.32 TFLOPS | 5 MB | 0 B |
| `GEMM [512x512] float16` | 0.748 | 2.63 | 0.36 TFLOPS | 3.5 MB | 0 B |
| `GEMM [512x512] bfloat16` | 0.779 | 2.46 | 0.34 TFLOPS | 3.5 MB | 0 B |
| `GEMM [1024x1024] float32` | 2.47 | 5.07 | 0.87 TFLOPS | 12 MB | 0 B |
| `GEMM [1024x1024] float16` | 2.31 | 3.92 | 0.93 TFLOPS | 6 MB | 0 B |
| `GEMM [1024x1024] bfloat16` | 2.42 | 4.04 | 0.89 TFLOPS | 6 MB | 0 B |
| `GEMM [2048x2048] float32` | 3.88 | 6.27 | 4.42 TFLOPS | 48 MB | 0 B |
| `GEMM [2048x2048] float16` | 3.41 | 4.64 | 5.03 TFLOPS | 24 MB | 0 B |
| `GEMM [2048x2048] bfloat16` | 3.35 | 4.07 | 5.13 TFLOPS | 24 MB | 0 B |
| `GEMM [4096x4096] float32` | 26.38 | 26.98 | 5.21 TFLOPS | 192 MB | 0 B |
| `GEMM [4096x4096] float16` | 23.34 | 23.61 | 5.89 TFLOPS | 96 MB | 0 B |
| `GEMM [4096x4096] bfloat16` | 23.35 | 24.33 | 5.89 TFLOPS | 96 MB | 0 B |
| `QMM [2048x4096]x[4096x4096] Q4_64` | 13.20 | 14.47 | 5.21 TFLOPS | 73.01 MB | 0 B |
| `QMV [1x4096]x[4096x4096] Q4_64` | 0.227 | 0.434 | 41.6 GB/s | 57.07 MB | 0 B |
| `QMM [2048x4096]x[4096x4096] Q8_64` | 13.19 | 13.90 | 5.21 TFLOPS | 81.01 MB | 0 B |
| `QMV [1x4096]x[4096x4096] Q8_64` | 0.278 | 0.621 | 64.2 GB/s | 65.07 MB | 0 B |

### 02. RAG Vector Search & 16 KB Zero-Copy Ingest (`bench/02-rag-vector-search.js`)

| Case | p50 (ms) | p95 (ms) | Throughput / Speedup | Peak RAM | Leak |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `V8 Float32Array CPU loop (100k x 768)` | 46.38 | 48.42 | 6.6 GB/s (1.0x) | 0 B | 0 B |
| `MLX Metal GPU float32 (100k x 768)` | 2.01 | 2.82 | 153.0 GB/s (**23.1x**) | 295.32 MB | 0 B |
| `MLX Metal GPU float16 (100k x 768)` | 1.58 | 2.09 | 97.4 GB/s (**29.4x**) | 441.24 MB | 0 B |
| `Standard copy ingest (16384 x 768 f32)` | 0.952 | 1.26 | 52.9 GB/s (1.0x) | 487.46 MB | 0 B |
| `16 KB zero-copy ingest (16384 x 768 f32)` | 0.212 | 0.626 | **4.5x faster** | 487.46 MB | 0 B |

### 03. GQA 8B Transformer Decoder Layer (`bench/03-llm-decoder-prefill.js`)

Config: `dim = 4096`, `nHeads = 32`, `nKvHeads = 8`, `headDim = 128`, `ffnDim = 14336`, `ctx = 512`, causal prefill `L = 256` (projected `tok/s` shown for a full 32-layer 8B model).

| Case | p50 (ms/layer) | p95 (ms/layer) | Throughput (@ 32L) | Peak RAM | Leak |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Decode 1-tok (Q4_64, 8B layer)` | 1.76 | 1.79 | **17.8 tok/s** \| 71 GB/s | 121.92 MB | 0 B |
| `Prefill 256-tok (Q4_64, 8B layer)` | 26.00 | 29.75 | **308 tok/s** @ 32L | 172.52 MB | 0 B |
| `Decode 1-tok (Q6_64, 8B layer)` | 2.07 | 2.21 | **15.1 tok/s** \| 86 GB/s | 173.92 MB | 0 B |
| `Prefill 256-tok (Q6_64, 8B layer)` | 23.91 | 26.17 | **335 tok/s** @ 32L | 224.52 MB | 0 B |
| `Decode 1-tok (Q8_64, 8B layer)` | 2.10 | 2.48 | **14.8 tok/s** \| 111 GB/s | 225.92 MB | 0 B |
| `Prefill 256-tok (Q8_64, 8B layer)` | 26.21 | 29.37 | **305 tok/s** @ 32L | 276.52 MB | 0 B |
| `Decode 1-tok (bfloat16, 8B layer)` | 3.83 | 4.26 | **8.2 tok/s** \| 115 GB/s | 420.92 MB | 0 B |
| `Prefill 256-tok (bfloat16, 8B layer)` | 24.96 | 25.21 | **320 tok/s** @ 32L | 471.52 MB | 0 B |

### 04. Audio DSP, 2D Complex FFT & VAE Spatial Decoder (`bench/04-dsp-vision-conv.js`)

| Case | p50 (ms) | p95 (ms) | Throughput | Peak RAM | Leak |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `30s 16 kHz Whisper stftMagnitude` | 2.51 | 3.62 | **11,936x real-time** | 18.89 MB | 0 B |
| `2D fft2 + ifft2 ([1024, 1024] float32)` | 1.63 | 2.54 | **643.9 MPix/s** | 93.84 MB | 0 B |
| `VAE Block GN+Conv2d+ConvT2d (64->128 f16)` | 3.72 | 5.74 | **269.0 frames/s** | 21.3 MB | 0 B |

### 05. Graph Fusion `compile()` Autograd & Custom MSL (`bench/05-compile-autograd-metal.js`)

| Case | p50 (ms) | p95 (ms) | Throughput / Speedup | Peak RAM | Leak |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Eager Q4 LoRA valueAndGrad + AdamW` | 3.22 | 3.90 | 311 steps/s (1.00x) | 7.2 MB | 0 B |
| `compile() Q4 LoRA valueAndGrad + AdamW` | 0.931 | 2.54 | **1,074 steps/s (3.46x)** | 5.7 MB | 0 B |
| `Composed SwiGLU+Res [512x14336] f16` | 1.46 | 3.81 | 40.2 GB/s (1.00x) | 84 MB | 0 B |
| `Custom MSL fastMetalKernel [512x14336]` | 1.06 | 1.64 | **55.5 GB/s (1.38x)** | 56 MB | 0 B |
