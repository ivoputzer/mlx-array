# 04 — Vision, Audio DSP, Embeddings & Linear Algebra

---

## Embeddings & Semantic Retrieval (RAG)

### `matmul(a, b)` & `dot(a, b)`

```ts
function matmul(a: MLXArray, b: MLXArray): MLXArray
function dot(a: MLXArray, b: MLXArray): MLXArray
```

- `matmul(a, b)` executes dense or batched matrix multiplication (`[M, K] @ [K, N] -> [M, N]`, `[B, H, M, K] @ [B, H, K, N] -> [B, H, M, N]`), broadcasting leading batch axes automatically.
- `dot(a, b)` computes the inner product (`[]` scalar) for two 1D vectors `[D]`, scalar multiply for 0D scalars, or `matmul` for 2D+ tensors.

### `l2Normalize(x, options?)` & `cosineSimilarity(a, b, options?)`

```ts
function l2Normalize(x: MLXArray, options?: { axis?: number | readonly number[] | Int32Array | null; eps?: number } | number): MLXArray
function cosineSimilarity(a: MLXArray, b: MLXArray, options?: { normalized?: boolean; eps?: number }): MLXArray
```

- `l2Normalize` scales vectors along `axis` (`-1` default) by $1 / \max(\|x\|_2, \epsilon)$ (`eps = 1e-12`), returning clean zeros (never `NaN`) for all-zero inputs.
- `cosineSimilarity` handles three common shapes directly inside `tidy()`:
  - `[D]` vs `[D]` -> `[]` (0D scalar similarity)
  - `[D]` vs `[N, D]` (or `[N, D]` vs `[D]`) -> `[N]` (1 query against $N$ corpus rows)
  - `[M, D]` vs `[N, D]` -> `[M, N]` (batched query-vs-corpus matrix via a single Metal GEMM)
- **Fast path**: Pre-normalize your document corpus once (`corpus = l2Normalize(raw).astype('float16')`) and pass `{ normalized: true }` on every query to skip redundant norm reductions (`1.58 ms` across `100,000 × 768` embeddings on M4 Pro).

### Sequence Pooling: `meanPool(hiddenStates, attentionMask?, options?)` & `clsPool(hiddenStates)`

```ts
function meanPool(
  hiddenStates: MLXArray,
  attentionMask?: MLXArray | readonly number[] | readonly number[][] | null,
  options?: { eps?: number }
): MLXArray

function clsPool(hiddenStates: MLXArray): MLXArray
```

- `meanPool` averages token representations `[Batch, SeqLen, HiddenDim] -> [Batch, HiddenDim]`, weighting tokens by `attentionMask` (`[Batch, SeqLen]`, `1` = valid token, `0` = padding) and clamping denominator counts by `eps = 1e-9` so empty masks never divide by zero.
- `clsPool` extracts token index `0` (`[CLS]` / BOS): `[Batch, SeqLen, HiddenDim] -> [Batch, HiddenDim]` (or `[SeqLen, HiddenDim] -> [HiddenDim]`).

---

## Vision Preprocessing (`prepareImageTensor`)

```ts
interface PrepareImageOptions {
  width: number
  height: number
  channels?: 1 | 3 | 4                // default 3 (strips alpha when input buffer is 4-channel RGBA)
  mean?: readonly number[] | null     // default ImageNet [0.485, 0.456, 0.406] (pass null to skip)
  std?: readonly number[] | null      // default ImageNet [0.229, 0.224, 0.225] (pass null to skip)
  layout?: 'NCHW' | 'NHWC' | 'CHW' | 'HWC' // default 'NCHW' ([1, C, H, W])
  dtype?: DTypeName                   // default 'float32' (supports 'float16' / 'bfloat16')
}

function prepareImageTensor(
  pixels: Uint8Array | Uint8ClampedArray | MLXArray,
  options: PrepareImageOptions
): MLXArray
```

Converts raw 8-bit Canvas/decoder pixel buffers (`[H * W * srcChannels]` `Uint8Array` / `Uint8ClampedArray`, or `[H, W, C]` `'uint8'`/`float` `MLXArray`) on the Metal GPU inside `tidy()`: strips the 4th alpha channel when `srcChannels === 4 && channels === 3`, scales `[0..255] -> [0..1]`, applies per-channel `(x - mean) / std`, permutes to the requested layout (`'NCHW'` for CLIP/SigLIP PyTorch checkpoints, `'NHWC'` for MLX native convs), and casts to `dtype`.

---

## 1D & 2D Convolutions, Transposed Convolutions & Spatial Upsampling

MLX's native Metal convolution kernels operate in **channel-last** layout (`'NLC'` for 1D, `'NHWC'` for 2D). `mlx-array` supports **both** channel-last and PyTorch channel-first (`'NCL'`, `'NCHW'`) layouts transparently inside `tidy()`.

```ts
function conv1d(input: MLXArray, weight: MLXArray, options?: Conv1dOptions): MLXArray
function conv2d(input: MLXArray, weight: MLXArray, options?: Conv2dOptions): MLXArray
function convTranspose1d(input: MLXArray, weight: MLXArray, options?: ConvTranspose1dOptions): MLXArray
function convTranspose2d(input: MLXArray, weight: MLXArray, options?: ConvTranspose2dOptions): MLXArray
function upsampleNearest2d(input: MLXArray, options?: { scaleFactor?: number | readonly [number, number] | Int32Array; layout?: 'NHWC' | 'NCHW' }): MLXArray
```

### Weight Layout Reference Table

| Operation | Input `layout` | Default `weightLayout` (MLX Native) | PyTorch Checkpoint `weightLayout` |
| :--- | :--- | :--- | :--- |
| `conv1d` | `'NLC'` *(default)* or `'NCL'` | `'OKI'` (`[C_out, K, C_in / groups]`) | `'OIK'` (`[C_out, C_in / groups, K]`) |
| `conv2d` | `'NHWC'` *(default)* or `'NCHW'` | `'OHWI'` (`[C_out, Kh, Kw, C_in / groups]`) | `'OIHW'` (`[C_out, C_in / groups, Kh, Kw]`) |
| `convTranspose1d` | `'NLC'` *(default)* or `'NCL'` | `'OKI'` (`[C_out, K, C_in / groups]`) | `'IOK'` (`[C_in, C_out / groups, K]`) or `'OIK'` |
| `convTranspose2d` | `'NHWC'` *(default)* or `'NCHW'` | `'OHWI'` (`[C_out, Kh, Kw, C_in / groups]`) | `'IOHW'` (`[C_in, C_out / groups, Kh, Kw]`) or `'OIHW'` |

- **2D tuple ergonomics**: `stride`, `padding`, `dilation`, `outputPadding` (`convTranspose2d`), and `scaleFactor` (`upsampleNearest2d`) accept either a single integer (`stride: 2 -> [2, 2]`) or an `[h, w]` 2-tuple (`stride: [2, 1]`).
- **Grouped PyTorch `ConvTranspose` checkpoints (`'IOK'` / `'IOHW'`)**: PyTorch stores transposed convolution weights as `[C_in, C_out / groups, ...]`. When `groups > 1`, a naive axis transpose mixes groups; `convTranspose1d` and `convTranspose2d` reshape `[groups, C_in / groups, C_out / groups, ...]` and permute per-group blocks so grouped vocoder/VAE weights match PyTorch bit-accurately.
- **`outputPadding` invariant**: Must be strictly less than `Math.max(stride, dilation)` along each spatial axis (`MLX_ERR_INVALID_ARG`), and computed spatial output sizes are checked against 64-bit integer overflow and `<= 0` underflow (`MLX_ERR_SHAPE_MISMATCH`).
- **`upsampleNearest2d`**: Pure-GPU zero-weight nearest-neighbor spatial repeater (`scaleFactor = 2` default) via `reshape -> broadcastTo -> reshape` inside `tidy()` (used in Flux/SDXL VAE decoder blocks to avoid checkerboard artifacts before `conv2d`).

---

## Spectral Audio DSP & 2D FFT

Because JavaScript has no native `complex64` primitive, `mlx-array` splits complex frequency tensors at the C boundary into clean, `float32` `{ real, imag }` pairs (`ComplexSpectrumPair`) with **zero `complex64` exposure**.

### `ComplexSpectrumPair`, `rfft`, `rfftMagnitude`, `irfft`, `fft2`, `ifft2`

```ts
interface ComplexSpectrumPair {
  real: MLXArray
  imag: MLXArray
  dispose(): boolean
  [Symbol.dispose](): void
}

function rfft(a: MLXArray, options?: { n?: number | null; axis?: number; norm?: 'backward' | 'ortho' | 'forward' }): ComplexSpectrumPair
function rfftMagnitude(a: MLXArray, options?: { n?: number | null; axis?: number; norm?: 'backward' | 'ortho' | 'forward'; power?: boolean }): MLXArray
function irfft(realOrPair: ComplexSpectrumPair | { real: MLXArray; imag: MLXArray } | MLXArray, imagOrOptions?: MLXArray | RfftOptions, options?: RfftOptions): MLXArray
function fft2(realOrPair: ComplexSpectrumPair | { real: MLXArray; imag?: MLXArray | null } | MLXArray, imagOrOptions?: MLXArray | Fft2Options | null, options?: Fft2Options): ComplexSpectrumPair
function ifft2(realOrPair: ComplexSpectrumPair | { real: MLXArray; imag?: MLXArray | null } | MLXArray, imagOrOptions?: MLXArray | Fft2Options | null, options?: Fft2Options): ComplexSpectrumPair
```

- **Disposable `{ real, imag }` pairs**: `rfft`, `fft2`, and `ifft2` attach non-enumerable `.dispose()` and `[Symbol.dispose]()` methods onto the returned object, so `using freq = fft2(image)` disposes **both** `freq.real` and `freq.imag` deterministically on scope exit, while `tidy(() => fft2(image))` keeps both tensors alive.
- **1D Real FFT (`rfft` / `irfft`)**:
  - `rfft(a, { n, axis = -1, norm = 'backward' })` maps length $N$ along `axis` to $\lfloor N/2 \rfloor + 1$ non-redundant Hermitian frequency bins.
  - **Odd-length `irfft` pitfall**: When `n` is omitted, `irfft` infers even output length $2 \cdot (K - 1)$. To reconstruct an odd-length signal (e.g. $N = 513$ from $K = 257$ bins), pass `{ n: 513 }` explicitly.
- **2D Complex FFT (`fft2` / `ifft2`)**:
  - Transform 2 distinct spatial axes (`axes = [-2, -1]` default). Accept either `{ s: [h, w] }` (NumPy convention) or `{ n: [h, w] }` for zero-padded/cropped 2D sizes, and accept real `MLXArray`, `(real, imag)`, or `{ real, imag }` inputs.

### `hannWindow(length, options?)` & `stftMagnitude(pcm, options?)`

```ts
function hannWindow(length: number, options?: { periodic?: boolean; dtype?: DTypeName }): MLXArray
function stftMagnitude(pcm: MLXArray | Float32Array, options?: StftMagnitudeOptions): MLXArray
```

- `hannWindow(length, { periodic = true, dtype = 'float32' })`: Periodic (`denom = length`, standard for STFT analysis) or symmetric (`denom = length - 1`).
- `stftMagnitude(pcm, { nFft = 400, hopLength = 160, winLength = nFft, window, center = false, padMode = 'reflect', norm = 'backward', power = false })`:
  - Accepts 1D `[numSamples]` (`Float32Array` or `MLXArray`) -> `[numFrames, Math.floor(nFft / 2) + 1]` or batched 2D `[batch, numSamples]` -> `[batch, numFrames, Math.floor(nFft / 2) + 1]`.
  - Uses zero-copy `asStrided` framing on Metal GPU—processing 30 seconds of 16 kHz audio (`480,000` samples, Whisper front-end) in **`2.51 ms` (~`11,900×` real-time)**.
  - `center` accepts `boolean` or a padding mode string (`'reflect' | 'constant' | 'symmetric' | 'edge'`).

---

## Linear Algebra Decompositions (`linalg*`)

Matrix factorizations in MLX execute on Apple's Accelerate `LAPACK` engine directly over shared Unified Memory (`g_cpu_stream`, zero host-device copy), while `linalgCross` runs directly on `g_gpu_stream`. Half-precision (`'float16'` / `'bfloat16'`) inputs are upcast to `'float32'` automatically with temporary cast handles freed in `finally`.

```ts
function linalgQr(a: MLXArray): { q: MLXArray; r: MLXArray }
function linalgSvd(a: MLXArray, options?: { computeUv?: boolean }): { u: MLXArray; s: MLXArray; vt: MLXArray } | MLXArray
function linalgInv(a: MLXArray): MLXArray
function linalgCholesky(a: MLXArray, options?: { upper?: boolean }): MLXArray
function linalgSolve(a: MLXArray, b: MLXArray): MLXArray
function linalgCross(a: MLXArray, b: MLXArray, options?: { axis?: number | null } | number): MLXArray
```

- **`linalgQr(a)`**: Full/reduced QR factorization $A = Q R$ on 2D+ `[..., M, N]` tensors, returning `{ q, r }`.
- **`linalgSvd(a, { computeUv = true })`**: Singular Value Decomposition $A = U \operatorname{diag}(S) V^\top$ returning `{ u, s, vt }` (with singular values `s` sorted descending), or returning the `MLXArray` `s` alone when `{ computeUv: false }`.
- **`linalgInv(a)`**: Square matrix inverse $A^{-1}$ on `[..., N, N]`. Prefer `linalgSolve(a, b)` over `matmul(linalgInv(a), b)` for numerical stability and speed.
- **`linalgCholesky(a, { upper = false })`**: Cholesky factor $L$ ($L L^\top = A$) or $U$ ($U^\top U = A$, `upper: true`) of symmetric positive-definite `[..., N, N]` matrices.
- **`linalgSolve(a, b)`**: Solves $A X = B$ for square `[..., N, N]` matrix `a` and 1D `[N]` or batched `[..., N, K]` right-hand side `b`.
- **`linalgCross(a, b, { axis = -1 })`**: 3D vector cross product $a \times b$; target `axis` must have dimension size `3`.
