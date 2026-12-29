# 03 — Fused Transformer Kernels, Quantization, MoE & GPU Sampling

`mlx-array` binds MLX's hand-tuned Apple Silicon Metal kernels for Transformer inference (`fastRmsNorm`, `fastLayerNorm`, `fastRope`, `fastScaledDotProductAttention`), affine & microscaling quantized matrix multiplication (`quantize`, `dequantize`, `quantizedMatmul`, MoE `gatherQmm`), deterministic Threefry GPU PRNG, and zero-readback `sampleLogits`.

---

## Activations & Probability Normalization

```ts
function sigmoid(x: TensorOrScalar): MLXArray
function tanh(x: TensorOrScalar): MLXArray
function erf(x: TensorOrScalar): MLXArray
function relu(x: TensorOrScalar): MLXArray
function silu(x: TensorOrScalar): MLXArray
function gelu(x: TensorOrScalar, options?: { approximate?: 'none' | 'tanh' | boolean } | 'none' | 'tanh' | boolean | null): MLXArray
function softmax(a: MLXArray, options?: { axis?: number | readonly number[] | Int32Array | null; precise?: boolean } | number): MLXArray
function logSoftmax(a: MLXArray, options?: { axis?: number | readonly number[] | Int32Array | null; precise?: boolean } | number): MLXArray
```

- `silu(x)` computes $x \cdot \sigma(x)$ (used in Llama, Qwen, Mistral, DeepSeek SwiGLU MLPs).
- `gelu(x)` defaults to exact Gauss-error-function GELU (`'none'`); pass `'tanh'`, `true`, or `{ approximate: 'tanh' }` for the fast $\tanh$ approximation.
- `softmax` and `logSoftmax` default to `axis: -1` and `precise: true` (accumulating exponentials in `float32` when inputs are `float16` / `bfloat16` to prevent overflow/underflow).

---

## Fused Transformer Kernels

All fused kernels require floating-point inputs (`'float16'`, `'bfloat16'`, or `'float32'`).

### `fastRmsNorm(x, weight?, eps?)` & `fastLayerNorm(x, weight?, bias?, eps?)`

```ts
function fastRmsNorm(
  x: MLXArray,
  weight?: MLXArray | { eps?: number } | null,
  eps?: number | { eps?: number }
): MLXArray

function fastLayerNorm(
  x: MLXArray,
  weight?: MLXArray | null,
  bias?: MLXArray | null,
  eps?: number | { eps?: number }
): MLXArray
```

- Normalize across the **last dimension** `D = x.shape[x.ndim - 1]` (`x.ndim >= 1` required) in a single fused Metal pass with internal `float32` variance accumulation.
- `weight` (and `bias` in `fastLayerNorm`) may be `null`/`undefined` (unit scale / zero shift) or a 1D floating-point tensor of shape `[D]`. Default `eps = 1e-5`.

### Group Normalization: `groupNorm(x, weight?, bias?, options?)`

```ts
interface GroupNormOptions {
  numGroups?: number // default 32; must evenly divide channel count C
  eps?: number       // default 1e-5
  layout?: 'NHWC' | 'NCHW' | 'NLC' | 'NCL' | 'NC'
}

function groupNorm(
  x: MLXArray,
  weight?: MLXArray | GroupNormOptions | null,
  bias?: MLXArray | null,
  options?: GroupNormOptions
): MLXArray
```

- Pure-GPU Group Normalization backed by fused `fastLayerNorm` inside `tidy()`, supporting 4D vision/diffusion tensors (`'NHWC'` default or `'NCHW'`), 3D audio/sequence tensors (`'NLC'` default or `'NCL'`), and 2D `[N, C]` (`'NC'`).
- **Channel-last layout accuracy**: On `'NHWC'` (`[N, H, W, C]`) and `'NLC'` (`[N, L, C]`), `groupNorm` permutes channel groups `[numGroups, C / numGroups]` ahead of spatial axes before normalizing so groups never slice across spatial rows, matching `'NCHW'`/`'NCL'` within `1e-5`.

### Rotary Position Embeddings: `fastRope(x, dims, options?)`

```ts
interface FastRopeOptions {
  traditional?: boolean     // true = adjacent pairs (Llama/GPT-J), false = split-half (Qwen/GPT-NeoX, default)
  base?: number | null      // default 10000 (omit when supplying custom `freqs`)
  scale?: number            // position scaling factor (default 1.0)
  offset?: number | MLXArray // int token offset or dynamic int MLXArray (scalar [] or [Batch]), default 0
  freqs?: MLXArray | null   // custom 1D inverse-frequency tensor of shape [dims / 2]
}

function fastRope(x: MLXArray, dims: number, options?: FastRopeOptions): MLXArray
```

- `x` must be at least 3D (typically `[Batch, Heads, SeqLen, HeadDim]`), and `dims` must be a positive **even** integer `<= HeadDim`.
- **Dynamic batched KV-cache offsets**: Passing an integer `MLXArray` for `offset` (scalar `[]` or per-batch 1D `[Batch]`) keeps decode steps inside `compile()` graphs without re-tracing per token position.
- **Pitfall**: Pass *either* `base` or `freqs`, never both (`MLX_ERR_INVALID_ARG`).

### Scaled Dot-Product Attention: `fastScaledDotProductAttention(q, k, v, options?)`

```ts
interface FastSdpaOptions {
  scale?: number                       // default 1 / Math.sqrt(q.shape[3])
  maskMode?: '' | 'causal' | 'array'
  mask?: MLXArray | 'causal' | null
}

function fastScaledDotProductAttention(
  q: MLXArray,
  k: MLXArray,
  v: MLXArray,
  options?: FastSdpaOptions
): MLXArray
```

- **Expected 4D shapes**:
  - `q`: `[Batch, N_heads_q, L_q, D]`
  - `k`: `[Batch, N_heads_kv, L_k, D]`
  - `v`: `[Batch, N_heads_kv, L_k, D]`
  - Output: `[Batch, N_heads_q, L_q, D]`
- **Native Grouped-Query Attention (GQA)**: `N_heads_q` must be a multiple of `N_heads_kv` (e.g. `32` query heads sharing `8` KV heads)—do **not** manually `repeat` `k`/`v` heads in memory; the fused Metal kernel broadcasts KV heads directly in registers.
- **Causal & custom masking**:
  - Autoregressive prefill: `{ maskMode: 'causal' }` (or `{ mask: 'causal' }`) applies hardware causal masking without allocating an $O(L^2)$ mask buffer.
  - Explicit mask: pass a `'bool'` mask (`true` = keep, `false` = mask out) or floating-point additive bias mask (`0.0` = keep, `-Infinity` = mask out) broadcastable to `[Batch, N_heads_q, L_q, L_k]`.

---

## Affine & Microscaling Quantization

### `quantize`, `dequantize`, and `quantizedMatmul`

```ts
type QuantizationMode = 'affine' | 'mxfp4' | 'mxfp8' | 'nvfp4'

interface QuantizeOptions {
  groupSize?: number        // default 64 for 'affine' (32, 64, 128); 32 for mxfp4/mxfp8; 16 for nvfp4
  bits?: number             // default 4 for 'affine' (1, 2, 3, 4, 5, 6, 8); 4 for mxfp4/nvfp4; 8 for mxfp8
  mode?: QuantizationMode   // default 'affine'
}

interface QuantizedResult {
  weights: MLXArray         // bit-packed uint32 [..., Out, In * bits / 32]
  scales: MLXArray          // float scales ('affine') or uint8 block exponents (mxfp4/mxfp8/nvfp4)
  biases: MLXArray | null   // float zero-points ('affine') or null (non-affine modes)
}

function quantize(w: MLXArray, options?: QuantizeOptions): QuantizedResult
function dequantize(weights: MLXArray, scales: MLXArray, biasesOrOptions?: MLXArray | DequantizeOptions | null, options?: DequantizeOptions): MLXArray
function quantizedMatmul(x: MLXArray, weights: MLXArray, scales: MLXArray, biasesOrOptions?: MLXArray | QuantizedMatmulOptions | null, options?: QuantizedMatmulOptions): MLXArray
```

- `w` must be 2D+ floating-point whose last dimension (`In`) is divisible by `groupSize` and packs evenly into 32-bit `uint32` words.
- `quantizedMatmul(x, weights, scales, biases, { transpose = true, groupSize, bits, mode })` computes $x W^\top$ on the fly in Metal registers without ever materializing dequantized FP16 weights in Unified Memory.
- Both 4-arg (`quantizedMatmul(x, w, s, { mode: 'mxfp4' })`) and 5-arg (`quantizedMatmul(x, w, s, b, opts)`) signatures are supported.

### Mixture-of-Experts Routed QMM: `gatherQmm`

```ts
interface GatherQmmOptions extends QuantizedMatmulOptions {
  lhsIndices?: MLXArray | ArrayBufferView | readonly unknown[] | null
  rhsIndices?: MLXArray | ArrayBufferView | readonly unknown[] | null
  globalScale?: MLXArray | null // float32 per-expert scale ('nvfp4' mode only)
  sortedIndices?: boolean       // default false; set true when expert IDs are sorted ascending
}

function gatherQmm(
  x: MLXArray,
  weights: MLXArray,
  scales: MLXArray,
  biasesOrOptions?: MLXArray | GatherQmmOptions | null,
  options?: GatherQmmOptions
): MLXArray
```

- Executes sparse MoE expert projections directly against stacked 3D quantized expert banks `weights: [NumExperts, Out, In_packed]`, `scales: [NumExperts, Out, In / groupSize]`, `biases: [NumExperts, Out, In / groupSize]`.
- **Coalesced `sortedIndices: true` pattern**: For larger batches, flatten `(token, topKSlot)` pairs, sort by expert ID on GPU with `order = argsort(flatExperts)`, gather `xSorted = reshape(take(x, sortedTokenIds, { axis: 0 }), [numSlots, 1, hiddenDim])`, call `gatherQmm(..., { rhsIndices: sortedExperts, sortedIndices: true })`, and unsort with `invOrder = argsort(order)`. See [`examples/08-moe-expert-router.js`](../examples/08-moe-expert-router.js).

---

## Deterministic GPU PRNG & Token Sampling

### Threefry PRNG Keys & Distributions

```ts
function randomSeed(seed: number | bigint): void
function randomKey(seed: number | bigint): MLXArray
function randomSplit(key: MLXArray, num?: number): MLXArray[]

function randomUniform(shape?: readonly number[] | Int32Array, options?: RandomUniformOptions): MLXArray
function randomNormal(shape?: readonly number[] | Int32Array, options?: RandomNormalOptions): MLXArray
function randomBernoulli(p?: number | MLXArray, options?: RandomBernoulliOptions): MLXArray
function randomRandint(low: number | bigint | MLXArray, high: number | bigint | MLXArray, shape?: readonly number[] | Int32Array, options?: RandomRandintOptions): MLXArray
function randomCategorical(logits: MLXArray, options?: RandomCategoricalOptions): MLXArray
```

- **Stateless functional keys (recommended)**: `using key = randomKey(42)` creates a `[2]` `'uint32'` Threefry key (`0 <= seed <= 2^64 - 1`). Split independent subkeys via `const [k1, k2] = randomSplit(key, 2)` (`1 <= num <= 65536`) and pass `{ key: k1 }` to any distribution for 100% reproducible GPU streams unaffected by global call order.
- **Global seed**: Omitting `{ key }` draws from MLX's default stateful generator seeded by `randomSeed(seed)`.
- Distribution options:
  - `randomUniform(shape = [], { low = 0, high = 1, dtype = 'float32', key })`
  - `randomNormal(shape = [], { loc = 0, scale = 1, dtype = 'float32', key })` (`loc` and `scale` accept scalars or broadcastable `MLXArray`s; `scale > 0` required for numeric scalars)
  - `randomBernoulli(p = 0.5, { shape, key })` -> `'bool'` `MLXArray`
  - `randomRandint(low, high, shape = [], { dtype = 'int32', key })` -> integer `MLXArray` in `[low, high)`
  - `randomCategorical(logits, { axis = -1, numSamples, shape, key })` -> `'uint32'` sampled indices from unnormalized `logits` (`numSamples` and `shape` are mutually exclusive)

### On-GPU LLM Token Sampling: `sampleLogits`

```ts
interface SampleLogitsOptions {
  temperature?: number // >= 0 (0 = deterministic greedy argmax fast-path), default 1.0
  topK?: number        // >= 0 (0 = disabled), default 0
  topP?: number        // in (0, 1] (1.0 = disabled), default 1.0
  minP?: number        // in [0, 1] (0.0 = disabled), default 0.0
  key?: MLXArray | null
}

function sampleLogits(logits: MLXArray, options?: SampleLogitsOptions): MLXArray
```

- Accepts 1D `[Vocab]` (returns `0D` `'uint32'` token ID) or 2D+ `[..., Vocab]` unnormalized floating-point `logits` (returns `[...]` `'uint32'` token IDs).
- Executes the entire filter chain (`temperature === 0` greedy `argmax` shortcut, or `1/temperature` scaling -> `topK` masking -> `minP * maxProb` floor -> `topP` nucleus cumulative-probability sort/cutoff -> `randomCategorical`) **100% on the Metal GPU** inside `tidy()`, avoiding copying 150,000-float vocabulary logits to CPU on every token step.
