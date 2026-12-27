import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import path from 'node:path'
import { performance } from 'node:perf_hooks'
import {
  isMetalAvailable, memorySnapshot, clearCache, formatBytes, tidy, evalSync, disposeAll,
  array, ones, add, mul, take, slice, reshape, transpose, concat, matmul, silu,
  fastRmsNorm, fastRope, fastScaledDotProductAttention, quantize, dequantize, quantizedMatmul,
  randomKey, randomSplit, randomNormal, sampleLogits, loadSafetensors
} from '../index.js'

function parseArgs (argv) {
  const o = { modelDir: null, synthetic: false, prompt: 'The meaning of Apple Silicon is', maxTokens: 32, temp: 0 }
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a === '--synthetic') o.synthetic = true
    else if (a === '--prompt' && i + 1 < argv.length) o.prompt = argv[++i]
    else if (a === '--max-tokens' && i + 1 < argv.length) o.maxTokens = Number(argv[++i])
    else if (a === '--temp' && i + 1 < argv.length) o.temp = Number(argv[++i])
    else if (!a.startsWith('-')) o.modelDir = a
  }
  if (!o.modelDir) o.synthetic = true
  if (!Number.isInteger(o.maxTokens) || o.maxTokens < 1) o.maxTokens = 32
  if (!Number.isFinite(o.temp) || o.temp < 0) o.temp = 0
  return o
}

function byteMaps () {
  const bs = []
  for (let b = 0; b < 256; b++) if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174) bs.push(b)
  const cs = [...bs]
  let n = 0
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n++) }
  const enc = new Map(bs.map((b, i) => [b, String.fromCharCode(cs[i])]))
  const dec = new Map(bs.map((b, i) => [String.fromCharCode(cs[i]), b]))
  return { enc, dec }
}

async function loadTokenizer (modelDir) {
  const raw = JSON.parse(await readFile(path.join(modelDir, 'tokenizer.json'), 'utf8'))
  const { enc: bEnc, dec: bDec } = byteMaps()
  const vocab = new Map(Object.entries(raw.model?.vocab ?? {}))
  const idToTok = new Map([...vocab].map(([t, id]) => [id, t]))
  const special = new Set()
  for (const at of raw.added_tokens ?? []) { vocab.set(at.content, at.id); idToTok.set(at.id, at.content); special.add(at.id) }
  const ranks = new Map((raw.model?.merges ?? []).map((m, i) => [Array.isArray(m) ? `${m[0]} ${m[1]}` : m, i]))
  const [uEnc, uDec] = [new TextEncoder(), new TextDecoder('utf-8', { fatal: false })]
  return {
    encode (text) {
      let syms = Array.from(uEnc.encode(text), b => bEnc.get(b))
      while (syms.length > 1) {
        let best = -1
        let bestR = Infinity
        for (let i = 0; i < syms.length - 1; i++) {
          const r = ranks.get(`${syms[i]} ${syms[i + 1]}`)
          if (r !== undefined && r < bestR) { bestR = r; best = i }
        }
        if (best === -1) break
        syms = [...syms.slice(0, best), syms[best] + syms[best + 1], ...syms.slice(best + 2)]
      }
      return syms.map(s => vocab.get(s) ?? 0)
    },
    decode (ids) {
      const out = []
      for (const id of ids) {
        const tok = idToTok.get(id) ?? ''
        if (special.has(id)) out.push(...uEnc.encode(tok))
        else for (const ch of tok) out.push(bDec.get(ch) ?? ch.charCodeAt(0))
      }
      return uDec.decode(Uint8Array.from(out))
    }
  }
}

const getProj = (t, p, q) => t[`${p}.weight`]
  ? { w: t[`${p}.weight`], s: t[`${p}.scales`] ?? null, b: t[`${p}.biases`] ?? null, bias: t[`${p}.bias`] ?? null, ...q }
  : null

async function loadModel (modelDir) {
  const c = JSON.parse(await readFile(path.join(modelDir, 'config.json'), 'utf8'))
  const qr = c.quantization ?? {}
  const qCfg = { bits: qr.bits ?? 4, groupSize: qr.group_size ?? 64, mode: qr.mode ?? 'affine' }
  let files = ['model.safetensors']
  try {
    const idx = JSON.parse(await readFile(path.join(modelDir, 'model.safetensors.index.json'), 'utf8'))
    files = [...new Set(Object.values(idx.weight_map))]
  } catch { /* single-shard model.safetensors */ }
  const bundles = []
  const t = Object.create(null)
  for (const f of files) { const b = await loadSafetensors(path.join(modelDir, f)); bundles.push(b); Object.assign(t, b.tensors) }
  const layers = Array.from({ length: c.num_hidden_layers }, (_, i) => {
    const p = `model.layers.${i}`
    const P = n => getProj(t, `${p}.${n}`, qCfg)
    return {
      attnNorm: t[`${p}.input_layernorm.weight`],
      ffnNorm: t[`${p}.post_attention_layernorm.weight`],
      qNorm: t[`${p}.self_attn.q_norm.weight`] ?? null,
      kNorm: t[`${p}.self_attn.k_norm.weight`] ?? null,
      q: P('self_attn.q_proj'),
      k: P('self_attn.k_proj'),
      v: P('self_attn.v_proj'),
      o: P('self_attn.o_proj'),
      gate: P('mlp.gate_proj'),
      up: P('mlp.up_proj'),
      down: P('mlp.down_proj')
    }
  })
  const embed = getProj(t, 'model.embed_tokens', qCfg)
  const eos = c.eos_token_id
  const cfg = { hidden: c.hidden_size, nHeads: c.num_attention_heads, nKvHeads: c.num_key_value_heads ?? c.num_attention_heads, headDim: c.head_dim ?? (c.hidden_size / c.num_attention_heads), eps: c.rms_norm_eps ?? 1e-6, ropeTheta: c.rope_theta ?? 10000, eosIds: new Set(Array.isArray(eos) ? eos : (eos === undefined ? [] : [eos])) }
  return { cfg, embed, lmHead: getProj(t, 'lm_head', qCfg) ?? embed, norm: t['model.norm.weight'], layers, bundles }
}

function buildSyntheticModel () {
  const cfg = { hidden: 256, nLayers: 4, nHeads: 4, nKvHeads: 2, headDim: 64, eps: 1e-6, ropeTheta: 10000, eosIds: new Set() }
  const qCfg = { bits: 4, groupSize: 64, mode: 'affine' }
  const [nLayers, ffn, vocab, kvDim] = [4, 512, 256, cfg.nKvHeads * cfg.headDim]
  const mkQ = (outF, inF, key) => tidy(() => {
    const q = quantize(randomNormal([outF, inF], { scale: 0.04, dtype: 'float16', key }), qCfg)
    evalSync(q.weights, q.scales, q.biases)
    return { w: q.weights, s: q.scales, b: q.biases, bias: null, ...qCfg }
  })
  const mkOnes = n => { const t = ones([n], { dtype: 'float16' }); evalSync(t); return t }
  const keys = tidy(() => randomSplit(randomKey(202604), nLayers * 7 + 1))
  let ki = 0
  const layers = Array.from({ length: nLayers }, () => ({
    attnNorm: mkOnes(cfg.hidden),
    ffnNorm: mkOnes(cfg.hidden),
    qNorm: mkOnes(cfg.headDim),
    kNorm: mkOnes(cfg.headDim),
    q: mkQ(cfg.hidden, cfg.hidden, keys[ki++]),
    k: mkQ(kvDim, cfg.hidden, keys[ki++]),
    v: mkQ(kvDim, cfg.hidden, keys[ki++]),
    o: mkQ(cfg.hidden, cfg.hidden, keys[ki++]),
    gate: mkQ(ffn, cfg.hidden, keys[ki++]),
    up: mkQ(ffn, cfg.hidden, keys[ki++]),
    down: mkQ(cfg.hidden, ffn, keys[ki++])
  }))
  const embed = mkQ(vocab, cfg.hidden, keys[ki++])
  disposeAll(keys)
  return { cfg, embed, lmHead: embed, norm: mkOnes(cfg.hidden), layers, bundles: null }
}

function linear (x, p) {
  const y = p.s
    ? quantizedMatmul(x, p.w, p.s, p.b, { transpose: true, groupSize: p.groupSize, bits: p.bits, mode: p.mode })
    : matmul(x, transpose(p.w))
  return p.bias ? add(y, p.bias) : y
}

function embedTokens (embed, idsArr) {
  const ids = array(Int32Array.from(idsArr), [idsArr.length])
  const w = take(embed.w, ids, 0)
  const flat = embed.s
    ? dequantize(w, take(embed.s, ids, 0), embed.b ? take(embed.b, ids, 0) : null, { groupSize: embed.groupSize, bits: embed.bits, mode: embed.mode, dtype: embed.s.dtype })
    : w
  return reshape(flat, [1, idsArr.length, flat.shape[flat.shape.length - 1]])
}

function forwardStep (model, tokenIds, cache, offset) {
  const { hidden, nHeads, nKvHeads, headDim, eps, ropeTheta } = model.cfg
  const L = tokenIds.length
  const nextCache = []
  const res = tidy(() => {
    let h = embedTokens(model.embed, tokenIds)
    for (let i = 0; i < model.layers.length; i++) {
      const l = model.layers[i]
      const h1 = fastRmsNorm(h, l.attnNorm, eps)
      let q = transpose(reshape(linear(h1, l.q), [1, L, nHeads, headDim]), [0, 2, 1, 3])
      let k = transpose(reshape(linear(h1, l.k), [1, L, nKvHeads, headDim]), [0, 2, 1, 3])
      const v = transpose(reshape(linear(h1, l.v), [1, L, nKvHeads, headDim]), [0, 2, 1, 3])
      if (l.qNorm) q = fastRmsNorm(q, l.qNorm, eps)
      if (l.kNorm) k = fastRmsNorm(k, l.kNorm, eps)
      q = fastRope(q, headDim, { base: ropeTheta, offset })
      k = fastRope(k, headDim, { base: ropeTheta, offset })
      const kAll = cache ? concat([cache[i].k, k], { axis: 2 }) : k
      const vAll = cache ? concat([cache[i].v, v], { axis: 2 }) : v
      const attn = fastScaledDotProductAttention(q, kAll, vAll, { maskMode: L > 1 ? 'causal' : '' })
      h = add(h, linear(reshape(transpose(attn, [0, 2, 1, 3]), [1, L, nHeads * headDim]), l.o))
      const h2 = fastRmsNorm(h, l.ffnNorm, eps)
      h = add(h, linear(mul(silu(linear(h2, l.gate)), linear(h2, l.up)), l.down))
      nextCache.push({ k: kAll, v: vAll })
    }
    const last = slice(h, [0, L - 1, 0], [1, L, hidden])
    const out = linear(fastRmsNorm(last, model.norm, eps), model.lmHead)
    evalSync(out, ...nextCache.flatMap(c => [c.k, c.v]))
    return { out, nextCache }
  })
  if (cache) disposeAll(cache)
  return res
}

async function main () {
  const opts = parseArgs(process.argv.slice(2))
  if (!isMetalAvailable()) {
    console.log('Skipping 04-qwen3-minimal: no Apple Silicon Metal GPU device accessible.')
    return
  }
  if (opts.temp > 0) for (let i = 0; i < 2; i++) tidy(() => sampleLogits(ones([2], { dtype: 'float16' }), { temperature: opts.temp }).item())
  clearCache()
  const baseActive = memorySnapshot().active
  const model = opts.synthetic ? buildSyntheticModel() : await loadModel(opts.modelDir)
  const tok = opts.synthetic ? null : await loadTokenizer(opts.modelDir)
  const promptIds = opts.synthetic ? [1, 42, 7, 13, 99, 12, 5, 200] : tok.encode(opts.prompt)
  const label = opts.synthetic ? 'synthetic 4L Q4_64 (GQA+QK-norm+RoPE+SwiGLU)' : path.basename(path.resolve(opts.modelDir))
  console.log(`Mode: ${label} | prompt tokens: ${promptIds.length} | max new tokens: ${opts.maxTokens}`)
  const t0 = performance.now()
  let state = forwardStep(model, promptIds, null, 0)
  const prefillMs = performance.now() - t0
  let nextId = tidy(() => sampleLogits(reshape(state.out, [-1]), { temperature: opts.temp }).item())
  state.out.dispose()
  let offset = promptIds.length
  const generated = []
  const t1 = performance.now()
  for (let step = 0; step < opts.maxTokens; step++) {
    generated.push(nextId)
    process.stdout.write(tok ? tok.decode([nextId]) : `${step === 0 ? 'Tokens: ' : ' '}${nextId}`)
    if (model.cfg.eosIds.has(nextId) || step === opts.maxTokens - 1) break
    state = forwardStep(model, [nextId], state.nextCache, offset++)
    nextId = tidy(() => sampleLogits(reshape(state.out, [-1]), { temperature: opts.temp }).item())
    state.out.dispose()
  }
  const decodeMs = performance.now() - t1
  process.stdout.write('\n')
  disposeAll(state.nextCache)
  disposeAll(model.bundles ?? model)
  clearCache()
  const leaked = memorySnapshot().active - baseActive
  const prefillTps = (promptIds.length * 1000) / Math.max(prefillMs, 1e-3)
  const decodeTps = (generated.length * 1000) / Math.max(decodeMs, 1e-3)
  console.log(`Prefill: ${prefillMs.toFixed(1)} ms (${prefillTps.toFixed(0)} tok/s) | Decode: ${generated.length} tok in ${decodeMs.toFixed(1)} ms (${decodeTps.toFixed(1)} tok/s)`)
  console.log(`Active Unified Memory leak after clearCache(): ${formatBytes(leaked)} (${leaked} B)`)
  assert.equal(leaked, 0, `Expected 0 B active Unified Memory leak, got ${leaked} B`)
}

main().catch(err => {
  console.error(err)
  process.exitCode = 1
})
