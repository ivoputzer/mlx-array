import assert from 'node:assert/strict'
import crypto from 'node:crypto'
import { MLXError } from '../../index.js'

function parseMasterSeed () {
  const raw = process.env.FUZZ_SEED
  if (raw !== undefined && raw.trim().length > 0) {
    const trimmed = raw.trim()
    const parsed = trimmed.startsWith('0x') || trimmed.startsWith('0X')
      ? Number.parseInt(trimmed.slice(2), 16)
      : Number.parseInt(trimmed, 10)
    if (Number.isFinite(parsed)) {
      return parsed >>> 0
    }
  }
  const buf = new Uint32Array(1)
  crypto.getRandomValues(buf)
  return buf[0] >>> 0
}

function parseTotalIterations () {
  const raw = process.env.FUZZ_ITERATIONS
  if (raw !== undefined && raw.trim().length > 0) {
    const parsed = Number.parseInt(raw.trim(), 10)
    if (Number.isInteger(parsed) && parsed >= 3) {
      return parsed
    }
  }
  return 2000
}

export const MASTER_FUZZ_SEED = parseMasterSeed()
export const TOTAL_FUZZ_ITERATIONS = parseTotalIterations()

const SUITE_1_BUDGET = Math.max(1, Math.round(TOTAL_FUZZ_ITERATIONS * 0.4))
const SUITE_2_BUDGET = Math.max(1, Math.round(TOTAL_FUZZ_ITERATIONS * 0.4))
const SUITE_3_BUDGET = Math.max(1, TOTAL_FUZZ_ITERATIONS - SUITE_1_BUDGET - SUITE_2_BUDGET)

export const FUZZ_BUDGETS = Object.freeze({
  shapes: SUITE_1_BUDGET,
  dtypes: SUITE_2_BUDGET,
  ioAutograd: SUITE_3_BUDGET
})

let bannerPrinted = false
export function printFuzzBannerOnce () {
  if (bannerPrinted) return
  bannerPrinted = true
  const seedHex = `0x${MASTER_FUZZ_SEED.toString(16).padStart(8, '0')}`
  process.stdout.write(
    `[fuzz] FUZZ_SEED=${seedHex} (${MASTER_FUZZ_SEED}) FUZZ_ITERATIONS=${TOTAL_FUZZ_ITERATIONS} ` +
    `(reproduce: FUZZ_SEED=${seedHex} FUZZ_ITERATIONS=${TOTAL_FUZZ_ITERATIONS} npm run fuzz)\n`
  )
}

/**
 * Deterministic 32-bit Mulberry32 PRNG with zero heap allocations per draw.
 */
export function createPrng (seed) {
  let state = (seed >>> 0) || 0x9e3779b9

  const nextU32 = () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return (t ^ (t >>> 14)) >>> 0
  }

  const nextFloat = () => nextU32() / 4294967296

  const int = (min, maxInclusive) => {
    const span = maxInclusive - min + 1
    return min + (nextU32() % span)
  }

  const bool = (p = 0.5) => nextFloat() < p

  const pick = list => list[nextU32() % list.length]

  const shuffle = list => {
    const copy = [...list]
    for (let i = copy.length - 1; i > 0; i--) {
      const j = nextU32() % (i + 1)
      const tmp = copy[i]
      copy[i] = copy[j]
      copy[j] = tmp
    }
    return copy
  }

  return {
    nextU32,
    nextFloat,
    int,
    bool,
    pick,
    shuffle
  }
}

export function deriveSuitePrng (salt) {
  return createPrng((MASTER_FUZZ_SEED ^ (salt >>> 0)) >>> 0)
}

export function shapeProduct (shape) {
  let prod = 1
  for (let i = 0; i < shape.length; i++) {
    prod *= shape[i]
  }
  return prod
}

export function randomShape (rng, { minRank = 0, maxRank = 5, maxDim = 5, allowZero = true } = {}) {
  const rank = rng.int(minRank, maxRank)
  const shape = new Array(rank)
  for (let i = 0; i < rank; i++) {
    if (allowZero && rng.bool(0.12)) {
      shape[i] = 0
    } else if (rng.bool(0.28)) {
      shape[i] = 1
    } else {
      shape[i] = rng.int(2, maxDim)
    }
  }
  return shape
}

export function assertMLXError (fn, expectedCodes = null) {
  assert.throws(fn, err => {
    assert.ok(
      err instanceof MLXError,
      `Expected MLXError instance, got ${err?.constructor?.name}: ${err?.message}`
    )
    if (expectedCodes !== null) {
      assert.ok(
        expectedCodes.includes(err.code),
        `Expected MLXError code in [${expectedCodes.join(', ')}], got ${err.code} (${err.message})`
      )
    }
    return true
  })
}
