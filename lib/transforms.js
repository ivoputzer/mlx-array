import driver from '../driver.js'
import { MLXArray } from './array.js'
import { ERR_CODES, MLXError, wrapNativeError } from './errors.js'
import { assertLiveArray, liveRef } from './ops.js'
import { isMLXArray, tidy } from './tidy.js'

const FLOAT_DTYPES = new Set(['float16', 'bfloat16', 'float32'])
const TREEDEF_BRAND = Symbol.for('mlx-array.treedef')

function isPlainObject (value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value) || isMLXArray(value) || ArrayBuffer.isView(value)) {
    return false
  }
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

// ============================================================================
// 1. PARAMETER TREE UTILITIES (treeFlatten, treeUnflatten, treeMap)
// ============================================================================

function flattenNode (node, leaves, activeAncestors, staticPool) {
  if (isMLXArray(node)) {
    leaves.push(node)
    return { kind: 'leaf', key: '$' }
  }

  if (Array.isArray(node)) {
    if (activeAncestors.has(node)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'Circular reference detected in parameter tree')
    }
    activeAncestors.add(node)
    const children = new Array(node.length)
    const keyParts = new Array(node.length)
    for (let i = 0; i < node.length; i++) {
      const child = flattenNode(node[i], leaves, activeAncestors, staticPool)
      children[i] = child
      keyParts[i] = child.key
    }
    activeAncestors.delete(node)
    return {
      kind: 'array',
      children,
      key: `[${keyParts.join(',')}]`
    }
  }

  if (isPlainObject(node)) {
    if (activeAncestors.has(node)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'Circular reference detected in parameter tree')
    }
    activeAncestors.add(node)
    const keys = Object.keys(node)
    const children = new Array(keys.length)
    const keyParts = new Array(keys.length)
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i]
      const child = flattenNode(node[k], leaves, activeAncestors, staticPool)
      children[i] = child
      keyParts[i] = `${JSON.stringify(k)}:${child.key}`
    }
    activeAncestors.delete(node)
    return {
      kind: 'object',
      keys,
      children,
      key: `{${keyParts.join(',')}}`
    }
  }

  staticPool.push(node)
  return {
    kind: 'static',
    value: node,
    key: 'S'
  }
}

function unflattenNode (spec, leaves, cursor) {
  if (spec.kind === 'leaf') {
    return leaves[cursor.index++]
  }
  if (spec.kind === 'static') {
    return spec.value
  }
  if (spec.kind === 'array') {
    const out = new Array(spec.children.length)
    for (let i = 0; i < spec.children.length; i++) {
      out[i] = unflattenNode(spec.children[i], leaves, cursor)
    }
    return out
  }
  const out = {}
  for (let i = 0; i < spec.keys.length; i++) {
    // Use Object.defineProperty ([[DefineOwnProperty]]) so keys like "__proto__"
    // never invoke Object.prototype.__proto__ setter or pollute prototypes!
    Object.defineProperty(out, spec.keys[i], {
      value: unflattenNode(spec.children[i], leaves, cursor),
      writable: true,
      enumerable: true,
      configurable: true
    })
  }
  return out
}

export function treeFlatten (tree) {
  const leaves = []
  const staticPool = []
  const root = flattenNode(tree, leaves, new Set(), staticPool)
  const treedef = Object.freeze({
    [TREEDEF_BRAND]: true,
    numLeaves: leaves.length,
    hasStatics: staticPool.length > 0,
    statics: Object.freeze(staticPool),
    key: root.key,
    root
  })
  return { leaves, treedef }
}

export function treeUnflatten (treedef, leaves) {
  if (!treedef || typeof treedef !== 'object' || treedef[TREEDEF_BRAND] !== true) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'treeUnflatten() expects a valid treedef returned by treeFlatten()')
  }
  if (!Array.isArray(leaves) || leaves.length !== treedef.numLeaves) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `treeUnflatten() expected ${treedef.numLeaves} tensor leaves, received ${Array.isArray(leaves) ? leaves.length : typeof leaves}`
    )
  }
  const cursor = { index: 0 }
  return unflattenNode(treedef.root, leaves, cursor)
}

export function treeMap (fn, tree, ...restTrees) {
  if (typeof fn !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'treeMap(fn, tree, ...) expects a mapping function as first argument')
  }
  const primary = treeFlatten(tree)
  if (restTrees.length === 0) {
    const mapped = primary.leaves.map(leaf => fn(leaf))
    return treeUnflatten(primary.treedef, mapped)
  }

  const restFlattened = restTrees.map(t => treeFlatten(t))
  for (let r = 0; r < restFlattened.length; r++) {
    if (restFlattened[r].treedef.numLeaves !== primary.treedef.numLeaves ||
        restFlattened[r].treedef.key !== primary.treedef.key) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `treeMap() tree structure mismatch at argument ${r + 2}: expected ${primary.treedef.numLeaves} matching leaves`
      )
    }
  }

  const mapped = new Array(primary.leaves.length)
  for (let i = 0; i < primary.leaves.length; i++) {
    const args = new Array(1 + restFlattened.length)
    args[0] = primary.leaves[i]
    for (let r = 0; r < restFlattened.length; r++) {
      args[r + 1] = restFlattened[r].leaves[i]
    }
    mapped[i] = fn(...args)
  }
  return treeUnflatten(primary.treedef, mapped)
}

// ============================================================================
// 2. STOP GRADIENT & CALLABLE DISPOSABLE RUNNER HELPER
// ============================================================================

export function stopGradient (a) {
  assertLiveArray(a, 'stopGradient')
  try {
    return new MLXArray(driver.stopGradient(a.ref))
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.EVAL_FAILED)
  }
}

MLXArray.prototype.stopGradient = function () {
  return stopGradient(this)
}

function attachDisposableMethods (runner, onDispose) {
  let isDisposed = false
  const dispose = () => {
    if (isDisposed) return false
    isDisposed = true
    onDispose()
    return true
  }

  Object.defineProperties(runner, {
    disposed: {
      get () {
        return isDisposed
      },
      enumerable: false,
      configurable: true
    },
    available: {
      get () {
        return !isDisposed
      },
      enumerable: false,
      configurable: true
    },
    dispose: {
      value: dispose,
      writable: true,
      configurable: true,
      enumerable: false
    },
    [Symbol.dispose]: {
      value () {
        dispose()
      },
      writable: true,
      configurable: true,
      enumerable: false
    }
  })

  return runner
}

function assertFloatingPrimal (tensor, fnName, label = 'primal') {
  assertLiveArray(tensor, fnName)
  if (!FLOAT_DTYPES.has(tensor.dtype)) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `${fnName}() requires floating-point ${label} tensors (float16, bfloat16, or float32), received "${tensor.dtype}"`
    )
  }
}

function wrapRawHandlesOrClean (handles) {
  const out = []
  try {
    for (let i = 0; i < handles.length; i++) {
      out.push(new MLXArray(handles[i]))
    }
    return out
  } catch (err) {
    for (const t of out) t.dispose()
    throw err
  }
}

let activeTraceCallDepth = 0
let activeUserThrown = { has: false, err: null }

function recordUserTraceThrow (err) {
  if (!activeUserThrown.has) {
    activeUserThrown = { has: true, err }
  }
  throw err
}

function invokeNativeTransform (callFn, fallbackCode) {
  activeTraceCallDepth++
  try {
    return callFn()
  } catch (err) {
    if (activeUserThrown.has && err === activeUserThrown.err) {
      throw err
    }
    throw wrapNativeError(err, fallbackCode)
  } finally {
    activeTraceCallDepth--
    if (activeTraceCallDepth === 0) {
      activeUserThrown = { has: false, err: null }
    }
  }
}

// ============================================================================
// 3. REVERSE-MODE (vjp) & FORWARD-MODE (jvp) JACOBIAN PRODUCTS
// ============================================================================

function normalizeJacobianOutputs (rawOut, unaryCall, fnName) {
  if (unaryCall) {
    if (!isMLXArray(rawOut)) {
      throw new MLXError(
        ERR_CODES.INVALID_RESOURCE,
        `${fnName}() unary function must return an MLXArray instance`
      )
    }
    rawOut.assertAvailable()
    return [rawOut]
  }

  if (isMLXArray(rawOut)) {
    rawOut.assertAvailable()
    return [rawOut]
  }
  if (Array.isArray(rawOut) && rawOut.length > 0) {
    for (let i = 0; i < rawOut.length; i++) {
      assertLiveArray(rawOut[i], fnName)
    }
    return rawOut
  }
  throw new MLXError(
    ERR_CODES.INVALID_RESOURCE,
    `${fnName}() function must return an MLXArray or non-empty array of MLXArray instances`
  )
}

export function vjp (fn, primals, cotangents) {
  if (typeof fn !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'vjp(fn, primals, cotangents) expects a function as first argument')
  }

  const unaryCall = isMLXArray(primals)
  let primalList
  let cotanList

  if (unaryCall) {
    if (!isMLXArray(cotangents)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'vjp() unary call requires cotangents to be a single MLXArray matching primals'
      )
    }
    primalList = [primals]
    cotanList = [cotangents]
  } else if (Array.isArray(primals) && Array.isArray(cotangents)) {
    if (primals.length === 0 || cotangents.length === 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'vjp() primals and cotangents arrays must be non-empty'
      )
    }
    primalList = primals
    cotanList = cotangents
  } else {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'vjp() primals and cotangents must both be MLXArray instances or both be non-empty MLXArray[] arrays'
    )
  }

  const primalRefs = new Array(primalList.length)
  for (let i = 0; i < primalList.length; i++) {
    assertFloatingPrimal(primalList[i], 'vjp', 'primal')
  }

  const cotanRefs = new Array(cotanList.length)
  for (let i = 0; i < cotanList.length; i++) {
    assertFloatingPrimal(cotanList[i], 'vjp', 'cotangent')
  }
  for (let i = 0; i < primalList.length; i++) primalRefs[i] = liveRef(primalList[i], 'vjp')
  for (let i = 0; i < cotanList.length; i++) cotanRefs[i] = liveRef(cotanList[i], 'vjp')

  const traceCallback = rawInputHandles => {
    const clonedRefs = []
    try {
      tidy(() => {
        const tracedPrimals = rawInputHandles.map(h => new MLXArray(h))
        const rawOut = fn(...tracedPrimals)
        const outList = normalizeJacobianOutputs(rawOut, unaryCall, 'vjp')
        if (outList.length !== cotanList.length) {
          throw new MLXError(
            ERR_CODES.SHAPE_MISMATCH,
            `vjp() function returned ${outList.length} output(s), but ${cotanList.length} cotangent(s) were provided`
          )
        }
        for (let i = 0; i < outList.length; i++) {
          const os = outList[i].shape
          const cs = cotanList[i].shape
          if (os.length !== cs.length || os.some((d, idx) => d !== cs[idx])) {
            throw new MLXError(
              ERR_CODES.SHAPE_MISMATCH,
              `vjp() output[${i}] shape [${os.join(', ')}] does not match cotangent[${i}] shape [${cs.join(', ')}]`
            )
          }
          clonedRefs.push(driver.cloneArrayRef(outList[i].ref))
        }
      })
    } catch (err) {
      recordUserTraceThrow(err)
    }
    return clonedRefs
  }

  const raw = invokeNativeTransform(
    () => driver.vjp(traceCallback, primalRefs, cotanRefs),
    ERR_CODES.SHAPE_MISMATCH
  )

  const outputs = wrapRawHandlesOrClean(raw.outputs)
  let vjps
  try {
    vjps = wrapRawHandlesOrClean(raw.vjps)
  } catch (err) {
    for (const t of outputs) t.dispose()
    throw err
  }

  return unaryCall ? [outputs[0], vjps[0]] : [outputs, vjps]
}

export function jvp (fn, primals, tangents) {
  if (typeof fn !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'jvp(fn, primals, tangents) expects a function as first argument')
  }

  const unaryCall = isMLXArray(primals)
  let primalList
  let tangentList

  if (unaryCall) {
    if (!isMLXArray(tangents)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'jvp() unary call requires tangents to be a single MLXArray matching primals'
      )
    }
    primalList = [primals]
    tangentList = [tangents]
  } else if (Array.isArray(primals) && Array.isArray(tangents)) {
    if (primals.length === 0 || tangents.length === 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'jvp() primals and tangents arrays must be non-empty'
      )
    }
    if (primals.length !== tangents.length) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `jvp() primals count (${primals.length}) must match tangents count (${tangents.length})`
      )
    }
    primalList = primals
    tangentList = tangents
  } else {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'jvp() primals and tangents must both be MLXArray instances or both be non-empty MLXArray[] arrays'
    )
  }

  const primalRefs = new Array(primalList.length)
  const tangentRefs = new Array(tangentList.length)
  for (let i = 0; i < primalList.length; i++) {
    assertFloatingPrimal(primalList[i], 'jvp', 'primal')
    assertFloatingPrimal(tangentList[i], 'jvp', 'tangent')
    const ps = primalList[i].shape
    const ts = tangentList[i].shape
    if (ps.length !== ts.length || ps.some((d, idx) => d !== ts[idx])) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `jvp() primal[${i}] shape [${ps.join(', ')}] does not match tangent[${i}] shape [${ts.join(', ')}]`
      )
    }
  }
  for (let i = 0; i < primalList.length; i++) {
    primalRefs[i] = liveRef(primalList[i], 'jvp')
    tangentRefs[i] = liveRef(tangentList[i], 'jvp')
  }

  const traceCallback = rawInputHandles => {
    const clonedRefs = []
    try {
      tidy(() => {
        const tracedPrimals = rawInputHandles.map(h => new MLXArray(h))
        const rawOut = fn(...tracedPrimals)
        const outList = normalizeJacobianOutputs(rawOut, unaryCall, 'jvp')
        for (let i = 0; i < outList.length; i++) {
          clonedRefs.push(driver.cloneArrayRef(outList[i].ref))
        }
      })
    } catch (err) {
      recordUserTraceThrow(err)
    }
    return clonedRefs
  }

  const raw = invokeNativeTransform(
    () => driver.jvp(traceCallback, primalRefs, tangentRefs),
    ERR_CODES.SHAPE_MISMATCH
  )

  const outputs = wrapRawHandlesOrClean(raw.outputs)
  let jvps
  try {
    jvps = wrapRawHandlesOrClean(raw.jvps)
  } catch (err) {
    for (const t of outputs) t.dispose()
    throw err
  }

  return unaryCall ? [outputs[0], jvps[0]] : [outputs, jvps]
}

// ============================================================================
// 4. VALUE_AND_GRAD & GRAD (PARAMETER TREES, MULTI-ARGNUMS & HAS_AUX)
// ============================================================================

function parseGradOptions (options, fnName) {
  if (options === undefined || options === null) {
    return { rawArgnums: [0], singleArgnum: true, hasAux: false }
  }
  if (typeof options === 'number') {
    if (!Number.isInteger(options)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() argnums must be an integer, received ${String(options)}`)
    }
    return { rawArgnums: [options], singleArgnum: true, hasAux: false }
  }
  if (Array.isArray(options) || options instanceof Int32Array) {
    const arr = Array.from(options)
    if (arr.length === 0) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() argnums array must contain at least one index`)
    }
    for (let i = 0; i < arr.length; i++) {
      if (typeof arr[i] !== 'number' || !Number.isInteger(arr[i])) {
        throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() argnums[${i}] must be an integer`)
      }
    }
    return { rawArgnums: arr, singleArgnum: false, hasAux: false }
  }
  if (!isPlainObject(options)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() options must be an integer argnum, array of argnums, or { argnums?, hasAux? } object`
    )
  }

  const hasAux = options.hasAux === undefined ? false : options.hasAux
  if (typeof hasAux !== 'boolean') {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() hasAux option must be a boolean`)
  }

  if (options.argnums === undefined || options.argnums === null) {
    return { rawArgnums: [0], singleArgnum: true, hasAux }
  }
  if (typeof options.argnums === 'number') {
    if (!Number.isInteger(options.argnums)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() argnums must be an integer, received ${String(options.argnums)}`)
    }
    return { rawArgnums: [options.argnums], singleArgnum: true, hasAux }
  }
  if (Array.isArray(options.argnums) || options.argnums instanceof Int32Array) {
    const arr = Array.from(options.argnums)
    if (arr.length === 0) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() argnums array must contain at least one index`)
    }
    for (let i = 0; i < arr.length; i++) {
      if (typeof arr[i] !== 'number' || !Number.isInteger(arr[i])) {
        throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() argnums[${i}] must be an integer`)
      }
    }
    return { rawArgnums: arr, singleArgnum: false, hasAux }
  }

  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    `${fnName}() argnums must be an integer or non-empty array of integers`
  )
}

function buildValueAndGradRunner (fn, options, gradOnly) {
  const fnName = gradOnly ? 'grad' : 'valueAndGrad'
  if (typeof fn !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}(fn, options?) expects a function as first argument`)
  }

  const { rawArgnums, singleArgnum, hasAux } = parseGradOptions(options, fnName)
  const cachedHandles = new Map()
  let activeCallCtx = null

  const traceCallback = rawInputHandles => {
    const ctx = activeCallCtx
    const clonedRefs = []
    try {
      tidy(() => {
        const tracedLeaves = rawInputHandles.map(h => new MLXArray(h))
        const reconstructedArgs = new Array(ctx.argDefs.length)
        let cursor = 0
        for (let i = 0; i < ctx.argDefs.length; i++) {
          const def = ctx.argDefs[i]
          const slice = tracedLeaves.slice(cursor, cursor + def.numLeaves)
          cursor += def.numLeaves
          reconstructedArgs[i] = treeUnflatten(def, slice)
        }

        const rawRet = fn(...reconstructedArgs)
        let lossTensor
        let auxLeaves = []

        if (hasAux) {
          if (!Array.isArray(rawRet) || rawRet.length !== 2) {
            throw new MLXError(
              ERR_CODES.INVALID_ARG,
              `${fnName}() with { hasAux: true } requires fn to return a 2-element [loss, aux] tuple`
            )
          }
          lossTensor = rawRet[0]
          const flatAux = treeFlatten(rawRet[1])
          for (let i = 0; i < flatAux.leaves.length; i++) {
            assertLiveArray(flatAux.leaves[i], fnName)
          }
          ctx.auxTreedef = flatAux.treedef
          auxLeaves = flatAux.leaves
        } else {
          lossTensor = rawRet
        }

        if (!isMLXArray(lossTensor)) {
          throw new MLXError(
            ERR_CODES.INVALID_RESOURCE,
            `${fnName}() loss value must be an MLXArray instance`
          )
        }
        lossTensor.assertAvailable()
        if (!FLOAT_DTYPES.has(lossTensor.dtype)) {
          throw new MLXError(
            ERR_CODES.INVALID_DTYPE,
            `${fnName}() loss tensor must have a floating-point dtype, received "${lossTensor.dtype}"`
          )
        }
        if (lossTensor.ndim !== 0) {
          throw new MLXError(
            ERR_CODES.SHAPE_MISMATCH,
            `${fnName}() requires a 0D scalar loss MLXArray (shape []), got shape [${lossTensor.shape.join(', ')}] — reduce with mean() or sum()`
          )
        }

        clonedRefs.push(driver.cloneArrayRef(lossTensor.ref))
        for (let i = 0; i < auxLeaves.length; i++) {
          clonedRefs.push(driver.cloneArrayRef(auxLeaves[i].ref))
        }
      })
    } catch (err) {
      recordUserTraceThrow(err)
    }
    return clonedRefs
  }

  const runner = (...callArgs) => {
    if (runner.disposed) {
      throw new MLXError(ERR_CODES.DISPOSED, `Cannot invoke a disposed ${fnName}() transform function`)
    }
    if (callArgs.length === 0) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() transformed function requires at least one argument`)
    }

    // Normalize and validate argnums against callArgs.length
    const normArgnums = new Array(rawArgnums.length)
    const seenArgs = new Set()
    for (let i = 0; i < rawArgnums.length; i++) {
      const rawIdx = rawArgnums[i]
      const idx = rawIdx < 0 ? rawIdx + callArgs.length : rawIdx
      if (idx < 0 || idx >= callArgs.length) {
        throw new MLXError(
          ERR_CODES.OUT_OF_BOUNDS,
          `${fnName}() argnum ${rawIdx} is out of bounds for ${callArgs.length} argument(s)`
        )
      }
      if (seenArgs.has(idx)) {
        throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() duplicate argnum ${rawIdx} is not allowed`)
      }
      seenArgs.add(idx)
      normArgnums[i] = idx
    }

    // Flatten every argument in callArgs so both parameter trees and non-differentiated data tensors are traced cleanly
    const argDefs = new Array(callArgs.length)
    const argLeafOffsets = new Array(callArgs.length)
    const allInputLeaves = []

    for (let i = 0; i < callArgs.length; i++) {
      const { leaves, treedef } = treeFlatten(callArgs[i])
      const isDiffArg = seenArgs.has(i)
      if (isDiffArg && leaves.length === 0) {
        throw new MLXError(
          ERR_CODES.INVALID_RESOURCE,
          `${fnName}() differentiated argument at index ${i} contains no MLXArray leaves`
        )
      }
      argDefs[i] = treedef
      argLeafOffsets[i] = allInputLeaves.length

      for (let j = 0; j < leaves.length; j++) {
        if (isDiffArg) {
          assertFloatingPrimal(leaves[j], fnName, 'parameter')
        } else {
          assertLiveArray(leaves[j], fnName)
        }
        allInputLeaves.push(leaves[j])
      }
    }

    if (runner.disposed) {
      throw new MLXError(ERR_CODES.DISPOSED, `Cannot invoke a disposed ${fnName}() transform function`)
    }
    const allInputRefs = allInputLeaves.map(t => liveRef(t, fnName))

    // Build sorted flat leaf indices for mlx_value_and_grad, while remembering each requested argnum's slice!
    const sortedNormArgs = [...normArgnums].sort((a, b) => a - b)
    const flatDiffList = []
    const gradSliceByArgIdx = new Map()

    for (let i = 0; i < sortedNormArgs.length; i++) {
      const argIdx = sortedNormArgs[i]
      const startInFlat = argLeafOffsets[argIdx]
      const count = argDefs[argIdx].numLeaves
      gradSliceByArgIdx.set(argIdx, { start: flatDiffList.length, count })
      for (let k = 0; k < count; k++) {
        flatDiffList.push(startInFlat + k)
      }
    }

    const flatDiffInt32 = new Int32Array(flatDiffList)
    const cacheKey = `${flatDiffList.join(',')}|${argDefs.map(d => d.key).join(';')}`

    let vagEntry = cachedHandles.get(cacheKey)
    if (!vagEntry) {
      const callHolder = { current: null }
      const boundTrace = rawInputs => {
        const prev = activeCallCtx
        activeCallCtx = callHolder.current
        try {
          return traceCallback(rawInputs)
        } finally {
          activeCallCtx = prev
        }
      }
      let handle
      try {
        handle = driver.valueAndGradNew(boundTrace, flatDiffInt32)
      } catch (err) {
        throw wrapNativeError(err, ERR_CODES.INVALID_ARG)
      }
      vagEntry = { handle, callHolder }
      cachedHandles.set(cacheKey, vagEntry)
    }

    const callCtx = { argDefs, auxTreedef: null }
    const prevHolderCtx = vagEntry.callHolder.current
    vagEntry.callHolder.current = callCtx

    let raw
    try {
      raw = invokeNativeTransform(
        () => driver.valueAndGradApply(vagEntry.handle, allInputRefs),
        ERR_CODES.SHAPE_MISMATCH
      )
    } finally {
      vagEntry.callHolder.current = prevHolderCtx
    }

    const wrappedValues = wrapRawHandlesOrClean(raw.values)
    let wrappedGrads
    try {
      wrappedGrads = wrapRawHandlesOrClean(raw.grads)
    } catch (err) {
      for (const t of wrappedValues) t.dispose()
      throw err
    }

    // Reconstruct gradient trees in the caller's exact argnums order
    const gradTrees = new Array(normArgnums.length)
    for (let i = 0; i < normArgnums.length; i++) {
      const argIdx = normArgnums[i]
      const { start, count } = gradSliceByArgIdx.get(argIdx)
      gradTrees[i] = treeUnflatten(argDefs[argIdx], wrappedGrads.slice(start, start + count))
    }
    const gradsOut = singleArgnum ? gradTrees[0] : gradTrees

    const lossOut = wrappedValues[0]
    const auxOut = hasAux
      ? treeUnflatten(callCtx.auxTreedef, wrappedValues.slice(1))
      : undefined

    if (gradOnly) {
      lossOut.dispose()
      return hasAux ? [gradsOut, auxOut] : gradsOut
    }

    return hasAux ? [[lossOut, auxOut], gradsOut] : [lossOut, gradsOut]
  }

  return attachDisposableMethods(runner, () => {
    for (const entry of cachedHandles.values()) {
      driver.freeValueAndGrad(entry.handle)
    }
    cachedHandles.clear()
  })
}

export function valueAndGrad (fn, options) {
  return buildValueAndGradRunner(fn, options, false)
}

export function grad (fn, options) {
  return buildValueAndGradRunner(fn, options, true)
}

// ============================================================================
// 5. ACTIVATION CHECKPOINTING (checkpoint)
// ============================================================================

export function checkpoint (fn) {
  if (typeof fn !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'checkpoint(fn) expects a function as first argument')
  }

  const cachedClosures = new Map()

  const runner = (...callArgs) => {
    if (runner.disposed) {
      throw new MLXError(ERR_CODES.DISPOSED, 'Cannot invoke a disposed checkpoint() function')
    }

    const { leaves: inLeaves, treedef: inDef } = treeFlatten(callArgs)
    if (inLeaves.length === 0) {
      throw new MLXError(
        ERR_CODES.INVALID_RESOURCE,
        'checkpoint() transformed function requires at least one MLXArray argument leaf'
      )
    }

    if (runner.disposed) {
      throw new MLXError(ERR_CODES.DISPOSED, 'Cannot invoke a disposed checkpoint() function')
    }
    const inRefs = new Array(inLeaves.length)
    for (let i = 0; i < inLeaves.length; i++) {
      inRefs[i] = liveRef(inLeaves[i], 'checkpoint')
    }

    const makeCheckpointEntry = () => {
      const meta = { outDef: null }
      const boundTrace = rawInputHandles => {
        const clonedRefs = []
        try {
          tidy(() => {
            const tracedLeaves = rawInputHandles.map(h => new MLXArray(h))
            const reconstructedArgs = treeUnflatten(inDef, tracedLeaves)
            const rawRet = fn(...reconstructedArgs)
            const { leaves: outLeaves, treedef: outDef } = treeFlatten(rawRet)
            if (outLeaves.length === 0) {
              throw new MLXError(
                ERR_CODES.INVALID_RESOURCE,
                'checkpoint() function must return an MLXArray or container with at least one MLXArray leaf'
              )
            }
            for (let i = 0; i < outLeaves.length; i++) {
              assertLiveArray(outLeaves[i], 'checkpoint')
              clonedRefs.push(driver.cloneArrayRef(outLeaves[i].ref))
            }
            meta.outDef = outDef
          })
        } catch (err) {
          recordUserTraceThrow(err)
        }
        return clonedRefs
      }

      let handle
      try {
        handle = driver.checkpointNew(boundTrace)
      } catch (err) {
        throw wrapNativeError(err, ERR_CODES.INVALID_ARG)
      }
      return { handle, meta }
    }

    // Cache pure-tensor signatures across steps; use a scoped closure when non-tensor JS values are embedded
    const canCache = !inDef.hasStatics
    let entry = canCache ? cachedClosures.get(inDef.key) : null
    if (!entry) {
      entry = makeCheckpointEntry()
      if (canCache) {
        cachedClosures.set(inDef.key, entry)
      }
    }

    let rawOuts
    try {
      rawOuts = invokeNativeTransform(
        () => driver.closureApply(entry.handle, inRefs),
        ERR_CODES.EVAL_FAILED
      )
    } finally {
      if (!canCache) {
        driver.freeClosure(entry.handle)
      }
    }

    const wrappedOuts = wrapRawHandlesOrClean(rawOuts)
    return treeUnflatten(entry.meta.outDef, wrappedOuts)
  }

  return attachDisposableMethods(runner, () => {
    for (const entry of cachedClosures.values()) {
      driver.freeClosure(entry.handle)
    }
    cachedClosures.clear()
  })
}

// ============================================================================
// 6. GRAPH COMPILATION (compile, enableCompile, disableCompile, setCompileMode)
// ============================================================================

const COMPILE_MODE_TO_CODE = Object.freeze({
  disabled: 0,
  no_simplify: 1,
  no_fuse: 2,
  enabled: 3
})

let currentCompileMode = 'enabled'

function serializePrimitiveStatics (statics) {
  if (statics.length === 0) return { ok: true, key: '' }
  const parts = new Array(statics.length)
  for (let i = 0; i < statics.length; i++) {
    const v = statics[i]
    if (v === null) parts[i] = 'null'
    else if (v === undefined) parts[i] = 'undef'
    else if (typeof v === 'boolean') parts[i] = v ? 'T' : 'F'
    else if (typeof v === 'number') parts[i] = Object.is(v, -0) ? '-0' : `N:${String(v)}`
    else if (typeof v === 'bigint') parts[i] = `I:${v.toString()}`
    else if (typeof v === 'string') parts[i] = `S:${JSON.stringify(v)}`
    else return { ok: false, key: '' }
  }
  return { ok: true, key: parts.join('|') }
}

export function enableCompile () {
  try {
    driver.enableCompile()
    currentCompileMode = 'enabled'
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.EVAL_FAILED)
  }
}

export function disableCompile () {
  try {
    driver.disableCompile()
    currentCompileMode = 'disabled'
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.EVAL_FAILED)
  }
}

export function setCompileMode (mode) {
  if (typeof mode !== 'string' || !Object.hasOwn(COMPILE_MODE_TO_CODE, mode)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `setCompileMode() expects one of "disabled", "no_simplify", "no_fuse", or "enabled", received ${JSON.stringify(mode)}`
    )
  }
  try {
    driver.setCompileMode(COMPILE_MODE_TO_CODE[mode])
    currentCompileMode = mode
  } catch (err) {
    throw wrapNativeError(err, ERR_CODES.INVALID_ARG)
  }
}

export function compile (fn, options = {}) {
  if (typeof fn !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'compile(fn, options?) expects a function as first argument')
  }
  if (options !== undefined && options !== null && !isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'compile() options must be a plain { shapeless? } object')
  }

  const shapeless = options?.shapeless === undefined ? false : options.shapeless
  if (typeof shapeless !== 'boolean') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'compile() shapeless option must be a boolean')
  }

  const cachedClosures = new Map()

  const makeCompileEntry = capturedInDef => {
    const entry = {
      handle: null,
      latestOutDef: null,
      outDefsBySig: new Map(),
      activeInputSig: ''
    }

    const boundTrace = rawInputHandles => {
      const clonedRefs = []
      try {
        tidy(() => {
          const tracedLeaves = rawInputHandles.map(h => new MLXArray(h))
          const reconstructedArgs = treeUnflatten(capturedInDef, tracedLeaves)
          const rawRet = fn(...reconstructedArgs)
          const { leaves: outLeaves, treedef: outDef } = treeFlatten(rawRet)
          if (outLeaves.length === 0) {
            throw new MLXError(
              ERR_CODES.INVALID_RESOURCE,
              'compile() function must return an MLXArray or container with at least one MLXArray leaf'
            )
          }
          for (let i = 0; i < outLeaves.length; i++) {
            assertLiveArray(outLeaves[i], 'compile')
            clonedRefs.push(driver.cloneArrayRef(outLeaves[i].ref))
          }
          entry.latestOutDef = outDef
          entry.outDefsBySig.set(entry.activeInputSig, outDef)
        })
      } catch (err) {
        recordUserTraceThrow(err)
      }
      return clonedRefs
    }

    let handle
    try {
      handle = driver.compileNew(boundTrace, shapeless)
    } catch (err) {
      throw wrapNativeError(err, ERR_CODES.INVALID_ARG)
    }
    entry.handle = handle
    return entry
  }

  const runner = (...callArgs) => {
    if (runner.disposed) {
      throw new MLXError(ERR_CODES.DISPOSED, 'Cannot invoke a disposed compile() function')
    }

    const { leaves: inLeaves, treedef: inDef } = treeFlatten(callArgs)
    if (inLeaves.length === 0) {
      throw new MLXError(
        ERR_CODES.INVALID_RESOURCE,
        'compile() transformed function requires at least one MLXArray argument leaf'
      )
    }

    if (runner.disposed) {
      throw new MLXError(ERR_CODES.DISPOSED, 'Cannot invoke a disposed compile() function')
    }
    const inRefs = new Array(inLeaves.length)
    for (let i = 0; i < inLeaves.length; i++) {
      inRefs[i] = liveRef(inLeaves[i], 'compile')
    }

    // Honor dynamic disableCompile() / setCompileMode('disabled') even on already-created wrappers
    if (currentCompileMode === 'disabled') {
      return tidy(() => {
        const rawRet = fn(...callArgs)
        const { leaves: outLeaves } = treeFlatten(rawRet)
        if (outLeaves.length === 0) {
          throw new MLXError(
            ERR_CODES.INVALID_RESOURCE,
            'compile() function must return an MLXArray or container with at least one MLXArray leaf'
          )
        }
        for (let i = 0; i < outLeaves.length; i++) {
          assertLiveArray(outLeaves[i], 'compile')
        }
        return rawRet
      })
    }

    const inputShapeSig = shapeless
      ? inLeaves.map(l => `${l.dtype}:${l.ndim}`).join('|')
      : inLeaves.map(l => `${l.dtype}:${l.shape.join('x')}`).join('|')

    const staticInfo = serializePrimitiveStatics(inDef.statics)
    const canCache = staticInfo.ok
    const cacheKey = canCache ? `${currentCompileMode}|${inDef.key}|${staticInfo.key}` : ''

    let entry = canCache ? cachedClosures.get(cacheKey) : null
    let isFreshEntry = false
    if (!entry) {
      entry = makeCompileEntry(inDef)
      if (canCache) {
        cachedClosures.set(cacheKey, entry)
        isFreshEntry = true
      }
    }

    const prevSig = entry.activeInputSig
    entry.activeInputSig = inputShapeSig

    let rawOuts
    try {
      rawOuts = invokeNativeTransform(
        () => driver.closureApply(entry.handle, inRefs),
        ERR_CODES.EVAL_FAILED
      )
    } catch (err) {
      if (canCache && (isFreshEntry || entry.latestOutDef === null)) {
        if (cachedClosures.get(cacheKey) === entry) {
          cachedClosures.delete(cacheKey)
        }
        driver.freeClosure(entry.handle)
      }
      throw err
    } finally {
      entry.activeInputSig = prevSig
      if (!canCache) {
        driver.freeClosure(entry.handle)
      }
    }

    const resolvedOutDef = entry.outDefsBySig.get(inputShapeSig) ?? entry.latestOutDef
    const wrappedOuts = wrapRawHandlesOrClean(rawOuts)
    return treeUnflatten(resolvedOutDef, wrappedOuts)
  }

  return attachDisposableMethods(runner, () => {
    for (const entry of cachedClosures.values()) {
      driver.freeClosure(entry.handle)
    }
    cachedClosures.clear()
  })
}
