export const ERR_CODES = Object.freeze({
  NO_METAL_DEVICE: 'MLX_ERR_NO_METAL_DEVICE',
  DISPOSED: 'MLX_ERR_DISPOSED',
  INVALID_RESOURCE: 'MLX_ERR_INVALID_RESOURCE',
  INVALID_ARG: 'MLX_ERR_INVALID_ARG',
  INVALID_DTYPE: 'MLX_ERR_INVALID_DTYPE',
  FLOAT64_UNSUPPORTED: 'MLX_ERR_FLOAT64_UNSUPPORTED',
  SHAPE_MISMATCH: 'MLX_ERR_SHAPE_MISMATCH',
  OUT_OF_BOUNDS: 'MLX_ERR_OUT_OF_BOUNDS',
  EVAL_FAILED: 'MLX_ERR_EVAL_FAILED',
  IO: 'MLX_ERR_IO'
})

export class MLXError extends Error {
  constructor (code, message, options) {
    super(message, options)
    this.name = 'MLXError'
    this.code = code
  }
}

export function wrapNativeError (err, fallbackCode = ERR_CODES.EVAL_FAILED) {
  if (err instanceof MLXError) return err
  const code = typeof err?.code === 'string' && err.code.startsWith('MLX_ERR_')
    ? err.code
    : fallbackCode
  return new MLXError(code, err?.message ?? String(err), { cause: err })
}
