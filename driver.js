import { createRequire } from 'node:module'

const require = createRequire(import.meta.url)
const addonPath = new URL('./mlx.node', import.meta.url).pathname
const mlx = require(addonPath)

// Copy N-API exports onto a mutable plain object so node:test mocks work deterministically
export default Object.fromEntries(
  Object.getOwnPropertyNames(mlx).map(key => [key, mlx[key]])
)
