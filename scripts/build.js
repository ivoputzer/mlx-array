import { execFileSync, spawnSync } from 'node:child_process'
import { copyFileSync, existsSync, readdirSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const buildDir = path.join(rootDir, '.build')
const nodeIncludeDir = path.join(process.execPath, '..', '..', 'include', 'node')
const cmakeOnly = process.argv.includes('--cmake-only')

function resolveBuildEnv () {
  const env = { ...process.env }
  const probe = spawnSync('xcrun', ['-sdk', 'macosx', 'metal', '--version'], {
    stdio: 'ignore',
    env
  })
  if (probe.status === 0) return env

  // Xcode 26+ stores MetalToolchain in a mounted cryptex that may require explicit TOOLCHAINS
  const show = spawnSync('xcodebuild', ['-showComponent', 'MetalToolchain'], {
    encoding: 'utf8',
    env
  })
  if (show.status === 0 && show.stdout) {
    const idMatch = show.stdout.match(/^Toolchain Identifier:\s*(.+)$/m)
    const pathMatch = show.stdout.match(/^Toolchain Search Path:\s*(.+)$/m)
    if (idMatch && pathMatch) {
      const identifier = idMatch[1].trim()
      const searchPath = pathMatch[1].trim()
      if (existsSync(searchPath)) {
        env.EXTERNAL_TOOLCHAINS_DIR = searchPath
        env.TOOLCHAINS = `${identifier}:com.apple.dt.toolchain.XcodeDefault`
      }
    }
  }
  return env
}

function findMetallib (dir) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) {
      const found = findMetallib(full)
      if (found) return found
    } else if (entry.name === 'mlx.metallib' || entry.name === 'default.metallib') {
      return full
    }
  }
  return null
}

const env = resolveBuildEnv()

if (!existsSync(path.join(buildDir, 'CMakeCache.txt')) || cmakeOnly) {
  execFileSync(
    'cmake',
    [
      '-S',
      rootDir,
      '-B',
      buildDir,
      '-DCMAKE_BUILD_TYPE=Release',
      `-DNODE_INCLUDE_DIR=${nodeIncludeDir}`
    ],
    { cwd: rootDir, stdio: 'inherit', env }
  )
}

execFileSync('cmake', ['--build', buildDir, '--config', 'Release', '--parallel'], {
  cwd: rootDir,
  stdio: 'inherit',
  env
})

if (!cmakeOnly) {
  const builtAddon = path.join(buildDir, 'mlx.node')
  if (!existsSync(builtAddon)) {
    throw new Error(`Expected built addon at ${builtAddon}`)
  }
  copyFileSync(builtAddon, path.join(rootDir, 'mlx.node'))

  const builtMetallib = findMetallib(buildDir)
  if (!builtMetallib) {
    throw new Error(`Expected compiled .metallib inside ${buildDir}`)
  }
  copyFileSync(builtMetallib, path.join(rootDir, 'default.metallib'))
}
