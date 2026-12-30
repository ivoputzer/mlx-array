import { execFileSync, spawnSync } from 'node:child_process'
import { copyFileSync, existsSync, readdirSync, readFileSync, rmSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const buildDir = path.join(rootDir, '.build')
const nodeIncludeDir = path.join(process.execPath, '..', '..', 'include', 'node')
const cmakeOnly = process.argv.includes('--cmake-only')

const parsedParallel = Number(process.env.CMAKE_BUILD_PARALLEL_LEVEL)
const jobs = (Number.isInteger(parsedParallel) && parsedParallel > 0 ? parsedParallel : 0) ||
  (process.env.CI ? 2 : Math.max(1, os.availableParallelism() - 1))

function isSafeLauncherValue (value) {
  return typeof value === 'string' && value.length > 0 && !/[;\0\r\n]/.test(value)
}
const FETCHCONTENT_DEPS = [
  ['FETCHCONTENT_SOURCE_DIR_MLX_C', 'mlx_c-src'],
  ['FETCHCONTENT_SOURCE_DIR_MLX', 'mlx-src'],
  ['FETCHCONTENT_SOURCE_DIR_METAL_CPP', 'metal_cpp-src'],
  ['FETCHCONTENT_SOURCE_DIR_FMT', 'fmt-src'],
  ['FETCHCONTENT_SOURCE_DIR_JSON', 'json-src']
]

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

function cleanRestoredDepsArtifacts ({ removeBuildDirs = false } = {}) {
  const localDepsDir = path.join(buildDir, '_deps')
  if (!existsSync(localDepsDir)) return

  for (const entry of readdirSync(localDepsDir, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue
    if (entry.name.endsWith('-subbuild') || (removeBuildDirs && entry.name.endsWith('-build'))) {
      rmSync(path.join(localDepsDir, entry.name), { recursive: true, force: true })
    }
  }
}

function collectCandidateDepsDirs (env) {
  const candidates = new Set()

  if (env.MLX_DEPS_CACHE_DIR) {
    candidates.add(path.resolve(rootDir, env.MLX_DEPS_CACHE_DIR))
  }

  candidates.add(path.join(buildDir, '_deps'))

  const commonGit = spawnSync('git', ['rev-parse', '--git-common-dir'], {
    cwd: rootDir,
    encoding: 'utf8',
    env
  })
  if (commonGit.status === 0 && commonGit.stdout) {
    const commonDir = path.resolve(rootDir, commonGit.stdout.trim())
    candidates.add(path.resolve(commonDir, '..', '.build', '_deps'))
  }

  const originRemote = spawnSync('git', ['config', '--get', 'remote.origin.url'], {
    cwd: rootDir,
    encoding: 'utf8',
    env
  })
  if (originRemote.status === 0 && originRemote.stdout) {
    const rawOrigin = originRemote.stdout.trim()
    if (rawOrigin && !/^(?:https?|ssh|git|file):\/\/|^[^/]+@[^:]+:/.test(rawOrigin)) {
      const originPath = path.resolve(rootDir, rawOrigin)
      const originRoot = path.basename(originPath) === '.git' ? path.dirname(originPath) : originPath
      candidates.add(path.join(originRoot, '.build', '_deps'))
    }
  }

  candidates.add(path.join(path.dirname(rootDir), 'mlx-core', '.build', '_deps'))

  return [...candidates]
}

function resolveCachedFetchContentArgs (env) {
  const candidateDirs = collectCandidateDepsDirs(env)
  const flags = []

  for (const [cmakeVar, subdir] of FETCHCONTENT_DEPS) {
    for (const depsDir of candidateDirs) {
      const srcDir = path.join(depsDir, subdir)
      try {
        if (existsSync(srcDir) && readdirSync(srcDir).length > 0) {
          flags.push(`-D${cmakeVar}=${srcDir}`)
          break
        }
      } catch {
        // Ignore unreadable candidate directories
      }
    }
  }

  return flags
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

function inspectExistingCache () {
  const cachePath = path.join(buildDir, 'CMakeCache.txt')
  if (!existsSync(cachePath)) {
    return { isFreshConfigure: true, needsReconfigure: true, staleToolchain: false }
  }
  const cacheText = readFileSync(cachePath, 'utf8')

  const homeMatch = cacheText.match(/^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$/m)
  if (!homeMatch || homeMatch[1].trim() !== rootDir) {
    return { isFreshConfigure: true, needsReconfigure: true, staleToolchain: true }
  }

  const xcodePaths = cacheText.match(/\/Applications\/Xcode[^\s:;]*/g) || []
  for (const p of new Set(xcodePaths)) {
    if (!existsSync(p)) {
      return { isFreshConfigure: true, needsReconfigure: true, staleToolchain: true }
    }
  }

  const nodeMatch = cacheText.match(/^NODE_INCLUDE_DIR:[^=]+=(.+)$/m)
  const cachedNodeInclude = nodeMatch ? nodeMatch[1].trim() : ''
  return {
    isFreshConfigure: false,
    needsReconfigure: cachedNodeInclude !== nodeIncludeDir,
    staleToolchain: false
  }
}

function detectGenerator (hasNinja) {
  const cachePath = path.join(buildDir, 'CMakeCache.txt')
  if (existsSync(cachePath)) {
    const match = readFileSync(cachePath, 'utf8').match(/^CMAKE_GENERATOR:INTERNAL=(.+)$/m)
    if (match) return match[1].trim()
  }
  return hasNinja ? 'Ninja' : 'default'
}

const env = resolveBuildEnv()
env.CMAKE_BUILD_PARALLEL_LEVEL = String(jobs)
const cacheState = inspectExistingCache()
if (cacheState.staleToolchain) {
  cleanRestoredDepsArtifacts({ removeBuildDirs: true })
  rmSync(path.join(buildDir, 'CMakeCache.txt'), { force: true })
  rmSync(path.join(buildDir, 'CMakeFiles'), { recursive: true, force: true })
  rmSync(path.join(buildDir, 'build.ninja'), { force: true })
  rmSync(path.join(buildDir, 'Makefile'), { force: true })
}
const { isFreshConfigure, needsReconfigure } = cacheState
const hasNinja = isFreshConfigure && spawnSync('ninja', ['--version'], { stdio: 'ignore', env }).status === 0
const generator = detectGenerator(hasNinja)

console.log(`build: generator=${generator} jobs=${jobs}`)

if (isFreshConfigure || needsReconfigure || cmakeOnly) {
  const generatorArgs = []
  const launcherArgs = []

  if (isFreshConfigure) {
    cleanRestoredDepsArtifacts({ removeBuildDirs: false })

    if (hasNinja) {
      generatorArgs.push('-G', 'Ninja')
    }

    if (isSafeLauncherValue(env.CMAKE_C_COMPILER_LAUNCHER)) {
      launcherArgs.push(`-DCMAKE_C_COMPILER_LAUNCHER=${env.CMAKE_C_COMPILER_LAUNCHER}`)
    }
    if (isSafeLauncherValue(env.CMAKE_CXX_COMPILER_LAUNCHER)) {
      launcherArgs.push(`-DCMAKE_CXX_COMPILER_LAUNCHER=${env.CMAKE_CXX_COMPILER_LAUNCHER}`)
    }
  }

  const fetchContentArgs = resolveCachedFetchContentArgs(env)
  const configureArgs = [
    '-S',
    rootDir,
    '-B',
    buildDir,
    ...generatorArgs,
    '-DCMAKE_BUILD_TYPE=Release',
    `-DNODE_INCLUDE_DIR=${nodeIncludeDir}`,
    ...launcherArgs,
    ...fetchContentArgs
  ]

  try {
    execFileSync('cmake', configureArgs, { cwd: rootDir, stdio: 'inherit', env })
  } catch (err) {
    if (!existsSync(path.join(buildDir, '_deps'))) {
      throw err
    }
    // Recover cleanly if a restored .build cache had incompatible CMake/SDK artifacts
    cleanRestoredDepsArtifacts({ removeBuildDirs: true })
    rmSync(path.join(buildDir, 'CMakeCache.txt'), { force: true })
    rmSync(path.join(buildDir, 'CMakeFiles'), { recursive: true, force: true })
    rmSync(path.join(buildDir, 'build.ninja'), { force: true })
    rmSync(path.join(buildDir, 'Makefile'), { force: true })
    const retryArgs = [
      '-S',
      rootDir,
      '-B',
      buildDir,
      ...(spawnSync('ninja', ['--version'], { stdio: 'ignore', env }).status === 0 ? ['-G', 'Ninja'] : []),
      '-DCMAKE_BUILD_TYPE=Release',
      `-DNODE_INCLUDE_DIR=${nodeIncludeDir}`,
      ...(isSafeLauncherValue(env.CMAKE_C_COMPILER_LAUNCHER) ? [`-DCMAKE_C_COMPILER_LAUNCHER=${env.CMAKE_C_COMPILER_LAUNCHER}`] : []),
      ...(isSafeLauncherValue(env.CMAKE_CXX_COMPILER_LAUNCHER) ? [`-DCMAKE_CXX_COMPILER_LAUNCHER=${env.CMAKE_CXX_COMPILER_LAUNCHER}`] : []),
      ...resolveCachedFetchContentArgs(env)
    ]
    execFileSync('cmake', retryArgs, { cwd: rootDir, stdio: 'inherit', env })
  }
}

execFileSync(
  'cmake',
  ['--build', buildDir, '--config', 'Release', '--parallel', String(jobs)],
  {
    cwd: rootDir,
    stdio: 'inherit',
    env
  }
)

if (!cmakeOnly) {
  const builtAddon = path.join(buildDir, 'mlx.node')
  if (!existsSync(builtAddon)) {
    throw new Error(`Expected built addon at ${builtAddon}`)
  }
  const destAddon = path.join(rootDir, 'mlx.node')
  rmSync(destAddon, { force: true })
  copyFileSync(builtAddon, destAddon)
  execFileSync('codesign', ['--force', '--sign', '-', './mlx.node'], {
    cwd: rootDir,
    stdio: 'inherit',
    env
  })

  const builtMetallib = findMetallib(buildDir)
  if (!builtMetallib) {
    throw new Error(`Expected compiled .metallib inside ${buildDir}`)
  }
  copyFileSync(builtMetallib, path.join(rootDir, 'default.metallib'))
}
