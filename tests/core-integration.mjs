import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, mkdirSync, readFileSync, rmSync, symlinkSync, renameSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { createServer } from 'node:http'
import { once } from 'node:events'

const { apply } = await import(pathToFileURL(resolve(process.argv[2], 'lib/index.js')))
const root = mkdtempSync(join(tmpdir(), 'soundcheck-test-'))
const settings = { dataRoot: join(root, '本地 数据'), runtimeDir: root, engineVenv: join(root, 'venv') }
const py = join(settings.engineVenv, 'Scripts', 'python.exe')
let tools, routes
function load() {
  tools = new Map()
  routes = new Map()
  apply({ inject(names, fn) {
    if (names[0] === 'tools') fn({ tools: { register(t) { tools.set(t.name, t) } } })
    if (names[0] === 'webServer') fn({ webServer: { register(t) { routes.set(t.path, t.handler) } } })
  } }, settings)
  for (const name of ['audio_analyze', 'audio_section', 'audio_bands', 'audio_provision', 'audio_reference'])
    assert.ok(tools.has(name))
}
const route = '/dsh-soundcheck/api/music-core'
const server = createServer((req, res) => routes.get(route)(req, res))
try {
  load()
  server.listen(0, '127.0.0.1')
  await once(server, 'listening')
  const endpoint = 'http://127.0.0.1:' + server.address().port + route
  const post = { method: 'POST', headers: { 'x-soundcheck-action': 'music-core' } }
  const action = async (a = '') => (await fetch(endpoint + (a ? '?action=' + a : ''), a ? post : {})).json()
  const ask = query => tools.get('audio_reference').execute({ query })
  assert.equal((await ask('切分')).ok, false)
  assert.equal((await fetch(endpoint + '?action=enable')).status, 405)
  assert.equal((await fetch(endpoint + '?action=enable', { method: 'POST' })).status, 403)
  assert.equal((await action('enable')).ok, false)
  assert.equal((await action()).enabled, false)
  const python = process.env.PYTHON || (process.platform === 'win32' ? 'python' : 'python3')
  if (process.platform === 'win32') {
    execFileSync(python, ['-m', 'venv', '--without-pip', settings.engineVenv])
  } else {
    mkdirSync(join(settings.engineVenv, 'Scripts'), { recursive: true })
    symlinkSync(execFileSync(python, ['-c', 'import sys;print(sys.executable)'], { encoding: 'utf8' }).trim(), py)
  }
  assert.equal((await action('enable')).reviewed, 67)
  assert.equal(JSON.parse((await ask('减七和弦')).text).records[0].id, 'concept:fully-diminished-seventh-chord')
  assert.equal((await ask(' ')).ok, false)
  assert.deepEqual(JSON.parse(readFileSync(join(settings.dataRoot, 'music-core-settings.json'))), { enabled: true })
  load()
  assert.equal((await action()).ready, true)
  assert.equal(JSON.parse((await ask('切分')).text).records[0].id, 'concept:syncopation')
  assert.equal(JSON.parse((await ask('sidechain compression attack and release settings')).text).records.length, 0)
  renameSync(py, py + '.off')
  assert.equal((await action()).ready, false)
  assert.equal((await action('disable')).enabled, false)
  renameSync(py + '.off', py)
  assert.equal((await ask('切分')).ok, false)
  console.log('Soundcheck Core integration passed with a simulated host on', process.platform)
} finally {
  server.close()
  rmSync(root, { recursive: true, force: true, maxRetries: 3 })
}
