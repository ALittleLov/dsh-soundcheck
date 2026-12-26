import { execFile } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { join, isAbsolute } from 'node:path'
import { existsSync, readFileSync, renameSync, writeFileSync, rmSync, mkdirSync } from 'node:fs'
import { randomUUID } from 'node:crypto'

const entry = fileURLToPath(new URL('./core-query.py', import.meta.url))
const version = '0.1.30a1'
const failed = text => ({ ok: false, text })
const missing = '未找到本地 Python，请先在音频分析页安装或修复 Engine。'

function lookup(py, query) {
  if (!isAbsolute(py) || !existsSync(py)) return Promise.resolve(failed(missing))
  return new Promise(resolve => {
    const child = execFile(py, ['-I', '-S', '-B', '-X', 'utf8', entry],
      { timeout: 12000, maxBuffer: 65536, windowsHide: true, encoding: 'utf8' }, (err, stdout) => {
        if (err) return resolve(failed(err.code === 'ENOENT' ? missing : 'Music Core 无法启动，请检查插件文件与 Python 3.12 环境。'))
        try {
          const data = JSON.parse(stdout)
          if (data.kind === 'reference_only' && data.version === version && Array.isArray(data.records))
            return resolve({ ok: true, data })
        } catch {}
        resolve(failed('Music Core 返回无效结果，请重新安装完整的插件包。'))
      })
    child.stdin.on('error', () => resolve(failed('Music Core 无法读取请求。')))
    child.stdin.end(JSON.stringify(query) + '\n')
  }).catch(() => failed('本地 Music Core 进程不可用。'))
}

export function createReference(getPaths, output) {
  let pending = null
  const config = () => join(getPaths().dataRoot, 'music-core-settings.json')
  function enabled() {
    try { return JSON.parse(readFileSync(config(), 'utf8')).enabled === true }
    catch (e) { if (e.code === 'ENOENT') return false; throw e }
  }
  function save(value) {
    const dest = config()
    const tmp = dest + '.' + randomUUID() + '.tmp'
    mkdirSync(getPaths().dataRoot, { recursive: true })
    try {
      writeFileSync(tmp, JSON.stringify({ enabled: value }), { mode: 0o600, flag: 'wx' })
      renameSync(tmp, dest)
    } finally { try { rmSync(tmp, { force: true }) } catch {} }
  }
  async function change(action) {
    if (action === 'disable') {
      save(false)
      return { ok: true, version, enabled: false, ready: false }
    }
    const active = enabled()
    const state = { enabled: active, ready: false, version }
    if (action === 'status' && !active) return { ...state, ok: true }
    const result = await lookup(getPaths().python, '切分')
    if (!result.ok) return { ...state, ok: false, error: result.text }
    if (result.data.records[0]?.id !== 'concept:syncopation' || !result.data.reviewed)
      return { ...state, ok: false, error: '音乐知识库自检未通过。' }
    if (!active) save(true)
    return { ok: true, version, enabled: true, ready: true, reviewed: result.data.reviewed }
  }
  function schedule(action) {
    const work = (pending || Promise.resolve()).then(() => change(action))
      .catch(() => ({ok: false, version, ready: false, enabled: null, error: '无法读写 Music Core 设置，请检查数据目录权限。'}))
    pending = work
    work.finally(() => { if (pending === work) pending = null })
    return work
  }
  return {
    route: send => ({
      kind: 'exact', path: '/dsh-soundcheck/api/music-core',
      handler: async (req, res) => {
        const method = req.method
        const action = new URL(req.url || '/', 'http://localhost').searchParams.get('action')
        if (method === 'GET' && !action) return send(res, 200, await schedule('status'))
        if (method !== 'POST') return send(res, 405, { ok: false })
        if (req.headers?.['x-soundcheck-action'] !== 'music-core' || req.headers?.['sec-fetch-site'] === 'cross-site')
          return send(res, 403, { ok: false })
        if (!['enable', 'disable'].includes(action)) return send(res, 400, { ok: false })
        send(res, 200, await schedule(action))
      },
    }),
    tool: {
      name: 'audio_reference',
      description: 'Look up a short music term in English or Chinese, such as syncopation or 减七和弦. Returns local definitions, checks, cautions and references. Combine with audio_analyze or audio_section when relevant. References alone establish no facts about a recording. An empty list means no strong match. Requires Music Core enabled in Audio Analysis settings.',
      parameters: { type: 'object', additionalProperties: false, required: ['query'],
        properties: { query: { type: 'string', minLength: 1, maxLength: 128 } } },
      output,
      execute: async args => {
        if (!args || typeof args.query !== 'string' || !args.query.trim() || args.query.length > 128 ||
            Object.keys(args).some(k => k !== 'query')) return failed('请提供一个简短的音乐术语。')
        try {
          if (!enabled()) return failed('Music Core 未启用。请在 DSH 设置 → 音频分析中启用 Music Core。')
          const result = await lookup(getPaths().python, args.query.trim())
          return result.ok ? { ok: true, text: JSON.stringify(result.data) } : result
        } catch { return failed('无法读取 Music Core 本地配置。') }
      },
    },
  }
}
