import { execFile } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { join, isAbsolute } from 'node:path'
import { existsSync, readFileSync, renameSync, writeFileSync, rmSync, mkdirSync } from 'node:fs'
import { randomUUID } from 'node:crypto'

const entry = fileURLToPath(new URL('./core-query.py', import.meta.url))
import { bundled, latest, prepare, compare, coreDir } from './core-update.js'
const failed = text => ({ ok: false, text })
const missing = '未找到本地 Python，请先在音频分析页安装或修复 Engine。'

function lookup(py, query, version, directory) {
  if (!isAbsolute(py) || !existsSync(py)) return Promise.resolve(failed(missing))
  return new Promise(resolve => {
    const child = execFile(py, ['-I', '-S', '-B', '-X', 'utf8', entry, directory],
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
  let offer = null
  const config = () => join(getPaths().dataRoot, 'music-core-settings.json')
  function settings() {
    try {
      const value = JSON.parse(readFileSync(config(), 'utf8'))
      if (typeof value?.enabled !== 'boolean') throw Error('Invalid settings')
      return value
    } catch (e) { if (e.code === 'ENOENT') return { enabled: false }; throw e }
  }
  function save(value) {
    const dest = config()
    const tmp = dest + '.' + randomUUID() + '.tmp'
    mkdirSync(getPaths().dataRoot, { recursive: true })
    try {
      writeFileSync(tmp, JSON.stringify(value), { mode: 0o600, flag: 'wx' })
      renameSync(tmp, dest)
    } finally { try { rmSync(tmp, { force: true }) } catch {} }
  }
  async function probe(target, dir = coreDir(getPaths().dataRoot, target)) {
    const result = await lookup(getPaths().python, '切分', target.version, dir)
    if (!result.ok) throw Error(result.text)
    if (result.data.records[0]?.id !== 'concept:syncopation' || !result.data.reviewed)
      throw Error('音乐知识库自检未通过。')
    return result.data.reviewed
  }
  async function change(action, token) {
    const cfg = settings()
    const current = cfg.current || bundled
    const state = (obj, count) => ({
      ok: true, enabled: obj.enabled, ready: obj.enabled && !!count,
      reviewed: count, version: (obj.current || bundled).version,
      previous: obj.previous?.version, bundled: bundled.version,
    })
    if (action === 'disable') {
      save({ ...cfg, enabled:false })
      return state({ ...cfg, enabled:false })
    }
    if (action === 'status' && !cfg.enabled) return state(cfg)
    if (action === 'check') {
      offer = null
      let release
      try { release = await latest(current.version) }
      catch (e) { return { ok:false, updateError:true, error:e.message } }
      if (compare(release.version,current.version) > 0)
        offer = { release, token:randomUUID(), current:current.version, expires:Date.now()+600000 }
      return { ok:true, checked:true, latest:release.version, token:offer?.token }
    }
    if (action === 'install' || action === 'rollback' || action === 'restore') {
      try {
        let target, count
        if (action === 'install') {
          if (!offer || token !== offer.token || offer.current !== current.version || offer.expires < Date.now())
            return {ok:false, updateError:true, error:'请重新检查 Music Core 版本后再更新。'}
          const { release } = offer
          offer = null
          const result = await prepare(getPaths(),release,probe)
          target = result.target
          count = result.count
        } else {
          target = action === 'rollback' ? cfg.previous : bundled
          if (!target) throw Error('没有可回退的版本。')
          count = await probe(target)
        }
        const next = { enabled:cfg.enabled, current:target, previous:action === 'install' ? current : undefined }
        save(next)
        offer = null
        return state(next,count)
      } catch (e) {
        return {ok:false,updateError:true,error:e.code ? '无法保存 Music Core 更新，原设置未变。' : e.message}
      }
    }
    try {
      const count = await probe(current)
      if (!cfg.enabled) save({ ...cfg,enabled:true })
      return state({ ...cfg,enabled:true },count)
    } catch (e) { return {...state(cfg), ok:false,error:e.code ? '无法保存 Music Core 设置。' : e.message} }
  }
  function schedule(action, token) {
    if (pending && action !== 'status')
      return Promise.resolve({ok:false,updateError:true,error:'Music Core 正在处理上一项操作，请稍后再试。'})
    const work = (pending || Promise.resolve()).then(() => change(action,token))
      .catch(() => ({ok:false, version:bundled.version, ready:false, enabled:null, error:'无法读写 Music Core 设置，请检查数据目录权限。'}))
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
        if (!['enable', 'disable', 'check', 'install', 'rollback', 'restore'].includes(action)) return send(res, 400, { ok: false })
        send(res, 200, await schedule(action, req.headers['x-core-offer']))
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
          const cfg = settings()
          if (!cfg.enabled) return failed('Music Core 未启用。请在 DSH 设置 → 音频分析中启用 Music Core。')
          const target = cfg.current || bundled
          const result = await lookup(getPaths().python, args.query.trim(), target.version, coreDir(getPaths().dataRoot, target))
          return result.ok ? { ok: true, text: JSON.stringify(result.data) } : result
        } catch { return failed('无法读取 Music Core 本地配置。') }
      },
    },
  }
}
