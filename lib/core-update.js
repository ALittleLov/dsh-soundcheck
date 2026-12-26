import { createHash, randomUUID } from 'node:crypto'
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { mkdirSync, writeFileSync, rmSync, mkdtempSync, renameSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

const run = promisify(execFile)
const unpack = fileURLToPath(new URL('./core-unpack.py', import.meta.url))
const repository = 'ALittleLov/music-core'
const api = 'https://api.github.com/repos/' + repository + '/releases?per_page=50'
const maxSize = 8 * 1024 * 1024
export const bundled = { version: '0.1.30a1' }
const syntax = /^(0|[1-9]\d{0,5})\.(0|[1-9]\d{0,5})\.(0|[1-9]\d{0,5})(?:(a|b|rc)(\d{1,6}))?$/
export function compare(a,b) {
  function parts(v) {
    const [,x,y,z,stage,n] = syntax.exec(v)
    return [+x,+y,+z,stage ? ['a','b','rc'].indexOf(stage) : 3,Number(n || 0)]
  }
  const other = parts(b)
  return parts(a).map((n,i) => n - other[i]).find(Boolean) || 0
}
export function selectRelease(list, current) {
  if (!Array.isArray(list)) throw Error('无法读取 Core 发布记录。')
  const candidates = []
  for (const r of list) {
    if (!r || r.draft !== false || typeof r.tag_name !== 'string' || !r.tag_name.startsWith('v')) continue
    const version = r.tag_name.slice(1)
    const match = syntax.exec(version)
    if (!match || typeof r.prerelease !== 'boolean') continue
    if ((r.prerelease || match[4]) && version !== current && version !== bundled.version) continue
    if (+match[1] !== 0 && version !== current) continue
    const name = 'music_core-' + version + '-py3-none-any.whl'
    const asset = r.assets?.find(x => x.name === name && x.state === 'uploaded')
    if (!asset) continue
    const url = 'https://github.com/' + repository + '/releases/download/v' + version + '/' + name
    if (asset.browser_download_url !== url || !/^sha256:[a-f0-9]{64}$/.test(asset.digest) ||
        !Number.isSafeInteger(asset.size) || asset.size <= 0 || asset.size > maxSize)
      throw Error('Core 发布文件信息不完整，无法校验。')
    candidates.push({ version, url, digest: asset.digest.slice(7), size: asset.size })
  }
  if (!candidates.length) throw Error('未找到兼容的 Music Core 发布包。')
  return candidates.sort((a,b) => compare(b.version,a.version))[0]
}
async function read(url, limit, ms) {
  const signal = AbortSignal.timeout(ms)
  for (let i = 0; i < 4; i++) {
    const u = new URL(url)
    if (u.protocol !== 'https:' || u.port || u.username || u.password ||
        !['api.github.com','github.com','release-assets.githubusercontent.com','objects.githubusercontent.com'].includes(u.hostname))
      throw Error('Core 下载地址不可用。')
    const r = await fetch(url, { redirect:'manual', signal, headers:{ 'user-agent':'dsh-soundcheck', accept: url === api ? 'application/vnd.github+json' : 'application/octet-stream' } })
    if (!r.ok) {
      await r.body?.cancel()
      const location = r.headers.get('location')
      if (r.status >= 300 && r.status < 400 && location) { url = new URL(location,url).href; continue }
      throw Error('Core HTTP ' + r.status)
    }
    const chunks = []
    let bytes = 0
    for await (const chunk of r.body) {
      bytes += chunk.length
      if (bytes > limit) throw Error('Core 文件过大。')
      chunks.push(chunk)
    }
    return Buffer.concat(chunks)
  }
  throw Error('Core 重定向失败。')
}
export async function latest(current) {
  let list
  try { list = JSON.parse((await read(api, 4 * 1024 * 1024, 14000)).toString('utf8')) }
  catch { throw Error('无法从 GitHub 检查 Music Core，请稍后重试。') }
  return selectRelease(list, current)
}
export function coreDir(root, target) {
  if (!target?.id && target?.version === bundled.version) return fileURLToPath(new URL('.', import.meta.url))
  if (!/^[0-9a-f-]{36}$/.test(target?.id) || !syntax.test(target?.version)) throw Error('Core 版本记录无效。')
  return join(root, 'music-core', target.id)
}
export async function prepare(paths, release, probe) {
  let bytes
  try { bytes = await read(release.url, release.size, 30000) }
  catch { throw Error('Music Core 下载失败，请检查 GitHub 连接。') }
  if (bytes.length !== release.size || createHash('sha256').update(bytes).digest('hex') !== release.digest)
    throw Error('Music Core 校验失败，已保留当前版本。')
  const target = { id: randomUUID(), version: release.version }
  const parent = join(paths.dataRoot, 'music-core')
  mkdirSync(parent, { recursive: true })
  const staging = mkdtempSync(join(parent,'stage-'))
  try {
    writeFileSync(join(staging,'payload.whl'),bytes,{flag:'wx'})
    await run(paths.python,['-I','-B','-S','-X','utf8',unpack,staging,target.version,release.digest],
      { windowsHide:true, timeout:12000, maxBuffer:65536 })
    const count = await probe(target, staging)
    renameSync(staging,coreDir(paths.dataRoot,target))
    return {target,count}
  } catch {
    throw Error('新 Core 解包或查询自检失败，当前版本未变。')
  } finally { try { rmSync(staging,{recursive:true,force:true}) } catch {} }
}
