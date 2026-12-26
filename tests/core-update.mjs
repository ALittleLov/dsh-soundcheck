import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const dir = resolve(process.argv[2], 'lib')
const { createReference } = await import(pathToFileURL(join(dir,'core-tool.js')))
const { compare, bundled, selectRelease } = await import(pathToFileURL(join(dir,'core-update.js')))
const root = mkdtempSync(join(tmpdir(), 'sc-update-'))
const python = execFileSync(process.env.PYTHON || (process.platform === 'win32' ? 'python' : 'python3'),
  ['-c','import sys;print(sys.executable)'],{encoding:'utf8'}).trim()
const create = () => createReference(() => ({python, dataRoot:join(root,'本地 数据')}), {})
let ref = create()
async function action(name, token) {
  let result
  const route = ref.route((res, code, data) => { assert.equal(code,200); result = data })
  await route.handler({ method:name ? 'POST':'GET',url:route.path + (name?'?action='+name:''),
    headers:{'x-soundcheck-action':'music-core','x-core-offer':token} },{})
  return result
}
const readVersion = async () => JSON.parse((await ref.tool.execute({query:'切分'})).text).version
const candidate = '0.1.31'
const name = 'music_core-' + candidate + '-py3-none-any.whl'
const url = 'https://github.com/ALittleLov/music-core/releases/download/v' + candidate + '/' + name
function fixture(mode) {
  execFileSync(python,['-I','-B','-c',`
import sys,json,zipfile
from pathlib import Path
root,output,mode=Path(sys.argv[1]),sys.argv[2],sys.argv[3]
with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED) as z:
    for p in (root/'music_core').rglob('*'):
        if not p.is_file(): continue
        rel=p.relative_to(root).as_posix()
        content=p.read_bytes()
        if rel in ('music_core/__init__.py','music_core/data/manifest.json'):
            content=content.replace(b'0.1.30a1',b'0.1.31')
        if mode=='failed-probe' and rel=='music_core/__init__.py':
            content=b'raise RuntimeError("fixture")'
        z.writestr(rel,content)
    if mode=='invalid-path': z.writestr("music_core/../outside.txt","no")
    z.writestr("music_core-0.1.31.dist-info/METADATA","Name: music-core\\nVersion: 0.1.31\\n")
`,dir,join(root,name),mode])
  return readFileSync(join(root,name))
}
const original = globalThis.fetch
try {
  assert(compare('0.1.30',bundled.version)>0)
  assert(compare('0.1.100','0.1.99')>0)
  assert(compare('0.1.30a10','0.1.30a2')>0)
  const good = fixture('valid')
  let served = good, corrupt = false, downloads = 0
  const list = () => [{tag_name:'v'+candidate,draft:false,prerelease:false,assets:[{name,state:'uploaded',
    browser_download_url:url,size:served.length,digest:'sha256:'+createHash('sha256').update(served).digest('hex')}]}]
  assert.throws(()=>selectRelease([{...list()[0],draft:true}],bundled.version))
  assert.throws(()=>selectRelease([{...list()[0],prerelease:true}],bundled.version))
  const bad = list()
  bad[0].assets[0].browser_download_url='https://example.invalid/not-approved'
  assert.throws(()=>selectRelease(bad,bundled.version))
  globalThis.fetch = async u => {
    if (u === url) {
      downloads++
      return new Response(corrupt ? Buffer.alloc(served.length) : served)
    }
    assert.equal(u,'https://api.github.com/repos/ALittleLov/music-core/releases?per_page=50')
    return Response.json(list())
  }
  assert((await action('enable')).ready)
  const check = await action('check')
  assert.equal(check.latest,candidate)
  assert.equal(downloads,0)
  assert.equal((await action('install','old')).ok,false)
  assert.equal(downloads,0)
  corrupt = true
  assert.match((await action('install',check.token)).error,/校验失败/)
  assert.equal(await readVersion(),bundled.version)
  corrupt = false
  for (const mode of ['invalid-path','failed-probe']) {
    served=fixture(mode)
    assert.equal((await action('install',(await action('check')).token)).ok,false)
    assert.equal(await readVersion(),bundled.version)
  }
  served = good
  const update = async () => action('install',(await action('check')).token)
  const installed = await update()
  assert.equal(installed.version,candidate,JSON.stringify(installed))
  assert.equal(installed.previous,bundled.version)
  ref = create()
  assert.equal(await readVersion(),candidate)
  assert.equal((await action('check')).token,undefined)
  assert.equal((await action('rollback')).version,bundled.version)
  assert.equal(await readVersion(),bundled.version)
  await action('disable')
  assert.equal((await update()).enabled,false)
  assert.equal((await action('restore')).version,bundled.version)
  assert.equal((await action()).enabled,false)
  globalThis.fetch = async () => { throw Error('offline') }
  assert.equal((await action('check')).ok,false)
  assert.equal((await action('enable')).ready,true)
  assert.equal(await readVersion(),bundled.version)
  console.log('PASS update fixtures, failure retention, restart, rollback, disabled state, offline lookup')
} finally {
  globalThis.fetch = original
  rmSync(root,{recursive:true,force:true,maxRetries:3})
}
