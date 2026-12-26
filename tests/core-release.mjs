import { selectRelease, latest, bundled, prepare, coreDir } from '../lib/core-update.js'
import { execFileSync } from 'node:child_process'
import { readFileSync, mkdtempSync, rmSync } from 'node:fs'
import { join } from 'node:path'
import { tmpdir } from 'node:os'
import assert from 'node:assert/strict'

const root = mkdtempSync(join(tmpdir(),'sc-release-'))
try {
  const release = selectRelease(JSON.parse(readFileSync(process.argv[2],'utf8')), bundled.version)
  assert.equal(release.version, bundled.version)
  assert.equal(release.digest,'8e1386c1fb862e4f68c90fa175c223e9a950f4d25722075eb81d7c2a2a06e198')
  if (process.argv[3]) {
    const bytes=readFileSync(process.argv[3])
    globalThis.fetch=async url=>{assert.equal(url,release.url);return new Response(bytes)}
  } else {
    try { console.log('Public API reports', (await latest(bundled.version)).version) }
    catch { console.log('Public API unavailable. Using release metadata fetched by GitHub CLI.') }
  }
  const python = process.platform === 'win32' ? 'python' : 'python3'
  const paths={python,dataRoot:root}
  const probe=async (target,dir)=>{
    const response=JSON.parse(execFileSync(python,['-I','-B','-S','-X','utf8','lib/core-query.py',dir],
      {input:JSON.stringify('切分')+'\n',encoding:'utf8'}))
    assert.equal(response.version,target.version)
    assert.equal(response.records[0].id,'concept:syncopation')
    return response.reviewed
  }
  const {target}=await prepare(paths,release,probe)
  assert.equal(await probe(target,coreDir(root,target)),67)
  console.log('PASS published wheel, digest, extraction and live query',release.version)
} finally { rmSync(root,{recursive:true,force:true}) }
