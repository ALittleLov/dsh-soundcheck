/** dsh-soundcheck host half —— 本地音乐分析工具,音频不出本机。 */
import { createHash } from 'node:crypto'
import { spawn } from 'node:child_process'
import { existsSync, writeFileSync, mkdirSync, readFileSync, readdirSync, statSync, unlinkSync } from 'node:fs'
import { join, dirname, basename } from 'node:path'
import { homedir } from 'node:os'
import { fileURLToPath } from 'node:url'
import {
  CHECKSUMS as ENGINE_CHECKSUMS, ENGINE_VERSION, provisionEngine, probeEngine, fetchEngineManifest,
  resolveEngineLayout, sha256File,
} from './engine-installer.js'

import { createReference } from './core-tool.js'

export const name = 'dsh-soundcheck'

/**
 * 引擎默认跟着插件走:插件目录/../engine。
 * 分享出去时插件放在哪都能找到自己那份引擎;开发机上用 config.root 指回工作区。
 */
const PLUGIN_DIR = dirname(fileURLToPath(import.meta.url))
// 面板重挂载后仍能看到“正在安装”：把任务表放到模块级，overview 可读。
let engineJobStore = null
const DEFAULT_ROOT = join(PLUGIN_DIR, '..', 'engine')

/** 数据目录里是否真有分轨模型（只有一层空目录不算）。 */
function hasStemModels(p) {
  const d = join(p, 'models', 'stems')
  try {
    return existsSync(d) && readdirSync(d).some(f => f.endsWith('.onnx'))
  } catch {
    return false
  }
}

function isAsciiPath(p) { return /^[\x20-\x7e]+$/.test(String(p || '')) }
function dirWritable(p) {
  try {
    mkdirSync(p, { recursive: true })
    const probe = join(p, '.write-probe')
    writeFileSync(probe, 'x')
    unlinkSync(probe)
    return true
  } catch { return false }
}
/** Engine 运行时目录：必须为 ASCII 且可写。 */
function resolveRuntimeDir(config) {
  const candidates = [
    config?.runtimeDir,
    process.env.DSH_SOUNDCHECK_RUNTIME,
    'D:\\DSH\\soundcheck-runtime',
    join(process.env.LOCALAPPDATA || '', 'dsh-soundcheck-runtime'),
    join(process.env.ProgramData || 'C:\\ProgramData', 'dsh-soundcheck-runtime'),
  ].filter(Boolean)
  for (const c of candidates) {
    if (isAsciiPath(c) && dirWritable(c)) return c
  }
  return join(process.env.ProgramData || 'C:\\ProgramData', 'dsh-soundcheck-runtime')
}

function resolvePaths(config) {
  const root = config?.root ?? DEFAULT_ROOT
  // 用户数据目录(缓存/模型/HF 缓存)。
  // 找一个「真的装着模型」的位置：开发机上模型在插件目录的上一级，
  // 早期版本在插件根下；找不到就落到用户目录（覆盖安装不会丢）。
  const explicitDataRoot = typeof config?.dataRoot === 'string' && config.dataRoot.trim()
    ? config.dataRoot.trim()
    : null
  const legacyCandidates = [
    join(PLUGIN_DIR, '..', '..', 'dsh-soundcheck-data'),   // 开发机工作区
    join(PLUGIN_DIR, '..', 'dsh-soundcheck-data'),         // 早期版本位置
  ]
  // cconmg07
  // 1zh69csy
  const dataRoot = explicitDataRoot
    ?? legacyCandidates.find(hasStemModels)
    ?? legacyCandidates.find(p => existsSync(p))
    ?? join(homedir(), '.dsh-soundcheck-data')
  const runtimeDir = resolveRuntimeDir(config)
  const engineVenv = config?.engineVenv ?? join(runtimeDir, 'engine-venv')
  const hasEngineVenv = existsSync(join(engineVenv, 'Scripts', 'python.exe'))
  const hasLegacy = existsSync(join(root, 'venv', 'Scripts', 'python.exe'))
  // 86vj3jjt
  // s1oyz166
  const engineModule = true
  const engineResources = config?.engineResources ?? join(dataRoot, 'engine-resources')
  const legacyEngine = config?.legacyEngine ?? join(PLUGIN_DIR, '..', 'engine')
  // oxv5bx4t
  const resources = engineModule
    ? (config?.root ?? (existsSync(join(engineResources, 'yamnet.onnx')) ? engineResources : legacyEngine))
    : root
  const cacheDir = config?.cacheDir ?? join(dataRoot, 'cache', 'stems')
  const tmpDir = config?.tmpDir ?? join(runtimeDir, 'tmp')
  const hfHome = config?.hfHome ?? join(dataRoot, 'hf_home')
  return {
    root: resources,
    dataRoot,
    engineModule,
    legacyForced: false,
    runtimeDir,
    engineVenv,
    engineResources,
    legacyEngine,
    cacheDir,
    tmpDir,
    hfHome,
    python: join(engineVenv, 'Scripts', 'python.exe'),
    script: config?.scriptPath ?? join(root, 'analyze.py'),
    model: config?.modelPath ?? join(resources, 'yamnet.onnx'),
    classes: config?.classMapPath ?? join(resources, 'yamnet_class_map.csv'),
    musicnn: config?.musicnnPath ?? join(resources, 'musicnn.onnx'),
    install: {
      // ew3xap47
      runtimeDir,
      engineDist: join(runtimeDir, 'engine-dist'),
      wheel: config?.engineWheel ?? null,
      manifestUrl: config?.engineManifestUrl
        ?? 'https://github.com/ALittleLov/music-evidence-engine/releases/latest/download/engine.json',
      assets: config?.engineAssets ?? join(PLUGIN_DIR, '..', 'engine-assets'),
      findLinks: config?.findLinks,
      noIndex: config?.noIndex === true,
      pipIndexUrls: config?.pipIndexUrls ?? [null,
        'https://pypi.tuna.tsinghua.edu.cn/simple',
        'https://mirrors.aliyun.com/pypi/simple'],
      pythonPath: config?.pythonPath,
      autoInstallPython: config?.autoInstallPython,
    },
    env: {
      DSH_AUDIO_DATA_DIR: dataRoot,
      DSH_AUDIO_CACHE_DIR: cacheDir,
      DSH_AUDIO_MODEL_DIR: join(dataRoot, 'models', 'stems'),
      DSH_AUDIO_HF_HOME: hfHome,
      // 34tyu8j8
      MEE_RESOURCE_DIR: resources,
      MEE_DATA_DIR: dataRoot,
      MEE_CACHE_DIR: cacheDir,
      MEE_MODEL_DIR: join(dataRoot, 'models', 'stems'),
      MEE_HF_HOME: hfHome,
      MEE_TMP_DIR: tmpDir,
      // 系统 TEMP 可能指向不可写目录（有的机器上是 F:\WINDOWS\TEMP），
      // pip / tempfile 拿不到临时目录就直接崩。统一指到数据目录下的 tmp。
      TEMP: tmpDir,
      TMP: tmpDir,
      TMPDIR: tmpDir,
      PIP_CACHE_DIR: join(runtimeDir, 'pip-cache'),
      PIP_DISABLE_PIP_VERSION_CHECK: '1',
      // 8lbd5mad
      ...(engineModule ? { HF_HUB_OFFLINE: '1' } : {}),
    },
  }
}

/** 起一个子进程并收齐输出;超时杀掉。 */
function run(python, args, timeoutMs, extraEnv = {}, hooks = {}) {
  return new Promise(resolve => {
    let child
    try {
      child = spawn(python, args, {
        windowsHide: true,
        env: { ...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8', ...extraEnv },
      })
      // irj0uptn
      try { hooks.onSpawn?.(child) } catch { /* yok732yq*/ }
    } catch (error) {
      resolve({ ok: false, error: `SPAWN_FAILED: ${error.message}`, stdout: '', stderr: '' })
      return
    }

    let out = ''
    let err = ''
    let settled = false
    const finish = value => { if (!settled) { settled = true; clearTimeout(timer); resolve(value) } }
    const timer = setTimeout(() => {
      try { child.kill() } catch { /* already gone */ }
      finish({ ok: false, error: `TIMEOUT after ${timeoutMs}ms`, stdout: out, stderr: err })
    }, timeoutMs)

    child.stdout?.on('data', d => { out += d.toString() })
    child.stderr?.on('data', d => { err += d.toString() })
    child.on('error', e => finish({ ok: false, error: `SPAWN_FAILED: ${e.message}`, stdout: out, stderr: err }))
    child.on('close', code => finish({ ok: code === 0, code, stdout: out, stderr: err }))
  })
}

/* sx3ba25y*/
function engineArgv(paths, audio) {
  return ['-m', 'music_evidence_engine', audio]
}

/** 接受秒数或 "1:30" / "1:02:03",与 analyze.py 的 --start/--end 一致。 */
function parseTime(value) {
  if (typeof value === 'number') return Number.isFinite(value) ? value : NaN
  const s = String(value ?? '').trim()
  if (!s) return NaN
  const parts = s.split(':')
  if (parts.length > 3) return NaN
  let total = 0
  for (const p of parts) {
    const n = Number(p)
    if (!Number.isFinite(n)) return NaN
    total = total * 60 + n
  }
  return total
}

/* ───────────────── provision:把引擎装到用户机器上 ───────────────── */

/* mi8xrnpk*/
async function findPython() {
  for (const cmd of ['python', 'python3', 'py']) {
    const r = await run(cmd, ['-c', 'import sys;print("%d.%d" % sys.version_info[:2])'], 15000)
    if (!r.ok) continue
    const m = String(r.stdout).trim().match(/(\d+)\.(\d+)/)
    if (m && Number(m[1]) === 3 && Number(m[2]) >= 10) {
      return { cmd, version: `${m[1]}.${m[2]}` }
    }
  }
  return null
}

// 模型文件的 sha256，发布时写死。
// 为什么写死在代码里而不是运行时从网上下：如果哈希也从镜像站取，镜像可以连文件带哈希一起换，
// 校验就失效了。写死在代码里，镜像只能「送错货」，不能「偷换货」。
const CHECKSUMS = {
  'yamnet.onnx': '04e27fca08e7a3aea2630d1a63a51e6b437c803e0ff6e26399f80870ac251dda',
  'musicnn.onnx': 'a4d64c1dac195bdb118e789ddd38115c68028d26ad692448f5a8748e39490df6',
  'beat-this-final0.onnx': 'e5e37b7d1802895e42559c5a1ced7619b1601d257a5c8e167c9d45de37c1b078',
  'frontend.json': '7b2ba71db92b79cb33f45feb21854161de329b86a7e6ea686c3fec51ce85eb9f',
  'htdemucs_fp16weights.onnx': 'd05c269d0178d2a72ad484b10b11dd370193fc923201c3b27a99f848745db70a',
  'htdemucs_6s_fp16weights.onnx': '7ce55792e2231c93fbf92de95f5fd5b3a5e6c89f7db690dfd693e8f1dce56869',
}

/** 校验下载到的字节是否与登记一致。没登记的返回 ok（不阻断旧流程）。 */
function verifySha256(buf, name) {
  const want = CHECKSUMS[name]
  if (!want) return { ok: true }
  const got = createHash('sha256').update(buf).digest('hex')
  if (got !== want) {
    return { ok: false, error: `sha256 不匹配（期望 ${want.slice(0, 12)}… 实际 ${got.slice(0, 12)}…），文件可能被替换` }
  }
  return { ok: true }
}

/** 下载声源模型(跟随重定向,多镜像兜底)。 */
async function downloadModel(dest) {
  const urls = [
    'https://hf-mirror.com/niobures/YAMNet/resolve/main/yamnetonnx/yamnet.onnx',
    'https://huggingface.co/niobures/YAMNet/resolve/main/yamnetonnx/yamnet.onnx',
  ]
  let lastErr = ''
  for (const url of urls) {
    try {
      const res = await fetch(url, { redirect: 'follow', signal: AbortSignal.timeout(900_000) })
      if (!res.ok) { lastErr = `HTTP ${res.status}`; continue }
      const buf = Buffer.from(await res.arrayBuffer())
      // 太小说明拿到的是错误页,不是模型
      if (buf.length < 1_000_000) { lastErr = `too small: ${buf.length}B`; continue }
      const v = verifySha256(buf, basename(dest))
      if (!v.ok) {
        // 校验失败不写盘，换下一个源；全部失败后由调用方报错
        lastErr = v.error
        continue
      }
      mkdirSync(dirname(dest), { recursive: true })
      writeFileSync(dest, buf)
      return { ok: true, bytes: buf.length }
    } catch (e) {
      lastErr = e.message
    }
  }
  return { ok: false, error: lastErr }
}

/** 下载标签模型(约 3 MB)。
 *  分发包里已经带了,只有从源码/git 安装的人才会缺 —— 他们 .gitignore 挡了 *.onnx。
 *  缺失时插件照常工作,只是不输出 [标签] 行。 */
async function downloadMusicnn(dest) {
  // 固定模型资产放在 models-v1 Release;插件版本不再各自带模型
  const urls = [
    'https://github.com/ALittleLov/dsh-soundcheck/releases/download/models-v1/musicnn.onnx',
  ]
  let lastErr = ''
  for (const url of urls) {
    try {
      const res = await fetch(url, { redirect: 'follow', signal: AbortSignal.timeout(900_000) })
      if (!res.ok) { lastErr = `HTTP ${res.status}`; continue }
      const buf = Buffer.from(await res.arrayBuffer())
      // 太小说明拿到的是 404 页或 LFS 指针,不是模型
      if (buf.length < 1_000_000) { lastErr = `too small: ${buf.length}B`; continue }
      const v = verifySha256(buf, basename(dest))
      if (!v.ok) {
        // 校验失败不写盘，换下一个源；全部失败后由调用方报错
        lastErr = v.error
        continue
      }
      mkdirSync(dirname(dest), { recursive: true })
      writeFileSync(dest, buf)
      return { ok: true, bytes: buf.length }
    } catch (e) {
      lastErr = e.message
    }
  }
  return { ok: false, error: lastErr }
}

/** 下载节拍模型(78.3 MB + frontend.json 0.3 MB)。
 *  和"可选组件"不同,这个默认装:缺了它 BPM 会静默回退 librosa,
 *  0.6.6 修过的倍频问题会原样回来,而且不报错、没人知道。
 *  文件放 dataRoot/models/beat_this/,与 analyze.py 的查找路径一致。 */
async function downloadBeatThis(dir) {
  const base = 'https://github.com/ALittleLov/dsh-soundcheck/releases/download/models-v1'
  const files = [
    { name: 'beat-this-final0.onnx', min: 50_000_000 },
    { name: 'frontend.json', min: 1000 },
  ]
  let total = 0
  for (const f of files) {
    const dest = join(dir, f.name)
    if (existsSync(dest)) continue
    let lastErr = ''
    try {
      const res = await fetch(`${base}/${f.name}`, { redirect: 'follow' })
      if (!res.ok) {
        lastErr = `HTTP ${res.status}`
      } else {
        const buf = Buffer.from(await res.arrayBuffer())
        if (buf.length < f.min) {
          lastErr = `too small: ${buf.length}B`
        } else if (!verifySha256(buf, f.name).ok) {
          lastErr = verifySha256(buf, f.name).error
        } else {
          mkdirSync(dir, { recursive: true })
          writeFileSync(dest, buf)
          total += buf.length
          continue
        }
      }
    } catch (e) {
      lastErr = e.message
    }
    return { ok: false, error: `${f.name} 下载失败:${lastErr}` }
  }
  return { ok: true, bytes: total }
}

/** 下载分轨模型(htdemucs 4-stem 或 6-stem,fp16 权重,各约 150 MB)。
 *  只有用户明确要分轨时才下 —— 默认安装不占这 150 MB。 */
async function downloadStemModel(dest, sixs) {
  const urls = sixs
    ? [
      // 固定模型资产:models-v1 Release(不随插件版本变化) → hf-mirror 兜底
      'https://github.com/ALittleLov/dsh-soundcheck/releases/download/models-v1/htdemucs_6s_fp16weights.onnx',
      'https://hf-mirror.com/StemSplitio/htdemucs-6s-onnx/resolve/main/htdemucs_6s_fp16weights.onnx',
    ]
    : [
      // 固定模型资产:models-v1 Release(不随插件版本变化) → hf-mirror 兜底
      'https://github.com/ALittleLov/dsh-soundcheck/releases/download/models-v1/htdemucs_fp16weights.onnx',
      'https://hf-mirror.com/StemSplitio/htdemucs-onnx/resolve/main/htdemucs_fp16weights.onnx',
    ]
  let lastErr = ''
  for (const url of urls) {
    try {
      const res = await fetch(url, { redirect: 'follow', signal: AbortSignal.timeout(900_000) })
      if (!res.ok) { lastErr = `HTTP ${res.status}`; continue }
      const buf = Buffer.from(await res.arrayBuffer())
      // 50 MB 以下说明拿到的是错误页,不是模型
      if (buf.length < 50_000_000) { lastErr = `too small: ${buf.length}B`; continue }
      const v = verifySha256(buf, basename(dest))
      if (!v.ok) { lastErr = v.error; continue }
      mkdirSync(dirname(dest), { recursive: true })
      writeFileSync(dest, buf)
      return { ok: true, bytes: buf.length }
    } catch (e) {
      lastErr = e.message
    }
  }
  return { ok: false, error: lastErr }
}

/* ───────────────── 两个分析工具共用的执行体 ───────────────── */

const READ_RULES = `How to read the output:
- Evidence tiers (classify every line before you relay it):
  A) MEASURED — duration, BPM, RMS/peak/LUFS, onset density, block energy, band dB/pp,
     spectral centroid. Report as fact.
  B) CONDITIONAL — key/mode (Western templates only), chord roots (root-level only),
     stem ratios and the vocals verdict (bleed), pitch (needs clean stems), ASR language,
     and [结构] acoustic-change segments (content-based detection, ≈3 s tolerance; strong
     boundaries are more reliable than weak ones).
     Report the number WITH its precondition; when the tool itself says the precondition
     failed, treat that line as unknown rather than repeating it as a conclusion.
- [结构] is ACOUSTIC-CHANGE segmentation, NOT functional sectioning. It marks where the
  measured sound state changes; it does not identify verse/chorus/bridge/intro. Never turn
  a boundary count or a novelty peak into a section label. If adjacent segments show
  continuous singing or instrumental activity, describe that continuity with evidence
  (energy/onset/vocal measurements); if there is no evidence for a higher-level change,
  say the continuity is unclear. Keep unknown as unknown.
  C) INFERRED / PROXY — [四维], [状态], [乐器], [钩子], [标签], and the ACTION words in
     [时间线]. Keep the tool's hedge (推测/可能/候选) in your own wording; never restate
     one of these as a measurement.
  D) UNKNOWN — a section the tool stayed silent about means "could not determine", NOT
     "does not exist". Silence is not a negative result.
- The [读法] line near the top restates this table in one line; follow it.
- If a call returns ENGINE_NOT_INSTALLED, the engine is not set up yet. Tell the user that
  /audio-install does it in one step (~570 MB, a few minutes) — or, if the user asks you to
  handle it, call audio_provision yourself and then retry. Never walk them through pip.
- Default text output is a VERDICT ([判断]) followed by [依据] (the numbers behind it),
  [可信] (how far each method applies) and [听不到] (what this tool cannot hear).
  Lead with the verdict. Quote [依据] only when the user asks "why" or "how sure".
- NEVER copy numbers from [依据] into your reply. That block is for your own verification,
  not for forwarding. Say "推得很满,只剩一点余量" — not "-14.4 dBFS". Say "偏快" — not
  "161 拍". The only measurements you may repeat are timestamps and duration, because they
  point at something the user can relisten to. If the user explicitly asks for the numbers,
  then give them.
- [可信] below 0.45 means that method does not apply to this audio (e.g. non-Western
  scales) and must not be quoted as fact.
- [听写] is machine transcription, CANDIDATES only. Expect wrong characters; repeated
  lines are often the only reliable part. If it says "本曲没有可用的歌词段", do not
  conclude the song is instrumental — check the [分轨] vocals share first; if vocals are
  present, say the lyrics could not be made out (possibly foreign-language, chanting or
  vocalising) rather than inventing Chinese words. Never translate non-Chinese
  vocalising into Chinese — give an approximate transliteration ("shai-lu-way",
  "om banza…") and say it is a SOUND, not a meaning.
- Chord information is ROOT-LEVEL CANDIDATES only, never a progression; 7th/sus/inversion
  details are collapsed because a full mix cannot resolve them.
- Sound-source labels are weak evidence (scores around 0.01–0.03). Emotion and genre labels
  are filtered out; instrument and region hints are still only a direction, not a fact.
- Nothing is source-separated: all values come from the full mix and cannot be attributed
  to a single instrument.
- Genre is an inference, not a measured property. When asked, give ONE primary hypothesis at
  the most specific level the evidence supports.
  Evidence rules: never pick a genre solely because it has the highest tag score;
  model tags are predictions, not calibrated probabilities of mutually exclusive genres;
  treat tags as cross-checks, not as the source of the answer; multiple tags from the SAME
  model are one piece of evidence, not several; tempo/key/energy/onset density give context,
  but none of them alone identifies a genre.
  Decision rules: if different kinds of evidence point to the same broad genre, name it and
  state the strongest cue; if the tags conflict with the musical evidence, prefer a broader
  category instead of following the top tag; if the evidence only supports a broad genre,
  name that and stop; if it supports nothing reliable, say so rather than inventing a name.
  Never quote tag scores as the answer. Never state a genre as if it were a measurement.
- Be decisive. Lead with the most likely answer in a plain declarative sentence, then a
  confidence level (high / medium / low) and the one caveat that matters. When the evidence is
  partial, name WHICH layer is uncertain — do not hedge every sentence or retreat into raw
  numbers. A wrong guess you own is more useful than a correct non-answer.
- Guessing is allowed and expected — a multimodal model that actually hears the file guesses
  too, and gets things wrong. The cost of a clearly-labelled wrong guess is low; the cost of a
  non-answer is high. So: give ONE answer, not three maybes; attach confidence; and add one
  falsifier ("if it is X instead, you would hear …") so the user can check it in one listen.
  When the user corrects you, accept it and move on — no defending, no re-hedging.
  The hard floor never moves: never invent a measurement, never dress inference as measurement,
  never put a guessed number where the tool actually measured something.
- Talk about the MUSIC, not the machinery. Do not name the tool's internal sections
  ([判断]/[FIT]/[依据]), the model behind sound-source hints, or confidence
  decimals, unless the user asks how it works. Say "人声像在垫底", not "Choir 0.021".
- 回答纪律（红线，中文场景尤其容易踩）:
  · 段落名称 ≠ 段落角色：说「这段人声消失、器乐主导」，不说「这是副歌」。
  · 测量与推断分离：每个结论都要能回溯到一项测量。说「听着像 X」（带依据），
    不说「检测到 X」。找不到依据就不写。
  · 听不到的维度不描述（气声、真假音、压缩、声场）：用可测事实替代，
    如人声能量占比、起音密度。
  · 不把归因推给音源质量：ASR 置信度低可能是自语/吟唱，不一定是录音差。
  · 文件名和元数据不是测量：标题、标签、封面都可能过时或错，要判断里面有什么，去测。`

const DESCRIPTION = `Analyze a whole local audio file and return a short, human-readable verdict.

Use this when the user asks "how is this song", "what kind of track is this", or about its
structure, tempo, key, loudness, or where it changes. The tool measures the mix, then writes
the verdict in plain language: duration, tempo (and whether two metrical levels exist), key,
how hot it is, where the arrangement is fullest, the biggest contrast, and how it ends.

Text mode returns:
  [读法]   one-line key to the evidence tiers below
  [判断]   the verdict (read this first, and relay its substance rather than the raw numbers)
  [状态]/[四维]   inferred one-liners (arousal; brightness/speed/weight/warmth) — guesses,
    not measurements; keep the "推测" hedge
  [依据]   the few measurements behind the verdict
  [可信]   how far each method applies (0-1)
  [分轨]/[结构]/[时间线]/[钩子]/[乐器]/[标签]/[听写]   optional sections, present only when data
    exists; see the evidence tiers in READ_RULES for how far to trust each
  [听不到] what the tool genuinely cannot hear

The [结构] section (whole-file analysis only) lists acoustic-change segments: the boundary
times on one line, then each segment's length/energy/onset density in --detail ([STRUCT] +
[FORM]). These are measured changes in sound state (mel-spectrogram novelty + persistence,
≈3 s tolerance), NOT verse/chorus/bridge. "strong" boundaries are more reliable than weak
ones. Never name a section function from boundary count or novelty peaks; if adjacent
segments show continuous singing/instrumental activity, describe the continuity with
evidence rather than inventing a section change.

The [时间线] section (when present) may end an event with band deltas like "B1 -9dB/-43pp".
B1..B6 = 30–120 / 120–300 / 300–800 / 800–2000 / 2000–5000 / 5000–12000 Hz.
dB = that band's absolute energy change; pp = its share of the mix in percentage points.
Negative pp with positive dB means the band did NOT drop — other layers grew faster.
Never turn a band id into an instrument name: this measures spectral distribution, not who plays.

Options:
- preview=true returns a FAST OVERVIEW (6–40 s): auto-picks the loudest+densest segment
  from the audio data (length determined by the song, not a fixed window), reports
  duration/BPM/key/loudness for that segment. ~8 s, no stems and no ASR. Add
  preview_asr='tiny'|'base'|'small' to also get a short lyric snippet from that
  segment (may be absent if it is instrumental) — that costs ~+17 s. Use it when the
  user wants a quick sense of a song before committing to a full run.
- detail=true returns the full measurement dump ([FIT], per-block energy, chord skeleton,
  sound sources). Use it only when the user asks for the raw data or wants a deep dive.
- format=json returns everything structured (~2.6k tokens); brief=true returns only
  conclusion-level fields (~130 tokens).
- stems='4s' or '6s' (optional component) splits the mix and adds a [分轨] line:
  each stem's share plus a vocals verdict (有人声 / 纯器乐 / 人声很轻).
  '4s' = vocals/drums/bass/other; '6s' also separates guitar and piano.
  Use it when the user asks about specific parts ("does it have vocals", "how is
  the guitar", "what instruments"), not for pure parameter questions (duration,
  tempo, key). First run on a song takes ~60-90 s on CPU; results are cached,
  so later questions about the same file return instantly. If the component is
  missing the tool returns STEMS_NOT_INSTALLED and states the download size —
  never install it without telling the user.
- asr='tiny'|'base'|'small' (optional component) transcribes lyrics: it separates the
  vocals, runs Whisper, and adds a [听写] section listing only the lines it is fairly
  sure about. Treat every line as a CANDIDATE — wrong characters are normal. If it
  says "本曲没有可用的歌词段", say you could not make out the lyrics; do not fill them
  in. Use it when the user asks what a song is about or what the lyrics say. First
  run ~90–120 s plus a 75–460 MB model download.

Setup: if the engine is not installed, the user can run /audio-install in DSH (one command,
~570 MB) and check /audio-status. You can also call audio_provision for them when asked.

${READ_RULES}`

const SECTION_DESCRIPTION = `Analyze ONE time range of a local audio file (e.g. 1:30–2:10).

Use this when the user points at a specific moment — "what happens at 2:40", "compare
the intro and the chorus", "is this part louder/denser" — instead of re-analyzing the
whole track. It runs the same measurements as audio_analyze but only on [start, end],
and reports all timestamps as absolute positions in the file.

Returns the same verdict format as audio_analyze ([判断]/[依据]/[可信]/[听不到]) with a
[SCOPE] header naming the range. detail=true gives the full measurement dump.

Caveats specific to sections:
- All statistics come from the slice only, so short ranges are noisier.
- BPM on a range under ~90 s can lock onto a different metrical level. The output warns
  about this; never present it as the tempo of the whole track.

${READ_RULES}`

const BANDS_DESCRIPTION = `Internal diagnostic: split the spectrum into 5 bands and measure, per band,
how much energy it carries, how often it hits, and how regular those hits are
(cv = coefficient of variation of the gaps; < 0.5 = steady, > 1 = scattered).

Use it when the normal verdict is not enough to decide — e.g. "is this music or a field
recording", "is there really a shaker/hi-hat layer", "which band dominates". BPM/key/chords
are meaningless on non-music audio; this tool helps you tell that apart.

Output is for YOUR reasoning, not for the user: relay the conclusion ("there is a steady
high-frequency tick layer"), not the raw numbers.`

/** 校验公共前置条件;返回 null 表示可以继续。 */
function preflight(paths, audio) {
  if (!audio) return 'ERROR: path is required'
  if (!existsSync(audio)) return `ERROR: file not found: ${audio}`
  if (!engineReady(paths)) {
    // 不在分析时偷偷装依赖 —— 装什么、装多大,得让用户先知道。
    return paths.engineModule
      ? 'ENGINE_NOT_INSTALLED: 独立 Engine venv/包/基础模型未就绪。'
        + '请在 DSH 里运行 /audio-install（安装阶段需联网），或运行 audio_provision 修复。'
      : 'ENGINE_NOT_INSTALLED: 本地分析引擎还没装。'
        + '请用户在 DSH 里运行 /audio-install(约 570 MB、几分钟),'
        + '或者明确让助手帮他装;装好后再重试这次分析。'
  }
  return null
}

/* 0ubocmic*/
function installedPackageVersion(venv) {
  const sitePackages = join(venv, 'Lib', 'site-packages')
  try {
    const dir = readdirSync(sitePackages)
      .find(n => n.startsWith('music_evidence_engine-') && n.endsWith('.dist-info'))
    if (!dir) return null
    const meta = readFileSync(join(sitePackages, dir, 'METADATA'), 'utf8')
    const m = meta.match(/^Version:\s*(.+)$/m)
    return m ? m[1].trim() : null
  } catch {
    return null
  }
}

function fileMatchesChecksum(path, name) {
  const want = ENGINE_CHECKSUMS[name]
  if (!want) return true
  try { return sha256File(path) === want } catch { return false }
}

/* dxc208jk
 * enjbd2a7*/
function engineReady(paths) {
  if (!paths.engineModule) return existsSync(paths.python) && existsSync(paths.script)
  const venv = paths.engineVenv
  const sitePackages = join(venv, 'Lib', 'site-packages')
  const expectedVersion = readEngineManifestCache(paths)?.version || installedPackageVersion(venv) || ENGINE_VERSION
  let markerOk = false
  try {
    markerOk = readFileSync(join(venv, '.mee-version'), 'utf8').trim() === expectedVersion
  } catch { markerOk = false }
  return markerOk
    && installedPackageVersion(venv) === expectedVersion
    && existsSync(paths.python)
    && existsSync(join(sitePackages, 'music_evidence_engine'))
    && existsSync(join(sitePackages, 'librosa'))
    && existsSync(join(sitePackages, 'onnxruntime'))
    && fileMatchesChecksum(join(paths.engineResources, 'yamnet.onnx'), 'yamnet.onnx')
    && fileMatchesChecksum(join(paths.engineResources, 'yamnet_class_map.csv'), 'yamnet_class_map.csv')
    && fileMatchesChecksum(join(paths.dataRoot, 'models', 'beat_this', 'beat-this-final0.onnx'), 'beat-this-final0.onnx')
    && fileMatchesChecksum(join(paths.dataRoot, 'models', 'beat_this', 'frontend.json'), 'frontend.json')
}

/** /audio-status 用:把当前安装状态说清楚。 */
function statusText(paths) {
  const mark = join(paths.root, '.provisioned')
  const lines = [
    engineReady(paths) ? '引擎: 已安装 ✅' : '引擎: 未安装 ❌',
    `  目录: ${paths.root}`,
    `  Engine venv: ${paths.engineModule ? paths.engineVenv : join(paths.root, 'venv')}`,
    `  资源目录: ${paths.root}`,
    `  Python 环境: ${existsSync(paths.python) ? '有' : '没有'}`,
    `  分析入口: ${paths.engineModule
      ? 'python -m music_evidence_engine'
      : (existsSync(paths.script) ? 'analyze.py' : '没有')}`,
    `  声源模型: ${existsSync(paths.model) ? '已下载 (16 MB)' : '未下载 (安装时自动下)'}`,
    `  标签模型: ${existsSync(paths.musicnn) ? '有 (3 MB)' : '缺失 — 不影响主功能,但 [标签] 行不会出现'}`,
    `  节拍模型: ${existsSync(join(paths.dataRoot, 'models', 'beat_this', 'beat-this-final0.onnx'))
      ? '有 (78 MB) — BPM 用新算法'
      : '缺失 — BPM 会回退到 librosa(旧算法,可能锁错倍频);重跑 /audio-install 可补'}`,
  ]
  if (existsSync(mark)) {
    try {
      lines.push(`  安装标记: ${String(readFileSync(mark, 'utf8')).slice(0, 24)}`)
    } catch { /* 读不到就算了 */ }
  }
  if (!engineReady(paths)) {
    lines.push('', '运行 /audio-install 安装独立 Engine(约 600 MB;安装阶段需联网)。')
  }
  return lines.join('\n')
}

/** 自检：把「为什么不能用」一次说清，别让用户挨个猜。
 * gwlwff2y*/
/* 5b9fuidn*/
async function doctorModule(paths) {
  const layout = resolveEngineLayout({
    dataRoot: paths.dataRoot,
    engineVenv: paths.engineVenv,
    engineResources: paths.engineResources,
    legacyEngine: paths.legacyEngine,
    engineWheel: paths.install?.wheel,
    env: paths.env,
    runtimeDir: paths.install?.runtimeDir,
    engineDist: paths.install?.engineDist,
    findLinks: paths.install?.findLinks,
    noIndex: paths.install?.noIndex,
    pipIndexUrls: paths.install?.pipIndexUrls,
  })
  let p = await probeEngine(layout)
  const out = []
  let ver = ''
  try { ver = JSON.parse(readFileSync(join(PLUGIN_DIR, '..', 'package.json'), 'utf8')).version } catch { /* ywoki87w*/ }
  out.push(`dsh-soundcheck ${ver || '?'}`)
  out.push(p.ok ? `✓ Engine：${p.engine ?? '?'}（python -m music_evidence_engine；Python ${p.version ?? '?'}）` : '✗ Engine：未就绪')
  out.push(`  venv：${paths.engineVenv}`)
  out.push(`  资源目录：${paths.engineResources}`)
  for (const [k, v] of Object.entries(p.deps ?? {})) out.push(`${v ? '✓' : '✗'} 依赖 ${k}`)
  for (const [k, v] of Object.entries(p.models ?? {})) out.push(`${v ? '✓' : '✗'} 模型 ${k}`)
  out.push(`${p.components?.stems ? '✓' : '✗'} 分轨组件`)
  out.push(`${p.components?.asr ? '✓' : '✗'} 听写组件`)
  if (p.ok && !p.components?.stems) {
    out.push('', '默认组件未安装（音轨分离 4 轨），正在自动补齐……')
    const r = await provision(paths, { stems: '4s' })
    out.push(r.ok ? '✓ 自动补装完成。' : `✗ 自动补装失败：${String(r.text ?? '').slice(0, 300)}`)
    p = await probeEngine(layout)
    out.push(`${p.components?.stems ? '✓' : '✗'} 分轨组件（补装后）`)
  }
  const missingOptional = []
  if (!p.components?.stems) missingOptional.push('分轨')
  if (!p.components?.asr) missingOptional.push('听写')
  if (p.errors?.length) out.push('', '问题：' + p.errors.join('；'))
  out.push('', !p.ok
    ? '运行 /audio-install 修复；或查看上方 ✗ 项。'
    : missingOptional.length
      ? `核心分析正常；可选组件未装：${missingOptional.join('、')}（设置 → 音频分析 → 按需功能 → 安装）`
      : '全部正常。')
  return out.join('\n')
}

async function doctorText(paths) {
  if (paths.engineModule) return doctorModule(paths)
  const out = []
  const ok = s => out.push('✓ ' + s)
  const bad = s => out.push('✗ ' + s)

  let ver = ''
  try { ver = JSON.parse(readFileSync(join(PLUGIN_DIR, '..', 'package.json'), 'utf8')).version } catch { /* 读不到 */ }
  out.push(`dsh-soundcheck ${ver || '?'}`)

  if (engineReady(paths)) ok(`引擎：${paths.root}${paths.engineModule ? '（python -m music_evidence_engine）' : ''}`)
  else bad(`引擎缺失：${paths.root}（运行 /audio-install）`)

  if (existsSync(paths.python)) {
    const py = await run(paths.python, ['-c', 'import sys;print("%d.%d.%d" % sys.version_info[:3])'], 20000, paths.env)
    py.ok ? ok(`Python ${String(py.stdout).trim()}`) : bad(`Python 起不来：${(py.stderr || py.error || '').slice(0, 120)}`)
  }

  // 临时目录 —— 本机踩过：系统 TEMP 指向不可写目录，pip 直接崩
  const tmp = paths.env.TEMP
  try {
    mkdirSync(tmp, { recursive: true })
    const probe = join(tmp, '.doctor-probe')
    writeFileSync(probe, 'ok')
    unlinkSync(probe)
    ok(`临时目录可写：${tmp}`)
  } catch (e) {
    bad(`临时目录不可写：${tmp}（${String(e?.message ?? e).slice(0, 100)}）`)
  }

  if (existsSync(paths.python)) {
    const pip = await run(paths.python, ['-m', 'pip', '--version'], 60000, paths.env)
    if (pip.ok) ok(`pip：${String(pip.stdout).trim().split(/\s+/)[1] || '可用'}`)
    else bad('pip 不可用（组件装不上）')
  }

  // 模型文件（大小做下限，被截断的下载能看出来）
  const models = [
    [paths.model, '声源模型', 10e6],
    [paths.musicnn, '标签模型', 2e6],
    [join(paths.dataRoot, 'models', 'beat_this', 'beat-this-final0.onnx'), '节拍模型', 50e6],
  ]
  for (const [p, name, min] of models) {
    try {
      const sz = statSync(p).size
      if (sz >= min) ok(`${name}：${(sz / 1048576).toFixed(0)} MB`)
      else bad(`${name}：文件不完整（${(sz / 1048576).toFixed(1)} MB），重跑 /audio-install`)
    } catch {
      bad(`${name}：缺失（重跑 /audio-install）`)
    }
  }

  // 组件
  const stemsDir = join(paths.dataRoot, 'models', 'stems')
  const hasStemModel = ['htdemucs_fp16weights.onnx', 'htdemucs_6s_fp16weights.onnx']
    .some(f => existsSync(join(stemsDir, f)))
  const demucs = await run(paths.python, ['-c', 'import demucs_onnx'], 30000, paths.env)
  ;(hasStemModel && demucs.ok)
    ? ok('分轨组件：可用')
    : bad(`分轨组件：${hasStemModel ? '依赖缺失' : '未装'}（设置 → 音频分析 → 安装）`)

  const asr = await run(paths.python, ['-c', 'import faster_whisper'], 30000, paths.env)
  asr.ok ? ok('听写组件：可用') : bad('听写组件：未装（设置 → 音频分析 → 安装）')
  if (!(hasStemModel && demucs.ok) && engineReady(paths)) {
    out.push('', '默认组件未安装（音轨分离 4 轨），正在自动补齐……')
    const r = await provision(paths, { stems: '4s' })
    out.push(r.ok ? '✓ 自动补装完成。' : `✗ 自动补装失败：${String(r.text ?? '').slice(0, 300)}`)
  }

  ok(`数据目录：${paths.dataRoot}`)
  const failed = out.filter(l => l.startsWith('✗')).length
  out.push('', failed === 0 ? '全部正常。' : `有 ${failed} 项需要处理，见上。`)
  return out.join('\n')
}

/** 面板用的状态总览（每次请求现查；面板是低频操作，慢一点好过读到旧数据）。 */
/* lkahba7j*/
function compareVersions(a, b) {
  const pa = String(a || '').split('.').map(n => parseInt(n, 10) || 0)
  const pb = String(b || '').split('.').map(n => parseInt(n, 10) || 0)
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
    const x = pa[i] || 0, y = pb[i] || 0
    if (x !== y) return x > y ? 1 : -1
  }
  return 0
}

async function refreshManifest(layout) {
  const got = await fetchEngineManifest(layout)
  return got.ok ? got.manifest : null
}

function readEngineManifestCache(paths) {
  try {
    const dir = paths.install?.runtimeDir || process.env.DSH_SOUNDCHECK_RUNTIME || 'D:\\DSH\\soundcheck-runtime'
    return JSON.parse(readFileSync(join(dir, 'engine.json'), 'utf8'))
  } catch { return null }
}

async function overviewModule(paths) {
  let manifest = readEngineManifestCache(paths)
  const layout = resolveEngineLayout({
    dataRoot: paths.dataRoot,
    engineVenv: paths.engineVenv,
    engineResources: paths.engineResources,
    legacyEngine: paths.legacyEngine,
    engineWheel: paths.install?.wheel,
    env: paths.env,
    runtimeDir: paths.install?.runtimeDir,
    engineDist: paths.install?.engineDist,
    findLinks: paths.install?.findLinks,
    noIndex: paths.install?.noIndex,
    pipIndexUrls: paths.install?.pipIndexUrls,
  })
  if (manifest && manifest.version) layout.expectedVersion = manifest.version
  const p = await probeEngine(layout)
  let version = ''
  try { version = JSON.parse(readFileSync(join(PLUGIN_DIR, '..', 'package.json'), 'utf8')).version } catch { /* bnwayy8i*/ }
  let temp = false
  try {
    mkdirSync(paths.env.TEMP, { recursive: true })
    writeFileSync(join(paths.env.TEMP, '.probe'), 'x')
    unlinkSync(join(paths.env.TEMP, '.probe'))
    temp = true
  } catch { /* 172u7995*/ }
  const sizeMb = p => {
    try { return +(statSync(p).size / 1048576).toFixed(1) } catch { return 0 }
  }
  const modelPaths = {
    'yamnet.onnx': join(paths.engineResources, 'yamnet.onnx'),
    'musicnn.onnx': join(paths.engineResources, 'musicnn.onnx'),
    'yamnet_class_map.csv': join(paths.engineResources, 'yamnet_class_map.csv'),
    beat_this: join(paths.dataRoot, 'models', 'beat_this', 'beat-this-final0.onnx'),
    stems: join(paths.dataRoot, 'models', 'stems', 'htdemucs_fp16weights.onnx'),
  }
  return {
    version,
    // pyy8jhv7
    engine: p.ok,
    engineState: (() => {
      const installed = p.engine
      const latest = manifest?.version ?? null
      if (!installed) return 'not_installed'
      if (!p.ok) return 'broken'
      if (latest && compareVersions(latest, installed) > 0) return 'update_available'
      return 'ready'
    })(),
    engineVersion: p.engine,
    expectedVersion: manifest?.version ?? ENGINE_VERSION,
    latestVersion: manifest?.version ?? null,
    engineApi: manifest?.engine_api ?? null,
    updateAvailable: !!(manifest?.version && p.engine && compareVersions(manifest.version, p.engine) > 0),
    groups: {
      runtime: [{ name: 'Python', ok: !!p.version, value: p.version || '—' }, { name: 'Engine', ok: p.engine !== null, value: p.engine || '—' }],
      deps: Object.entries(p.deps ?? {}).filter(([n]) => ['librosa','onnxruntime','soundfile','soxr'].includes(n)).map(([name, ok]) => ({ name, ok })),
      models: Object.entries(p.models ?? {}).filter(([n]) => ['yamnet.onnx','yamnet_class_map.csv','beat_this','frontend.json'].includes(n)).map(([name, ok]) => ({ name, ok, size_mb: sizeMb(modelPaths[name] ?? '') })),
    },
    versionMatch: p.version_match === true,
    activeJobs: (() => {
      const out = { engine: null, check: null }
      if (!engineJobStore) return out
      for (const [id, j] of engineJobStore) {
        if (j.status !== 'running') continue
        out[j.kind === 'check-update' ? 'check' : 'engine'] = { id, kind: j.kind, status: j.status, startedAt: j.startedAt || 0 }
      }
      return out
    })(),
    recentJobs: (() => {
      const out = { engine: null, check: null }
      if (!engineJobStore) return out
      for (const [id, j] of engineJobStore) {
        if (j.status === 'running') continue
        const ch = j.kind === 'check-update' ? 'check' : 'engine'
        const prev = out[ch]
        if (!prev || (j.updatedAt || 0) > (prev.updatedAt || 0)) out[ch] = { id, kind: j.kind, status: j.status, error: j.error || null, updatedAt: j.updatedAt || 0 }
      }
      return out
    })(),
    python: p.version,
    temp,
    deps: p.deps,
    models: Object.entries(p.models ?? {}).map(([name, ok]) => ({
      name,
      ok,
      size_mb: name === 'asr_model' ? 0 : sizeMb(modelPaths[name] ?? ''),
    })),
    components: p.components,
    venvDir: paths.engineVenv,
    dataRoot: paths.dataRoot,
    root: paths.engineResources,
    errors: p.errors,
  }
}

async function overview(paths) {
  if (paths.engineModule) return overviewModule(paths)
  const out = {
    version: '', engine: false, python: null, temp: false, deps: {},
    models: [], components: {}, dataRoot: paths.dataRoot, root: paths.root,
  }
  try {
    out.version = JSON.parse(readFileSync(join(PLUGIN_DIR, '..', 'package.json'), 'utf8')).version
  } catch { /* 读不到就不显示 */ }
  out.engine = engineReady(paths)

  if (out.engine) {
    const r = await run(paths.python, ['-c', 'import sys;print("%d.%d.%d" % sys.version_info[:3])'], 15000, paths.env)
    if (r.ok) out.python = String(r.stdout).trim()
  }

  try {
    mkdirSync(paths.env.TEMP, { recursive: true })
    writeFileSync(join(paths.env.TEMP, '.probe'), 'x')
    unlinkSync(join(paths.env.TEMP, '.probe'))
    out.temp = true
  } catch {
    out.temp = false
  }

  if (out.engine) {
    const code = 'import importlib.util as u, json; print(json.dumps({m: bool(u.find_spec(m)) for m in '
      + '["librosa","onnxruntime","demucs_onnx","faster_whisper","soundfile","soxr"]}))'
    const r = await run(paths.python, ['-c', code], 30000, paths.env)
    if (r.ok) {
      try { out.deps = JSON.parse(String(r.stdout).trim()) } catch { /* 解析失败就空着 */ }
    }
  }

  for (const [p, name, min] of [
    [paths.model, '声源模型', 10e6],
    [paths.musicnn, '标签模型', 2e6],
    [join(paths.dataRoot, 'models', 'beat_this', 'beat-this-final0.onnx'), '节拍模型', 50e6],
  ]) {
    let size = 0
    try { size = statSync(p).size } catch { /* 缺失 */ }
    out.models.push({ name, ok: size >= min, size_mb: size ? +(size / 1048576).toFixed(1) : 0 })
  }

  const stemsDir = join(paths.dataRoot, 'models', 'stems')
  out.components.stems = out.deps.demucs_onnx === true
    && ['htdemucs_fp16weights.onnx', 'htdemucs_6s_fp16weights.onnx']
      .some(f => existsSync(join(stemsDir, f)))
  out.components.asr = out.deps.faster_whisper === true
  return out
}

/** 装分轨组件（demucs-onnx + 模型）。issue #2：单独抽出来，短路分支也能补装。
 *  模型放 dataRoot，和 analyze.py 的 DSH_AUDIO_MODEL_DIR 一致。 */
async function installStems(paths, sixs, mirrors) {
  const stemsDir = join(paths.dataRoot, 'models', 'stems')
  const modelFile = join(stemsDir, sixs
    ? 'htdemucs_6s_fp16weights.onnx'
    : 'htdemucs_fp16weights.onnx')
  let deps = null
  let lastErr = ''
  for (const mirror of mirrors) {
    const args = ['-m', 'pip', 'install', '--quiet', '--disable-pip-version-check',
      'demucs-onnx', 'soundfile', 'soxr']
    if (mirror) args.push('-i', mirror)
    const r = await run(paths.python, args, 900_000, paths.env)
    if (r.ok) { deps = r; break }
    lastErr = (r.stderr || r.error || `exit ${r.code}`).slice(0, 240)
  }
  if (!deps) {
    return {
      ok: false,
      text: `分轨组件安装失败(demucs-onnx): ${lastErr}\n`
        + `（python: ${paths.python}）`,
    }
  }
  if (existsSync(modelFile)) return { ok: true, text: '分轨组件已装，模型已存在' }
  const dl = await downloadStemModel(modelFile, sixs)
  if (!dl.ok) return { ok: false, text: `分轨模型下载失败:${String(dl.error).slice(0, 80)}` }
  return { ok: true, text: `分轨组件已装，模型 ${(dl.bytes / 1048576).toFixed(0)} MB${sixs ? '(6-stem)' : '(4-stem)'}` }
}

/** 装歌词听写组件（faster-whisper + Whisper 模型）。 */
async function installAsr(paths, asrModel, mirrors) {
  let deps = null
  for (const mirror of mirrors) {
    const args = ['-m', 'pip', 'install', '--quiet', '--disable-pip-version-check',
      'faster-whisper']
    if (mirror) args.push('-i', mirror)
    const r = await run(paths.python, args, 900_000, paths.env)
    if (r.ok) { deps = r; break }
  }
  if (!deps) return { ok: false, text: '歌词听写组件安装失败(faster-whisper)' }
  const whisperDir = join(paths.dataRoot, 'whisper').replace(/\\/g, '/')
  const py = 'from faster_whisper import WhisperModel; '
    + `WhisperModel(${JSON.stringify(asrModel)}, download_root=${JSON.stringify(whisperDir)})`
  const dl = await run(paths.python, ['-c', py], 900_000, {
    ...paths.env,
    HF_ENDPOINT: 'https://hf-mirror.com',
    HF_HUB_DISABLE_XET: '1',
  })
  return dl.ok
    ? { ok: true, text: `歌词听写组件已装，Whisper ${asrModel} 模型已下` }
    : { ok: true, text: `歌词听写组件已装，但 Whisper 模型未下(${String(dl.stderr || dl.error || '').slice(0, 60)})——首次 --asr 时会再试` }
}

/* vzxz57yo*/
async function readModelsDoc(manifest, runtimeDir) {
  try {
    if (!manifest || !manifest.models) return null
    const uri = String(manifest.models)
    if (/^https?:/i.test(uri)) {
      const dir = runtimeDir || process.env.DSH_SOUNDCHECK_RUNTIME || 'D:\\DSH\\soundcheck-runtime'
      const cache = join(dir, 'models.json')
      try {
        const cached = JSON.parse(readFileSync(cache, 'utf8'))
        if (cached && cached.engine_version === manifest.version) return cached
      } catch {}
      try {
        const res = await fetch(uri, { redirect: 'follow', signal: AbortSignal.timeout(60000) })
        if (!res.ok) return null
        const text = await res.text()
        const doc = JSON.parse(text)
        try { mkdirSync(dir, { recursive: true }); writeFileSync(cache, text) } catch {}
        return doc
      } catch { return null }
    }
    const path = uri.startsWith('file:') ? fileURLToPath(uri) : uri
    return JSON.parse(readFileSync(path, 'utf8'))
  } catch { return null }
}

async function provision(paths, opts = {}) {
  if (!paths.legacyForced) {
    const manifest = readEngineManifestCache(paths)
    const modelsDoc = await readModelsDoc(manifest, paths.install?.runtimeDir)
    const layout = resolveEngineLayout({
      dataRoot: paths.dataRoot,
      engineVenv: paths.engineVenv,
      engineResources: paths.engineResources,
      legacyEngine: paths.legacyEngine,
      engineWheel: paths.install?.wheel,
      env: paths.env,
      runtimeDir: paths.install?.runtimeDir,
      engineDist: paths.install?.engineDist,
      expectedVersion: manifest?.version,
      models: modelsDoc?.models ?? null,
      engineAssets: paths.install?.assets,
      pluginDir: join(PLUGIN_DIR, '..'),
      findLinks: paths.install?.findLinks,
      noIndex: paths.install?.noIndex,
      pipIndexUrls: paths.install?.pipIndexUrls,
      pythonPath: paths.install?.pythonPath,
      autoInstallPython: paths.install?.autoInstallPython,
    })
    return provisionEngine(layout, opts)
  }
  const mark = join(paths.root, '.provisioned')
  if (existsSync(mark) && existsSync(paths.python)) {
    // ptx0mz0a
    const notes = []
    if (!existsSync(paths.musicnn)) {
      const dl = await downloadMusicnn(paths.musicnn)
      notes.push(dl.ok
        ? `补下了标签模型(${(dl.bytes / 1048576).toFixed(1)} MB)`
        : `标签模型下载失败:${String(dl.error).slice(0, 100)}(不影响分析,只是没有 [标签] 行)`)
    }
    const beatDir = join(paths.dataRoot, 'models', 'beat_this')
    if (!existsSync(join(beatDir, 'beat-this-final0.onnx'))) {
      const dl = await downloadBeatThis(beatDir)
      if (dl.ok) {
        notes.push(`补下了节拍模型(${(dl.bytes / 1048576).toFixed(1)} MB)`)
      } else {
        return {
          ok: false,
          text: `引擎已安装,但 节拍模型下载失败:${String(dl.error).slice(0, 120)}\n`
            + 'BPM 会回退到 librosa(旧算法,可能锁错倍频)。可以稍后重跑 /audio-install 再试。',
        }
      }
    }
    // pv5eymm3
    const stemsWant = opts.stems === undefined ? '4s' : opts.stems
    if (stemsWant) {
      const mirrors0 = [null, 'https://pypi.tuna.tsinghua.edu.cn/simple',
        'https://mirrors.aliyun.com/pypi/simple']
      const r = await installStems(paths, stemsWant === '6s', mirrors0)
      notes.push(r.text)
    }
    if (opts.asr) {
      const mirrors0 = [null, 'https://pypi.tuna.tsinghua.edu.cn/simple',
        'https://mirrors.aliyun.com/pypi/simple']
      const model = typeof opts.asr === 'string' ? opts.asr : 'base'
      const r = await installAsr(paths, model, mirrors0)
      notes.push(r.text)
    }
    if (notes.length) return { ok: true, text: '引擎已安装;' + notes.join(';') }
    return { ok: true, text: '引擎已安装(.provisioned 标记存在),无需重复。' }
  }

  const steps = []

  // 8s7ystd5
  const py = await findPython()
  if (!py) {
    return { ok: false, text: 'ERROR: 找不到 Python 3.10+。请先安装 Python 并确保它在 PATH 里。' }
  }
  steps.push(`Python ${py.version}(${py.cmd})`)

  // jv348ves
  if (!existsSync(paths.python)) {
    const r = await run(py.cmd, ['-m', 'venv', join(paths.root, 'venv')], 300_000)
    if (!r.ok) {
      return { ok: false, text: `ERROR: 建 venv 失败\n${(r.stderr || r.error).slice(0, 800)}` }
    }
    steps.push('venv 已建')
  } else {
    steps.push('venv 已存在')
  }

  // 70n3x9zr
  // jr583sih
  const mirrors = [
    null,
    'https://pypi.tuna.tsinghua.edu.cn/simple',
    'https://mirrors.aliyun.com/pypi/simple',
  ]
  let deps = null
  let usedMirror = ''
  let depErr = ''
  for (const mirror of mirrors) {
    const args = ['-m', 'pip', 'install', '--quiet', '--disable-pip-version-check',
      'librosa', 'onnxruntime']
    if (mirror) args.push('-i', mirror)
    const r = await run(paths.python, args, 1_500_000, paths.env)
    if (r.ok) {
      deps = r
      usedMirror = mirror ? `(走 ${mirror.split('/')[2]})` : '(默认源)'
      break
    }
    depErr = r.stderr || r.error || `exit ${r.code}`
  }
  if (!deps) {
    return {
      ok: false,
      text: `ERROR: 装依赖失败(默认源和国内镜像都试过了)。可手动执行:\n  "${paths.python}" -m pip install librosa onnxruntime -i https://mirrors.aliyun.com/pypi/simple\n\n${depErr.slice(0, 1200)}`,
    }
  }
  steps.push(`依赖已装(librosa + onnxruntime)${usedMirror}`)

  // 4. 下模型
  const modelPath = paths.model
  if (!existsSync(modelPath)) {
    const dl = await downloadModel(modelPath)
    if (!dl.ok) {
      return { ok: false, text: `ERROR: 下模型失败:${dl.error}` }
    }
    steps.push(`模型已下(${Math.round(dl.bytes / 1048576)} MB)`)
  } else {
    steps.push('模型已存在')
  }

  // 4b. 标签模型(可缺失,不影响主功能)
  if (!existsSync(paths.musicnn)) {
    const dl2 = await downloadMusicnn(paths.musicnn)
    if (dl2.ok) {
      steps.push(`标签模型已下(${(dl2.bytes / 1024 / 1024).toFixed(1)} MB)`)
    } else {
      steps.push(`标签模型未下(${String(dl2.error).slice(0, 60)})—— [标签] 行不可用,其余正常`)
    }
  } else {
    steps.push('标签模型已存在')
  }

  // 4c. 节拍模型(默认装,不是可选 —— 缺了 BPM 静默降级)
  const beatDir = join(paths.dataRoot, 'models', 'beat_this')
  if (existsSync(join(beatDir, 'beat-this-final0.onnx'))) {
    steps.push('节拍模型已存在')
  } else {
    const dl3 = await downloadBeatThis(beatDir)
    if (dl3.ok) {
      steps.push(`节拍模型已下(${(dl3.bytes / 1048576).toFixed(1)} MB)`)
    } else {
      steps.push(`节拍模型未下(${String(dl3.error).slice(0, 60)})—— BPM 会回退到旧算法`)
    }
  }

  // 4d. 分轨组件(可选;只有明确要求时才装 —— 默认不占这 150 MB)
  if (opts.stems) {
    const r = await installStems(paths, opts.stems === '6s', mirrors)
    steps.push(r.text)
  }

  // 4e. 歌词听写组件(可选;只有明确要求时才装)
  if (opts.asr) {
    const asrModel = typeof opts.asr === 'string' ? opts.asr : 'base'
    const r = await installAsr(paths, asrModel, mirrors)
    steps.push(r.text)
  }

  // 5. 写标记
  try { writeFileSync(mark, new Date().toISOString()) } catch { /* 标记失败不影响使用 */ }

  return {
    ok: true,
    text: '安装完成:\n- ' + steps.join('\n- ') + '\n\n现在可以分析音频了。',
  }
}

const TEXT_OUTPUT = {
  schema: {
    type: 'object',
    additionalProperties: false,
    required: ['ok', 'text'],
    properties: {
      ok: { type: 'boolean', description: 'Whether analysis succeeded.' },
      text: { type: 'string', description: 'Analyzer output (text or JSON) or an error message.' },
    },
  },
  render: (_args, value) => [{ type: 'text', text: String(value?.text ?? '') }],
}

export function apply(root, config) {
  let paths = resolvePaths(config)
  // 08r5rjl7
  // zict3inj
  const syncPaths = () => { paths = resolvePaths(config); return paths }
  // 子进程的 TEMP 指向这里，先保证它存在
  try { mkdirSync(join(paths.dataRoot, 'tmp'), { recursive: true }) } catch { /* 建不了就让子进程自己报 */ }

  const reference = createReference(() => paths, TEXT_OUTPUT)
  root.inject(['tools'], ctx => {
    ctx.tools.register(reference.tool)
    ctx.tools.register({
      name: 'audio_analyze',
      description: DESCRIPTION,
      parameters: {
        type: 'object',
        properties: {
          path: {
            type: 'string',
            description: 'Absolute path to a local audio file (mp3/flac/wav/m4a/ogg).',
          },
          format: {
            type: 'string',
            enum: ['text', 'json'],
            description: 'text (default, human/model readable) or json (structured, for programmatic use).',
          },
          brief: {
            type: 'boolean',
            description: 'With json: return a compact summary instead of the full evidence tree (~130 vs ~2600 tokens).',
          },
          detail: {
            type: 'boolean',
            description: 'Return the full measurement dump instead of the short verdict.',
          },
          blocks: {
            type: 'number',
            description: 'Energy block length in seconds. Omit = content-based segmentation (default, recommended: segments follow the music, not the clock). Set a number only to force fixed-size blocks.',
          },
          stems: {
            type: 'string',
            enum: ['4s', '6s'],
            description: 'Optional stem separation. 4s = vocals/drums/bass/other; 6s = adds guitar/piano. Adds a [分轨] section. First run ~60-90 s (cached afterwards).',
          },
          preview: {
            type: 'boolean',
            description: 'Fast overview (6–40 s): auto-picks the loudest+densest segment from the audio data, reports duration/BPM/key/loudness. ~8 s, runs no stems and no ASR. Prefer this when the user just wants a quick sense of a song; run without it for a full analysis.',
          },
          preview_asr: {
            type: 'string',
            enum: ['tiny', 'base', 'small'],
            description: 'Only with preview=true: also transcribe a lyric snippet from the picked segment (separates that segment, then Whisper; adds ~17 s, tiny recommended). Default off. Lines are CANDIDATES — wrong characters are normal.',
          },
          asr: {
            type: 'string',
            enum: ['tiny', 'base', 'small'],
            description: 'Optional lyrics transcription (ASR). Separates vocals, runs Whisper, adds a [听写] section with only the lines it is fairly sure about. Lines are CANDIDATES — wrong characters are normal; never present them as exact lyrics. First run ~90–120 s plus a 75–460 MB model download.',
          },
          async: {
            type: 'boolean',
            description: 'Run as a background job and return immediately with a job id (recommended for stems/asr, which take 1–4 minutes). DSH notifies you when it finishes; collect the result with job_output. Default false = block until the analysis is done.',
          },
          // qwm4wy27
          pitch_track: {
            type: 'boolean',
            description: 'Experimental: return a time-stamped pitch contour (pyin). Caller must declare pitch_source; without it the contour is treated as unknown and is diagnostic only, not a melody conclusion.',
          },
          pitch_detail: {
            type: 'boolean',
            description: 'With pitch_track: also return the full 0.5 s contour series (larger JSON payload).',
          },
          pitch_source: {
            type: 'string',
            enum: ['isolated_track', 'mixture', 'unknown'],
            description: 'Caller-declared input kind. isolated_track = a single target track; mixture = full mix (pyin tracks whatever line is strongest — must NOT be used as target melody); unknown = default, not treated as a single track. Engine does not verify this claim.',
          },
          pitch_role: {
            type: 'string',
            enum: ['melody', 'vocal', 'instrument', 'bass', 'accompaniment', 'unknown'],
            description: 'Caller-declared target role. Metadata only — Engine does not infer instrument identity.',
          },
        },
        required: ['path'],
      },
      execute: async (args, exec) => {
        syncPaths()
        const audio = String(args?.path ?? '')
        const bad = preflight(paths, audio)
        if (bad) return { ok: false, text: bad }

        const argv = engineArgv(paths, audio)
        if (args?.format === 'json') argv.push('--json')
        if (args?.brief) argv.push('--brief')
        if (args?.detail) argv.push('--detail')
        if (typeof args?.blocks === 'number' && args.blocks > 0) {
          argv.push('--blocks', String(args.blocks))
        }
        if (args?.stems === '4s' || args?.stems === '6s') argv.push('--stems', args.stems)
        if (args?.preview === true) argv.push('--preview')
        if (args?.preview_asr === 'tiny' || args?.preview_asr === 'base' || args?.preview_asr === 'small') {
          argv.push('--preview-asr', args.preview_asr)
        }
        if (args?.asr === 'tiny' || args?.asr === 'base' || args?.asr === 'small') {
          argv.push('--asr', args.asr)
        }
        // m70i1d9d
        if (args?.pitch_track === true) argv.push('--pitch-track')
        if (args?.pitch_detail === true) argv.push('--pitch-detail')
        if (args?.pitch_source === 'isolated_track' || args?.pitch_source === 'mixture'
            || args?.pitch_source === 'unknown') {
          argv.push('--pitch-source', args.pitch_source)
        }
        if (args?.pitch_role === 'melody' || args?.pitch_role === 'vocal' || args?.pitch_role === 'instrument'
            || args?.pitch_role === 'bass' || args?.pitch_role === 'accompaniment'
            || args?.pitch_role === 'unknown') {
          argv.push('--pitch-role', args.pitch_role)
        }

        const timeout = args?.asr ? 420_000
          : (args?.stems === '4s' || args?.stems === '6s') ? 300_000
            : args?.pitch_track === true ? 300_000 : 180_000

        // ── 后台模式(默认关)──────────────────────────────────────────
        // 分轨/听写要 1–4 分钟,阻塞调用会让用户干等。传 async: true 时把工作
        // 交给 DSH 的后台任务(ctx.jobs),立刻返回 job id;跑完 DSH 会通知模型,
        // 模型再用 job_output 收结果。不传 async 时行为与旧版完全一致。
        if (args?.async === true) {
          const jobs = typeof ctx.get === 'function' ? ctx.get('jobs') : undefined
          if (!jobs || typeof jobs.start !== 'function') {
            return {
              ok: false,
              text: 'BACKGROUND_UNAVAILABLE: 当前宿主没有加载后台任务服务(dsh-jobs)。'
                + '去掉 async 参数改为同步调用即可。',
            }
          }
          const label = `分析 ${audio.split(/[\\/]/).pop()}`
          let jobId = ''
          try {
            jobId = jobs.start({
              kind: 'audio',
              label,
              owner: exec?.agent?.id,
              run: (handle) => {
                const started = Date.now()
                const tick = setInterval(() => {
                  handle.updateProgress(`分析中… ${Math.round((Date.now() - started) / 1000)}s`)
                }, 1000)
                const ctl = { child: null }
                const done = (async () => {
                  const r = await run(paths.python, argv, timeout, paths.env, {
                    onSpawn: child => { ctl.child = child },
                  })
                  clearInterval(tick)
                  if (!r.ok) {
                    const detail = (r.stderr || r.error || '').slice(0, 800)
                    handle.append(`ERROR: ${r.error ?? `exit ${r.code}`}\n${detail}`)
                    return { status: 'failed', detail: r.error ?? `exit ${r.code}` }
                  }
                  handle.append(r.stdout.trim() || '(analyzer produced no output)')
                  return { status: 'completed', detail: 'done' }
                })()
                return {
                  done,
                  cancel: () => {
                    clearInterval(tick)
                    // f43hiskm
                    try { ctl.child?.kill() } catch { /* hrhv807q*/ }
                  },
                }
              },
            })
          } catch (e) {
            return { ok: false, text: `BACKGROUND_FAILED: ${String(e?.message ?? e).slice(0, 300)}` }
          }
          return {
            ok: true,
            text: `已提交后台分析(job ${jobId})。预计 ${args?.asr ? '2–4' : '1–2'} 分钟,`
              + '跑完会通知你;到时候用 job_output 取结果,别重复提交。',
          }
        }

        const r = await run(paths.python, argv, timeout, paths.env)

        if (!r.ok) {
          const detail = (r.stderr || r.error || '').slice(0, 1200)
          return { ok: false, text: `ERROR: analysis failed (${r.error ?? `exit ${r.code}`})\n${detail}` }
        }

        const text = r.stdout.trim()
        if (!text) return { ok: false, text: 'ERROR: analyzer produced no output' }
        return { ok: true, text }
      },
      output: TEXT_OUTPUT,
    })

    // ── 局部分析:用户追问「这一分钟怎么回事」时用 ──
    ctx.tools.register({
      name: 'audio_section',
      description: SECTION_DESCRIPTION,
      parameters: {
        type: 'object',
        properties: {
          path: {
            type: 'string',
            description: 'Absolute path to a local audio file (mp3/flac/wav/m4a/ogg).',
          },
          start: {
            description: 'Start of the range: seconds (number) or "m:ss" (e.g. "1:30").',
          },
          end: {
            description: 'End of the range: seconds (number) or "m:ss" (e.g. "2:10").',
          },
          format: {
            type: 'string',
            enum: ['text', 'json'],
            description: 'text (default) or json (structured).',
          },
          brief: {
            type: 'boolean',
            description: 'With json: return only conclusion-level fields (much fewer tokens).',
          },
          detail: {
            type: 'boolean',
            description: 'Return the full measurement dump instead of the short verdict.',
          },
          blocks: {
            type: 'number',
            description: 'Energy block length in seconds for this range. Omit = 16 s fixed blocks (a short range cannot be segmented by content).',
          },
        },
        required: ['path', 'start', 'end'],
      },
      execute: async (args) => {
        syncPaths()
        const audio = String(args?.path ?? '')
        const bad = preflight(paths, audio)
        if (bad) return { ok: false, text: bad }

        const start = parseTime(args?.start)
        const end = parseTime(args?.end)
        if (!Number.isFinite(start) || !Number.isFinite(end)) {
          return { ok: false, text: 'ERROR: start/end must be seconds (90) or "m:ss" ("1:30")' }
        }
        if (end <= start) {
          return { ok: false, text: `ERROR: end (${end}s) must be greater than start (${start}s)` }
        }
        if (end - start < 2) {
          return { ok: false, text: 'ERROR: range is too short to analyze (need at least 2 s)' }
        }

        const argv = engineArgv(paths, audio)
        argv.push('--start', String(start), '--end', String(end))
        if (args?.format === 'json') argv.push('--json')
        if (args?.brief) argv.push('--brief')
        if (args?.detail) argv.push('--detail')
        if (typeof args?.blocks === 'number' && args.blocks > 0) {
          argv.push('--blocks', String(args.blocks))
        }

        const r = await run(paths.python, argv, 180_000, paths.env)

        if (!r.ok) {
          const detail = (r.stderr || r.error || '').slice(0, 1200)
          return { ok: false, text: `ERROR: section analysis failed (${r.error ?? `exit ${r.code}`})\n${detail}` }
        }

        const text = r.stdout.trim()
        if (!text) return { ok: false, text: 'ERROR: analyzer produced no output' }
        return { ok: true, text }
      },
      output: TEXT_OUTPUT,
    })

    // ── 分频段诊断:内部用,判断「音乐还是录音」/验证某层打击 ──
    ctx.tools.register({
      name: 'audio_bands',
      description: BANDS_DESCRIPTION,
      parameters: {
        type: 'object',
        properties: {
          path: {
            type: 'string',
            description: 'Absolute path to a local audio file (mp3/flac/wav/m4a/ogg).',
          },
          start: {
            description: 'Optional start: seconds or "m:ss".',
          },
          end: {
            description: 'Optional end: seconds or "m:ss".',
          },
        },
        required: ['path'],
      },
      execute: async (args) => {
        syncPaths()
        const audio = String(args?.path ?? '')
        const bad = preflight(paths, audio)
        if (bad) return { ok: false, text: bad }

        const argv = engineArgv(paths, audio)
        argv.push('--bands')
        if (args?.start !== undefined || args?.end !== undefined) {
          const start = parseTime(args?.start ?? 0)
          const end = parseTime(args?.end)
          if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) {
            return { ok: false, text: 'ERROR: start/end must be seconds (90) or "m:ss" ("1:30"), end > start' }
          }
          argv.push('--start', String(start), '--end', String(end))
        }

        const r = await run(paths.python, argv, 120_000, paths.env)
        if (!r.ok) {
          const detail = (r.stderr || r.error || '').slice(0, 1200)
          return { ok: false, text: `ERROR: band analysis failed (${r.error ?? `exit ${r.code}`})\n${detail}` }
        }
        const text = r.stdout.trim()
        if (!text) return { ok: false, text: 'ERROR: analyzer produced no output' }
        return { ok: true, text }
      },
      output: TEXT_OUTPUT,
    })

    // ── 安装引擎:建 venv + 装依赖 + 下模型 ──
    // 幂等:已装就直接返回。这是「点一下就装前置」背后真正干活的那个工具。
    ctx.tools.register({
      name: 'audio_provision',
      description: `Install the standalone Music Evidence Engine (Python 3.12 + persistent venv + Engine wheel + base models).

G2-B prototype: detects a compatible Python 3.12 (or installs a private one under <data>/engine-runtime),
creates <data>/engine-venv, installs the Engine wheel and base dependencies, and copies base models
into <data>/engine-resources. The 4-stem separation model is installed by default; 6-stem and ASR are opt-in.

Idempotent: already-installed and verified environments are reused; models are copied/reused with sha256,
not downloaded again.`,
      parameters: {
        type: 'object',
        properties: {
          stems: {
            type: 'string',
            enum: ['4s', '6s'],
            description: 'Also install optional stem separation (demucs-onnx + model): 4s ~150 MB, 6s ~300 MB. Needed for the [分轨] output.',
          },
          asr: {
            type: 'string',
            enum: ['tiny', 'base', 'small'],
            description: 'Also install optional lyrics transcription (faster-whisper + Whisper model): tiny ~75 MB, base ~145 MB, small ~460 MB. Needed for the [听写] output.',
          },
        },
        required: [],
      },
      execute: async (args) => {
        syncPaths()
        const r = await provision(paths, { stems: args?.stems, asr: args?.asr })
        syncPaths()   // filni992
        return r
      },
      output: TEXT_OUTPUT,
    })
  })

  // ── 命令:DSH 的 / 菜单里会有这两个「按钮」 ──
  // /audio-status  看装没装
  // /audio-install 一键装(会告诉用户要下多少)
  try {
    root.inject(['commands'], ctx => {
      const offs = []
      offs.push(ctx.commands.register({
        name: 'audio-status',
        description: '查看 dsh-soundcheck 引擎状态:Python 环境、分析脚本、声源模型是否就绪',
        handler: () => ({ kind: 'success', text: statusText(syncPaths()) }),
      }))
      offs.push(ctx.commands.register({
        name: 'audio-install',
        description: '安装/修复独立 Engine(Python 3.12 + 持久 venv + Engine wheel + 基础模型;分轨/听写需显式补装;约 600 MB,几分钟)',
        handler: async () => {
          syncPaths()
          const r = await provision(paths)
          syncPaths()
          return { kind: r.ok ? 'success' : 'error', text: r.text }
        },
      }))
      // i7chqmhz
      offs.push(ctx.commands.register({
        name: 'audio-doctor',
        description: '自检：引擎、Python、临时目录、pip、模型完整度、可选组件状态，给出一句「怎么办」',
        handler: async () => ({ kind: 'success', text: await doctorText(syncPaths()) }),
      }))
      return () => { for (const off of offs) { try { off?.() } catch { /* 已卸载 */ } } }
    })
  } catch {
    // 命令服务不可用时,插件其余功能照常 —— 工具仍然能用
  }

  // 9plfh7cz
  // 只读状态走 GET；按钮走 POST /action，异步跑，前端轮询 /job。
  try {
    root.inject(['webServer'], ctx => {
      const ws = ctx?.webServer
      if (!ws || typeof ws.register !== 'function') return

      const jobs = new Map()
      engineJobStore = jobs
      let seq = 0

      // 两个通道：engine（安装/更新/修复互斥）与 check（检查更新独立）。
      const channelOf = (kind) => (kind === 'check-update' ? 'check' : 'engine')
      const activeOf = (channel) => {
        for (const [id, j] of jobs) {
          if (j.status === 'running' && channelOf(j.kind) === channel) return { id, ...j }
        }
        return null
      }
      const startJob = (kind) => {
        const channel = channelOf(kind)
        const running = activeOf(channel)
        if (running) return running.id   // 防重复启动：复用现有任务
        const id = String(++seq)
        const now = Date.now()
        jobs.set(id, { id, kind, status: 'running', startedAt: now, updatedAt: now, message: '', error: null })
        const go = async () => {
          syncPaths()
          let r
          if (kind === 'engine') r = await provision(paths)
          else if (kind === 'stems') r = await provision(paths, { stems: '4s' })
          else if (kind === 'stems6s') r = await provision(paths, { stems: '6s' })
          else if (kind === 'asr') r = await provision(paths, { asr: 'base' })
          else if (kind === 'check-update') {
            const layout = resolveEngineLayout({ dataRoot: paths.dataRoot, engineVenv: paths.engineVenv, engineResources: paths.engineResources, legacyEngine: paths.legacyEngine, env: paths.env, runtimeDir: paths.install?.runtimeDir, engineDist: paths.install?.engineDist })
            const m = await refreshManifest(layout)
            r = m ? { ok: true, version:m.version, text: `最新 Engine ${m.version}` } : { ok: false, text: '检查更新失败：清单不可达' }
          }
          else r = { ok: true, text: await doctorText(paths) }
          syncPaths()
          const done = jobs.get(id) || {}
          jobs.set(id, { ...done, version: r.version, status: r.ok ? 'done' : 'error', text: r.text, error: r.ok ? null : String(r.text || ''), updatedAt: Date.now() })
        }
        go().catch(e => {
          const done = jobs.get(id) || {}
          jobs.set(id, { ...done, status: 'error', text: String(e?.message ?? e), error: String(e?.message ?? e), updatedAt: Date.now() })
        })
        return id
      }
      engineJobStore = jobs

      const send = (res, code, obj) => {
        const buf = Buffer.from(JSON.stringify(obj), 'utf8')
        res.writeHead(code, {
          'content-type': 'application/json; charset=utf-8',
          'content-length': buf.length,
          'cache-control': 'no-store',
        })
        res.end(buf)
      }

      ws.register(reference.route(send))
      ws.register({
        kind: 'exact',
        path: '/dsh-soundcheck/api/overview',
        handler: async (req, res) => {
          try { send(res, 200, { ok: true, data: await overview(syncPaths()) }) }
          catch (e) { send(res, 500, { ok: false, error: String(e?.message ?? e) }) }
        },
      })

      ws.register({
        kind: 'exact',
        path: '/dsh-soundcheck/api/action',
        handler: (req, res) => {
          // 51p95we5
          if (req.method !== 'POST') {
            send(res, 405, { ok: false, error: 'method not allowed: use POST' })
            return
          }
          const u = new URL(req.url ?? '/', 'http://x')
          let kind = u.searchParams.get('kind') ?? ''
          if (kind === 'core') kind = 'engine'   // 6s8x98fg
          if (!['engine', 'stems', 'stems6s', 'asr', 'doctor', 'check-update'].includes(kind)) {
            send(res, 400, { ok: false, error: 'unknown kind' })
            return
          }
          send(res, 200, { ok: true, job: startJob(kind) })
        },
      })

      ws.register({
        kind: 'exact',
        path: '/dsh-soundcheck/api/job',
        handler: (req, res) => {
          const u = new URL(req.url ?? '/', 'http://x')
          const id = u.searchParams.get('id') ?? ''
          const j = jobs.get(id)
          if (!j) { send(res, 404, { ok: false, error: 'no such job' }); return }
          send(res, 200, { ok: true, job: j })
        },
      })
    })
  } catch {
    // 没有 webServer 服务的宿主：面板不出现，命令与工具照常
  }
}

export { doctorText, overview, resolvePaths }
