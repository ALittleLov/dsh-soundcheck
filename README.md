# dsh-soundcheck

[简体中文](README.md) | [English](README.en.md)

**DSH 的本地音乐分析插件**。通过独立的 [Music Evidence Engine](https://github.com/ALittleLov/music-evidence-engine) 提取可核对的音乐证据，让 Agent 能依据具体测量与时间位置讨论音频，而不只是猜测。

- **本地、CPU 运行**：不要求独立显卡；分析音频不会上传到云端。首次安装依赖、下载模型需要联网。
- **分析内容**：速度、调性候选、响度与能量、频段、结构变化、时间线、人声及乐器候选等；支持文本与 JSON 证据。
- **按需能力**：标准安装包含四轨音源分离（人声、鼓、贝斯、其他）；六轨分离与歌词听写可选。
- **独立更新**：Soundcheck 负责 DSH 连接、安装和界面；Engine 独立发布。检查到新版后由用户决定是否升级，失败时保留旧版。

## Music Core · 1.1.1

已安装 Engine 的用户更新插件后，在 **设置 → 音频分析 → Music Core → 启用 Music Core** 点击一次。出现「已启用 · 67 条已审知识 · audio_reference」即表示插件已通过本地查询自检。若当前会话尚未发现工具，重新加载插件或新建会话。

例如，问助手“请调用 audio_reference 查切分，说明判断这个鼓点是否构成切分还缺哪些证据”。工具接收简短中英文术语，按需返回最多两条匹配、核验提示、误区及来源。检索只读，不会自动分析音频或自动把 Engine 的输出变成结论。关闭后调用会提示未启用，原有音频工具保留。

[Music Core 0.1.30a1](https://github.com/ALittleLov/music-core) 随本包提供，沿用已有 Engine 的 Python 3.12，不另外安装库。设置写入 Soundcheck 数据目录的 music-core-settings.json，仅保存开关，不写入问题或音频。全新安装请先完成原有 Engine 安装。

## 分别更新 Core 和 Engine

- 在 Music Core 一栏点 **检查 Core 更新**。有可用版本时点 **更新到 v…** 确认。插件只从 Music Core 的 GitHub Releases 下载，校验 SHA-256、检查包结构并执行真实查询，通过后切换。更新不会改变开关，也不需要重装 Engine。可回退到上一版或恢复内置版。
- 内置 0.1.30a1 可作为起点。更新器识别最近 50 条发布中的 0.x.y 正式版，要求有标准 Python 纯代码 wheel、匹配的版本清单和可验证的 GitHub 文件摘要。不会自动安装后续预览版。Core 文件留在 Soundcheck 数据目录的 music-core 子目录。
- 底部 **检查 Engine 更新** 只查询音频引擎。Soundcheck 插件本身仍通过 DSH 插件管理器更新。

## 安装

优先通过 DSH 插件管理器更新到 1.1.1。也可以从 [GitHub Releases](https://github.com/ALittleLov/dsh-soundcheck/releases/tag/v1.1.1) 下载插件包，在下载目录运行 `dsh plugin add ./dsh-soundcheck-1.1.1.tgz`，安装到所用的 DSH profile。请勿同时加载同名的旧插件。

打开 DSH **设置 → 音频分析**，按界面提示安装 Engine。首次安装会准备 Python 3.12、隔离环境、依赖与模型；随后在本机分析音频。CPU 性能、文件长度及分轨/听写任务会影响处理时间。

## 工具

- `audio_analyze`：整首或指定范围的音乐证据
- `audio_section`：针对时间片段的分析
- `audio_bands`：频带、能量与起音相关测量
- `audio_reference`：查询乐理概念、判断依据和常见误区（需启用 Music Core）
- `audio_provision`：Engine 与模型的安装、修复和更新

**定位**：这是证据工具，不是自动作曲/混音参数推荐器；测量数据、候选识别和音乐意义应加以区分。

## 项目与许可

[Music Evidence Engine（独立引擎）](https://github.com/ALittleLov/music-evidence-engine) · [最新 Soundcheck 版本](https://github.com/ALittleLov/dsh-soundcheck/releases/latest)

Soundcheck 原有代码为 MIT 许可，随附的 lib/music_core/ 未指定开源许可，请勿作为 MIT 代码再分发。
