# dsh-soundcheck

[简体中文](README.md) | [English](README.en.md)

**Local music analysis for DSH.** dsh-soundcheck connects DSH Agents to the independent [Music Evidence Engine](https://github.com/ALittleLov/music-evidence-engine), providing inspectable audio measurements and time-localized evidence instead of unsupported guesses.

- **Local and CPU-based:** no dedicated GPU required. Audio is analyzed on your machine, not uploaded. Initial setup downloads dependencies and model files.
- **Evidence:** tempo, key candidates, loudness, energy, spectral bands, acoustic structure changes, timeline events, and vocal/instrument candidates; text and JSON outputs.
- **Optional capabilities:** the standard setup includes four-stem separation (vocals, drums, bass, other). Six-stem separation and lyric transcription are optional.
- **Independent updates:** Soundcheck handles the DSH integration, setup, and UI; the Engine is released separately. Engine upgrades require user confirmation and preserve the previous installation on failure.

## Music Core

With Engine configured, select Settings → Audio Analysis → Music Core → Enable Core. A successful local lookup enables audio_reference until disabled. The bundled [Music Core 0.1.30a1](https://github.com/ALittleLov/music-core) uses the existing Python environment. It provides references for short queries and does not analyze recordings. This build has not been verified in Windows DSH.

## Independent updates

Use **Check Core updates** and confirm the offered version. Soundcheck checks the latest 50 GitHub releases for compatible stable 0.x.y wheels, verifies the asset digest and contents, and tests a local query before switching. You can roll back or restore the bundled version. The switch state and Engine environment are preserved. **Check Engine updates** only checks the audio engine. Update Soundcheck through the DSH plugin manager.

## Install

Download [the plugin package](https://github.com/ALittleLov/dsh-soundcheck/releases/tag/v1.1.1) and run `dsh plugin add ./dsh-soundcheck-1.1.1.tgz` in the intended profile.

In DSH, open **Settings → Audio Analysis** and follow the Engine installation action. First-time setup prepares Python 3.12, an isolated environment, dependencies, and model files. All audio analysis runs locally. Processing time depends on CPU performance, audio duration, and selected tasks.

## Agent tools

- `audio_analyze` — whole-track or range-based evidence
- `audio_section` — focused analysis of a time interval
- `audio_bands` — frequency-band, energy, and onset-related measurements
- `audio_reference` — music terminology, checks, common mistakes and references (requires Music Core)
- `audio_provision` — install, repair, and update the Engine and models

**Scope:** this is an evidence tool, not an automatic composition or mixing-settings recommender. Measurements, recognition candidates, and musical interpretation are different things.

## Project and license

[Music Evidence Engine](https://github.com/ALittleLov/music-evidence-engine) · [Latest Soundcheck release](https://github.com/ALittleLov/dsh-soundcheck/releases/latest)

The original Soundcheck code is MIT licensed. The bundled lib/music_core/ has no specified open-source license. Other third-party dependencies and model weights retain their respective licenses.
