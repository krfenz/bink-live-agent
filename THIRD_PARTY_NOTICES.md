# Third-Party Notices

`bink-live-agent` is distributed under the MIT License (see [LICENSE](LICENSE)).

It contains or derives from the following third-party works. Their licenses are
reproduced or linked here as required.

---

## 1. zerolan-data → `vendor/bink_data/` (vendored, MIT)

- **Source**: https://github.com/AkagawaTsurunaki/zerolan-data
- **Use**: the pipeline data models (`TextGenerationInputModel`, ASR/TTS/Visual
  request & response models, `LLMPredictConfig`, …) used throughout
  `pipeline/`, `soul/` and `game/`.
- **Modification**: package renamed `zerolan-data` → `bink-data`, version 1.5.0,
  imported as `bink_data`; no behavioural changes to the models.
- **License**: MIT, Copyright (c) 2024 AkagawaTsurunaki.
  The full text ships at [`vendor/bink_data/LICENSE`](vendor/bink_data/LICENSE).

## 2. KataCR (MIT) — architecture & vision reference

- **Source**: https://github.com/wty-yy/KataCR
- **Use**: reference for the clash-royale decision-tree / FSM structure and the
  card detection pipeline. No KataCR source tree is copied verbatim beyond
  small adapted helpers.
- **License**: MIT, Copyright (c) 2024 wty.

## 3. ClashRoyaleBuildABot — `game/games/clash_royale/vision/crbot/` (MIT)

- **Source**: https://github.com/wty-yy/ClashRoyaleBuildABot
- **Use**: unit-detection (YOLO) and card/elixir recognition stack, adapted to
  the local `GameState` schema and to a 6 ms window-capture source.
- **License**: MIT.

> The adaptation keeps the upstream module layout (`crbot/`) so that upstream
> updates remain easy to track.

## 4. Runtime dependencies (not vendored)

Installed via `requirements.txt`, each under its own license:

| Package | License | Use |
|---|---|---|
| `openai` | Apache-2.0 | OpenAI-compatible LLM client |
| `PyQt5` | GPL-3.0 (Qt) / PyQt commercial | Desktop control panel |
| `edge-tts` | GPL-3.0 | Free TTS (Edge voices) |
| `live2d-py` | MIT | Live2D Cubism rendering bridge |
| `bilibili-api-python` | GPL-3.0 | Bilibili danmaku |
| `loguru` | MIT | Logging |
| `pyyaml` | MIT | Config |
| `mss` | MIT | Screen capture |
| `onnxruntime` | MIT | Inference |
| `pynput` | LGPL-3.0 | Input simulation |
| `pyaudio` | MIT | Microphone capture (optional) |

> **Note on GPL components**: `edge-tts` and `bilibili-api-python` are GPL-3.0.
> This repository's own code is MIT; if you redistribute a *bundled* build that
> contains those libraries, comply with their licenses (ship the GPL text and
> make the corresponding source available). They are not vendored here.

## 5. Assets NOT included

The following are **not** distributed and must be supplied locally:

- Live2D model files (Cubism licence is per-model; obtain legally).
- RVC voice-timbre checkpoints (`*.pth`) — usually trained from a voice you have
  rights to.
- Large vision weights (`*.onnx`, YOLO `*.pt`). Run
  `python scripts/fetch_assets.py` to download them from their upstream sources.
- Game replay datasets and any Bilibili account cookies.

---

If you believe a file here misattributes your work, please open an issue and it
will be corrected promptly.