# swoop

**Fast, cross-platform desktop computer-use agent with streaming line-DSL, 4 FPS visual-settle perception, and Human-First safety guardrails.**

> **swoop** is a frontier exploration project from **FSQ-Lab** ([FSQ](https://github.com/microsoft/FSQ)), exploring ultra-fast streaming desktop computer use and human-in-the-loop control.

**English** | [简体中文](./README.zh-CN.md)

[![CI](https://github.com/FSQ-lab/swoop/actions/workflows/ci.yml/badge.svg)](https://github.com/FSQ-lab/swoop/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

> **Why Swoop?** Inspired by the real-time desktop computer-use direction popularized by OpenAI Skydive, `swoop` is an open-source (MIT), model-agnostic prototype (Copilot / OpenAI / Gemini / local Ollama & vLLM) with **~3s TTFA**, **1× real-time execution**, and **millisecond physical mouse-takeover safety**.
>
> Looking for production cross-platform testing & zero-LLM deterministic replay? See **[microsoft/FSQ](https://github.com/microsoft/FSQ)**.

## Demo

> **1× Real-Time Side-by-Side Split-Screen Demo (No Speed-Up)** — Left: Swoop TUI & Turn Timeline · Right: Live Windows Desktop (Microsoft Edge)
>
> 1. **One-Shot Multi-Step**: Switch Edge Appearance to Dark theme in one prompt (`TTFA 3.06s · total 10.75s`)
> 2. **Multi-Turn Session**: Visit `example.com`, then follow up naturally to inspect `edge://history`
> 3. **Human-First Safety**: High-risk `Ctrl+W` pauses for inline `[Y] Allow / [N] Deny / [A] Auto` confirmation

![Swoop 1× Real-Time Split-Screen Demo](docs/demo.gif)

[▶ Watch Full 1080p MP4 (1× Real-Time, 1:15)](https://github.com/FSQ-lab/swoop/releases/download/v0.1.0/swoop_demo_annotated.mp4)

### Primary-Screen TUI & Orchestrator Integration (Herdr / Orca)

| Orchestrator | Demo Preview | Full HD MP4 |
|---|---|---|
| **Herdr (`hc`, native OSC 7501)** | ![Herdr Integration Demo](docs/demo-herdr.gif) | [▶ demo-herdr.mp4](https://github.com/FSQ-lab/swoop/releases/download/v0.2.0/demo-herdr.mp4) |
| **Orca (`orca terminal`)** | ![Orca Integration Demo](docs/demo-orca.gif) | [▶ demo-orca.mp4](https://github.com/FSQ-lab/swoop/releases/download/v0.2.0/demo-orca.mp4) |

---

> **Built by FSQ-Lab** — `swoop` is a frontier exploration project from **FSQ-Lab**, dedicated to building the best AI testing tools and the best engineering practices for AI Computer / Browser / App Use.
>
> Looking for production AI testing & deterministic zero-LLM replay? Check out **[microsoft/FSQ](https://github.com/microsoft/FSQ)** ⭐

---

## Quickstart

### 1. Install

Requires **Python 3.11+**.

```bash
git clone https://github.com/FSQ-lab/swoop.git
cd swoop
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .
```

> **macOS Permissions:** Grant **Screen Recording** and **Accessibility** permissions to your terminal app in *System Settings → Privacy & Security*.

### 2. Launch the TUI & Authenticate

```bash
swoop
```

Inside the TUI, run `/login` to configure a provider (e.g., GitHub Copilot OAuth Device Flow or an API key), then type any desktop task and press `Enter`.

### 3. Slash Commands & Keybindings

| Command / Key | Description |
| :--- | :--- |
| `/login` | Open interactive provider login modal (Copilot, OpenAI, Gemini, OpenAI-Compat) |
| `/logout [provider]` | Remove saved credentials (all or one provider) |
| `/model [name]` | Switch model or open the interactive model picker |
| `/auto [on\|off]` | Toggle or set auto-approve for high-risk actions |
| `/rerun` | Re-run the last task |
| `/new` (`/reset`) | Reset multi-turn session context |
| `/clear` | Clear timeline display while keeping session memory |
| `/history [N]` | Show recent tasks or re-run task `#N` |
| `/help` | Show command and keybinding reference |
| `Ctrl+B` | Toggle 6-clock telemetry & AX context sidebar |
| `Esc × 2` / `Ctrl+C` | Stop running agent immediately |
| `/overlay [on\|off]` | Toggle or set transparent click-through screen overlay HUD |
| `/takeover [on\|off]` | Toggle or set global physical mouse / `Esc × 2` takeover interrupt |
| `/voice` / `Ctrl+T` | Push-to-talk voice input (requires `pip install 'swoop[voice]'`) |

### 4. Headless CLI (`--once` & `--smoke`)

Verify desktop capture and accessibility driver health:

```bash
swoop --smoke
```

Run a single task headlessly with live event output and optional 6-clock JSONL timing logs:

```bash
swoop --once "Open Calculator and compute 42 * 17" --log timings.jsonl
```

Useful flags: `--provider`, `--model`, `--base-url`, `--max-turns`, `--fps`, `--no-stream`, `--live`, `--auto-confirm`.

---

## Supported Providers

| Provider | `--provider` | Auth Method | Example Models |
| :--- | :--- | :--- | :--- |
| **GitHub Copilot** | `copilot` | OAuth Device Flow (`/login`) or `GITHUB_COPILOT_TOKEN` | `gpt-5.6-sol-fast`, `gpt-5.4-mini`, `claude-sonnet-4.5` |
| **OpenAI** | `openai` | API Key (`/login` or `OPENAI_API_KEY`) | `gpt-5.4-mini`, `gpt-5.4`, `gpt-4.1`, `gpt-4o` |
| **Gemini Live** | `gemini` | API Key (`/login` or `GEMINI_API_KEY` / `GOOGLE_API_KEY`) | `gemini-2.5-flash`, `gemini-2.5-pro`, `gemini-2.0-flash-live-001` |
| **OpenAI-Compatible** | `openai-compat` | Custom `--base-url` + optional API key (Ollama, vLLM, DeepSeek, etc.) | `qwen2.5-vl-72b-instruct`, `llama-3.2-90b-vision-instruct`, any vision model |

---

## Roadmap

- [x] **Global mouse-takeover interrupt** — Detects physical mouse movement and global `Esc × 2` (`CGEventTap` on macOS / `WH_MOUSE_LL` + `WH_KEYBOARD_LL` on Windows) to yield control in milliseconds.
- [x] **Transparent screen overlay** — Non-blocking click-through HUD showing active screen border, target click reticles, and live action captions (`pip install 'swoop[macos-overlay]'` on macOS; zero extra deps on Windows).
- [x] **Push-to-talk voice input** — Optional microphone recording + Whisper transcription (`pip install 'swoop[voice]'`, `Ctrl+T` / `/voice`).
- [ ] **TUI polish & Herdr / Orca integration** — Refine TUI responsiveness and ergonomics, and integrate natively with multi-agent terminal orchestrators like **Herdr** and **Orca**.
- [ ] **~35% faster end-to-end execution** — Further optimize the 6-clock pipeline (observation, streaming inference, action dispatch, and settle) for another ~35% speedup.
- [ ] **Non-intrusive background execution** — Minimize reliance on the active foreground UI session and execute desktop tasks without hijacking the user's physical mouse and keyboard.
- [ ] **Higher-accuracy voice recognition** — Improve speech-to-text accuracy, noise robustness, and streaming low-latency voice transcription.
- [ ] **Richer human-in-the-loop interaction** — Smoother live steering, clearer visual feedback, and more intuitive multi-turn collaboration.
- [ ] **Deterministic trajectory export** — Export verified agent runs into replayable, zero-LLM automation scripts.

---

## Security & Contributing

- See [SECURITY.md](SECURITY.md) for guardrail details, credential storage (`0600`), and vulnerability reporting.
- See [CONTRIBUTING.md](CONTRIBUTING.md) for local dev setup and PR guidelines.
- Licensed under the [MIT License](LICENSE).
