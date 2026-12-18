# swoop

**高速跨平台桌面 Computer Use Agent：流式 Line-DSL 边生成边执行、4 FPS 视觉稳态感知、人类优先安全护栏。**

> **swoop** 是 **FSQ-Lab**（[FSQ](https://github.com/microsoft/FSQ) 前沿探索实验室）的探索项目，面向超高速实时流式桌面 Computer Use 与人机协作控屏交互。

[English](./README.md) | **简体中文**

[![CI](https://github.com/houlianpi/swoop/actions/workflows/ci.yml/badge.svg)](https://github.com/houlianpi/swoop/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 实录演示（Demo）

> **1× 真实原速左右分屏实录（零加速）** — 左侧：Swoop 极简 TUI 与 Turn Timeline · 右侧：Windows 真实桌面（Microsoft Edge）
>
> 1. **一次性多步执行**：一句话打开 Edge 外观设置并切换深色主题（`首动作 TTFA 3.06s · 总耗时 10.75s`）
> 2. **多轮连续会话**：先访问 `example.com`，完成后无需重复上下文，直接接着说打开 `edge://history` 查看记录
> 3. **人类优先安全确认**：高危快捷键 `Ctrl+W` 自动暂停，弹出内联 `[Y] Allow / [N] Deny / [A] Auto` 审批条

![Swoop 1× 真实原速分屏演示](docs/demo.gif)

[▶ 观看完整 1080p 高清原片 MP4（1× 原速，1 分 15 秒）](https://github.com/houlianpi/swoop/releases/download/v0.1.0/swoop_demo_annotated.mp4)

---

## 核心特性

- **流式 Line-DSL（`LineParser`）** — 模型 Token 流出一行即执行一行（`open`、`click`、`double`、`right_click`、`hover`、`drag`、`scroll`、`type`、`press`、`wait`、`note`、`done`），无需等待完整 JSON Tool Call 返回，大幅压缩首动作延迟（TTFA）。
- **4 FPS `CaptureRing` 视觉稳态与突变急停** — 后台环形缓冲区持续抓帧，基于画面差分判断 UI 是否渲染稳定（Visual Settle）；若连续动作中途画面发生意外跳变，立即中止剩余过期动作队列。
- **macOS & Windows 双端原生驱动（`cua-driver`）** — 结合 macOS 原生 Accessibility（`AX`）与 Windows UI Automation（`UIA`），优先使用 `#N` 语义控件引用定位，并自动兜底物理坐标点击。
- **极简多轮 TUI 与 6 时钟遥测** — 单栏对话式 Textual TUI，提供结构化 Turn Timeline 卡片与多轮会话记忆；按 `Ctrl+B` 可展开侧边栏实时查看每轮 6 时钟延迟拆解（`obs`、`net`、`inf`、`disp`、`app`、`fb`）及当前窗口与控件列表。
- **多 Provider `/login` 认证** — 内置交互式登录弹窗，支持 GitHub Copilot（OAuth Device Flow）、OpenAI、Gemini Live 及任意 OpenAI-Compatible 端点，凭证以 `0600` 权限保存在本地 `~/.config/swoop/auth.json`。
- **人类优先安全护栏（Human-First）** — 遇到高危命令、不可逆界面操作或关闭/提交快捷键时自动暂停等待用户审批，并支持 `Esc × 2` / `Ctrl+C` 随时急停。

---

## 快速开始

### 1. 安装

需要 **Python 3.11+**。

```bash
git clone https://github.com/houlianpi/swoop.git
cd swoop
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .
```

> **macOS 权限说明**：请在 *系统设置 → 隐私与安全性* 中为终端应用开启 **录屏与系统录音（Screen Recording）** 和 **辅助功能（Accessibility）** 权限。

### 2. 启动 TUI 并登录

```bash
swoop
```

进入 TUI 后输入 `/login` 配置模型提供商（如 GitHub Copilot OAuth 设备码授权或各家 API Key），随后直接输入桌面任务按 `Enter` 即可开始。

### 3. 常用斜杠命令与快捷键

| 命令 / 快捷键 | 说明 |
| :--- | :--- |
| `/login` | 打开交互式 Provider 登录弹窗（Copilot / OpenAI / Gemini / OpenAI-Compat） |
| `/logout [provider]` | 清除已保存的本地凭证（全部或指定 Provider） |
| `/model [name]` | 切换模型或打开交互式模型选择器 |
| `/auto [on\|off]` | 切换或设置高危动作自动放行 |
| `/rerun` | 重新执行上一条任务 |
| `/new`（`/reset`） | 重置多轮会话上下文 |
| `/clear` | 清空界面 Timeline（保留当前会话记忆） |
| `/history [N]` | 查看历史任务或重跑第 `#N` 条任务 |
| `/help` | 查看命令与快捷键帮助 |
| `Ctrl+B` | 展开 / 收起 6 时钟遥测与 AX 控件侧边栏 |
| `Esc × 2` / `Ctrl+C` | 立即停止正在运行的 Agent |
| `/overlay [on\|off]` | 开关屏幕透明点击穿透 HUD 浮层（边框、靶点准星与实时字幕） |
| `/takeover [on\|off]` | 开关全局物理鼠标移动与全局 `Esc × 2` 抢控中断 |
| `/voice` / `Ctrl+T` | 语音输入开关（需安装 `pip install 'swoop[voice]'`） |

### 4. 无头命令行模式（`--once` 与 `--smoke`）

检查桌面抓帧与无障碍驱动状态：

```bash
swoop --smoke
```

单次无头执行任务，并可选输出每轮 6 时钟 JSONL 性能日志：

```bash
swoop --once "Open Calculator and compute 42 * 17" --log timings.jsonl
```

常用参数：`--provider`、`--model`、`--base-url`、`--max-turns`、`--fps`、`--no-stream`、`--live`、`--auto-confirm`。

---

## 支持的模型提供商

| 提供商 | `--provider` | 认证方式 | 示例模型 |
| :--- | :--- | :--- | :--- |
| **GitHub Copilot** | `copilot` | OAuth Device Flow（`/login`）或 `GITHUB_COPILOT_TOKEN` | `gpt-5.6-sol-fast`、`gpt-5.4-mini`、`claude-sonnet-4.5` |
| **OpenAI** | `openai` | API Key（`/login` 或 `OPENAI_API_KEY`） | `gpt-5.4-mini`、`gpt-5.4`、`gpt-4.1`、`gpt-4o` |
| **Gemini Live** | `gemini` | API Key（`/login` 或 `GEMINI_API_KEY` / `GOOGLE_API_KEY`） | `gemini-2.5-flash`、`gemini-2.5-pro`、`gemini-2.0-flash-live-001` |
| **OpenAI-Compatible** | `openai-compat` | 自定义 `--base-url` + 可选 API Key（Ollama / vLLM / DeepSeek 等） | `qwen2.5-vl-72b-instruct`、`llama-3.2-90b-vision-instruct` 等视觉模型 |

---

## 路线图（Roadmap）

- [x] **全局物理鼠标抢控中断** — 系统级监听物理鼠标移动与全局 `Esc × 2`（macOS `CGEventTap` / Windows `WH_MOUSE_LL` + `WH_KEYBOARD_LL`），毫秒级交回控制权。
- [x] **透明屏幕 Overlay** — 非阻塞点击穿透 HUD 浮层，实时标注屏幕边界状态、点击靶点准星与动作字幕（Windows 零额外依赖；macOS 可选 `pip install 'swoop[macos-overlay]'`）。
- [x] **语音输入（Push-to-Talk）** — 可选麦克风录音 + Whisper 转写（`pip install 'swoop[voice]'`，`Ctrl+T` / `/voice`）。
- [ ] **TUI 体验优化与 Herdr / Orca 集成** — 持续打磨 TUI 交互与性能，并支持无缝接入 **Herdr**、**Orca** 等多 Agent 终端编排工具。
- [ ] **执行速度再提升 ~35%** — 持续压榨 6 时钟全链路（抓帧观测、流式推理、动作派发与稳态检测），目标将端到端执行速度再提高约 35%。
- [ ] **非侵入式后台执行** — 尽可能不依赖前台活跃 UI Session，执行操作时不抢占用户的物理鼠标与键盘。
- [ ] **更高精度的语音识别** — 提升语音输入识别准确率、抗噪能力与低延迟流式转写体验。
- [ ] **更自然的用户交互体验** — 优化中途干预纠偏、实时视觉反馈与多轮人机协作流程。
- [ ] **确定性轨迹导出** — 将已跑通的 Agent 探索轨迹一键沉淀为可复现的零 LLM 自动化脚本。

---

## 关于 FSQ-Lab

**FSQ-Lab** 汇聚了 [FSQ](https://github.com/microsoft/FSQ) 的前沿探索类项目，专注于孵化下一代实验性原型与工程突破。

我们的目标很纯粹：**打造最好的 AI 测试工具，沉淀 AI Computer / Browser / App Use 领域最好的技术实践。**

---

## 安全与贡献

- 安全护栏设计、本地 `0600` 凭证存储与漏洞反馈请参见 [SECURITY.md](SECURITY.md)。
- 本地开发与 PR 规范请参见 [CONTRIBUTING.md](CONTRIBUTING.md)。
- 本项目基于 [MIT License](LICENSE) 开源。
