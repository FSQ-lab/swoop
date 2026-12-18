from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Literal

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.events import Key, Resize
from textual.message import Message
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import (
    Button,
    Input,
    OptionList,
    Static,
    TabbedContent,
    TabPane,
    TextArea,
)
from textual.widgets.option_list import Option

from swoop.agent import AgentEvent, DesktopAgent
from swoop.auth import (
    PROVIDER_LABELS,
    PROVIDER_MODELS,
    DeviceCodeInfo,
    ProviderCredential,
    SwoopConfig,
    append_history,
    delete_credential,
    has_any_credentials,
    load_auth,
    load_config,
    load_history,
    poll_github_device_token,
    save_config,
    save_credential,
    start_github_device_flow,
)
from swoop.driver import DesktopDriver
from swoop.interrupt import GlobalInterruptMonitor
from swoop.model import (
    DEFAULT_OPENAI_BASE_URL,
    ModelClient,
    create_model_client,
    discover_github_oauth_token,
)
from swoop.overlay import ScreenOverlay
from swoop.types import ConfirmRequest
from swoop.voice import VoiceRecorder, VoiceUnavailableError, _import_sounddevice, transcribe_audio

_UNSET: Any = object()
_SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
_SIDEBAR_MIN_COLS = 100
_CLOCK_KEYS = (
    ("obs_ms", "obs"),
    ("net_ms", "net"),
    ("inf_ms", "inf"),
    ("disp_ms", "disp"),
    ("app_ms", "app"),
    ("fb_ms", "fb"),
)


def _build_help_text() -> Text:
    return Text.assemble(
        ("Commands\n", "bold"),
        ("  ", ""), ("/login", "cyan"), ("              Configure provider credentials (Copilot, OpenAI, Gemini, OpenAI-Compat)\n", ""),
        ("  ", ""), ("/logout", "cyan"), (" ", ""), ("[provider]", "dim"), ("  Remove saved credentials (all or one provider)\n", ""),
        ("  ", ""), ("/model", "cyan"), (" ", ""), ("[name]", "dim"), ("       Switch model or open interactive model picker\n", ""),
        ("  ", ""), ("/auto", "cyan"), (" ", ""), ("[on|off]", "dim"), ("      Toggle or set auto-approve for high-risk actions\n", ""),
        ("  ", ""), ("/overlay", "cyan"), (" ", ""), ("[on|off]", "dim"), ("   Toggle or set transparent screen overlay\n", ""),
        ("  ", ""), ("/takeover", "cyan"), (" ", ""), ("[on|off]", "dim"), ("  Toggle or set global mouse/Esc takeover\n", ""),
        ("  ", ""), ("/voice", "cyan"), ("              Toggle push-to-talk voice recording\n", ""),
        ("  ", ""), ("/rerun", "cyan"), ("              Re-run the last task\n", ""),
        ("  ", ""), ("/new", "cyan"), (" ", ""), ("(/reset)", "dim"), ("       Reset multi-turn session context\n", ""),
        ("  ", ""), ("/clear", "cyan"), ("              Clear timeline display (keeps session memory)\n", ""),
        ("  ", ""), ("/history", "cyan"), (" ", ""), ("[N]", "dim"), ("        Show recent tasks or re-run task #N\n", ""),
        ("  ", ""), ("/help", "cyan"), ("               Show this reference\n\n", ""),
        ("Keybindings\n", "bold"),
        ("  ", ""), ("Enter", "cyan"), ("               Submit prompt\n", ""),
        ("  ", ""), ("Shift+Enter / Ctrl+J", "cyan"), (" Insert newline\n", ""),
        ("  ", ""), ("↑ / ↓", "cyan"), ("               Cycle input history\n", ""),
        ("  ", ""), ("Ctrl+B", "cyan"), ("              Toggle telemetry sidebar (auto-hidden < 100 cols)\n", ""),
        ("  ", ""), ("Ctrl+T", "cyan"), ("              Toggle push-to-talk voice recording\n", ""),
        ("  ", ""), ("Esc × 2", "cyan"), ("             Stop running agent\n", ""),
        ("  ", ""), ("Ctrl+C", "cyan"), ("              Stop running agent or quit", ""),
    )


def _format_bar(value_ms: float, max_ms: float, width: int = 10) -> str:
    if max_ms <= 0:
        filled = 0
    else:
        ratio = max(0.0, min(1.0, value_ms / max_ms))
        filled = int(round(ratio * width))
        if value_ms > 0 and filled == 0:
            filled = 1
    return "█" * filled + "░" * (width - filled)


def _canonical_provider(name: str) -> str:
    norm = name.strip().lower()
    if norm in {"copilot", "github-copilot"}:
        return "copilot"
    if norm in {"gemini", "gemini-live"}:
        return "gemini"
    return norm


def _join_lines(lines: list[Text]) -> Text:
    out = Text()
    for idx, line in enumerate(lines):
        if idx > 0:
            out.append("\n")
        out.append_text(line)
    return out


class PromptComposer(TextArea):
    """Multiline prompt composer: Enter submits, Shift+Enter/Ctrl+J newline, Up/Down history."""

    class Submitted(Message):
        def __init__(self, composer: PromptComposer, value: str) -> None:
            super().__init__()
            self.composer = composer
            self.value = value

    def __init__(
        self,
        *,
        placeholder: str = "Describe a desktop task or type /help…",
        id: str | None = None,
    ) -> None:
        super().__init__(
            "",
            soft_wrap=True,
            show_line_numbers=False,
            highlight_cursor_line=False,
            compact=True,
            placeholder=placeholder,
            id=id,
        )
        self._history: list[str] = []
        self._history_index: int | None = None
        self._draft: str = ""

    def set_history(self, entries: list[str]) -> None:
        self._history = list(entries)
        self._history_index = None

    def clear_input(self) -> None:
        self.load_text("")
        self._history_index = None
        self._draft = ""

    async def _on_key(self, event: Key) -> None:
        if self.disabled:
            return

        if event.key == "enter":
            event.prevent_default()
            event.stop()
            value = self.text.strip()
            if value:
                self.post_message(self.Submitted(self, value))
            return

        if event.key in ("shift+enter", "ctrl+j"):
            event.prevent_default()
            event.stop()
            self.insert("\n")
            return

        if event.key == "up":
            if self.cursor_location[0] == 0 and self._history:
                event.prevent_default()
                event.stop()
                if self._history_index is None:
                    self._draft = self.text
                    self._history_index = len(self._history) - 1
                elif self._history_index > 0:
                    self._history_index -= 1
                self.load_text(self._history[self._history_index])
                self.move_cursor((0, len(self.document.get_line(0))))
                return

        if event.key == "down":
            if (
                self._history_index is not None
                and self.cursor_location[0] >= self.document.line_count - 1
            ):
                event.prevent_default()
                event.stop()
                if self._history_index < len(self._history) - 1:
                    self._history_index += 1
                    self.load_text(self._history[self._history_index])
                else:
                    self._history_index = None
                    self.load_text(self._draft)
                self.move_cursor(self.document.end)
                return

        if event.is_printable or event.key in ("backspace", "delete"):
            self._history_index = None

        await super()._on_key(event)


class TurnCard(Vertical):
    """Structured widget representing one observe-plan-act turn in the timeline."""

    def __init__(self, turn_number: int) -> None:
        super().__init__(classes="turn-card active")
        self.turn_number = turn_number
        self.phase = "observing"
        self.active = True
        self.started_at = time.monotonic()
        self.elapsed_s = 0.0
        self._spinner_idx = 0
        self._timing_summary = ""
        self._lines: list[Text] = []

    def compose(self) -> ComposeResult:
        yield Static(self._render_header(), classes="turn-header")
        yield Static("", classes="turn-body")

    def on_mount(self) -> None:
        self._refresh_header()
        if self._lines:
            with contextlib.suppress(NoMatches):
                body = self.query_one(".turn-body", Static)
                body.update(_join_lines(self._lines))
                body.add_class("has-lines")

    def _render_header(self) -> Text:
        if self.active:
            frame = _SPINNER_FRAMES[self._spinner_idx % len(_SPINNER_FRAMES)]
            return Text.assemble(
                (frame, "bold cyan"),
                (" ", ""),
                (f"Turn {self.turn_number}", "bold"),
                (" · ", "dim"),
                (self.phase, "yellow"),
                (f" {self.elapsed_s:.1f}s", "dim"),
            )
        parts: list[tuple[str, str]] = [
            ("●", "green"),
            (" ", ""),
            (f"Turn {self.turn_number}", "bold"),
            (f" {self.elapsed_s:.1f}s", "dim"),
        ]
        if self._timing_summary:
            parts.append((f" · {self._timing_summary}", "dim"))
        return Text.assemble(*parts)

    def _refresh_header(self) -> None:
        if not self.is_mounted:
            return
        with contextlib.suppress(NoMatches):
            self.query_one(".turn-header", Static).update(self._render_header())

    def set_phase(self, phase: str) -> None:
        self.phase = phase
        self.elapsed_s = time.monotonic() - self.started_at
        self._refresh_header()

    def tick_spinner(self) -> None:
        if not self.active:
            return
        self._spinner_idx = (self._spinner_idx + 1) % len(_SPINNER_FRAMES)
        self.elapsed_s = time.monotonic() - self.started_at
        self._refresh_header()

    def add_line(self, line: Text) -> None:
        self._lines.append(line)
        if not self.is_mounted:
            return
        with contextlib.suppress(NoMatches):
            body = self.query_one(".turn-body", Static)
            body.update(_join_lines(self._lines))
            body.add_class("has-lines")

    def finish(self, timing_summary: str = "") -> None:
        if not self.active and not timing_summary:
            return
        self.active = False
        self.elapsed_s = time.monotonic() - self.started_at
        if timing_summary:
            self._timing_summary = timing_summary
        self.remove_class("active")
        self._refresh_header()


class TaskBlock(Vertical):
    """Groups one user task, its TurnCards, and its final DONE/STOPPED/ERROR summary card."""

    def __init__(self, task_text: str) -> None:
        super().__init__(classes="task-block")
        self.task_text = task_text
        self.started_at = time.monotonic()
        self.ttfa_s: float | None = None
        self.turns: dict[int, TurnCard] = {}
        self.active_turn: TurnCard | None = None
        self._pre_turn_lines: list[Text] = []
        self._completed = False

    def compose(self) -> ComposeResult:
        yield Static(
            Text.assemble(("❯ ", "bold cyan"), (self.task_text, "bold")),
            classes="task-prompt",
        )
        yield Static("", classes="task-pre-log")
        yield Vertical(classes="task-turns")
        yield Static("", classes="task-summary")

    def ensure_turn(self, turn_number: int) -> TurnCard:
        existing = self.turns.get(turn_number)
        if existing is not None:
            self.active_turn = existing
            return existing
        if self.active_turn is not None and self.active_turn.active:
            self.active_turn.finish()
        card = TurnCard(turn_number)
        self.turns[turn_number] = card
        self.active_turn = card
        if self.is_mounted:
            with contextlib.suppress(NoMatches):
                self.query_one(".task-turns", Vertical).mount(card)
        return card

    def add_line(self, line: Text, *, turn: int | None = None) -> None:
        if turn is not None:
            card = self.ensure_turn(turn)
            card.add_line(line)
            return
        if self.active_turn is not None:
            self.active_turn.add_line(line)
            return
        self._pre_turn_lines.append(line)
        if self.is_mounted:
            with contextlib.suppress(NoMatches):
                pre = self.query_one(".task-pre-log", Static)
                pre.update(_join_lines(self._pre_turn_lines))
                pre.add_class("has-lines")

    def record_first_action(self) -> None:
        if self.ttfa_s is None:
            self.ttfa_s = time.monotonic() - self.started_at

    def tick(self) -> None:
        if self.active_turn is not None and self.active_turn.active:
            self.active_turn.tick_spinner()

    def complete(self, status: Literal["DONE", "STOPPED", "ERROR"], text: str) -> None:
        if self._completed:
            return
        self._completed = True
        if self.active_turn is not None and self.active_turn.active:
            self.active_turn.finish()
        total_s = time.monotonic() - self.started_at
        ttfa_str = f"{self.ttfa_s:.2f}s" if self.ttfa_s is not None else "—"
        turns_count = len(self.turns)
        badge_style = {
            "DONE": "bold green",
            "STOPPED": "bold yellow",
            "ERROR": "bold red",
        }[status]
        body_text = text.strip() or status.lower()
        summary_text = Text.assemble(
            (status, badge_style),
            ("  ", ""),
            (body_text, ""),
            ("\n", ""),
            (f"turns: {turns_count}  ·  TTFA: {ttfa_str}  ·  total: {total_s:.2f}s", "dim"),
        )
        if self.is_mounted:
            with contextlib.suppress(NoMatches):
                summary = self.query_one(".task-summary", Static)
                summary.update(summary_text)
                summary.add_class("visible", f"status-{status.lower()}")


class TelemetrySidebar(VerticalScroll):
    """Collapsible right sidebar showing 6-clock latency bars and active window + AX #N refs."""

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self._last_timing: dict[str, Any] = {}
        self._last_observe: dict[str, Any] = {}

    def compose(self) -> ComposeResult:
        yield Static(Text("TELEMETRY", style="bold"), classes="sidebar-title")
        yield Static(Text("No timing data yet.", style="dim"), id="telemetry-clocks")
        yield Static(Text("CONTEXT", style="bold"), classes="sidebar-title")
        yield Static(Text("No observation yet.", style="dim"), id="telemetry-context")

    def update_timing(self, data: dict[str, Any]) -> None:
        self._last_timing = dict(data)
        self._render_clocks()

    def update_observe(self, data: dict[str, Any]) -> None:
        self._last_observe = dict(data)
        self._render_context()

    def clear_telemetry(self) -> None:
        self._last_timing = {}
        self._last_observe = {}
        if self.is_mounted:
            with contextlib.suppress(NoMatches):
                self.query_one("#telemetry-clocks", Static).update(
                    Text("No timing data yet.", style="dim")
                )
                self.query_one("#telemetry-context", Static).update(
                    Text("No observation yet.", style="dim")
                )

    def _render_clocks(self) -> None:
        if not self.is_mounted or not self._last_timing:
            return
        turn = self._last_timing.get("turn", "?")
        values = [
            (label, float(self._last_timing.get(key, 0.0) or 0.0))
            for key, label in _CLOCK_KEYS
        ]
        max_ms = max((v for _, v in values), default=0.0)
        total_ms = sum(v for _, v in values)
        lines: list[Text] = [Text(f"Turn {turn} · total {total_ms:.0f}ms", style="dim")]
        for label, ms in values:
            bar = _format_bar(ms, max_ms, width=10)
            lines.append(
                Text.assemble(
                    (f"{label:<4}", "cyan"),
                    (f" {bar} ", ""),
                    (f"{ms:5.0f}ms", "dim"),
                )
            )
        if "frame_diff" in self._last_timing:
            diff = float(self._last_timing.get("frame_diff") or 0.0)
            lines.append(Text(f"frame diff: {diff:.4f}", style="dim"))
        with contextlib.suppress(NoMatches):
            self.query_one("#telemetry-clocks", Static).update(_join_lines(lines))

    def _render_context(self) -> None:
        if not self.is_mounted or not self._last_observe:
            return
        win = str(self._last_observe.get("active_window") or "—")
        screen = str(self._last_observe.get("screen") or "—")
        diff = self._last_observe.get("frame_diff")
        diff_str = f"{float(diff):.4f}" if diff is not None else "—"
        lines: list[Text] = [
            Text.assemble(("Window: ", "bold"), (win, "")),
            Text(f"Screen: {screen} · diff={diff_str}", style="dim"),
        ]
        elements = self._last_observe.get("elements") or []
        if elements:
            lines.append(Text(""))
            lines.append(Text("Top AX Refs", style="bold"))
            for el in elements[:12]:
                ref = el.get("ref", "?")
                role = str(el.get("role") or "")
                name = str(el.get("name") or "")
                if len(name) > 26:
                    name = name[:25] + "…"
                label = f'{role} "{name}"' if name else role
                lines.append(Text.assemble((f"#{ref}", "cyan"), (f" {label}", "")))
        else:
            lines.append(Text("No AX elements", style="dim"))
        with contextlib.suppress(NoMatches):
            self.query_one("#telemetry-context", Static).update(_join_lines(lines))


class LoginModal(ModalScreen[dict[str, Any] | None]):
    """Interactive provider login & credential configuration modal."""

    BINDINGS = [Binding("escape", "cancel", "Cancel", show=False)]

    CSS = """
    LoginModal {
        align: center middle;
        background: $background 65%;
    }

    #login-dialog {
        width: 74;
        max-width: 92%;
        height: auto;
        max-height: 88%;
        background: $surface;
        border: round $accent;
        padding: 1 2;
    }

    #login-title {
        text-style: bold;
        margin-bottom: 1;
    }

    #login-tabs {
        height: auto;
        min-height: 15;
    }

    .field-label {
        margin-top: 1;
        color: $text-muted;
    }

    .modal-actions {
        height: auto;
        margin-top: 1;
        align: right middle;
    }

    .modal-actions Button {
        margin-left: 1;
    }

    #copilot-device-box {
        margin-top: 1;
        padding: 1;
        background: $boost;
        display: none;
    }

    #copilot-device-box.visible {
        display: block;
    }

    #login-error {
        color: $error;
        margin-top: 1;
        display: none;
    }

    #login-error.visible {
        display: block;
    }
    """

    def __init__(self, *, current_provider: str = "auto") -> None:
        super().__init__()
        self._current_provider = current_provider
        self._discovered_copilot_token: str | None = None
        self._device_task: asyncio.Task[None] | None = None
        self._cancel_event = asyncio.Event()

    def compose(self) -> ComposeResult:
        saved = load_auth()
        copilot_default = (
            saved["copilot"].model
            if "copilot" in saved and saved["copilot"].model
            else PROVIDER_MODELS["copilot"][0]
        )
        openai_default = (
            saved["openai"].model
            if "openai" in saved and saved["openai"].model
            else PROVIDER_MODELS["openai"][0]
        )
        gemini_default = (
            saved["gemini"].model
            if "gemini" in saved and saved["gemini"].model
            else PROVIDER_MODELS["gemini"][0]
        )
        compat_cred = saved.get("openai-compat")
        compat_url = compat_cred.base_url if compat_cred and compat_cred.base_url else ""
        compat_model = (
            compat_cred.model
            if compat_cred and compat_cred.model
            else PROVIDER_MODELS["openai-compat"][0]
        )

        initial_tab = "tab-copilot"
        if self._current_provider in ("openai", "gemini", "openai-compat", "copilot"):
            initial_tab = f"tab-{self._current_provider}"

        with Vertical(id="login-dialog"):
            yield Static("Configure Model Provider (/login)", id="login-title", markup=False)
            with TabbedContent(initial=initial_tab, id="login-tabs"):
                with TabPane(PROVIDER_LABELS["copilot"], id="tab-copilot"):
                    yield Static(
                        "Sign in with GitHub Copilot OAuth.",
                        id="copilot-status",
                        markup=False,
                    )
                    yield Static("Default model", classes="field-label", markup=False)
                    yield Input(value=copilot_default, id="copilot-model")
                    yield Static("", id="copilot-device-box")
                    with Horizontal(classes="modal-actions"):
                        yield Button(
                            "Import existing token",
                            id="copilot-import-btn",
                            variant="success",
                        )
                        yield Button(
                            "Start GitHub Device Flow",
                            id="copilot-device-btn",
                            variant="primary",
                        )

                with TabPane(PROVIDER_LABELS["openai"], id="tab-openai"):
                    yield Static("OpenAI API Key", classes="field-label", markup=False)
                    yield Input(placeholder="sk-...", password=True, id="openai-key")
                    yield Static("Default model (optional)", classes="field-label", markup=False)
                    yield Input(value=openai_default, id="openai-model")
                    with Horizontal(classes="modal-actions"):
                        yield Button("Save OpenAI", id="openai-save", variant="primary")

                with TabPane(PROVIDER_LABELS["gemini"], id="tab-gemini"):
                    yield Static("Gemini API Key", classes="field-label", markup=False)
                    yield Input(placeholder="AIza...", password=True, id="gemini-key")
                    yield Static("Default model (optional)", classes="field-label", markup=False)
                    yield Input(value=gemini_default, id="gemini-model")
                    with Horizontal(classes="modal-actions"):
                        yield Button("Save Gemini", id="gemini-save", variant="primary")

                with TabPane(PROVIDER_LABELS["openai-compat"], id="tab-openai-compat"):
                    yield Static("Base URL", classes="field-label", markup=False)
                    yield Input(
                        value=compat_url,
                        placeholder="https://api.example.com/v1",
                        id="compat-base-url",
                    )
                    yield Static("API Key", classes="field-label", markup=False)
                    yield Input(placeholder="API key", password=True, id="compat-key")
                    yield Static("Model", classes="field-label", markup=False)
                    yield Input(value=compat_model, id="compat-model")
                    with Horizontal(classes="modal-actions"):
                        yield Button("Save Endpoint", id="compat-save", variant="primary")

            yield Static("", id="login-error", markup=False)
            with Horizontal(classes="modal-actions"):
                yield Button("Cancel (Esc)", id="login-cancel")

    def on_mount(self) -> None:
        self._discovered_copilot_token = discover_github_oauth_token()
        import_btn = self.query_one("#copilot-import-btn", Button)
        status = self.query_one("#copilot-status", Static)
        if self._discovered_copilot_token:
            import_btn.display = True
            status.update(
                "Detected an existing GitHub token on this machine. "
                "Import in 1 click or start a fresh Device Flow."
            )
        else:
            import_btn.display = False
            status.update(
                "No existing GitHub token detected. Start GitHub OAuth Device Flow below."
            )

    async def on_unmount(self) -> None:
        self._cancel_device_flow()

    def _cancel_device_flow(self) -> None:
        self._cancel_event.set()
        if self._device_task is not None and not self._device_task.done():
            self._device_task.cancel()

    def action_cancel(self) -> None:
        self._cancel_device_flow()
        self.dismiss(None)

    def _show_error(self, msg: str) -> None:
        err = self.query_one("#login-error", Static)
        err.update(Text(msg))
        err.add_class("visible")

    def _clear_error(self) -> None:
        err = self.query_one("#login-error", Static)
        err.update("")
        err.remove_class("visible")

    def _save_and_dismiss(self, cred: ProviderCredential) -> None:
        save_credential(cred)
        cfg = load_config()
        cfg.provider = cred.provider
        cfg.model = cred.model
        cfg.base_url = cred.base_url
        save_config(cfg)
        self.dismiss(
            {
                "provider": cred.provider,
                "model": cred.model,
                "base_url": cred.base_url,
                "api_key": cred.api_key or None,
                "cred": cred,
            }
        )

    async def _run_device_flow(self) -> None:
        box = self.query_one("#copilot-device-box", Static)
        device_btn = self.query_one("#copilot-device-btn", Button)
        device_btn.disabled = True
        self._cancel_event.clear()
        self._clear_error()
        try:
            box.update(Text("Requesting GitHub device code…", style="dim"))
            box.add_class("visible")
            info: DeviceCodeInfo = await start_github_device_flow()
            box.update(
                Text.assemble(
                    ("Open: ", "bold"),
                    (info.verification_uri, "cyan"),
                    ("\n", ""),
                    ("Code: ", "bold"),
                    (info.user_code, "bold yellow"),
                    ("\n", ""),
                    ("Waiting for GitHub authorization…", "dim"),
                )
            )
            token = await poll_github_device_token(info, cancel_event=self._cancel_event)
            model_name = (
                self.query_one("#copilot-model", Input).value.strip()
                or PROVIDER_MODELS["copilot"][0]
            )
            cred = ProviderCredential(
                provider="copilot",
                oauth_token=token,
                model=model_name,
            )
            self._save_and_dismiss(cred)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self._show_error(f"GitHub Device Flow failed: {exc}")
            device_btn.disabled = False

    def on_button_pressed(self, event: Button.Pressed) -> None:
        btn_id = event.button.id
        self._clear_error()

        if btn_id == "login-cancel":
            self.action_cancel()
            return

        if btn_id == "copilot-import-btn":
            if not self._discovered_copilot_token:
                self._show_error("No existing GitHub token available.")
                return
            model_name = (
                self.query_one("#copilot-model", Input).value.strip()
                or PROVIDER_MODELS["copilot"][0]
            )
            self._save_and_dismiss(
                ProviderCredential(
                    provider="copilot",
                    oauth_token=self._discovered_copilot_token,
                    model=model_name,
                )
            )
            return

        if btn_id == "copilot-device-btn":
            if self._device_task is None or self._device_task.done():
                self._device_task = asyncio.create_task(self._run_device_flow())
            return

        if btn_id == "openai-save":
            api_key = self.query_one("#openai-key", Input).value.strip()
            if not api_key:
                self._show_error("OpenAI API key is required.")
                return
            model_name = (
                self.query_one("#openai-model", Input).value.strip()
                or PROVIDER_MODELS["openai"][0]
            )
            self._save_and_dismiss(
                ProviderCredential(provider="openai", api_key=api_key, model=model_name)
            )
            return

        if btn_id == "gemini-save":
            api_key = self.query_one("#gemini-key", Input).value.strip()
            if not api_key:
                self._show_error("Gemini API key is required.")
                return
            model_name = (
                self.query_one("#gemini-model", Input).value.strip()
                or PROVIDER_MODELS["gemini"][0]
            )
            self._save_and_dismiss(
                ProviderCredential(provider="gemini", api_key=api_key, model=model_name)
            )
            return

        if btn_id == "compat-save":
            base_url = self.query_one("#compat-base-url", Input).value.strip()
            api_key = self.query_one("#compat-key", Input).value.strip()
            model_name = self.query_one("#compat-model", Input).value.strip()
            if not base_url:
                self._show_error("Base URL is required for OpenAI-Compatible provider.")
                return
            if not model_name:
                self._show_error("Model name is required.")
                return
            self._save_and_dismiss(
                ProviderCredential(
                    provider="openai-compat",
                    base_url=base_url,
                    api_key=api_key,
                    model=model_name,
                )
            )
            return


class ModelModal(ModalScreen[tuple[str | None, str] | None]):
    """Interactive model picker modal listing PROVIDER_MODELS + custom model input."""

    BINDINGS = [Binding("escape", "cancel", "Cancel", show=False)]

    CSS = """
    ModelModal {
        align: center middle;
        background: $background 65%;
    }

    #model-dialog {
        width: 68;
        max-width: 90%;
        height: auto;
        max-height: 85%;
        background: $surface;
        border: round $accent;
        padding: 1 2;
    }

    #model-title {
        text-style: bold;
        margin-bottom: 1;
    }

    #model-list {
        height: 12;
        margin-bottom: 1;
    }

    #custom-model-input {
        margin-top: 1;
    }

    .model-actions {
        height: auto;
        margin-top: 1;
        align: right middle;
    }

    .model-actions Button {
        margin-left: 1;
    }
    """

    def __init__(self, *, current_provider: str = "auto", current_model: str | None = None) -> None:
        super().__init__()
        self._current_provider = current_provider
        self._current_model = current_model

    def compose(self) -> ComposeResult:
        providers = list(PROVIDER_MODELS.keys())
        if self._current_provider in providers:
            providers.remove(self._current_provider)
            providers.insert(0, self._current_provider)

        options: list[Option] = []
        for prov in providers:
            label = PROVIDER_LABELS.get(prov, prov)
            for model_name in PROVIDER_MODELS[prov]:
                marker = " (current)" if model_name == self._current_model else ""
                options.append(
                    Option(Text(f"[{label}] {model_name}{marker}"), id=f"{prov}::{model_name}")
                )

        with Vertical(id="model-dialog"):
            yield Static("Select Model (/model)", id="model-title", markup=False)
            yield OptionList(*options, id="model-list")
            yield Static("Or enter a custom model name:", classes="field-label", markup=False)
            yield Input(
                value="",
                placeholder="e.g. gpt-5.4-mini, claude-sonnet-4.5…",
                id="custom-model-input",
            )
            with Horizontal(classes="model-actions"):
                yield Button("Cancel (Esc)", id="model-cancel")
                yield Button("Use Custom", id="model-apply", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#model-list", OptionList).focus()

    def action_cancel(self) -> None:
        self.dismiss(None)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        opt_id = event.option.id or ""
        if "::" in opt_id:
            prov, model_name = opt_id.split("::", 1)
            self.dismiss((prov, model_name))
        else:
            self.dismiss((None, str(event.option.prompt)))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "custom-model-input":
            custom = event.value.strip()
            if custom:
                self.dismiss((None, custom))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "model-cancel":
            self.dismiss(None)
        elif event.button.id == "model-apply":
            custom = self.query_one("#custom-model-input", Input).value.strip()
            if custom:
                self.dismiss((None, custom))


class SwoopApp(App[None]):
    """Minimalist omp-style single-column Textual TUI for swoop."""

    CSS = """
    Screen {
        layout: vertical;
        background: $background;
    }

    #status-bar {
        height: 1;
        dock: top;
        background: $boost;
        color: $text;
        padding: 0 1;
    }

    #main-body {
        height: 1fr;
        layout: horizontal;
    }

    #timeline {
        width: 1fr;
        height: 1fr;
        padding: 1 2;
        scrollbar-size: 1 1;
    }

    #sidebar {
        width: 34;
        height: 1fr;
        border-left: solid $panel;
        background: $surface;
        padding: 1 1;
        display: none;
    }

    #sidebar.visible {
        display: block;
    }

    .sidebar-title {
        color: $accent;
        margin-top: 1;
        margin-bottom: 0;
    }

    #telemetry-clocks, #telemetry-context {
        margin-bottom: 1;
    }

    .task-block {
        height: auto;
        margin-bottom: 1;
    }

    .task-prompt {
        padding: 0 0 0 0;
        margin-bottom: 0;
    }

    .task-pre-log {
        display: none;
        padding-left: 2;
    }

    .task-pre-log.has-lines {
        display: block;
    }

    .task-turns {
        height: auto;
        padding-left: 2;
    }

    .turn-card {
        height: auto;
        margin-top: 0;
        padding: 0 0 0 1;
        border-left: solid $panel;
    }

    .turn-card.active {
        border-left: solid $accent;
    }

    .turn-header {
        height: auto;
    }

    .turn-body {
        display: none;
        height: auto;
        padding-left: 2;
    }

    .turn-body.has-lines {
        display: block;
    }

    .task-summary {
        display: none;
        height: auto;
        margin-top: 1;
        margin-left: 2;
        padding: 0 1;
        background: $surface;
        border-left: thick $panel;
    }

    .task-summary.visible {
        display: block;
    }

    .task-summary.status-done {
        border-left: thick $success;
    }

    .task-summary.status-stopped {
        border-left: thick $warning;
    }

    .task-summary.status-error {
        border-left: thick $error;
    }

    .system-note {
        height: auto;
        margin-bottom: 1;
        padding: 0 1;
        color: $text-muted;
    }

    .session-divider {
        height: auto;
        margin: 1 0;
        color: $text-muted;
        text-align: center;
    }

    #confirm-bar {
        height: auto;
        display: none;
        background: $warning 18%;
        border-top: solid $warning;
        padding: 0 2;
        align: left middle;
    }

    #confirm-bar.visible {
        display: block;
    }

    #confirm-text {
        width: 1fr;
        padding: 1 1 1 0;
    }

    #confirm-bar Button {
        margin-left: 1;
    }

    #hint-bar {
        height: 1;
        display: none;
        background: $warning 15%;
        color: $warning;
        padding: 0 2;
    }

    #hint-bar.visible {
        display: block;
    }

    #composer-wrap {
        height: auto;
        dock: bottom;
        border-top: solid $panel;
        background: $surface;
        padding: 0 1;
    }

    #composer-row {
        height: auto;
        align: left middle;
    }

    #task-input {
        width: 1fr;
        min-height: 2;
        max-height: 6;
        height: 3;
        border: none;
        background: $surface;
    }

    #stop-btn {
        min-width: 8;
        margin-left: 1;
    }

    #footer-hints {
        height: 1;
        color: $text-muted;
        padding: 0 1;
    }
    """

    BINDINGS = [
        Binding("ctrl+b", "toggle_sidebar", "Telemetry", show=False),
        Binding("ctrl+t", "toggle_voice", "Voice", show=False),
    ]

    def __init__(
        self,
        *,
        provider: str | None = None,
        model: str | ModelClient | None = None,
        base_url: str | None = None,
        effort: str | None = None,
        max_turns: int = 20,
        log_path: Path | None = None,
        auto_confirm: bool | None = None,
        driver: Any | None = None,
        stream_mode: bool | None = None,
        capture_fps: float = 4.0,
        live: bool = False,
        overlay_enabled: bool = True,
        takeover_enabled: bool = True,
    ) -> None:
        super().__init__()
        self._explicit_provider = provider is not None and provider != "auto"
        self._explicit_model = model is not None
        self._explicit_base_url = base_url is not None
        self._explicit_effort = effort is not None
        self._explicit_auto_confirm = auto_confirm is not None
        self._explicit_stream_mode = stream_mode is not None
        self._injected_model_client = model is not None and not isinstance(model, str)

        self._provider = provider if provider is not None else "auto"
        self._model_arg: str | None = model if isinstance(model, str) or model is None else None
        self._cli_base_url: str | None = base_url
        self._base_url: str | None = base_url
        self._effort = effort if effort is not None else "none"
        self._max_turns = max_turns
        self._log_path = log_path
        self._persisted_auto_confirm = bool(auto_confirm) if auto_confirm is not None else False
        self._session_auto_confirm = False
        self._live = live
        self._persisted_stream_mode = bool(stream_mode) if stream_mode is not None else True
        self._stream_mode = self._persisted_stream_mode or live
        self._capture_fps = capture_fps

        self._desktop_driver: Any | None = driver
        self._model_client: ModelClient | None = (
            model if model is not None and not isinstance(model, str) else None
        )
        self._agent: DesktopAgent | None = None
        self._run_task: asyncio.Task[None] | None = None
        self._pending_confirm: asyncio.Future[bool] | None = None
        self._closing = False
        self._stop_requested = False
        self._state = "idle"
        self._last_timing = ""
        self._last_esc_time = 0.0
        self._esc_hint_timer: Timer | None = None
        self._spinner_timer: Timer | None = None

        self._sidebar_user_open = False
        self._active_task_block: TaskBlock | None = None
        self._task_outcome_status: Literal["DONE", "STOPPED", "ERROR"] | None = None
        self._task_outcome_text: str = ""
        self._last_task: str | None = None
        self._history: list[str] = []
        self._overlay_enabled = bool(overlay_enabled)
        self._takeover_enabled = bool(takeover_enabled)
        self._overlay = ScreenOverlay(enabled=self._overlay_enabled)
        self._interrupt_monitor = GlobalInterruptMonitor(
            self._on_global_interrupt,
            enabled=self._takeover_enabled,
        )
        self._voice_recorder: VoiceRecorder | None = None
        self._voice_transcribing = False
        self._voice_task: asyncio.Task[None] | None = None
        self._voice_generation = 0
        self._app_loop: asyncio.AbstractEventLoop | None = None
        self._run_generation = 0

    @property
    def _auto_confirm(self) -> bool:
        return self._persisted_auto_confirm or self._session_auto_confirm

    def compose(self) -> ComposeResult:
        yield Static("swoop | initializing…", id="status-bar", markup=False)
        with Horizontal(id="main-body"):
            yield VerticalScroll(id="timeline")
            yield TelemetrySidebar(id="sidebar")
        with Horizontal(id="confirm-bar"):
            yield Static("", id="confirm-text")
            yield Button("[Y] Allow", id="confirm-yes", variant="success")
            yield Button("[N/Esc] Deny", id="confirm-no", variant="error")
            yield Button("[A] Auto-approve session", id="confirm-auto", variant="warning")
        yield Static("", id="hint-bar", markup=False)
        with Vertical(id="composer-wrap"):
            with Horizontal(id="composer-row"):
                yield PromptComposer(id="task-input")
                yield Button("Stop", id="stop-btn", variant="error", disabled=True)
            yield Static(
                "Enter send · Shift+Enter newline · ↑/↓ history · Ctrl+T voice · Ctrl+B telemetry · /help",
                id="footer-hints",
                markup=False,
            )

    async def on_mount(self) -> None:
        self._app_loop = asyncio.get_running_loop()
        if self.is_headless:
            self._overlay._spawn = False
            self._interrupt_monitor._enabled = False
        cfg = load_config()
        if not self._explicit_provider and cfg.provider and cfg.provider != "auto":
            self._provider = cfg.provider

        same_provider_as_cfg = (not self._explicit_provider) or (self._provider == cfg.provider)
        if not self._explicit_model and same_provider_as_cfg and cfg.model:
            self._model_arg = cfg.model
        if not self._explicit_base_url and same_provider_as_cfg and cfg.base_url:
            self._base_url = cfg.base_url
        if not self._explicit_effort and cfg.reasoning_effort:
            self._effort = cfg.reasoning_effort
        if not self._explicit_auto_confirm:
            self._persisted_auto_confirm = cfg.auto_confirm
        if not self._explicit_stream_mode:
            self._persisted_stream_mode = cfg.stream_mode
            self._stream_mode = cfg.stream_mode or self._live

        self._history = load_history()
        if self._history:
            self._last_task = self._history[-1]
        composer = self.query_one("#task-input", PromptComposer)
        composer.set_history(self._history)

        if self._desktop_driver is None:
            self._desktop_driver = DesktopDriver()
        try:
            await self._desktop_driver.start()
        except Exception as exc:
            self._add_system_note(
                Text.assemble(("Driver start failed: ", "bold red"), (str(exc), ""))
            )

        needs_onboarding = not self._injected_model_client and not has_any_credentials()
        if needs_onboarding:
            self._add_system_note(
                Text.assemble(
                    ("Welcome to swoop!", "bold yellow"),
                    (" No model credentials configured yet.\nRun ", ""),
                    ("/login", "cyan"),
                    (
                        " to sign in with GitHub Copilot, OpenAI, Gemini, or an OpenAI-compatible endpoint.",
                        "",
                    ),
                )
            )
        else:
            try:
                if self._model_client is None:
                    self._model_client = create_model_client(
                        provider=self._provider,
                        model=self._model_arg,
                        base_url=self._cli_base_url,
                        reasoning_effort=self._effort,
                        live=self._live,
                    )
                self._agent = self._build_agent(self._model_client)
            except Exception as exc:
                self._add_system_note(
                    Text.assemble(
                        ("Model init failed: ", "bold red"),
                        (str(exc), ""),
                        ("\nRun ", ""),
                        ("/login", "cyan"),
                        (" to configure credentials.", ""),
                    )
                )

        if self._overlay_enabled and self._overlay.unavailable_reason:
            self._add_system_note(
                Text.assemble(
                    ("Overlay unavailable: ", "dim yellow"),
                    (self._overlay.unavailable_reason, "dim"),
                )
            )
        self._spinner_timer = self.set_interval(0.1, self._tick_spinner)
        self._sync_sidebar_visibility()
        self._refresh_status()
        composer.focus()

    async def on_unmount(self) -> None:
        already_stopping = self._stop_requested
        self._closing = True
        self._stop_requested = True
        if self._spinner_timer is not None:
            self._spinner_timer.stop()
        if self._esc_hint_timer is not None:
            self._esc_hint_timer.stop()
        if self._agent is not None:
            self._agent.stop()
        if self._pending_confirm is not None and not self._pending_confirm.done():
            self._pending_confirm.set_result(False)
        if self._run_task is not None and not self._run_task.done():
            if not already_stopping:
                self._run_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._run_task
        if self._model_client is not None:
            with contextlib.suppress(Exception):
                await self._model_client.aclose()
        if self._desktop_driver is not None:
            with contextlib.suppress(Exception):
                await self._desktop_driver.close()
        if self._voice_task is not None and not self._voice_task.done():
            self._voice_generation += 1
            self._voice_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._voice_task
        self._voice_task = None
        self._app_loop = None
        if self._voice_recorder is not None and self._voice_recorder.is_recording:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(self._voice_recorder.stop)
        with contextlib.suppress(Exception):
            await asyncio.to_thread(self._interrupt_monitor.stop)
        with contextlib.suppress(Exception):
            await asyncio.to_thread(self._overlay.stop)

    def _on_global_interrupt(self, reason: str, expected_gen: int | None = None) -> None:
        loop = self._app_loop
        if expected_gen is None or self._closing or loop is None or loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(self._apply_global_interrupt_ui, expected_gen, reason)

    def _apply_global_interrupt_ui(self, expected_gen: int, reason: str = "") -> None:
        if self._closing or not self.is_mounted or expected_gen != self._run_generation:
            return
        if self._pending_confirm is not None and not self._pending_confirm.done():
            self._pending_confirm.set_result(False)
        if self._run_task is not None and not self._run_task.done():
            self._stop_requested = True
            self._state = "stopping"
            self._refresh_status()

    def _build_agent(self, model_client: ModelClient) -> DesktopAgent:
        assert self._desktop_driver is not None
        return DesktopAgent(
            self._desktop_driver,
            model_client,
            max_turns=self._max_turns,
            log_path=self._log_path,
            on_event=self._handle_agent_event,
            on_confirm=None if self._auto_confirm else self._request_confirm,
            stream_mode=self._stream_mode,
            capture_fps=self._capture_fps,
            continue_session=True,
            overlay=self._overlay,
            interrupt_monitor=self._interrupt_monitor,
        )

    def _persist_config(self) -> None:
        save_config(
            SwoopConfig(
                provider=self._provider,
                model=self._model_arg,
                base_url=self._base_url,
                reasoning_effort=self._effort,
                auto_confirm=self._persisted_auto_confirm,
                stream_mode=self._persisted_stream_mode,
            )
        )

    async def _swap_model_client(
        self,
        *,
        provider: str | None = None,
        model: str | None = _UNSET,
        base_url: str | None = _UNSET,
        api_key: str | None = None,
    ) -> None:
        provider_changed = provider is not None and (
            _canonical_provider(provider) != _canonical_provider(self._provider)
        )
        if provider is not None:
            self._provider = provider
        if model is not _UNSET:
            self._model_arg = model
        if provider_changed:
            self._cli_base_url = None
            self._base_url = None
        if base_url is not _UNSET:
            effective_base_url = base_url
            self._base_url = base_url
        else:
            effective_base_url = self._cli_base_url

        new_client = create_model_client(
            provider=self._provider,
            model=self._model_arg,
            base_url=effective_base_url,
            api_key=api_key,
            reasoning_effort=self._effort,
            live=self._live,
        )
        old_client = self._model_client
        self._model_client = new_client
        if self._agent is not None:
            self._agent.model = new_client
        elif self._desktop_driver is not None:
            self._agent = self._build_agent(new_client)

        if old_client is not None and old_client is not new_client:
            with contextlib.suppress(Exception):
                await old_client.aclose()

        self._refresh_status()

    def _model_label(self) -> str:
        if self._model_client is not None:
            return self._model_client.model_name
        return self._model_arg or self._provider

    def _refresh_status(self) -> None:
        if self._closing or not self.is_mounted:
            return
        segments: list[tuple[str, str]] = [
            ("swoop", "bold"),
            ("  |  model: ", ""),
            (self._model_label(), "cyan"),
        ]
        if self._provider and self._provider != "auto":
            segments.append((f"  |  provider: {self._provider}", ""))
        if self._agent is not None:
            steps = getattr(self._agent, "session_step_count", 0)
            if steps > 0:
                segments.append((f"  |  session: {steps}", ""))
        if self._auto_confirm:
            label = "auto:on" if self._persisted_auto_confirm else "auto:session"
            segments.append(("  |  ", ""))
            segments.append((label, "yellow"))
        if self._voice_recorder is not None and self._voice_recorder.is_recording:
            segments.append(("  |  ", ""))
            segments.append(("mic:rec", "bold red"))
        elif self._voice_transcribing:
            segments.append(("  |  ", ""))
            segments.append(("mic:transcribing", "yellow"))
        segments.append((f"  |  state: {self._state}", ""))
        if self._last_timing:
            segments.append(("  |  ", ""))
            segments.append((self._last_timing, "dim"))
        with contextlib.suppress(NoMatches):
            self.query_one("#status-bar", Static).update(Text.assemble(*segments))

    def _sync_sidebar_visibility(self) -> None:
        if self._closing or not self.is_mounted:
            return
        with contextlib.suppress(NoMatches):
            sidebar = self.query_one("#sidebar", TelemetrySidebar)
            should_show = self._sidebar_user_open and self.size.width >= _SIDEBAR_MIN_COLS
            sidebar.set_class(should_show, "visible")

    def on_resize(self, _event: Resize) -> None:
        self._sync_sidebar_visibility()

    def action_toggle_sidebar(self) -> None:
        if self.size.width < _SIDEBAR_MIN_COLS and not self._sidebar_user_open:
            self._add_system_note(
                Text(
                    f"Telemetry sidebar requires at least {_SIDEBAR_MIN_COLS} columns "
                    f"(current: {self.size.width}).",
                    style="dim",
                )
            )
            return
        self._sidebar_user_open = not self._sidebar_user_open
        self._sync_sidebar_visibility()

    def _resolve_voice_credentials(self) -> tuple[str, str] | None:
        auth = load_auth()
        for prov in ("openai", "openai-compat"):
            cred = auth.get(prov)
            if cred is not None and cred.api_key.strip():
                return cred.api_key.strip(), (cred.base_url or DEFAULT_OPENAI_BASE_URL)
        env_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if env_key:
            env_url = os.environ.get("OPENAI_BASE_URL", "").strip() or DEFAULT_OPENAI_BASE_URL
            return env_key, env_url
        return None

    async def _toggle_voice(self) -> None:
        if self._voice_transcribing:
            self._add_system_note(Text("Voice transcription already in progress.", style="dim"))
            return

        if self._voice_recorder is not None and self._voice_recorder.is_recording:
            wav_bytes = self._voice_recorder.stop()
            self._refresh_status()
            creds = self._resolve_voice_credentials()
            if creds is None:
                self._add_system_note(
                    Text.assemble(
                        (
                            "Voice transcription requires an OpenAI or OpenAI-Compat API key. Run ",
                            "yellow",
                        ),
                        ("/login", "cyan"),
                        (" to configure one.", "yellow"),
                    )
                )
                return
            api_key, base_url = creds
            self._voice_generation += 1
            gen = self._voice_generation
            self._voice_transcribing = True
            self._refresh_status()
            self._add_system_note(Text("Transcribing voice…", style="dim"))
            self._voice_task = asyncio.create_task(
                self._run_voice_transcription(wav_bytes, api_key, base_url, gen),
                name="swoop-voice-transcribe",
            )
            return

        try:
            _import_sounddevice()
        except VoiceUnavailableError:
            self._add_system_note(
                Text("Install voice support: pip install 'swoop[voice]'", style="yellow")
            )
            return

        if self._resolve_voice_credentials() is None:
            self._add_system_note(
                Text.assemble(
                    (
                        "Voice transcription requires an OpenAI or OpenAI-Compat API key. Run ",
                        "yellow",
                    ),
                    ("/login", "cyan"),
                    (" to configure one.", "yellow"),
                )
            )
            return

        recorder = self._voice_recorder or VoiceRecorder()
        try:
            recorder.start()
        except VoiceUnavailableError:
            self._add_system_note(
                Text("Install voice support: pip install 'swoop[voice]'", style="yellow")
            )
            return
        except Exception as exc:
            self._add_system_note(
                Text.assemble(("Voice recording failed: ", "bold red"), (str(exc), ""))
            )
            return

        self._voice_recorder = recorder
        self._refresh_status()
        self._add_system_note(
            Text(
                "Recording voice… press Ctrl+T or run /voice again to stop and transcribe.",
                style="cyan",
            )
        )

    async def _run_voice_transcription(
        self,
        wav_bytes: bytes,
        api_key: str,
        base_url: str,
        gen: int,
    ) -> None:
        try:
            text = await transcribe_audio(
                wav_bytes,
                api_key=api_key,
                base_url=base_url,
            )
        except asyncio.CancelledError:
            return
        except Exception as exc:
            if not self._closing and self.is_mounted and gen == self._voice_generation:
                self._add_system_note(
                    Text.assemble(("Voice transcription failed: ", "bold red"), (str(exc), ""))
                )
            return
        finally:
            if gen == self._voice_generation:
                self._voice_transcribing = False
                self._voice_task = None
                if not self._closing and self.is_mounted:
                    self._refresh_status()

        if self._closing or not self.is_mounted or gen != self._voice_generation:
            return
        self._add_system_note(Text.assemble(("Voice: ", "cyan"), (text, "")))
        if self._agent is not None and (self._run_task is None or self._run_task.done()):
            self._start_task(text)
        else:
            with contextlib.suppress(NoMatches):
                composer = self.query_one("#task-input", PromptComposer)
                composer.text = text
                composer.focus()


    async def action_toggle_voice(self) -> None:
        await self._toggle_voice()

    def _scroll_timeline_end(self) -> None:
        if self._closing or not self.is_mounted:
            return
        with contextlib.suppress(NoMatches):
            self.query_one("#timeline", VerticalScroll).scroll_end(animate=False)

    def _add_system_note(self, content: Text | str) -> None:
        if self._closing or not self.is_mounted:
            return
        renderable = content if isinstance(content, Text) else Text(content)
        with contextlib.suppress(NoMatches):
            timeline = self.query_one("#timeline", VerticalScroll)
            timeline.mount(Static(renderable, classes="system-note"))
        self._scroll_timeline_end()

    def _tick_spinner(self) -> None:
        if self._closing or not self.is_mounted:
            return
        if self._active_task_block is not None:
            self._active_task_block.tick()

    def _handle_agent_event(self, event: AgentEvent) -> None:
        if self._closing or not self.is_mounted:
            return
        turn = event.data.get("turn")
        turn_num = int(turn) if isinstance(turn, int) else None
        block = self._active_task_block

        if event.kind == "phase":
            phase = str(event.data.get("phase") or event.text or "running")
            self._state = phase
            self._refresh_status()
            if block is not None and turn_num is not None:
                block.ensure_turn(turn_num).set_phase(phase)
            return

        if event.kind == "observe":
            with contextlib.suppress(NoMatches):
                self.query_one("#sidebar", TelemetrySidebar).update_observe(event.data)
            if block is not None:
                block.add_line(Text(f"◎ {event.text}", style="dim"), turn=turn_num)
            self._scroll_timeline_end()
            return

        if event.kind == "note":
            line = Text.assemble(("note: ", "cyan"), (event.text, ""))
            if block is not None:
                block.add_line(line, turn=turn_num)
            else:
                self._add_system_note(line)
            self._scroll_timeline_end()
            return

        if event.kind == "action":
            self._state = "executing"
            self._refresh_status()
            if block is not None:
                block.record_first_action()
                if turn_num is not None:
                    block.ensure_turn(turn_num).set_phase("executing")
                elif block.active_turn is not None:
                    block.active_turn.set_phase("executing")
                block.add_line(
                    Text.assemble(("▸ ", "bold yellow"), (event.text, "")),
                    turn=turn_num,
                )
            self._scroll_timeline_end()
            return

        if event.kind == "outcome":
            ok = bool(event.data.get("ok", True))
            icon = "✓" if ok else "✗"
            color = "green" if ok else "red"
            if block is not None:
                block.add_line(
                    Text.assemble(("  ", ""), (f"{icon} ", color), (event.text, color)),
                    turn=turn_num,
                )
            self._scroll_timeline_end()
            return

        if event.kind == "confirm":
            if block is not None:
                block.add_line(Text(f"? {event.text}", style="bold magenta"), turn=turn_num)
            self._scroll_timeline_end()
            return

        if event.kind == "timing":
            self._last_timing = event.text
            self._refresh_status()
            with contextlib.suppress(NoMatches):
                self.query_one("#sidebar", TelemetrySidebar).update_timing(event.data)
            if block is not None:
                summary_parts = []
                for key, label in _CLOCK_KEYS:
                    if key in event.data:
                        summary_parts.append(f"{label} {float(event.data[key]):.0f}ms")
                timing_summary = " · ".join(summary_parts) if summary_parts else event.text
                if turn_num is not None and turn_num in block.turns:
                    block.turns[turn_num].finish(timing_summary)
                elif block.active_turn is not None:
                    block.active_turn.finish(timing_summary)
            self._scroll_timeline_end()
            return

        if event.kind == "status":
            if "stopped by user" in event.text.lower():
                self._task_outcome_status = "STOPPED"
                self._task_outcome_text = event.text
            line = Text(event.text, style="dim")
            if block is not None:
                block.add_line(line, turn=turn_num)
            else:
                self._add_system_note(line)
            self._scroll_timeline_end()
            return

        if event.kind == "done":
            self._task_outcome_status = "DONE"
            self._task_outcome_text = event.text
            return

        if event.kind == "error":
            self._task_outcome_status = "ERROR"
            self._task_outcome_text = event.text
            if block is None:
                self._add_system_note(Text.assemble(("ERROR: ", "bold red"), (event.text, "")))
            return

    async def _request_confirm(self, req: ConfirmRequest) -> bool:
        if self._closing or not self.is_mounted:
            return False
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[bool] = loop.create_future()
        self._pending_confirm = fut
        self._state = "confirm"
        self._refresh_status()

        bar = self.query_one("#confirm-bar", Horizontal)
        label = req.command.raw.strip() or req.command.verb
        self.query_one("#confirm-text", Static).update(
            Text.assemble(
                ("High-risk action: ", "bold yellow"),
                (label, "bold"),
                (" — ", ""),
                (req.reason, ""),
            )
        )
        bar.add_class("visible")
        self.query_one("#confirm-yes", Button).focus()
        try:
            return await fut
        finally:
            self._pending_confirm = None
            if not self._closing and self.is_mounted:
                with contextlib.suppress(NoMatches):
                    bar.remove_class("visible")
                self._state = "running"
                self._refresh_status()

    def _resolve_confirm(self, approved: bool) -> None:
        if self._pending_confirm is not None and not self._pending_confirm.done():
            self._pending_confirm.set_result(approved)

    def _enable_auto_confirm_session(self) -> None:
        self._session_auto_confirm = True
        if self._agent is not None:
            self._agent.on_confirm = None
        self._refresh_status()
        self._add_system_note(Text("Auto-approve enabled for this session.", style="yellow"))

    def _show_esc_hint(self) -> None:
        if self._closing or not self.is_mounted:
            return
        with contextlib.suppress(NoMatches):
            hint = self.query_one("#hint-bar", Static)
            hint.update("Press Esc again to stop")
            hint.add_class("visible")
        if self._esc_hint_timer is not None:
            self._esc_hint_timer.stop()
        self._esc_hint_timer = self.set_timer(1.0, self._clear_esc_hint)

    def _clear_esc_hint(self) -> None:
        self._last_esc_time = 0.0
        if self._esc_hint_timer is not None:
            self._esc_hint_timer.stop()
            self._esc_hint_timer = None
        if not self._closing and self.is_mounted:
            with contextlib.suppress(NoMatches):
                hint = self.query_one("#hint-bar", Static)
                hint.update("")
                hint.remove_class("visible")

    def _stop_agent(self) -> None:
        self._clear_esc_hint()
        if self._pending_confirm is not None and not self._pending_confirm.done():
            self._pending_confirm.set_result(False)
        if self._run_task is not None and not self._run_task.done():
            self._stop_requested = True
            self._state = "stopping"
            self._refresh_status()
            if self._agent is not None:
                self._agent.stop()
            else:
                self._run_task.cancel()

    def _start_task(self, task: str) -> None:
        if self._agent is None:
            self._add_system_note(
                Text.assemble(
                    ("Agent is not initialized.", "bold red"),
                    (" Run ", ""),
                    ("/login", "cyan"),
                    (" to configure a provider.", ""),
                )
            )
            return
        if self._run_task is not None and not self._run_task.done():
            self._add_system_note(
                Text("Agent is already running; press Esc×2 or Stop first.", style="yellow")
            )
            return

        self._stop_requested = False
        self._run_generation += 1
        run_gen = self._run_generation
        self._interrupt_monitor._on_interrupt = (
            lambda reason, g=run_gen: self._on_global_interrupt(reason, g)
        )
        self._last_task = task
        self._history = append_history(task)
        self.query_one("#task-input", PromptComposer).set_history(self._history)
        self._run_task = asyncio.create_task(self._run_agent_task(task, run_gen))

    async def _run_agent_task(self, task: str, run_gen: int) -> None:
        assert self._agent is not None
        self._state = "running"
        self._task_outcome_status = None
        self._task_outcome_text = ""
        self._refresh_status()

        composer = self.query_one("#task-input", PromptComposer)
        stop_btn = self.query_one("#stop-btn", Button)
        composer.disabled = True
        stop_btn.disabled = False

        block = TaskBlock(task)
        self._active_task_block = block
        await self.query_one("#timeline", VerticalScroll).mount(block)
        self._scroll_timeline_end()

        result = ""
        try:
            if self._stop_requested or self._closing:
                self._task_outcome_status = "STOPPED"
                self._task_outcome_text = "Stopped by user"
                result = "Stopped by user"
            else:
                bound_cb = lambda reason, g=run_gen: self._on_global_interrupt(reason, g)
                self._interrupt_monitor._on_interrupt = bound_cb
                if self._agent.interrupt_monitor is not None:
                    self._agent.interrupt_monitor._on_interrupt = bound_cb
                result = await self._agent.run(task)
        except asyncio.CancelledError:
            if self._closing:
                raise
            self._task_outcome_status = "STOPPED"
            self._task_outcome_text = "Stopped by user"
            result = "Stopped by user"
        except Exception as exc:
            self._task_outcome_status = "ERROR"
            self._task_outcome_text = str(exc)
            result = str(exc)
        finally:
            self._active_task_block = None
            if not self._closing and self.is_mounted:
                status = self._task_outcome_status
                text = self._task_outcome_text or result
                if status is None:
                    if "stopped by user" in text.lower() or "paused by user" in text.lower():
                        status = "STOPPED"
                    elif text.lower().startswith("error:") or "reached max_turns" in text.lower():
                        status = "ERROR"
                    else:
                        status = "DONE"
                block.complete(status, text)
                self._clear_esc_hint()
                self._state = "idle"
                with contextlib.suppress(NoMatches):
                    composer.disabled = False
                    stop_btn.disabled = True
                self._refresh_status()
                self._scroll_timeline_end()
                with contextlib.suppress(NoMatches):
                    composer.focus()

    async def _retire_model_client(self) -> None:
        old_client = self._model_client
        self._model_client = None
        self._agent = None
        if old_client is not None:
            with contextlib.suppress(Exception):
                await old_client.aclose()

    async def _handle_slash_command(self, raw: str) -> None:
        parts = raw.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "/help":
            self._add_system_note(_build_help_text())
            return

        if cmd == "/login":
            self.push_screen(
                LoginModal(current_provider=self._provider),
                callback=self._on_login_modal_closed,
            )
            return

        if cmd == "/logout":
            canon_target = _canonical_provider(arg) if arg else None
            removed = delete_credential(canon_target)
            if removed:
                canon_active = _canonical_provider(self._provider)
                canon_removed = {_canonical_provider(p) for p in removed}
                active_affected = (
                    canon_target is None
                    or canon_active in canon_removed
                    or canon_active == "auto"
                )
                if active_affected:
                    await self._retire_model_client()
                    self._provider = "auto"
                    self._model_arg = None
                    self._cli_base_url = None
                    self._base_url = None
                    self._persist_config()
                    self._refresh_status()
                self._add_system_note(
                    Text.assemble(
                        ("Logged out: ", "green"),
                        (", ".join(removed), ""),
                        (
                            " (active model client retired; run /login to sign in)."
                            if active_affected
                            else "",
                            "dim",
                        ),
                    )
                )
            else:
                msg = (
                    f"No saved credentials for '{arg}'."
                    if arg
                    else "No saved credentials to remove."
                )
                self._add_system_note(Text(msg, style="dim"))
            return

        if cmd == "/model":
            if arg:
                await self._apply_model_selection(None, arg)
            else:
                self.push_screen(
                    ModelModal(
                        current_provider=self._provider,
                        current_model=self._model_label(),
                    ),
                    callback=self._on_model_modal_closed,
                )
            return

        if cmd == "/auto":
            if not arg:
                new_val = not self._persisted_auto_confirm
                self._persisted_auto_confirm = new_val
                if not new_val:
                    self._session_auto_confirm = False
            elif arg.lower() in ("on", "true", "1", "yes"):
                self._persisted_auto_confirm = True
            elif arg.lower() in ("off", "false", "0", "no"):
                self._persisted_auto_confirm = False
                self._session_auto_confirm = False
            else:
                self._add_system_note(
                    Text.assemble(("Usage: ", "yellow"), ("/auto [on|off]", ""))
                )
                return
            if self._agent is not None:
                self._agent.on_confirm = None if self._auto_confirm else self._request_confirm
            self._persist_config()
            self._refresh_status()
            state_label = (
                "ON (auto-approving high-risk actions)"
                if self._auto_confirm
                else "OFF (prompting for high-risk actions)"
            )
            self._add_system_note(
                Text.assemble(("Auto-confirm: ", ""), (state_label, "bold"))
            )
            return

        if cmd == "/overlay":
            if not arg:
                self._overlay_enabled = not self._overlay_enabled
            elif arg.lower() in ("on", "true", "1", "yes"):
                self._overlay_enabled = True
            elif arg.lower() in ("off", "false", "0", "no"):
                self._overlay_enabled = False
            else:
                self._add_system_note(
                    Text.assemble(("Usage: ", "yellow"), ("/overlay [on|off]", ""))
                )
                return
            await asyncio.to_thread(self._overlay.stop)
            self._overlay = ScreenOverlay(
                enabled=self._overlay_enabled,
                spawn=not self.is_headless,
            )
            if self._agent is not None:
                self._agent.overlay = self._overlay
            if self._overlay_enabled and self._overlay.unavailable_reason:
                self._add_system_note(
                    Text.assemble(
                        ("Overlay unavailable: ", "yellow"),
                        (self._overlay.unavailable_reason, ""),
                    )
                )
                return
            state_label = "ON" if self._overlay_enabled else "OFF"
            self._add_system_note(
                Text.assemble(("Screen overlay: ", ""), (state_label, "bold"))
            )
            return

        if cmd == "/takeover":
            if not arg:
                self._takeover_enabled = not self._takeover_enabled
            elif arg.lower() in ("on", "true", "1", "yes"):
                self._takeover_enabled = True
            elif arg.lower() in ("off", "false", "0", "no"):
                self._takeover_enabled = False
            else:
                self._add_system_note(
                    Text.assemble(("Usage: ", "yellow"), ("/takeover [on|off]", ""))
                )
                return
            await asyncio.to_thread(self._interrupt_monitor.stop)
            active_gen = self._run_generation
            cb = (
                (lambda reason, g=active_gen: self._on_global_interrupt(reason, g))
                if self._run_task is not None and not self._run_task.done()
                else self._on_global_interrupt
            )
            self._interrupt_monitor = GlobalInterruptMonitor(
                cb,
                enabled=self._takeover_enabled and not self.is_headless,
            )
            if self._agent is not None:
                self._agent.interrupt_monitor = self._interrupt_monitor
            if self._takeover_enabled and self._run_task is not None and not self._run_task.done():
                await asyncio.to_thread(self._interrupt_monitor.start)
            state_label = "ON" if self._takeover_enabled else "OFF"
            self._add_system_note(
                Text.assemble(("Global takeover: ", ""), (state_label, "bold"))
            )
            return

        if cmd == "/voice":
            await self._toggle_voice()
            return

        if cmd == "/rerun":
            if not self._last_task:
                self._add_system_note(Text("No previous task to re-run.", style="dim"))
                return
            self._start_task(self._last_task)
            return

        if cmd in ("/new", "/reset"):
            self._session_auto_confirm = False
            if self._agent is not None:
                self._agent.reset_session()
                self._agent.on_confirm = None if self._auto_confirm else self._request_confirm
            timeline = self.query_one("#timeline", VerticalScroll)
            timeline.mount(
                Static(
                    "──────────  new session  ──────────",
                    classes="session-divider",
                    markup=False,
                )
            )
            self._refresh_status()
            self._scroll_timeline_end()
            return
        if cmd == "/clear":
            timeline = self.query_one("#timeline", VerticalScroll)
            await timeline.remove_children()
            self._add_system_note(
                Text("Timeline cleared (session context preserved).", style="dim")
            )
            return

        if cmd == "/history":
            entries = load_history()
            self._history = entries
            self.query_one("#task-input", PromptComposer).set_history(entries)
            if not entries:
                self._add_system_note(Text("History is empty.", style="dim"))
                return
            if arg:
                try:
                    idx = int(arg)
                except ValueError:
                    self._add_system_note(
                        Text.assemble(("Usage: ", "yellow"), ("/history [N]", ""))
                    )
                    return
                if idx < 1 or idx > len(entries):
                    self._add_system_note(
                        Text(f"History index out of range (1..{len(entries)}).", style="yellow")
                    )
                    return
                self._start_task(entries[idx - 1])
                return
            start_idx = max(0, len(entries) - 20)
            lines: list[Text] = [
                Text.assemble(
                    ("Recent tasks ", "bold"),
                    ("(run /history N to re-run)", "dim"),
                )
            ]
            for i in range(start_idx, len(entries)):
                lines.append(
                    Text.assemble(("  ", ""), (f"{i + 1:>3}", "cyan"), (f"  {entries[i]}", ""))
                )
            self._add_system_note(_join_lines(lines))
            return

        self._add_system_note(
            Text.assemble(
                ("Unknown command: ", "yellow"),
                (cmd, ""),
                (" — type ", ""),
                ("/help", "cyan"),
                (" for commands.", ""),
            )
        )

    def _on_login_modal_closed(self, result: dict[str, Any] | None) -> None:
        if result is None:
            if not self._closing and self.is_mounted:
                with contextlib.suppress(NoMatches):
                    self.query_one("#task-input", PromptComposer).focus()
            return
        asyncio.create_task(self._apply_login_result(result))

    async def _apply_login_result(self, result: dict[str, Any]) -> None:
        prov = result["provider"]
        model_name = result.get("model")
        base_url = result.get("base_url")
        api_key = result.get("api_key")
        self._cli_base_url = None
        try:
            await self._swap_model_client(
                provider=prov,
                model=model_name,
                base_url=base_url,
                api_key=api_key,
            )
            label = PROVIDER_LABELS.get(prov, prov)
            self._add_system_note(
                Text.assemble(
                    ("Logged in: ", "green"),
                    (label, "bold"),
                    (" (", ""),
                    (self._model_label(), "cyan"),
                    (")", ""),
                )
            )
        except Exception as exc:
            self._add_system_note(
                Text.assemble(
                    ("Saved credentials, but model init failed: ", "bold red"),
                    (str(exc), ""),
                )
            )
        finally:
            if not self._closing and self.is_mounted:
                with contextlib.suppress(NoMatches):
                    self.query_one("#task-input", PromptComposer).focus()

    def _on_model_modal_closed(self, result: tuple[str | None, str] | None) -> None:
        if result is None:
            if not self._closing and self.is_mounted:
                with contextlib.suppress(NoMatches):
                    self.query_one("#task-input", PromptComposer).focus()
            return
        prov, model_name = result
        asyncio.create_task(self._apply_model_selection(prov, model_name))

    async def _apply_model_selection(self, provider: str | None, model_name: str) -> None:
        try:
            same_provider = provider is None or (
                _canonical_provider(provider) == _canonical_provider(self._provider)
            )
            base_url_override = self._cli_base_url if same_provider else None
            await self._swap_model_client(
                provider=provider,
                model=model_name,
                base_url=base_url_override,
            )
            self._persist_config()
            self._add_system_note(
                Text.assemble(
                    ("Model switched to ", "green"),
                    (self._model_label(), "cyan"),
                )
            )
        except Exception as exc:
            self._add_system_note(
                Text.assemble(("Failed to switch model: ", "bold red"), (str(exc), ""))
            )
        finally:
            if not self._closing and self.is_mounted:
                with contextlib.suppress(NoMatches):
                    self.query_one("#task-input", PromptComposer).focus()

    async def on_prompt_composer_submitted(self, event: PromptComposer.Submitted) -> None:
        text = event.value.strip()
        if not text:
            return
        event.composer.clear_input()
        if text.startswith("/"):
            await self._handle_slash_command(text)
            return
        self._start_task(text)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        btn_id = event.button.id
        if btn_id == "stop-btn":
            self._stop_agent()
        elif btn_id == "confirm-yes":
            self._resolve_confirm(True)
        elif btn_id == "confirm-no":
            self._resolve_confirm(False)
        elif btn_id == "confirm-auto":
            self._enable_auto_confirm_session()
            self._resolve_confirm(True)

    def on_key(self, event: Key) -> None:
        if len(self.screen_stack) > 1:
            return

        if self._pending_confirm is not None and not self._pending_confirm.done():
            if event.key in ("y", "Y"):
                self._resolve_confirm(True)
                event.stop()
                return
            if event.key in ("n", "N", "escape"):
                self._resolve_confirm(False)
                event.stop()
                return
            if event.key in ("a", "A"):
                self._enable_auto_confirm_session()
                self._resolve_confirm(True)
                event.stop()
                return

        if event.key == "escape":
            if self._run_task is not None and not self._run_task.done():
                now = time.monotonic()
                if self._last_esc_time > 0 and (now - self._last_esc_time) <= 1.0:
                    self._stop_agent()
                else:
                    self._last_esc_time = now
                    self._show_esc_hint()
                event.stop()
            return

        if event.key == "ctrl+c":
            if self._run_task is not None and not self._run_task.done():
                self._stop_agent()
                event.stop()
            else:
                self.exit()


async def _run_smoke() -> int:
    driver = DesktopDriver()
    await driver.start()
    try:
        info = await driver.smoke_info()
    finally:
        await driver.close()
    print(json.dumps(info, indent=2, default=str))
    return 0


async def _stdin_confirm(req: ConfirmRequest) -> bool:
    if not sys.stdin.isatty():
        return False
    label = req.command.raw.strip() or req.command.verb
    prompt = f"[confirm] Allow '{label}' ({req.reason})? [y/N]: "
    answer = await asyncio.to_thread(input, prompt)
    return answer.strip().lower() in ("y", "yes")


def _print_cli_event(event: AgentEvent) -> None:
    prefix = event.kind.upper()
    print(f"[{prefix}] {event.text}", flush=True)


async def _run_once(args: argparse.Namespace) -> int:
    cfg = load_config()
    provider = args.provider if args.provider is not None else "auto"
    stream_mode = (
        args.stream if args.stream is not None else cfg.stream_mode
    ) or args.live
    auto_confirm = (
        bool(args.auto_confirm) if args.auto_confirm is not None else cfg.auto_confirm
    )

    driver = DesktopDriver()
    model = create_model_client(
        provider=provider,
        model=args.model,
        base_url=args.base_url,
        reasoning_effort=args.effort,
        live=args.live,
    )
    agent = DesktopAgent(
        driver,
        model,
        max_turns=args.max_turns,
        log_path=args.log,
        on_event=_print_cli_event,
        on_confirm=None if auto_confirm else _stdin_confirm,
        stream_mode=stream_mode,
        capture_fps=args.fps,
    )
    await driver.start()
    try:
        result = await agent.run(args.once)
        print(result, flush=True)
        return 0
    except KeyboardInterrupt:
        agent.stop()
        return 130
    finally:
        await model.aclose()
        await driver.close()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="swoop",
        description="Cross-platform desktop computer-use agent.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run DesktopDriver.smoke_info() and print JSON.",
    )
    parser.add_argument(
        "--once",
        type=str,
        default=None,
        metavar="TASK",
        help="Run a single task headlessly and print live events.",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="Model provider: auto|copilot|openai|gemini|openai-compat (default: auto).",
    )
    parser.add_argument("--model", default=None, help="Model name override.")
    parser.add_argument("--base-url", default=None, help="Custom OpenAI-compatible base URL.")
    parser.add_argument("--effort", default=None, help="Reasoning effort (default: none).")
    parser.add_argument(
        "--max-turns",
        type=int,
        default=20,
        help="Maximum observe-plan-act turns (default: 20).",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Optional JSONL path for 6-clock StepTiming logs.",
    )
    parser.add_argument(
        "--auto-confirm",
        action="store_true",
        default=None,
        help="Automatically approve high-risk actions without prompting.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        dest="stream",
        default=None,
        help="Enable continuous video CaptureRing + visual settle mode (default: enabled).",
    )
    parser.add_argument(
        "--no-stream",
        action="store_false",
        dest="stream",
        help="Disable continuous video CaptureRing mode.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=4.0,
        help="CaptureRing FPS in stream mode (default: 4.0).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Enable live WebSocket video-streaming model channel with HTTP SSE fallback.",
    )
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        default=False,
        help="Disable transparent click-through screen overlay during agent runs.",
    )
    parser.add_argument(
        "--no-takeover",
        action="store_true",
        default=False,
        help="Disable global mouse/Esc human takeover interrupt monitor.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.smoke:
        return asyncio.run(_run_smoke())

    if args.once is not None:
        return asyncio.run(_run_once(args))

    app = SwoopApp(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        effort=args.effort,
        max_turns=args.max_turns,
        log_path=args.log,
        auto_confirm=args.auto_confirm,
        stream_mode=args.stream,
        capture_fps=args.fps,
        live=args.live,
        overlay_enabled=not args.no_overlay,
        takeover_enabled=not args.no_takeover,
    )
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
