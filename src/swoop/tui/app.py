"""Primary-screen omp / Claude Code style TUI application powered by prompt_toolkit + rich."""

from __future__ import annotations

import asyncio
from collections import deque
import contextlib
from contextlib import asynccontextmanager
import os
from pathlib import Path
import re
import time
from typing import Any, AsyncIterator, Literal, TextIO

from prompt_toolkit.application import Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.key_processor import KeyPressEvent
from prompt_toolkit.layout import (
    ConditionalContainer,
    Float,
    FloatContainer,
    HSplit,
    Layout,
    VSplit,
    Window,
    WindowAlign,
)
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.menus import CompletionsMenu
from prompt_toolkit.layout.processors import PasswordProcessor
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.text import Text

from swoop.agent import AgentEvent, DesktopAgent
from swoop.auth import (
    PROVIDER_LABELS,
    SwoopConfig,
    append_history,
    delete_credential,
    has_any_credentials,
    load_auth,
    load_config,
    load_history,
    save_config,
)
from swoop.driver import DesktopDriver
from swoop.interrupt import GlobalInterruptMonitor
from swoop.model import DEFAULT_OPENAI_BASE_URL, ModelClient, create_model_client
from swoop.overlay import ScreenOverlay
from swoop.tui.completer import SlashCompleter
from swoop.tui.menus import ConfirmMenu, LoginWizard, ModelPickerMenu
from swoop.tui.osc import OscBlockedKind, OscStatus, emit_osc_7501
from swoop.tui.renderer import (
    render_action_line,
    render_confirm_event_line,
    render_help,
    render_history_list,
    render_note_line,
    render_outcome_line,
    render_session_divider,
    render_startup_header,
    render_system_note,
    render_task_summary,
    render_telemetry_dump,
    render_turn_timing,
    render_user_prompt,
)
from swoop.types import ConfirmRequest
from swoop.voice import VoiceRecorder, VoiceUnavailableError, _import_sounddevice, transcribe_audio

_UNSET: Any = object()
_HC_ENVELOPE_RE = re.compile(r"^<hc(?:\s+[^>]*)?>\s*(.*?)\s*</hc>$", re.DOTALL)
_SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")

_TUI_STYLE = Style.from_dict(
    {
        "composer.border": "bold fg:#7aa2f7",
        "composer.border.running": "bold fg:#e0af68",
        "composer.gutter": "bold fg:#7aa2f7",
        "composer.gutter.running": "bold fg:#e0af68",
        "composer.surface": "bg:default fg:default",
        "prompt": "bold fg:#7aa2f7",
        "prompt.panel": "bold fg:#7aa2f7",
        "dim": "fg:#6c7086",
        "activity.spinner": "bold fg:#7aa2f7",
        "activity.phase": "bold fg:#e0af68",
        "activity.queue": "fg:#7dcfff",
        "hint": "bold fg:#e0af68",
        "status.bar": "bg:default fg:#6c7086",
        "status.model": "bold fg:#7dcfff",
        "status.ok": "fg:#9ece6a",
        "status.guard": "fg:#7aa2f7",
        "status.warn": "bold fg:#e0af68",
        "status.rec": "bold fg:#f7768e",
        "status.dim": "fg:#6c7086",
        "confirm.warn": "bold fg:#e0af68",
        "confirm.title": "bold",
        "confirm.bar": "bold fg:#e0af68",
        "menu.title": "bold fg:#7aa2f7",
        "menu.selected": "bold fg:#7aa2f7 underline",
        "error": "bold fg:#f7768e",
        "completion-menu": "bg:default fg:default",
        "completion-menu.completion": "bg:default fg:#6c7086",
        "completion-menu.completion.current": "bold fg:#7aa2f7 underline",
        "completion-menu.meta.completion": "bg:default fg:#6c7086",
        "completion-menu.meta.completion.current": "fg:default",
    }
)


def canonical_provider(name: str) -> str:
    norm = name.strip().lower()
    if norm in ("github-copilot", "github_copilot", "gh-copilot"):
        return "copilot"
    if norm in ("compat", "openai_compat", "openai-compatible"):
        return "openai-compat"
    return norm


class SwoopApp:
    """Primary-screen omp / Claude Code style TUI for swoop (prompt_toolkit + rich)."""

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
        console: Console | None = None,
        headless: bool = False,
        osc_stream: TextIO | None = None,
    ) -> None:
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
        self._started = False
        self._stop_requested = False
        self._state = "idle"
        self._last_timing_str = ""
        self._last_timing_data: dict[str, Any] = {}
        self._last_observe_data: dict[str, Any] = {}
        self._last_esc_time = 0.0
        self._esc_hint_visible = False
        self._esc_hint_handle: asyncio.TimerHandle | None = None
        self._spinner_idx = 0
        self._spinner_task: asyncio.Task[None] | None = None

        # Active task metrics
        self._task_started_at: float = 0.0
        self._task_ttfa_s: float | None = None
        self._task_turns: set[int] = set()
        self._current_turn: int = 0
        self._current_turn_started_at: float = 0.0
        self._task_outcome_status: Literal["DONE", "STOPPED", "ERROR"] | None = None
        self._task_outcome_text: str = ""
        self._last_task: str | None = None
        self._task_queue: deque[str] = deque()

        # History & composer state
        self._history: list[str] = []
        self._history_index: int | None = None
        self._draft: str = ""

        # Inline interactive panels
        self._confirm_menu: ConfirmMenu | None = None
        self._model_menu: ModelPickerMenu | None = None
        self._login_wizard: LoginWizard | None = None

        # Desktop safety & voice
        self._overlay_enabled = bool(overlay_enabled)
        self._takeover_enabled = bool(takeover_enabled)
        self._headless = bool(headless)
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

        # Rendering & OSC 7501
        self._console = console if console is not None else Console(highlight=False, soft_wrap=True)
        self._osc_stream = osc_stream
        self._last_osc_status: OscStatus | None = None
        self._transcript: list[str] = []

        # prompt_toolkit buffers & Application (constructed lazily or ready for key dispatch)
        self._input_buffer = Buffer(
            name="composer",
            multiline=True,
            completer=SlashCompleter(),
            complete_while_typing=True,
        )
        self._panel_buffer = Buffer(name="panel_input", multiline=False)
        self._input_control: BufferControl | None = None
        self._panel_control: BufferControl | None = None
        self._ptk_app: Application[None] | None = None

    @property
    def _auto_confirm(self) -> bool:
        return self._persisted_auto_confirm or self._session_auto_confirm

    @property
    def is_running(self) -> bool:
        return self._run_task is not None and not self._run_task.done()

    @property
    def transcript(self) -> list[str]:
        """Plain-text lines printed to the primary-screen scrollback (useful for inspection/tests)."""
        return list(self._transcript)

    @property
    def queued_tasks(self) -> list[str]:
        return list(self._task_queue)

    def _has_active_panel(self) -> bool:
        return (
            self._confirm_menu is not None
            or self._model_menu is not None
            or self._login_wizard is not None
        )

    def _panel_needs_text_input(self) -> bool:
        if self._model_menu is not None and self._model_menu.custom_mode:
            return True
        if self._login_wizard is not None and self._login_wizard.needs_text_input:
            return True
        return False

    def _panel_is_password(self) -> bool:
        if self._login_wizard is not None and self._login_wizard.current_field is not None:
            return self._login_wizard.current_field.password
        return False

    def _invalidate(self) -> None:
        if self._ptk_app is not None and self._ptk_app.is_running:
            with contextlib.suppress(Exception):
                self._ptk_app.invalidate()

    def _sync_focus(self) -> None:
        if self._ptk_app is None or not self._ptk_app.is_running:
            return
        target = self._panel_control if self._panel_needs_text_input() else self._input_control
        if target is not None:
            with contextlib.suppress(Exception):
                self._ptk_app.layout.focus(target)
        self._invalidate()

    def _emit_osc(
        self,
        status: OscStatus,
        *,
        kind: OscBlockedKind | None = None,
    ) -> None:
        key = f"{status}:{kind}" if kind else status
        if key == self._last_osc_status:
            return
        self._last_osc_status = key  # type: ignore[assignment]
        emit_osc_7501(
            status,
            kind=kind,
            stream=self._osc_stream,
            force=self._osc_stream is not None,
        )

    def _print(self, renderable: Text | str) -> None:
        if self._closing:
            return
        text_obj = renderable if isinstance(renderable, Text) else Text(renderable)
        self._transcript.append(text_obj.plain)
        self._console.print(text_obj)
        self._invalidate()

    def _add_system_note(self, content: Text | str) -> None:
        self._print(render_system_note(content))

    def _model_label(self) -> str:
        if self._model_client is not None:
            return self._model_client.model_name
        return self._model_arg or self._provider

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._closing = False
        self._app_loop = asyncio.get_running_loop()
        if self._headless:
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

        if self._desktop_driver is None:
            self._desktop_driver = DesktopDriver()
        try:
            await self._desktop_driver.start()
        except Exception as exc:
            self._add_system_note(
                Text.assemble(("Driver start failed: ", "bold red"), (str(exc), ""))
            )

        needs_onboarding = not self._injected_model_client and not has_any_credentials()
        if not needs_onboarding:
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

        self._print(
            render_startup_header(
                provider=self._provider,
                model=self._model_label(),
                overlay_on=self._overlay_enabled and not self._overlay.unavailable_reason,
                takeover_on=self._takeover_enabled,
                needs_login=needs_onboarding,
            )
        )

        if self._overlay_enabled and self._overlay.unavailable_reason:
            self._add_system_note(
                Text.assemble(
                    ("Overlay unavailable: ", "dim yellow"),
                    (self._overlay.unavailable_reason, "dim"),
                )
            )
        self._emit_osc("idle")

    async def shutdown(self) -> None:
        already_stopping = self._stop_requested
        self._closing = True
        self._stop_requested = True
        self._task_queue.clear()
        self._clear_esc_hint()
        self._stop_spinner()

        if self._login_wizard is not None:
            self._login_wizard.cancel()
            self._login_wizard = None
        self._model_menu = None
        self._confirm_menu = None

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
        self._emit_osc("idle")

    @asynccontextmanager
    async def lifecycle(self) -> AsyncIterator[SwoopApp]:
        """Async context manager for headless / automated testing without a TTY."""
        await self.start()
        try:
            yield self
        finally:
            await self.shutdown()

    async def run_async(self) -> None:
        await self.start()
        self._ptk_app = self._build_ptk_app()
        try:
            with patch_stdout(raw=True):
                await self._ptk_app.run_async()
        finally:
            await self.shutdown()

    def run(self) -> None:
        asyncio.run(self.run_async())

    # ── Spinner (active only while busy) ───────────────────────────────────────

    def _ensure_spinner(self) -> None:
        if self._closing or self._headless:
            return
        if self._spinner_task is not None and not self._spinner_task.done():
            return
        self._spinner_task = asyncio.create_task(self._spinner_loop(), name="swoop-tui-spinner")

    def _stop_spinner(self) -> None:
        if self._spinner_task is not None and not self._spinner_task.done():
            self._spinner_task.cancel()
        self._spinner_task = None

    async def _spinner_loop(self) -> None:
        try:
            while not self._closing and (
                self.is_running
                or self._voice_transcribing
                or (self._voice_recorder is not None and self._voice_recorder.is_recording)
            ):
                if self._confirm_menu is None:
                    self._spinner_idx = (self._spinner_idx + 1) % len(_SPINNER_FRAMES)
                    self._invalidate()
                await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            pass

    # ── Agent & Config Management ──────────────────────────────────────────────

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
            canonical_provider(provider) != canonical_provider(self._provider)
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

        self._invalidate()

    async def _retire_model_client(self) -> None:
        old_client = self._model_client
        self._model_client = None
        self._agent = None
        if old_client is not None:
            with contextlib.suppress(Exception):
                await old_client.aclose()

    # ── Global Interrupt & Stop ────────────────────────────────────────────────

    def _on_global_interrupt(self, reason: str, expected_gen: int | None = None) -> None:
        loop = self._app_loop
        if expected_gen is None or self._closing or loop is None or loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(self._apply_global_interrupt_ui, expected_gen, reason)

    def _apply_global_interrupt_ui(self, expected_gen: int, reason: str = "") -> None:
        if self._closing or expected_gen != self._run_generation:
            return
        if self._pending_confirm is not None and not self._pending_confirm.done():
            self._pending_confirm.set_result(False)
        if self.is_running:
            self._stop_requested = True
            self._task_queue.clear()
            self._state = "stopping"
            self._invalidate()

    def _show_esc_hint(self) -> None:
        if self._closing:
            return
        self._esc_hint_visible = True
        if self._esc_hint_handle is not None:
            self._esc_hint_handle.cancel()
        loop = self._app_loop
        if loop is not None and not loop.is_closed():
            self._esc_hint_handle = loop.call_later(1.0, self._clear_esc_hint)
        self._invalidate()

    def _clear_esc_hint(self) -> None:
        self._last_esc_time = 0.0
        self._esc_hint_visible = False
        if self._esc_hint_handle is not None:
            self._esc_hint_handle.cancel()
            self._esc_hint_handle = None
        self._invalidate()

    def _stop_agent(self) -> None:
        self._clear_esc_hint()
        cleared = len(self._task_queue)
        self._task_queue.clear()
        if cleared:
            self._add_system_note(Text(f"Cleared {cleared} queued task(s).", style="dim"))
        if self._pending_confirm is not None and not self._pending_confirm.done():
            self._pending_confirm.set_result(False)
        if self.is_running:
            self._stop_requested = True
            self._state = "stopping"
            self._invalidate()
            if self._agent is not None:
                self._agent.stop()
            elif self._run_task is not None:
                self._run_task.cancel()

    # ── Task Execution, Queue, and Live Steer ──────────────────────────────────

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
        if self.is_running:
            self._enqueue_task(task)
            return

        self._stop_requested = False
        self._run_generation += 1
        run_gen = self._run_generation
        self._interrupt_monitor._on_interrupt = (
            lambda reason, g=run_gen: self._on_global_interrupt(reason, g)
        )
        self._last_task = task
        self._history = append_history(task)
        self._run_task = asyncio.create_task(self._run_agent_task(task, run_gen))

    def _enqueue_task(self, task: str) -> None:
        self._task_queue.append(task)
        self._history = append_history(task)
        self._add_system_note(
            Text.assemble(
                ("↳ Queued ", "cyan"),
                (f"(#{len(self._task_queue)}): ", "dim"),
                (task, ""),
            )
        )
        self._invalidate()

    def _steer_running_task(self, guidance: str) -> None:
        text = guidance.strip()
        if not text:
            return
        if not self.is_running or self._agent is None:
            self._add_system_note(Text("No running task to steer.", style="dim"))
            return
        if self._agent.steer(text):
            self._add_system_note(
                Text.assemble(("↳ Steer: ", "bold cyan"), (text, ""))
            )

    async def _run_agent_task(self, task: str, run_gen: int) -> None:
        assert self._agent is not None
        self._state = "running"
        self._task_started_at = time.monotonic()
        self._task_ttfa_s = None
        self._task_turns = set()
        self._current_turn = 0
        self._current_turn_started_at = self._task_started_at
        self._task_outcome_status = None
        self._task_outcome_text = ""

        self._print(render_user_prompt(task))
        self._emit_osc("working")
        self._ensure_spinner()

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
            if not self._closing:
                status = self._task_outcome_status
                text = self._task_outcome_text or result
                if status is None:
                    low = text.lower()
                    if "stopped by user" in low or "paused by user" in low:
                        status = "STOPPED"
                    elif low.startswith("error:") or "reached max_turns" in low:
                        status = "ERROR"
                    else:
                        status = "DONE"
                total_s = time.monotonic() - self._task_started_at
                self._print(
                    render_task_summary(
                        status,
                        text,
                        turns=len(self._task_turns),
                        ttfa_s=self._task_ttfa_s,
                        total_s=total_s,
                    )
                )
                self._clear_esc_hint()
                self._state = "idle"
                self._stop_spinner()
                if status == "DONE":
                    self._emit_osc("done")
                elif status == "ERROR":
                    self._emit_osc("error")
                else:
                    self._emit_osc("idle")

                # Auto-start next queued task if user did not stop.
                if (
                    not self._stop_requested
                    and status != "STOPPED"
                    and self._task_queue
                    and self._agent is not None
                ):
                    next_task = self._task_queue.popleft()
                    loop = self._app_loop
                    if loop is not None and not loop.is_closed():
                        loop.call_soon(self._start_task, next_task)
                self._invalidate()

    # ── Agent Event Stream (compact_with_note) ─────────────────────────────────

    def _handle_agent_event(self, event: AgentEvent) -> None:
        if self._closing:
            return
        turn = event.data.get("turn")
        turn_num = int(turn) if isinstance(turn, int) else None
        if turn_num is not None:
            if turn_num != self._current_turn:
                self._current_turn = turn_num
                self._current_turn_started_at = time.monotonic()
            self._task_turns.add(turn_num)

        if event.kind == "phase":
            phase = str(event.data.get("phase") or event.text or "running")
            self._state = phase
            self._invalidate()
            return

        if event.kind == "observe":
            # Keep compact primary stream clean; store full observe context for Ctrl+O telemetry.
            self._last_observe_data = dict(event.data)
            self._invalidate()
            return

        if event.kind == "note":
            self._print(render_note_line(event.text))
            return

        if event.kind == "action":
            self._state = "executing"
            if self._task_ttfa_s is None and self._task_started_at > 0:
                self._task_ttfa_s = time.monotonic() - self._task_started_at
            self._print(render_action_line(event.text))
            return

        if event.kind == "outcome":
            ok = bool(event.data.get("ok", True))
            self._print(render_outcome_line(ok, event.text))
            return

        if event.kind == "confirm":
            self._print(render_confirm_event_line(event.text))
            return

        if event.kind == "timing":
            # Keep 6-clock breakdown out of the main stream; inspect on demand via Ctrl+O / /telemetry.
            self._last_timing_str = event.text
            self._last_timing_data = dict(event.data)
            self._invalidate()
            return

        if event.kind == "status":
            if "stopped by user" in event.text.lower() or "paused by user" in event.text.lower():
                self._task_outcome_status = "STOPPED"
                self._task_outcome_text = event.text
            if event.data.get("steer") or event.data.get("task"):
                # Steer already printed by _steer_running_task; task prompt already printed by _run_agent_task.
                return
            self._add_system_note(Text(event.text, style="dim"))
            return

        if event.kind == "done":
            self._task_outcome_status = "DONE"
            self._task_outcome_text = event.text
            return

        if event.kind == "error":
            self._task_outcome_status = "ERROR"
            self._task_outcome_text = event.text
            if not self.is_running:
                self._add_system_note(Text.assemble(("ERROR: ", "bold red"), (event.text, "")))
            return

    # ── Inline Confirmation ────────────────────────────────────────────────────

    async def _request_confirm(self, req: ConfirmRequest) -> bool:
        if self._closing:
            return False
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[bool] = loop.create_future()
        self._pending_confirm = fut
        self._confirm_menu = ConfirmMenu(req)
        self._state = "confirm"
        self._emit_osc("blocked", kind="permission")
        self._invalidate()
        try:
            return await fut
        finally:
            self._pending_confirm = None
            self._confirm_menu = None
            if not self._closing:
                self._state = "running"
                self._emit_osc("working")
                self._invalidate()

    def _resolve_confirm_choice(self, choice: Literal["allow", "auto", "deny"]) -> None:
        if choice == "auto":
            self._enable_auto_confirm_session()
            approved = True
        elif choice == "allow":
            approved = True
        else:
            approved = False
        if self._pending_confirm is not None and not self._pending_confirm.done():
            self._pending_confirm.set_result(approved)

    def _enable_auto_confirm_session(self) -> None:
        self._session_auto_confirm = True
        if self._agent is not None:
            self._agent.on_confirm = None
        self._add_system_note(Text("Auto-approve enabled for this session.", style="yellow"))
        self._invalidate()

    # ── Inline Model Picker & Login Wizard ─────────────────────────────────────

    def open_model_picker(self) -> None:
        self._model_menu = ModelPickerMenu(
            current_provider=self._provider,
            current_model=self._model_label(),
        )
        self._panel_buffer.text = ""
        self._sync_focus()

    def open_login_wizard(self) -> None:
        self._login_wizard = LoginWizard(
            current_provider=self._provider,
            on_update=self._on_login_wizard_update,
            on_complete=self._on_login_wizard_complete,
        )
        self._panel_buffer.text = ""
        self._sync_focus()

    def _on_login_wizard_update(self) -> None:
        self._panel_buffer.text = ""
        self._sync_focus()

    def _on_login_wizard_complete(self, result: dict[str, Any] | None) -> None:
        self._login_wizard = None
        self._panel_buffer.text = ""
        self._sync_focus()
        if result is not None and not self._closing:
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

    async def _apply_model_selection(self, provider: str | None, model_name: str) -> None:
        try:
            same_provider = provider is None or (
                canonical_provider(provider) == canonical_provider(self._provider)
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

    # ── Voice Input ────────────────────────────────────────────────────────────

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
            self._invalidate()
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
            self._ensure_spinner()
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
        self._ensure_spinner()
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
            if not self._closing and gen == self._voice_generation:
                self._add_system_note(
                    Text.assemble(("Voice transcription failed: ", "bold red"), (str(exc), ""))
                )
            return
        finally:
            if gen == self._voice_generation:
                self._voice_transcribing = False
                self._voice_task = None
                if not self._closing:
                    self._invalidate()

        if self._closing or gen != self._voice_generation:
            return
        self._add_system_note(Text.assemble(("Voice: ", "cyan"), (text, "")))
        if self._agent is not None and not self.is_running:
            self._start_task(text)
        else:
            self._input_buffer.text = text
            self._invalidate()

    # ── Slash Commands & Submission ────────────────────────────────────────────

    async def submit_input(self, raw: str) -> None:
        text = raw.strip()
        if not text:
            return
        if not text.startswith("/"):
            hc_match = _HC_ENVELOPE_RE.match(text)
            if hc_match is not None:
                inner = hc_match.group(1).strip()
                if inner.startswith("/"):
                    text = inner
        if text.startswith("/"):
            await self._handle_slash_command(text)
            return
        self._start_task(text)

    async def _handle_slash_command(self, raw: str) -> None:
        parts = raw.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "/help":
            self._print(render_help())
            return

        if cmd in ("/quit", "/exit"):
            if self._ptk_app is not None and self._ptk_app.is_running:
                self._ptk_app.exit()
            return

        if cmd == "/telemetry":
            self._print(render_telemetry_dump(self._last_timing_data, self._last_observe_data))
            return

        if cmd == "/steer":
            if not arg:
                self._add_system_note(
                    Text.assemble(("Usage: ", "yellow"), ("/steer <guidance>", ""))
                )
                return
            self._steer_running_task(arg)
            return

        if cmd == "/queue":
            if arg.lower() == "clear":
                count = len(self._task_queue)
                self._task_queue.clear()
                self._add_system_note(Text(f"Cleared {count} queued task(s).", style="dim"))
                self._invalidate()
                return
            if not self._task_queue:
                self._add_system_note(Text("Task queue is empty.", style="dim"))
                return
            lines = [Text("Queued tasks:", style="bold")]
            for idx, item in enumerate(self._task_queue, start=1):
                lines.append(Text.assemble(("  ", ""), (f"{idx}. ", "cyan"), (item, "")))
            out = Text()
            for idx, ln in enumerate(lines):
                if idx:
                    out.append("\n")
                out.append_text(ln)
            self._add_system_note(out)
            return

        if cmd == "/login":
            self.open_login_wizard()
            return

        if cmd == "/logout":
            canon_target = canonical_provider(arg) if arg else None
            removed = delete_credential(canon_target)
            if removed:
                canon_active = canonical_provider(self._provider)
                canon_removed = {canonical_provider(p) for p in removed}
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
                    self._invalidate()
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
                self.open_model_picker()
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
            self._invalidate()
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
                spawn=not self._headless,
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
            self._invalidate()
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
                if self.is_running
                else self._on_global_interrupt
            )
            self._interrupt_monitor = GlobalInterruptMonitor(
                cb,
                enabled=self._takeover_enabled and not self._headless,
            )
            if self._agent is not None:
                self._agent.interrupt_monitor = self._interrupt_monitor
            if self._takeover_enabled and self.is_running:
                await asyncio.to_thread(self._interrupt_monitor.start)
            state_label = "ON" if self._takeover_enabled else "OFF"
            self._add_system_note(
                Text.assemble(("Global takeover: ", ""), (state_label, "bold"))
            )
            self._invalidate()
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
            self._print(render_session_divider())
            self._invalidate()
            return

        if cmd == "/clear":
            self._transcript.clear()
            if not self._headless:
                self._console.clear()
            self._add_system_note(
                Text("Screen cleared (session context preserved).", style="dim")
            )
            return

        if cmd == "/history":
            entries = load_history()
            self._history = entries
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
            self._print(render_history_list(entries))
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

    # ── History Navigation & Key Handling (shared by PTK & headless tests) ─────

    def history_up(self) -> bool:
        buf = self._input_buffer
        if buf.document.cursor_position_row != 0 or not self._history:
            return False
        if self._history_index is None:
            self._draft = buf.text
            self._history_index = len(self._history) - 1
        elif self._history_index > 0:
            self._history_index -= 1
        entry = self._history[self._history_index]
        buf.text = entry
        buf.cursor_position = len(entry.splitlines()[0]) if entry else 0
        return True

    def history_down(self) -> bool:
        buf = self._input_buffer
        if (
            self._history_index is None
            or buf.document.cursor_position_row < buf.document.line_count - 1
        ):
            return False
        if self._history_index < len(self._history) - 1:
            self._history_index += 1
            entry = self._history[self._history_index]
        else:
            self._history_index = None
            entry = self._draft
        buf.text = entry
        buf.cursor_position = len(entry)
        return True

    def handle_escape(self) -> None:
        if self._confirm_menu is not None:
            self._resolve_confirm_choice("deny")
            return
        if self._model_menu is not None:
            self._model_menu = None
            self._panel_buffer.text = ""
            self._sync_focus()
            return
        if self._login_wizard is not None:
            self._login_wizard.cancel()
            return
        if self.is_running:
            now = time.monotonic()
            if self._last_esc_time > 0 and (now - self._last_esc_time) <= 1.0:
                self._stop_agent()
            else:
                self._last_esc_time = now
                self._show_esc_hint()

    def handle_confirm_key(self, key: str) -> bool:
        if self._confirm_menu is None:
            return False
        choice = self._confirm_menu.handle_key(key)
        if choice is not None:
            self._resolve_confirm_choice(choice)
        self._invalidate()
        return True

    # ── prompt_toolkit Inline Layout & Status Rendering ────────────────────────

    def _render_activity_line(self) -> StyleAndTextTuples:
        frame = _SPINNER_FRAMES[self._spinner_idx % len(_SPINNER_FRAMES)]
        out: StyleAndTextTuples = []
        if self._voice_recorder is not None and self._voice_recorder.is_recording:
            out.append(("class:status.rec", f"{frame} Recording voice… "))
            out.append(("class:dim", "(Ctrl+T to stop & transcribe)"))
            return out
        if self._voice_transcribing:
            out.append(("class:activity.phase", f"{frame} Transcribing voice…"))
            return out
        if not self.is_running:
            return out
        if self._confirm_menu is not None:
            out.append(("class:confirm.warn", "? "))
            out.append(("class:confirm.warn", "awaiting confirmation"))
            out.append(("class:dim", " · y/1 allow · 2 auto · n/esc deny"))
            return out

        elapsed = max(0.0, time.monotonic() - self._task_started_at)
        turn_label = f"turn {self._current_turn}" if self._current_turn > 0 else "starting"
        out.append(("class:activity.spinner", f"{frame} "))
        out.append(("class:activity.phase", f"{self._state}"))
        out.append(("class:dim", f" · {turn_label} · {elapsed:.1f}s · esc×2 stop · ctrl+s steer"))
        if self._task_queue:
            out.append(("class:activity.queue", f"  [queued: {len(self._task_queue)}]"))
        return out

    def _render_active_panel(self) -> StyleAndTextTuples:
        if self._confirm_menu is not None:
            return self._confirm_menu.render_formatted_text()
        if self._model_menu is not None:
            return self._model_menu.render_formatted_text()
        if self._login_wizard is not None:
            return self._login_wizard.render_formatted_text()
        return []

    def render_status_text(self) -> StyleAndTextTuples:
        out: StyleAndTextTuples = []
        if self._provider and self._provider != "auto":
            out.append(("class:status.dim", f"{self._provider} · "))
        out.append(("class:status.model", self._model_label()))

        out.append(("class:status.dim", " · "))
        hud_ok = self._overlay_enabled and not self._overlay.unavailable_reason
        out.append(("class:status.ok" if hud_ok else "class:status.dim", "● hud"))

        out.append(("class:status.dim", " · "))
        out.append(("class:status.guard" if self._takeover_enabled else "class:status.dim", "● guard"))

        if self._agent is not None:
            steps = getattr(self._agent, "session_step_count", 0)
            if steps > 0:
                out.append(("class:status.dim", f" · sess {steps}"))

        if self._auto_confirm:
            label = "auto:on" if self._persisted_auto_confirm else "auto:session"
            out.append(("class:status.dim", " · "))
            out.append(("class:status.warn", label))

        if self._voice_recorder is not None and self._voice_recorder.is_recording:
            out.append(("class:status.dim", " · "))
            out.append(("class:status.rec", "● mic:rec"))
        elif self._voice_transcribing:
            out.append(("class:status.dim", " · "))
            out.append(("class:status.warn", "● mic:transcribing"))

        return out

    def _render_status_hints(self) -> StyleAndTextTuples:
        return [("class:status.dim", "ctrl+o telemetry · ctrl+t voice · /help")]

    def _build_key_bindings(self) -> KeyBindings:
        kb = KeyBindings()
        in_confirm = Condition(lambda: self._confirm_menu is not None)
        in_model_list = Condition(
            lambda: self._model_menu is not None and not self._model_menu.custom_mode
        )
        in_login_list = Condition(
            lambda: self._login_wizard is not None and not self._login_wizard.needs_text_input
        )
        in_panel_text = Condition(self._panel_needs_text_input)
        in_composer = Condition(lambda: not self._has_active_panel())

        # Global Escape & Ctrl+C
        @kb.add("escape", eager=True)
        def _on_escape(_event: KeyPressEvent) -> None:
            if self._input_buffer.complete_state is not None:
                self._input_buffer.cancel_completion()
                return
            self.handle_escape()

        @kb.add("c-c", eager=True)
        def _on_ctrl_c(event: KeyPressEvent) -> None:
            if self._has_active_panel():
                self.handle_escape()
                return
            if self.is_running:
                self._stop_agent()
                return
            event.app.exit()

        @kb.add("c-o", eager=True)
        def _on_ctrl_o(_event: KeyPressEvent) -> None:
            self._print(render_telemetry_dump(self._last_timing_data, self._last_observe_data))

        @kb.add("c-t", eager=True)
        def _on_ctrl_t(_event: KeyPressEvent) -> None:
            asyncio.create_task(self._toggle_voice())

        # Confirm menu keys
        for key in ("up", "down", "enter", "1", "2", "3", "y", "Y", "n", "N", "a", "A"):

            @kb.add(key, filter=in_confirm)
            def _on_confirm_key(event: KeyPressEvent, k: str = key) -> None:
                self.handle_confirm_key(k)

        # Model list keys
        @kb.add("up", filter=in_model_list)
        def _model_up(_event: KeyPressEvent) -> None:
            if self._model_menu is not None:
                self._model_menu.move(-1)

        @kb.add("down", filter=in_model_list)
        def _model_down(_event: KeyPressEvent) -> None:
            if self._model_menu is not None:
                self._model_menu.move(1)

        @kb.add("enter", filter=in_model_list)
        def _model_enter(_event: KeyPressEvent) -> None:
            if self._model_menu is None:
                return
            res = self._model_menu.activate_selected()
            if res == "custom":
                self._panel_buffer.text = ""
                self._sync_focus()
                return
            prov, model_name = res
            self._model_menu = None
            self._sync_focus()
            asyncio.create_task(self._apply_model_selection(prov, model_name))

        # Login wizard list keys
        @kb.add("up", filter=in_login_list)
        def _login_up(_event: KeyPressEvent) -> None:
            if self._login_wizard is not None:
                self._login_wizard.move(-1)

        @kb.add("down", filter=in_login_list)
        def _login_down(_event: KeyPressEvent) -> None:
            if self._login_wizard is not None:
                self._login_wizard.move(1)

        @kb.add("enter", filter=in_login_list)
        def _login_enter(_event: KeyPressEvent) -> None:
            if self._login_wizard is not None:
                self._login_wizard.activate_selected()

        for digit in ("1", "2", "3", "4"):

            @kb.add(digit, filter=in_login_list)
            def _login_digit(_event: KeyPressEvent, d: str = digit) -> None:
                wiz = self._login_wizard
                if wiz is None:
                    return
                idx = int(d) - 1
                if wiz.step == "provider" and 0 <= idx < len(wiz.PROVIDERS):
                    wiz.selected = idx
                    wiz.activate_selected()
                elif wiz.step == "copilot_method" and 0 <= idx < len(wiz.copilot_methods):
                    wiz.selected = idx
                    wiz.activate_selected()

        # Panel single-line text submission (custom model or login fields)
        @kb.add("enter", filter=in_panel_text)
        def _panel_text_submit(_event: KeyPressEvent) -> None:
            val = self._panel_buffer.text
            self._panel_buffer.text = ""
            if self._model_menu is not None and self._model_menu.custom_mode:
                custom = val.strip()
                self._model_menu = None
                self._sync_focus()
                if custom:
                    asyncio.create_task(self._apply_model_selection(None, custom))
                return
            if self._login_wizard is not None and self._login_wizard.needs_text_input:
                self._login_wizard.submit_field(val)

        # Composer keys
        @kb.add("enter", filter=in_composer)
        def _composer_enter(_event: KeyPressEvent) -> None:
            buf = self._input_buffer
            if buf.complete_state is not None and buf.complete_state.current_completion is not None:
                buf.apply_completion(buf.complete_state.current_completion)
                return
            value = buf.text.strip()
            buf.text = ""
            self._history_index = None
            self._draft = ""
            if value:
                asyncio.create_task(self.submit_input(value))

        @kb.add("c-j", filter=in_composer)
        @kb.add("escape", "enter", filter=in_composer)
        def _composer_newline(_event: KeyPressEvent) -> None:
            self._input_buffer.insert_text("\n")

        @kb.add("c-s", filter=in_composer)
        def _composer_steer(_event: KeyPressEvent) -> None:
            value = self._input_buffer.text.strip()
            if not value:
                return
            self._input_buffer.text = ""
            self._history_index = None
            self._draft = ""
            self._steer_running_task(value)

        @kb.add("up", filter=in_composer)
        def _composer_up(_event: KeyPressEvent) -> None:
            buf = self._input_buffer
            if buf.complete_state is not None:
                buf.complete_previous()
                return
            if not self.history_up():
                buf.cursor_up()

        @kb.add("down", filter=in_composer)
        def _composer_down(_event: KeyPressEvent) -> None:
            buf = self._input_buffer
            if buf.complete_state is not None:
                buf.complete_next()
                return
            if not self.history_down():
                buf.cursor_down()

        return kb

    def _build_ptk_app(self) -> Application[None]:
        self._input_control = BufferControl(buffer=self._input_buffer)
        self._panel_control = BufferControl(
            buffer=self._panel_buffer,
            input_processors=[
                PasswordProcessor(char="•")
            ],
        )
        # Apply PasswordProcessor only when current field is a password via dynamic control:
        password_control = BufferControl(
            buffer=self._panel_buffer,
            input_processors=[PasswordProcessor(char="•")],
        )
        plain_panel_control = BufferControl(buffer=self._panel_buffer)
        self._panel_control = plain_panel_control

        has_activity = Condition(
            lambda: self.is_running
            or self._voice_transcribing
            or (self._voice_recorder is not None and self._voice_recorder.is_recording)
        )
        has_esc_hint = Condition(lambda: self._esc_hint_visible)
        has_panel = Condition(self._has_active_panel)
        panel_text_plain = Condition(
            lambda: self._panel_needs_text_input() and not self._panel_is_password()
        )
        panel_text_secret = Condition(
            lambda: self._panel_needs_text_input() and self._panel_is_password()
        )
        show_composer = Condition(lambda: not self._has_active_panel())

        # Keep focus tracking aligned with plain vs password control.
        def _sync_focus_with_controls() -> None:
            if self._ptk_app is None or not self._ptk_app.is_running:
                return
            if self._panel_needs_text_input():
                target = password_control if self._panel_is_password() else plain_panel_control
            else:
                target = self._input_control
            if target is not None:
                with contextlib.suppress(Exception):
                    self._ptk_app.layout.focus(target)
            self._invalidate()

        self._sync_focus = _sync_focus_with_controls  # type: ignore[method-assign]

        body = HSplit(
            [
                ConditionalContainer(
                    Window(
                        content=FormattedTextControl(self._render_activity_line),
                        height=1,
                    ),
                    filter=has_activity,
                ),
                ConditionalContainer(
                    Window(
                        content=FormattedTextControl(
                            lambda: [("class:hint", "  Press Esc again to stop")]
                        ),
                        height=1,
                    ),
                    filter=has_esc_hint,
                ),
                ConditionalContainer(
                    Window(
                        content=FormattedTextControl(self._render_active_panel),
                        dont_extend_height=True,
                    ),
                    filter=has_panel,
                ),
                ConditionalContainer(
                    VSplit(
                        [
                            Window(
                                width=4,
                                content=FormattedTextControl([("class:prompt.panel", "  ❯ ")]),
                            ),
                            Window(content=plain_panel_control, height=1),
                        ]
                    ),
                    filter=panel_text_plain,
                ),
                ConditionalContainer(
                    VSplit(
                        [
                            Window(
                                width=4,
                                content=FormattedTextControl([("class:prompt.panel", "  ❯ ")]),
                            ),
                            Window(content=password_control, height=1),
                        ]
                    ),
                    filter=panel_text_secret,
                ),
                ConditionalContainer(
                    HSplit(
                        [
                            Window(
                                height=1,
                                char="━",
                                style=lambda: (
                                    "class:composer.border.running"
                                    if self.is_running
                                    else "class:composer.border"
                                ),
                            ),
                            VSplit(
                                [
                                    Window(
                                        width=4,
                                        content=FormattedTextControl(
                                            lambda: [
                                                (
                                                    "class:composer.gutter.running"
                                                    if self.is_running
                                                    else "class:composer.gutter",
                                                    "┃ ",
                                                ),
                                                ("class:prompt", "❯ "),
                                            ]
                                        ),
                                        style="class:composer.surface",
                                    ),
                                    Window(
                                        content=self._input_control,
                                        height=lambda: Dimension.exact(
                                            min(6, max(1, self._input_buffer.document.line_count))
                                        ),
                                        wrap_lines=True,
                                        style="class:composer.surface",
                                    ),
                                ],
                                style="class:composer.surface",
                            ),
                            Window(
                                height=1,
                                char="━",
                                style=lambda: (
                                    "class:composer.border.running"
                                    if self.is_running
                                    else "class:composer.border"
                                ),
                            ),
                        ]
                    ),
                    filter=show_composer,
                ),
                VSplit(
                    [
                        Window(
                            content=FormattedTextControl(self.render_status_text),
                            height=1,
                            style="class:status.bar",
                        ),
                        Window(
                            content=FormattedTextControl(self._render_status_hints),
                            height=1,
                            dont_extend_width=True,
                            align=WindowAlign.RIGHT,
                            style="class:status.bar",
                        ),
                    ],
                    height=1,
                ),
            ]
        )

        root = FloatContainer(
            content=body,
            floats=[
                Float(
                    xcursor=True,
                    ycursor=True,
                    content=CompletionsMenu(max_height=8, scroll_offset=1),
                )
            ],
        )

        return Application(
            layout=Layout(root, focused_element=self._input_control),
            key_bindings=self._build_key_bindings(),
            style=_TUI_STYLE,
            full_screen=False,
            erase_when_done=False,
            mouse_support=False,
        )
