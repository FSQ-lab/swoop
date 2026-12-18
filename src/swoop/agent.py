from __future__ import annotations

import asyncio
import contextlib
import json
import re
import sys
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from swoop.driver import DesktopDriver, compute_frame_diff
from swoop.dsl import LineParser, format_action_reference
from swoop.interrupt import GlobalInterruptMonitor
from swoop.overlay import ScreenOverlay, overlay_for_command
from swoop.model import ModelClient
from swoop.stream import (
    DEFAULT_BIG_CHANGE_THRESHOLD,
    DEFAULT_FPS,
    CaptureRing,
    TimestampedFrame,
    compute_thumb_gray,
    thumb_diff,
)
from swoop.types import (
    ActionOutcome,
    Command,
    ConfirmRequest,
    DesktopSnapshot,
    ElementInfo,
    ModelMessage,
    ScreenFrame,
    StepTiming,
)

_NO_CHANGE_DIFF_THRESHOLD = 0.003
_STUCK_STREAK_LIMIT = 2
_SETTLE_SECONDS = 0.08
_MAX_WAIT_MS = 600.0
_MAX_PROMPT_ELEMENTS = 80
_MAX_PROMPT_WINDOWS = 12
_SYNTHETIC_INPUT_VERBS: frozenset[str] = frozenset(
    {"click", "double", "right_click", "hover", "drag", "scroll", "type", "press"}
)

_RISKY_KEYWORD_RE = re.compile(
    r"\b("
    r"delete|remove|erase|purge|destroy|uninstall|format|shutdown|reboot|poweroff|"
    r"send|submit|pay|purchase|checkout|transfer|publish|post|empty\s+trash|"
    r"confirm\s+order|place\s+order"
    r")\b",
    re.IGNORECASE,
)

_RISKY_SHELL_RE = re.compile(
    r"("
    r"\brm\s+-[a-z]*[rf][a-z]*\b|"
    r"\bdel\s+/[a-z]*[fq][a-z]*\b|"
    r"\brmdir\s+/s\b|"
    r"\bmkfs(?:\.[a-z0-9]+)?\b|"
    r"\bdd\s+if=|"
    r"\bdrop\s+(?:table|database)\b|"
    r"\btruncate\s+table\b"
    r")",
    re.IGNORECASE,
)

_CLOSE_HOTKEYS = frozenset(
    {
        "alt+f4",
        "ctrl+w",
        "control+w",
        "cmd+w",
        "command+w",
        "meta+w",
        "super+w",
        "ctrl+shift+w",
        "cmd+shift+w",
        "cmd+q",
        "command+q",
        "meta+q",
        "super+q",
    }
)

_SUBMIT_HOTKEYS = frozenset(
    {
        "ctrl+enter",
        "ctrl+return",
        "control+enter",
        "cmd+enter",
        "cmd+return",
        "command+enter",
    }
)


@dataclass(slots=True)
class AgentEvent:
    kind: Literal[
        "status",
        "phase",
        "observe",
        "action",
        "outcome",
        "note",
        "confirm",
        "timing",
        "done",
        "error",
    ]
    text: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class _TurnRecord:
    turn: int
    frame: ScreenFrame
    outcomes: list[str]
    notes: list[str]
    frame_diff: float



@dataclass(slots=True)
class _SessionStep:
    task: str
    actions: list[str]
    result: str
    interrupted: bool = False

def _normalize_hotkey(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        parts = [str(p).strip().lower() for p in value if str(p).strip()]
        return "+".join(parts)
    text = str(value or "").strip().lower()
    text = re.sub(r"\s*\+\s*", "+", text)
    return text


def _find_element(snapshot: DesktopSnapshot | None, ref: Any) -> ElementInfo | None:
    if snapshot is None or ref is None:
        return None
    try:
        ref_id = int(ref)
    except (TypeError, ValueError):
        return None
    for el in snapshot.elements:
        if el.ref == ref_id:
            return el
    return None


def is_risky_command(cmd: Command, snapshot: DesktopSnapshot | None = None) -> str | None:
    """Return a human-readable risk reason if *cmd* looks destructive or irreversible."""
    verb = cmd.verb
    if verb in ("note", "done", "wait", "scroll", "open"):
        return None

    if verb in ("click", "double", "right_click", "drag"):
        el = _find_element(snapshot, cmd.args.get("ref"))
        if el is not None:
            match = _RISKY_KEYWORD_RE.search(el.name)
            if match:
                return f"High-risk {verb} on element #{el.ref} '{el.name}' (matched '{match.group(0)}')"
        raw_match = _RISKY_KEYWORD_RE.search(cmd.raw)
        if raw_match:
            return f"High-risk {verb} command (matched '{raw_match.group(0)}')"
        return None

    if verb == "type":
        text = str(cmd.args.get("text", ""))
        shell_match = _RISKY_SHELL_RE.search(text) or _RISKY_SHELL_RE.search(cmd.raw)
        if shell_match:
            return f"Destructive command text detected ('{shell_match.group(0)}')"
        kw_match = _RISKY_KEYWORD_RE.search(text)
        if kw_match:
            return f"High-risk typed text (matched '{kw_match.group(0)}')"
        return None

    if verb == "press":
        raw_keys = cmd.args.get("keys")
        if raw_keys is None:
            raw_keys = cmd.args.get("key")
        if raw_keys is None and cmd.raw.lower().startswith("press "):
            raw_keys = cmd.raw[6:].strip()
        combo = _normalize_hotkey(raw_keys)

        if combo in _CLOSE_HOTKEYS:
            return f"Close hotkey '{combo}' may discard unsaved work"
        if combo in _SUBMIT_HOTKEYS:
            return f"Submit/send hotkey '{combo}'"
        if combo in ("enter", "return"):
            raw_match = _RISKY_KEYWORD_RE.search(cmd.raw)
            if raw_match:
                return f"High-risk enter press (matched '{raw_match.group(0)}')"
            if snapshot is not None and snapshot.active_window is not None:
                title = snapshot.active_window.title
                title_match = _RISKY_KEYWORD_RE.search(title)
                if title_match:
                    return (
                        f"Pressing enter in '{title}' may confirm a high-risk action "
                        f"(matched '{title_match.group(0)}')"
                    )
        return None

    return None


def _format_elements(elements: list[ElementInfo]) -> str:
    if not elements:
        return "(none)"
    lines: list[str] = []
    for el in elements[:_MAX_PROMPT_ELEMENTS]:
        name = el.name.replace("\n", " ").strip()
        if len(name) > 60:
            name = name[:57] + "..."
        lines.append(f"#{el.ref} [{el.role}] {name!r} ({int(round(el.x))}, {int(round(el.y))})")
    if len(elements) > _MAX_PROMPT_ELEMENTS:
        lines.append(f"... ({len(elements) - _MAX_PROMPT_ELEMENTS} more elements omitted)")
    return "\n".join(lines)


def _format_windows(snapshot: DesktopSnapshot) -> str:
    parts: list[str] = []
    if snapshot.active_window is not None:
        aw = snapshot.active_window
        parts.append(f"Active window: {aw.app_name} — {aw.title!r} (pid={aw.pid})")
    else:
        parts.append("Active window: (unknown)")
    if snapshot.windows:
        win_items = [
            f"{w.app_name}: {w.title!r}" for w in snapshot.windows[:_MAX_PROMPT_WINDOWS]
        ]
        parts.append("Open windows: " + "; ".join(win_items))
    return "\n".join(parts)


def _format_turn_summary(rec: _TurnRecord) -> str:
    parts = [f"Turn {rec.turn} (diff={rec.frame_diff:.4f}):"]
    if rec.notes:
        parts.append("notes: " + "; ".join(rec.notes))
    if rec.outcomes:
        parts.append("actions: " + "; ".join(rec.outcomes))
    else:
        parts.append("actions: (none)")
    return " ".join(parts)


def _format_session_context(steps: list[_SessionStep]) -> str:
    lines = ["Previous conversation context:"]
    for idx, step in enumerate(steps[-10:], start=1):
        status = " [interrupted]" if step.interrupted else ""
        actions_summary = "; ".join(step.actions[:8]) if step.actions else "(no actions)"
        if len(step.actions) > 8:
            actions_summary += f" (+{len(step.actions) - 8} more)"
        lines.append(
            f"{idx}. Task: {step.task}{status} | Actions: {actions_summary} | Result: {step.result}"
        )
    return "\n".join(lines)


class DesktopAgent:
    def __init__(
        self,
        driver: DesktopDriver,
        model: ModelClient,
        *,
        max_turns: int = 20,
        max_history_images: int = 2,
        log_path: Path | None = None,
        on_event: Callable[[AgentEvent], None] | None = None,
        on_confirm: Callable[[ConfirmRequest], Awaitable[bool]] | None = None,
        stream_mode: bool = False,
        capture_ring: CaptureRing | None = None,
        capture_fps: float = DEFAULT_FPS,
        settle_min_ms: float = 50.0,
        settle_quiet_ms: float = 90.0,
        settle_max_ms: float = 350.0,
        big_change_threshold: float = DEFAULT_BIG_CHANGE_THRESHOLD,
        stream_include_elements: bool = True,
        continue_session: bool = False,
        overlay: ScreenOverlay | None = None,
        interrupt_monitor: GlobalInterruptMonitor | None = None,
    ) -> None:
        self.driver = driver
        self.model = model
        self.max_turns = max(1, max_turns)
        self.max_history_images = max(0, max_history_images)
        self.log_path = log_path
        self.on_event = on_event
        self.on_confirm = on_confirm
        self.stream_mode = stream_mode or (capture_ring is not None)
        self._external_ring = capture_ring
        self.capture_fps = capture_fps
        self.settle_min_ms = settle_min_ms
        self.settle_quiet_ms = settle_quiet_ms
        self.settle_max_ms = settle_max_ms
        self.big_change_threshold = big_change_threshold
        self.stream_include_elements = stream_include_elements
        self._stop_event = threading.Event()
        self._async_stop_event: asyncio.Event | None = None
        self._run_loop: asyncio.AbstractEventLoop | None = None
        self.continue_session = continue_session
        self._session_steps: list[_SessionStep] = []
        self.overlay = overlay
        self.interrupt_monitor = interrupt_monitor
        self._stop_lock = threading.Lock()
        self._run_id = 0
        self._stop_reason: str | None = None
        self._steer_queue: list[str] = []

    def reset_session(self) -> None:
        """Clear accumulated multi-turn conversation history."""
        self._session_steps.clear()

    @property
    def session_step_count(self) -> int:
        """Return the number of recorded session steps."""
        return len(self._session_steps)

    def steer(self, guidance: str) -> bool:
        """Queue mid-run user steering guidance to be injected on the next turn (thread-safe)."""
        text = guidance.strip()
        if not text:
            return False
        with self._stop_lock:
            self._steer_queue.append(text)
        self._emit("status", f"Steer queued: {text}", steer=text)
        return True

    def _drain_steers(self) -> list[str]:
        with self._stop_lock:
            if not self._steer_queue:
                return []
            items = list(self._steer_queue)
            self._steer_queue.clear()
            return items

    async def _capture_driver_frame(self) -> ScreenFrame:
        capture_fn = getattr(self.driver, "capture_frame", None)
        if callable(capture_fn):
            return await capture_fn()
        snap = await self.driver.snapshot(include_elements=False)
        return snap.frame

    async def _observe(
        self,
        ring: CaptureRing | None,
    ) -> tuple[DesktopSnapshot, bytes | None, float]:
        t_obs = time.perf_counter()
        if ring is not None:
            ts_frame: TimestampedFrame | None = ring.latest_frame()
            if ts_frame is None:
                ts_frame = await ring.wait_for_frame(after_seq=0, timeout_s=1.0)
            if ts_frame is not None:
                snap_from_frame = getattr(self.driver, "snapshot_from_frame", None)
                if self.stream_include_elements and callable(snap_from_frame):
                    snapshot = await snap_from_frame(ts_frame.frame, include_elements=True)
                else:
                    snapshot = DesktopSnapshot(frame=ts_frame.frame)
                obs_ms = (time.perf_counter() - t_obs) * 1000.0
                return snapshot, ts_frame.thumb_gray, obs_ms

        snapshot = await self.driver.snapshot()
        obs_ms = (time.perf_counter() - t_obs) * 1000.0
        return snapshot, None, obs_ms

    async def _forward_live_frames(self, ring: CaptureRing) -> None:
        push_fn = getattr(self.model, "push_frame", None)
        if not callable(push_fn):
            return
        try:
            async for entry in ring.iter_changed_frames(since_seq=0):
                if self._stop_event.is_set():
                    break
                try:
                    await push_fn(entry.frame, ts=entry.ts_monotonic)
                except Exception:
                    pass
        except asyncio.CancelledError:
            pass
    def stop(self, reason: str | None = None, *, run_id: int | None = None) -> bool:
        """Request immediate cancellation of the active run (thread-safe).

        Returns False if scoped to a stale ``run_id``; True when applied.
        """
        with self._stop_lock:
            if run_id is not None and run_id != self._run_id:
                return False
            if reason is not None and self._stop_reason is None:
                self._stop_reason = reason
            self._stop_event.set()
            loop = self._run_loop
            async_ev = self._async_stop_event
        if loop is not None and async_ev is not None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(async_ev.set)
        return True

    def _stop_message(self) -> str:
        if self._stop_reason == "mouse_takeover":
            return "Paused by user (mouse takeover)"
        if self._stop_reason == "global_esc":
            return "Paused by user (global Esc x2)"
        return "Stopped by user"

    def _handle_early_stop(self, turn: int) -> str:
        msg = self._stop_message()
        if self.overlay is not None and self._stop_reason in ("mouse_takeover", "global_esc"):
            self.overlay.show_caption(msg, tone="warn")
        if self._stop_reason is not None:
            self._emit("status", msg, turn=turn, reason=self._stop_reason)
        else:
            self._emit("status", msg, turn=turn)
        return msg

    def _emit(
        self,
        kind: Literal[
            "status",
            "phase",
            "observe",
            "action",
            "outcome",
            "note",
            "confirm",
            "timing",
            "done",
            "error",
        ],
        text: str,
        **data: Any,
    ) -> None:
        if self.on_event is not None:
            self.on_event(AgentEvent(kind=kind, text=text, data=data))

    def _write_timing(self, timing: StepTiming) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(asdict(timing), ensure_ascii=False)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def _build_messages(
        self,
        task: str,
        turn: int,
        snapshot: DesktopSnapshot,
        frame_diff: float,
        history: list[_TurnRecord],
        *,
        no_change_streak: int,
        wait_only_streak: int,
        user_steers: list[str] | None = None,
    ) -> list[ModelMessage]:
        is_macos = sys.platform == "darwin"
        shortcut_rule = (
            "- Platform is macOS: use `cmd` (NOT `ctrl`) for standard shortcuts "
            "(e.g. `cmd+l` address bar, `cmd+c`/`cmd+v` copy/paste, `cmd+n` new, `cmd+,` settings, `cmd+shift+g` Go to Folder)."
            if is_macos
            else "- Platform shortcuts: use `ctrl` for standard shortcuts (e.g. `ctrl+l`, `ctrl+c`/`ctrl+v`)."
        )
        batch_example = (
            "`press cmd+l`, `type url`, `press enter`"
            if is_macos
            else "`press ctrl+l`, `type url`, `press enter`"
        )
        system_text = "\n".join(
            [
                "You are a fast, precise desktop computer-use agent.",
                "Respond ONLY with line-DSL commands, one command per line. Never use markdown code fences.",
                "Foreground rules:",
                "- Prefer clicking UI elements by #N ref when available; fall back to coordinates only when needed.",
                "- Ensure the target app/window is focused before typing or pressing hotkeys.",
                shortcut_rule,
                f"- Batch predictable sequential steps into ONE turn (e.g. {batch_example} or `click #N`, `type text`, `press enter`); keep any `wait` short (200-500ms).",
                "- NEVER emit `done` in the same turn as any mutating action (click, type, press, open); end your turn after acting so the next turn provides a fresh screenshot to verify the result.",
                "- Call `done <summary>` as soon as the user's task is complete.",
                "",
                format_action_reference().strip(),
                "",
                f"Screen: {snapshot.frame.width}x{snapshot.frame.height} (scale={snapshot.frame.scale_factor:.2f})",
                _format_windows(snapshot),
                "Elements:",
                _format_elements(snapshot.elements),
            ]
        )

        messages: list[ModelMessage] = [ModelMessage(role="system", text=system_text)]
        if self.continue_session and self._session_steps:
            messages.append(
                ModelMessage(
                    role="user",
                    text=_format_session_context(self._session_steps),
                )
            )
        messages.append(ModelMessage(role="user", text=f"Task: {task}"))

        # Keep at most max_history_images total frames across all messages (including current snapshot).
        prior_image_budget = max(0, self.max_history_images - 1) if self.max_history_images > 0 else 0
        split_idx = max(0, len(history) - prior_image_budget)

        older = history[:split_idx]
        recent_with_images = history[split_idx:]

        if older:
            summary_lines = [_format_turn_summary(rec) for rec in older]
            messages.append(
                ModelMessage(
                    role="user",
                    text="Earlier turns summary:\n" + "\n".join(summary_lines),
                )
            )

        for rec in recent_with_images:
            messages.append(
                ModelMessage(
                    role="user",
                    text=_format_turn_summary(rec),
                    images=[rec.frame],
                )
            )

        if user_steers:
            steer_lines = "\n".join(f"- {s}" for s in user_steers)
            messages.append(
                ModelMessage(
                    role="user",
                    text=f"Live user steering updates (prioritize these over earlier plan):\n{steer_lines}",
                )
            )

        obs_lines = [f"Turn {turn} observation (frame_diff={frame_diff:.4f})."]
        if no_change_streak >= _STUCK_STREAK_LIMIT:
            obs_lines.append(
                f"HINT: Screen did not change for {no_change_streak} consecutive turns "
                "(frame_diff < 0.003). Do not repeat wait or the same click—try a hotkey, "
                "focus the target window, or use a different element/coordinate."
            )
        if wait_only_streak >= _STUCK_STREAK_LIMIT:
            obs_lines.append(
                f"HINT: You only waited for {wait_only_streak} consecutive turns. "
                "Do not repeat wait—take a concrete action (click, hotkey, open, or type) "
                "or finish with done."
            )
        obs_lines.append("Next DSL commands:")

        current_images = [snapshot.frame] if self.max_history_images > 0 else []
        messages.append(
            ModelMessage(
                role="user",
                text="\n".join(obs_lines),
                images=current_images,
            )
        )
        return messages

    async def run(self, task: str) -> str:
        with self._stop_lock:
            self._run_id += 1
            my_run_id = self._run_id
            self._stop_event.clear()
            self._stop_reason = None
            self._steer_queue.clear()
            self._run_loop = asyncio.get_running_loop()
            self._async_stop_event = asyncio.Event()
        self._emit("status", f"Starting task: {task}", task=task, model=self.model.model_name)

        prev_jpeg: bytes | None = None
        prev_thumb: bytes | None = None
        history: list[_TurnRecord] = []
        active_steers: list[str] = []
        no_change_streak = 0
        wait_only_streak = 0
        last_turn_mutated = False
        all_actions: list[str] = []
        run_result = "Stopped by user"
        run_interrupted = True

        ring: CaptureRing | None = None
        owns_ring = False
        started_ring = False
        push_task: asyncio.Task[None] | None = None
        overlay = self.overlay
        interrupt_monitor = self.interrupt_monitor
        prev_interrupt_cb: Callable[[str], None] | None = None
        run_active = threading.Event()
        run_active.set()

        try:
            if overlay is not None:
                await asyncio.to_thread(overlay.start)
                overlay.set_active(True)
                overlay.show_caption(f"Task: {task}", tone="info")
            if interrupt_monitor is not None:
                prev_interrupt_cb = getattr(interrupt_monitor, "_on_interrupt", None)

                def _on_monitor_interrupt(reason: str) -> None:
                    if not run_active.is_set():
                        return
                    if not self.stop(reason=reason, run_id=my_run_id):
                        return
                    if callable(prev_interrupt_cb):
                        prev_interrupt_cb(reason)

                if hasattr(interrupt_monitor, "_on_interrupt"):
                    interrupt_monitor._on_interrupt = _on_monitor_interrupt
                interrupt_monitor.reset()
                await asyncio.to_thread(interrupt_monitor.start)
            if self.stream_mode:
                if self._external_ring is not None:
                    ring = self._external_ring
                else:
                    ring = CaptureRing(self._capture_driver_frame, fps=self.capture_fps)
                    owns_ring = True
                if not ring.is_running:
                    await ring.start(warm=True)
                    started_ring = True
                if callable(getattr(self.model, "push_frame", None)):
                    push_task = asyncio.create_task(
                        self._forward_live_frames(ring),
                        name="swoop-live-frame-push",
                    )

            for turn in range(1, self.max_turns + 1):
                if self._stop_event.is_set():
                    run_result = self._handle_early_stop(turn)
                    run_interrupted = True
                    return run_result

                # 1. Observe
                self._emit("phase", "observing", turn=turn, phase="observing")
                snapshot, curr_thumb, obs_ms = await self._observe(ring)
                if curr_thumb is not None:
                    frame_diff = thumb_diff(prev_thumb, curr_thumb)
                    prev_thumb = curr_thumb
                    prev_jpeg = snapshot.frame.jpeg_bytes
                else:
                    frame_diff = compute_frame_diff(prev_jpeg, snapshot.frame.jpeg_bytes)
                    prev_jpeg = snapshot.frame.jpeg_bytes
                    if ring is not None:
                        curr_thumb = compute_thumb_gray(snapshot.frame.jpeg_bytes)
                        prev_thumb = curr_thumb

                if snapshot.active_window is not None:
                    aw = snapshot.active_window
                    win_label = f"{aw.app_name} — {aw.title}" if aw.title else aw.app_name
                else:
                    win_label = "(unknown)"
                self._emit(
                    "observe",
                    f"{win_label} | diff={frame_diff:.4f} | {len(snapshot.elements)} els",
                    turn=turn,
                    frame_diff=round(frame_diff, 4),
                    screen=f"{snapshot.frame.width}x{snapshot.frame.height}@{snapshot.frame.scale_factor:.1f}x",
                    active_window=win_label,
                    elements=[
                        {"ref": e.ref, "role": e.role, "name": e.name}
                        for e in snapshot.elements[:12]
                    ],
                )
                if turn > 1 and last_turn_mutated:
                    if frame_diff < _NO_CHANGE_DIFF_THRESHOLD:
                        no_change_streak += 1
                    else:
                        no_change_streak = 0

                if self._stop_event.is_set():
                    run_result = self._handle_early_stop(turn)
                    run_interrupted = True
                    return run_result
                # 2. Build sliding-window prompt (incorporating any live user steers)
                new_steers = self._drain_steers()
                if new_steers:
                    active_steers.extend(new_steers)
                messages = self._build_messages(
                    task,
                    turn,
                    snapshot,
                    frame_diff,
                    history,
                    no_change_streak=no_change_streak,
                    wait_only_streak=wait_only_streak,
                    user_steers=active_steers or None,
                )

                # 3. Stream & dispatch commands immediately
                parser = LineParser()
                t_stream = time.perf_counter()
                first_chunk = False
                net_ms = 0.0
                disp_ms = 0.0
                app_ms = 0.0
                exec_overhead_ms = 0.0

                turn_actions: list[str] = []
                turn_outcomes: list[str] = []
                turn_notes: list[str] = []
                mutating_count = 0
                wait_count = 0
                non_meta_count = 0
                done_text: str | None = None
                burst_stopped = False

                async def dispatch(cmd: Command) -> bool:
                    nonlocal disp_ms, app_ms, exec_overhead_ms
                    nonlocal mutating_count, wait_count, non_meta_count, done_text

                    if self._stop_event.is_set():
                        return False

                    if cmd.verb == "note":
                        note_text = str(cmd.args.get("text", cmd.raw)).strip()
                        turn_notes.append(note_text)
                        self._emit("note", note_text, turn=turn)
                        return True

                    if cmd.verb == "done":
                        candidate = str(cmd.args.get("text", "Task completed")).strip()
                        if mutating_count > 0 and turn < self.max_turns:
                            defer_msg = (
                                "Deferred premature same-turn done after mutating actions; "
                                "inspect the next observation before deciding PASS or FAIL."
                            )
                            turn_notes.append(defer_msg)
                            turn_outcomes.append(defer_msg)
                            self._emit("note", defer_msg, turn=turn, deferred_done=True)
                            return False
                        done_text = candidate
                        done_label = cmd.raw.strip() or f"done {done_text}"
                        turn_actions.append(done_label)
                        all_actions.append(done_label)
                        self._emit("done", done_text, turn=turn)
                        if overlay is not None:
                            overlay_for_command(overlay, cmd, snapshot)
                        return False

                    if (
                        ring is not None
                        and mutating_count > 0
                        and curr_thumb
                        and cmd.verb in ("click", "double", "right_click", "drag")
                    ):
                        changed, big_diff = ring.detect_big_change(
                            curr_thumb, threshold=self.big_change_threshold
                        )
                        if changed:
                            label = cmd.raw.strip() or cmd.verb
                            abort_msg = (
                                f"Aborted stale burst before '{label}': "
                                f"screen changed unexpectedly (diff={big_diff:.4f})"
                            )
                            turn_notes.append(abort_msg)
                            turn_outcomes.append(abort_msg)
                            self._emit(
                                "note",
                                abort_msg,
                                turn=turn,
                                burst_aborted=True,
                                diff=round(big_diff, 4),
                            )
                            return False

                    non_meta_count += 1
                    if cmd.verb == "wait":
                        wait_count += 1
                    else:
                        mutating_count += 1
                    label = cmd.raw.strip() or cmd.verb
                    self._emit("action", label, turn=turn, verb=cmd.verb, args=cmd.args)

                    risk_reason = is_risky_command(cmd, snapshot)
                    if risk_reason is not None and self.on_confirm is not None:
                        req = ConfirmRequest(command=cmd, reason=risk_reason)
                        self._emit(
                            "confirm",
                            f"Confirm required: {label} ({risk_reason})",
                            turn=turn,
                            reason=risk_reason,
                            raw=label,
                        )
                        if overlay is not None:
                            overlay.show_caption(f"Confirm: {cmd.raw}", tone="warn")
                        t_conf = time.perf_counter()
                        approved = await self.on_confirm(req)
                        exec_overhead_ms += (time.perf_counter() - t_conf) * 1000.0
                        if self._stop_event.is_set():
                            return False
                        if not approved:
                            msg = f"{label} -> DENIED ({risk_reason})"
                            turn_outcomes.append(msg)
                            self._emit("outcome", msg, turn=turn, ok=False, denied=True)
                            return False

                    turn_actions.append(label)
                    all_actions.append(label)

                    if overlay is not None:
                        overlay_for_command(overlay, cmd, snapshot)
                    t_exec = time.perf_counter()
                    if cmd.verb == "wait":
                        req_ms = float(cmd.args.get("ms", 500) or 500)
                        if ring is not None:
                            _, waited_ms = await ring.wait_for_settle(
                                min_ms=min(req_ms, 60.0),
                                quiet_ms=80.0,
                                max_ms=min(req_ms, _MAX_WAIT_MS),
                            )
                            outcome = ActionOutcome(
                                command=cmd,
                                ok=True,
                                via="settle",
                                detail=f"settled in {int(round(waited_ms))}ms (req {int(round(req_ms))}ms)",
                                duration_ms=waited_ms,
                            )
                        else:
                            capped_ms = min(req_ms, _MAX_WAIT_MS)
                            capped_cmd = Command(
                                verb="wait",
                                args={"ms": int(round(capped_ms))},
                                raw=cmd.raw,
                            )
                            outcome = await self.driver.execute(capped_cmd, snapshot)
                    else:
                        suppress_ctx = (
                            interrupt_monitor.suppressed()
                            if (interrupt_monitor is not None and cmd.verb in _SYNTHETIC_INPUT_VERBS)
                            else contextlib.nullcontext()
                        )
                        with suppress_ctx:
                            outcome = await self.driver.execute(cmd, snapshot)
                    wall_ms = (time.perf_counter() - t_exec) * 1000.0
                    exec_overhead_ms += wall_ms

                    if cmd.verb == "wait":
                        app_ms += wall_ms
                    elif outcome.duration_ms > 0:
                        disp_ms += outcome.duration_ms
                        app_ms += max(0.0, wall_ms - outcome.duration_ms)
                    else:
                        disp_ms += wall_ms

                    if outcome.ok:
                        detail_suffix = f": {outcome.detail}" if outcome.detail else ""
                        msg = f"{label} -> ok ({outcome.via}){detail_suffix}"
                    else:
                        err = outcome.error or outcome.detail or "execution failed"
                        msg = f"{label} -> FAIL ({err})"

                    turn_outcomes.append(msg)
                    self._emit(
                        "outcome",
                        msg,
                        turn=turn,
                        ok=outcome.ok,
                        via=outcome.via,
                        error=outcome.error,
                    )
                    return outcome.ok

                self._emit("phase", "streaming", turn=turn, phase="streaming")
                stream = self.model.stream(messages)
                async_stop = self._async_stop_event
                assert async_stop is not None
                stream_iter = stream.__aiter__()
                next_task: asyncio.Task[str] | None = None
                stop_task: asyncio.Task[bool] | None = None
                try:
                    while True:
                        if self._stop_event.is_set():
                            burst_stopped = True
                            break
                        next_task = asyncio.create_task(anext(stream_iter))
                        stop_task = asyncio.create_task(async_stop.wait())
                        try:
                            done_tasks, _ = await asyncio.wait(
                                {next_task, stop_task},
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                        finally:
                            for child in (next_task, stop_task):
                                if not child.done():
                                    child.cancel()
                            for child in (next_task, stop_task):
                                if child.cancelled() or not child.done():
                                    with contextlib.suppress(
                                        asyncio.CancelledError, StopAsyncIteration, Exception
                                    ):
                                        await child
                        if stop_task in done_tasks or self._stop_event.is_set():
                            if next_task in done_tasks and not next_task.cancelled():
                                with contextlib.suppress(StopAsyncIteration, Exception):
                                    next_task.result()
                            burst_stopped = True
                            break
                        try:
                            chunk = next_task.result()
                        except StopAsyncIteration:
                            break
                        if self._stop_event.is_set():
                            burst_stopped = True
                            break
                        if not first_chunk and chunk:
                            net_ms = (time.perf_counter() - t_stream) * 1000.0
                            first_chunk = True
                        for cmd in parser.feed(chunk):
                            if not await dispatch(cmd):
                                burst_stopped = True
                                break
                        if burst_stopped or done_text is not None or self._stop_event.is_set():
                            break
                finally:
                    for child in (next_task, stop_task):
                        if child is not None and not child.done():
                            child.cancel()
                            with contextlib.suppress(
                                asyncio.CancelledError, StopAsyncIteration, Exception
                            ):
                                await child
                    aclose = getattr(stream, "aclose", None)
                    if callable(aclose):
                        await aclose()

                if not burst_stopped and done_text is None and not self._stop_event.is_set():
                    for cmd in parser.flush():
                        if not await dispatch(cmd):
                            break

                total_stream_ms = (time.perf_counter() - t_stream) * 1000.0
                inf_ms = max(net_ms, total_stream_ms - exec_overhead_ms)

                # 4. Post-action settle feedback clock
                fb_ms = 0.0
                last_was_wait = bool(turn_actions) and turn_actions[-1].lower().startswith("wait")
                if (
                    mutating_count > 0
                    and not last_was_wait
                    and done_text is None
                    and not self._stop_event.is_set()
                ):
                    self._emit("phase", "settling", turn=turn, phase="settling")
                    t_fb = time.perf_counter()
                    if ring is not None:
                        _, fb_ms = await ring.wait_for_settle(
                            min_ms=self.settle_min_ms,
                            quiet_ms=self.settle_quiet_ms,
                            max_ms=self.settle_max_ms,
                        )
                    else:
                        await asyncio.sleep(_SETTLE_SECONDS)
                        fb_ms = (time.perf_counter() - t_fb) * 1000.0
                if non_meta_count > 0 and wait_count == non_meta_count:
                    wait_only_streak += 1
                else:
                    wait_only_streak = 0
                last_turn_mutated = mutating_count > 0

                # 5. Record 6-clock timing
                timing = StepTiming(
                    turn=turn,
                    obs_ms=round(obs_ms, 2),
                    net_ms=round(net_ms, 2),
                    inf_ms=round(inf_ms, 2),
                    disp_ms=round(disp_ms, 2),
                    app_ms=round(app_ms, 2),
                    fb_ms=round(fb_ms, 2),
                    actions=turn_actions,
                    frame_diff=round(frame_diff, 6),
                    note=" | ".join(turn_notes),
                )
                self._write_timing(timing)
                self._emit(
                    "timing",
                    (
                        f"turn={turn} obs={timing.obs_ms:.0f}ms net={timing.net_ms:.0f}ms "
                        f"inf={timing.inf_ms:.0f}ms disp={timing.disp_ms:.0f}ms "
                        f"app={timing.app_ms:.0f}ms fb={timing.fb_ms:.0f}ms "
                        f"diff={timing.frame_diff:.4f}"
                    ),
                    **asdict(timing),
                )

                history.append(
                    _TurnRecord(
                        turn=turn,
                        frame=snapshot.frame,
                        outcomes=turn_outcomes,
                        notes=turn_notes,
                        frame_diff=frame_diff,
                    )
                )

                if done_text is not None:
                    run_result = done_text
                    run_interrupted = False
                    return done_text
                if self._stop_event.is_set():
                    run_result = self._handle_early_stop(turn)
                    run_interrupted = True
                    return run_result

            msg = f"Reached max_turns ({self.max_turns}) without done"
            self._emit("error", msg)
            run_result = msg
            run_interrupted = True
            return msg
        except Exception as exc:
            err_msg = f"Error: {exc}"
            self._emit("error", err_msg, exc_type=type(exc).__name__)
            run_result = err_msg
            run_interrupted = True
            return err_msg
        finally:
            run_active.clear()
            try:
                try:
                    try:
                        if self.continue_session:
                            self._session_steps.append(
                                _SessionStep(
                                    task=task,
                                    actions=all_actions,
                                    result=run_result,
                                    interrupted=run_interrupted,
                                )
                            )
                        self._async_stop_event = None
                        self._run_loop = None
                        if push_task is not None:
                            push_task.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await push_task
                    finally:
                        if ring is not None and (owns_ring or started_ring):
                            await ring.stop()
                finally:
                    if interrupt_monitor is not None:
                        with contextlib.suppress(Exception):
                            await asyncio.to_thread(interrupt_monitor.stop)
                        if prev_interrupt_cb is not None and hasattr(
                            interrupt_monitor, "_on_interrupt"
                        ):
                            interrupt_monitor._on_interrupt = prev_interrupt_cb
            finally:
                if overlay is not None:
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(overlay.set_active, False)
                        await asyncio.to_thread(overlay.clear)
