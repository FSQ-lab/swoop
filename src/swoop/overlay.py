"""Transparent click-through screen overlay for Swoop.

Provides:
- Newline-delimited JSON protocol (`OverlayCommand`, `encode_command`, `decode_command`)
- `overlay_for_command()` helper to map DSL `Command` + `DesktopSnapshot` to reticle + caption
- `ScreenOverlay` controller that manages an isolated child worker process
- Native overlay worker (`python -m swoop.overlay`) for Windows (ctypes Win32) and macOS (AppKit)
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import queue
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .types import Command, DesktopSnapshot, ElementInfo

MACOS_OVERLAY_INSTALL_HINT = "Install macOS overlay support: pip install 'swoop[macos-overlay]'"
CommandType = Literal["border", "reticle", "caption", "clear", "quit"]
CaptionTone = Literal["info", "ok", "warn", "error"]

VALID_COMMAND_TYPES: frozenset[str] = frozenset({"border", "reticle", "caption", "clear", "quit"})
VALID_TONES: frozenset[str] = frozenset({"info", "ok", "warn", "error"})

DEFAULT_BORDER_COLOR = "#00D4FF"
DEFAULT_RETICLE_TTL_MS = 900
DEFAULT_CAPTION_TTL_MS = 2500

_TONE_COLORS: dict[str, str] = {
    "info": "#00D4FF",
    "ok": "#22C55E",
    "warn": "#F59E0B",
    "error": "#EF4444",
}

_POINTER_VERBS: frozenset[str] = frozenset({"click", "double", "right_click", "hover"})


@dataclass(slots=True)
class OverlayCommand:
    """Single overlay protocol command."""

    type: CommandType
    active: bool | None = None
    color: str | None = None
    x: float | None = None
    y: float | None = None
    label: str | None = None
    text: str | None = None
    tone: CaptionTone | None = None
    ttl_ms: int | None = None


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def encode_command(cmd: OverlayCommand) -> str:
    """Serialize an OverlayCommand to a single newline-delimited JSON line."""
    if cmd.type not in VALID_COMMAND_TYPES:
        raise ValueError(f"Unsupported overlay command type: {cmd.type!r}")

    payload: dict[str, Any]
    if cmd.type == "border":
        payload = {
            "type": "border",
            "active": bool(cmd.active),
            "color": cmd.color if isinstance(cmd.color, str) and cmd.color else DEFAULT_BORDER_COLOR,
        }
    elif cmd.type == "reticle":
        x = float(cmd.x) if cmd.x is not None else 0.0
        y = float(cmd.y) if cmd.y is not None else 0.0
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Reticle coordinates must be finite numbers")
        ttl = int(cmd.ttl_ms) if cmd.ttl_ms is not None else DEFAULT_RETICLE_TTL_MS
        payload = {
            "type": "reticle",
            "x": x,
            "y": y,
            "label": str(cmd.label) if cmd.label is not None else "",
            "ttl_ms": max(0, ttl),
        }
    elif cmd.type == "caption":
        tone = cmd.tone if cmd.tone in VALID_TONES else "info"
        ttl = int(cmd.ttl_ms) if cmd.ttl_ms is not None else DEFAULT_CAPTION_TTL_MS
        payload = {
            "type": "caption",
            "text": str(cmd.text) if cmd.text is not None else "",
            "tone": tone,
            "ttl_ms": max(0, ttl),
        }
    else:
        payload = {"type": cmd.type}

    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n"


def decode_command(line: str | bytes) -> OverlayCommand | None:
    """Parse one newline-delimited JSON line into an OverlayCommand, or None if invalid."""
    try:
        if isinstance(line, bytes):
            text = line.decode("utf-8")
        elif isinstance(line, str):
            text = line
        else:
            return None

        stripped = text.strip()
        if not stripped:
            return None

        data = json.loads(stripped)
        if not isinstance(data, dict):
            return None

        cmd_type = data.get("type")
        if not isinstance(cmd_type, str) or cmd_type not in VALID_COMMAND_TYPES:
            return None

        if cmd_type == "border":
            active = data.get("active")
            if not isinstance(active, bool):
                return None
            color = data.get("color", DEFAULT_BORDER_COLOR)
            if not isinstance(color, str) or not color:
                return None
            return OverlayCommand(type="border", active=active, color=color)

        if cmd_type == "reticle":
            x = data.get("x")
            y = data.get("y")
            if not (_is_finite_number(x) and _is_finite_number(y)):
                return None
            label = data.get("label", "")
            if not isinstance(label, str):
                return None
            ttl_ms = data.get("ttl_ms", DEFAULT_RETICLE_TTL_MS)
            if not _is_nonneg_int(ttl_ms):
                return None
            return OverlayCommand(
                type="reticle",
                x=float(x),
                y=float(y),
                label=label,
                ttl_ms=ttl_ms,
            )

        if cmd_type == "caption":
            msg = data.get("text")
            if not isinstance(msg, str):
                return None
            tone = data.get("tone", "info")
            if not isinstance(tone, str) or tone not in VALID_TONES:
                return None
            ttl_ms = data.get("ttl_ms", DEFAULT_CAPTION_TTL_MS)
            if not _is_nonneg_int(ttl_ms):
                return None
            return OverlayCommand(
                type="caption",
                text=msg,
                tone=tone,  # type: ignore[arg-type]
                ttl_ms=ttl_ms,
            )

        return OverlayCommand(type=cmd_type)  # type: ignore[arg-type]
    except (ValueError, TypeError, UnicodeDecodeError):
        return None


def _parse_hex_color(color: str | None, fallback: tuple[int, int, int] = (0, 212, 255)) -> tuple[int, int, int]:
    if not isinstance(color, str):
        return fallback
    s = color.strip().lstrip("#")
    if len(s) != 6:
        return fallback
    try:
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    except ValueError:
        return fallback


class ScreenOverlay:
    """Controller for the isolated transparent click-through screen overlay worker.

    All operations are fail-safe: if the overlay is disabled, unsupported on the current
    platform/environment, or the child process exits/breaks its pipe, methods degrade
    silently to no-ops and never raise.
    """

    def __init__(
        self,
        enabled: bool = True,
        spawn: bool = True,
        *,
        color: str = DEFAULT_BORDER_COLOR,
        worker_cmd: Sequence[str] | None = None,
        require_ready: bool | None = None,
        ready_timeout_s: float = 1.5,
    ) -> None:
        self._enabled = bool(enabled)
        self._spawn = bool(spawn)
        self._color = color if isinstance(color, str) and color else DEFAULT_BORDER_COLOR
        self._worker_cmd = list(worker_cmd) if worker_cmd is not None else [sys.executable, "-m", "swoop.overlay"]
        self._require_ready = (worker_cmd is None) if require_ready is None else bool(require_ready)
        self._ready_timeout_s = max(0.05, float(ready_timeout_s))
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._queue: queue.Queue[bytes | None] | None = None
        self._writer_thread: threading.Thread | None = None
        self._stdout_thread: threading.Thread | None = None
        self._ready_event = threading.Event()
        self._pipe_broken = False
        self._generation = 0
        self._recorded: list[OverlayCommand] = []
        self._unavailable_reason: str | None = None
        if self._spawn and worker_cmd is None and sys.platform == "darwin":
            if importlib.util.find_spec("AppKit") is None:
                self._unavailable_reason = MACOS_OVERLAY_INSTALL_HINT

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def unavailable_reason(self) -> str | None:
        return self._unavailable_reason

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return (
                self._proc is not None
                and self._proc.poll() is None
                and not self._pipe_broken
                and self._ready_event.is_set()
            )

    @property
    def is_running(self) -> bool:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None or self._pipe_broken:
                return False
            if self._require_ready and not self._ready_event.is_set():
                return False
            return True

    @property
    def recorded_commands(self) -> list[OverlayCommand]:
        """Commands recorded when `spawn=False` (for unit testing)."""
        with self._lock:
            return list(self._recorded)

    @staticmethod
    def _enqueue_drop_oldest(q: queue.Queue[bytes | None], item: bytes | None) -> bool:
        try:
            q.put_nowait(item)
            return True
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            try:
                q.put_nowait(item)
                return True
            except queue.Full:
                return False

    @staticmethod
    def _terminate_and_reap(
        proc: subprocess.Popen[bytes],
        *,
        graceful_wait_s: float = 0.15,
    ) -> None:
        """Wait briefly for graceful exit, then terminate/kill and reap.

        NEVER closes proc.stdin here: the writer thread owns closing proc.stdin
        so a full pipe write cannot deadlock buffered stdin.close().
        """
        if graceful_wait_s > 0:
            try:
                proc.wait(timeout=graceful_wait_s)
                return
            except subprocess.TimeoutExpired:
                pass
            except Exception:
                return

        try:
            proc.terminate()
            proc.wait(timeout=0.2)
            return
        except subprocess.TimeoutExpired:
            pass
        except Exception:
            return

        try:
            proc.kill()
            proc.wait(timeout=0.2)
        except Exception:
            pass

    def _stdout_loop(
        self,
        proc: subprocess.Popen[bytes],
        ready_ev: threading.Event,
        q: queue.Queue[bytes | None],
    ) -> None:
        stdout = proc.stdout
        try:
            if stdout is not None:
                for raw_line in stdout:
                    if raw_line.strip() == b"READY":
                        ready_ev.set()
        except Exception:
            pass
        finally:
            # Child exited (stdout EOF): wake writer thread immediately so it never leaks idle.
            self._enqueue_drop_oldest(q, None)
            if stdout is not None:
                try:
                    stdout.close()
                except Exception:
                    pass

    def _writer_loop(
        self,
        proc: subprocess.Popen[bytes],
        q: queue.Queue[bytes | None],
    ) -> None:
        stdin = proc.stdin
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                if stdin is None or proc.poll() is not None:
                    with self._lock:
                        if self._proc is proc:
                            self._pipe_broken = True
                    break
                try:
                    stdin.write(item)
                    stdin.flush()
                except Exception:
                    with self._lock:
                        if self._proc is proc:
                            self._pipe_broken = True
                    # Terminate and reap broken-pipe child so it never leaks alive.
                    self._terminate_and_reap(proc, graceful_wait_s=0.05)
                    with self._lock:
                        if self._proc is proc:
                            self._proc = None
                    return
        finally:
            # Writer thread has sole ownership of closing proc.stdin.
            if stdin is not None:
                try:
                    stdin.close()
                except Exception:
                    pass

    def _retire_bundle(
        self,
        proc: subprocess.Popen[bytes] | None,
        q: queue.Queue[bytes | None] | None,
        writer: threading.Thread | None,
        stdout_t: threading.Thread | None,
        *,
        send_quit: bool = True,
    ) -> None:
        if q is not None:
            if send_quit:
                quit_bytes = encode_command(OverlayCommand(type="quit")).encode("utf-8")
                self._enqueue_drop_oldest(q, quit_bytes)
            self._enqueue_drop_oldest(q, None)

        if proc is not None:
            # Terminate/kill BEFORE joining writer so a stalled full-pipe write unblocks immediately.
            self._terminate_and_reap(proc, graceful_wait_s=0.15 if send_quit else 0.0)
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                    self._pipe_broken = False

        if writer is not None and writer.is_alive() and writer is not threading.current_thread():
            writer.join(timeout=0.3)

        if stdout_t is not None and stdout_t.is_alive() and stdout_t is not threading.current_thread():
            stdout_t.join(timeout=0.2)

    def start(self) -> bool:
        """Start the isolated overlay worker process. Returns True if running & ready."""
        if not self._enabled or not self._spawn:
            return False
        if self._unavailable_reason is not None:
            return False

        with self._lock:
            if self._proc is not None and self._proc.poll() is None and not self._pipe_broken:
                return (not self._require_ready) or self._ready_event.is_set()
            self._generation += 1
            gen = self._generation
            stale_proc = self._proc
            stale_q = self._queue
            stale_writer = self._writer_thread
            stale_stdout = self._stdout_thread
            self._proc = None
            self._queue = None
            self._writer_thread = None
            self._stdout_thread = None
            self._pipe_broken = False
            ready_ev = threading.Event()
            self._ready_event = ready_ev

        if any(x is not None for x in (stale_proc, stale_q, stale_writer, stale_stdout)):
            self._retire_bundle(stale_proc, stale_q, stale_writer, stale_stdout, send_quit=False)

        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        try:
            proc: subprocess.Popen[bytes] = subprocess.Popen(self._worker_cmd, **popen_kwargs)
        except Exception:
            return False

        q: queue.Queue[bytes | None] = queue.Queue(maxsize=64)
        writer = threading.Thread(
            target=self._writer_loop,
            args=(proc, q),
            name="swoop-overlay-writer",
            daemon=True,
        )
        stdout_reader = threading.Thread(
            target=self._stdout_loop,
            args=(proc, ready_ev, q),
            name="swoop-overlay-stdout",
            daemon=True,
        )

        with self._lock:
            if self._generation != gen:
                aborted = True
            else:
                aborted = False
                self._proc = proc
                self._queue = q
                self._writer_thread = writer
                self._stdout_thread = stdout_reader

        if aborted:
            self._terminate_and_reap(proc)
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            return False

        stdout_reader.start()
        writer.start()

        if self._require_ready:
            deadline = time.monotonic() + self._ready_timeout_s
            while time.monotonic() < deadline:
                with self._lock:
                    if self._generation != gen:
                        return False
                if ready_ev.is_set():
                    with self._lock:
                        if self._generation != gen:
                            return False
                    return proc.poll() is None
                if proc.poll() is not None:
                    break
                ready_ev.wait(timeout=0.02)
            if not ready_ev.is_set() or proc.poll() is not None:
                with self._lock:
                    if self._generation == gen and self._proc is proc:
                        self._generation += 1
                        self._proc = None
                        self._queue = None
                        self._writer_thread = None
                        self._stdout_thread = None
                        self._pipe_broken = False
                        self._ready_event.clear()
                        retire_local = True
                    else:
                        retire_local = False
                if retire_local:
                    self._retire_bundle(proc, q, writer, stdout_reader, send_quit=True)
                return False
        with self._lock:
            if self._generation != gen:
                return False
        return True
    def _send(self, cmd: OverlayCommand) -> bool:
        if not self._enabled:
            return False

        try:
            data = encode_command(cmd).encode("utf-8")
        except Exception:
            return False

        with self._lock:
            if not self._spawn:
                self._recorded.append(cmd)
                return True

            proc = self._proc
            q = self._queue
            if proc is None or q is None or self._pipe_broken or proc.poll() is not None:
                return False

        try:
            q.put_nowait(data)
            return True
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            try:
                q.put_nowait(data)
                return True
            except queue.Full:
                return False

    def set_active(self, active: bool, color: str | None = None) -> None:
        self._send(
            OverlayCommand(
                type="border",
                active=bool(active),
                color=color or self._color,
            )
        )

    def show_target(self, x: float, y: float, label: str = "", ttl_ms: int = DEFAULT_RETICLE_TTL_MS) -> None:
        try:
            fx = float(x)
            fy = float(y)
        except (TypeError, ValueError):
            return
        if not (math.isfinite(fx) and math.isfinite(fy)):
            return
        self._send(
            OverlayCommand(
                type="reticle",
                x=fx,
                y=fy,
                label=str(label),
                ttl_ms=max(0, int(ttl_ms)),
            )
        )

    def show_caption(
        self,
        text: str,
        tone: str = "info",
        ttl_ms: int = DEFAULT_CAPTION_TTL_MS,
    ) -> None:
        normalized_tone: CaptionTone = tone if tone in VALID_TONES else "info"  # type: ignore[assignment]
        self._send(
            OverlayCommand(
                type="caption",
                text=str(text),
                tone=normalized_tone,
                ttl_ms=max(0, int(ttl_ms)),
            )
        )

    def clear(self) -> None:
        self._send(OverlayCommand(type="clear"))

    def stop(self) -> None:
        """Cleanly stop and reap the overlay worker process (idempotent, non-blocking writes)."""
        with self._lock:
            self._generation += 1
            proc = self._proc
            q = self._queue
            writer = self._writer_thread
            stdout_t = self._stdout_thread
            self._proc = None
            self._queue = None
            self._writer_thread = None
            self._stdout_thread = None
            self._pipe_broken = False
            self._ready_event.clear()

        self._retire_bundle(proc, q, writer, stdout_t, send_quit=True)
    def __enter__(self) -> ScreenOverlay:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

def _find_element_by_ref(snapshot: DesktopSnapshot | None, ref_val: Any) -> ElementInfo | None:
    if snapshot is None or ref_val is None:
        return None
    try:
        ref_id = int(str(ref_val).strip().lstrip("#"))
    except (TypeError, ValueError):
        return None
    for el in snapshot.elements:
        if el.ref == ref_id:
            return el
    return None


def overlay_for_command(
    overlay: ScreenOverlay | None,
    cmd: Command,
    snapshot: DesktopSnapshot | None = None,
) -> None:
    """Resolve target coordinates from a DSL Command + DesktopSnapshot and emit overlay visuals."""
    if overlay is None:
        return

    verb = cmd.verb
    args = cmd.args or {}

    if verb in _POINTER_VERBS:
        ref_val = args.get("ref")
        if ref_val is not None:
            el = _find_element_by_ref(snapshot, ref_val)
            if el is not None:
                label = f"{verb} #{el.ref}"
                overlay.show_target(el.x, el.y, label=label)
                if el.name:
                    overlay.show_caption(f"{verb} #{el.ref} {el.name}")
                else:
                    overlay.show_caption(label)
                return
            overlay.show_caption(f"{verb} #{str(ref_val).lstrip('#')}")
            return

        if "x" in args and "y" in args:
            try:
                x = float(args["x"])
                y = float(args["y"])
            except (TypeError, ValueError):
                return
            overlay.show_target(x, y, label=verb)
            overlay.show_caption(f"{verb} ({int(round(x))}, {int(round(y))})")
            return

    if verb == "drag":
        to_x = args.get("to_x")
        to_y = args.get("to_y")
        from_x = args.get("from_x")
        from_y = args.get("from_y")
        if _is_finite_number(to_x) and _is_finite_number(to_y):
            tx, ty = float(to_x), float(to_y)
            overlay.show_target(tx, ty, label="drag")
            if _is_finite_number(from_x) and _is_finite_number(from_y):
                fx, fy = float(from_x), float(from_y)
                overlay.show_caption(
                    f"drag ({int(round(fx))}, {int(round(fy))}) -> ({int(round(tx))}, {int(round(ty))})"
                )
            else:
                overlay.show_caption(f"drag ({int(round(tx))}, {int(round(ty))})")
            return
        if _is_finite_number(from_x) and _is_finite_number(from_y):
            fx, fy = float(from_x), float(from_y)
            overlay.show_target(fx, fy, label="drag")
            overlay.show_caption(f"drag ({int(round(fx))}, {int(round(fy))})")
            return

    if verb == "done":
        msg = str(args.get("text") or "Done")
        overlay.show_caption(msg, tone="ok")
    elif verb == "note":
        msg = str(args.get("text") or "")
        if msg:
            overlay.show_caption(msg, tone="info")
    elif verb == "open":
        app = str(args.get("app") or "")
        if app:
            overlay.show_caption(f"open {app}", tone="info")
    elif verb == "type":
        text = str(args.get("text") or "")
        preview = text if len(text) <= 40 else text[:37] + "..."
        overlay.show_caption(f'type "{preview}"', tone="info")
    elif verb == "press":
        keys = args.get("keys")
        if isinstance(keys, list) and keys:
            overlay.show_caption(f"press {'+'.join(str(k) for k in keys)}", tone="info")
    elif verb == "scroll":
        direction = str(args.get("direction") or "")
        if direction:
            overlay.show_caption(f"scroll {direction}", tone="info")


# ---------------------------------------------------------------------------
# Overlay worker state & platform runners
# ---------------------------------------------------------------------------


class _OverlayState:
    """Thread-safe shared state between the stdin reader thread and native UI thread."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.border_active: bool = False
        self.border_color: str = DEFAULT_BORDER_COLOR
        self.reticle: tuple[float, float, str, float] | None = None
        self.caption: tuple[str, str, float] | None = None
        self.quit_requested: bool = False

    def apply(self, cmd: OverlayCommand, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        with self.lock:
            if cmd.type == "border":
                self.border_active = bool(cmd.active)
                if cmd.color:
                    self.border_color = cmd.color
                return False
            if cmd.type == "reticle":
                ttl = cmd.ttl_ms if cmd.ttl_ms is not None else DEFAULT_RETICLE_TTL_MS
                if ttl <= 0:
                    self.reticle = None
                else:
                    self.reticle = (
                        float(cmd.x or 0.0),
                        float(cmd.y or 0.0),
                        str(cmd.label or ""),
                        ts + ttl / 1000.0,
                    )
                return False
            if cmd.type == "caption":
                ttl = cmd.ttl_ms if cmd.ttl_ms is not None else DEFAULT_CAPTION_TTL_MS
                text = str(cmd.text or "")
                if ttl <= 0 or not text:
                    self.caption = None
                else:
                    tone = cmd.tone if cmd.tone in VALID_TONES else "info"
                    self.caption = (text, tone, ts + ttl / 1000.0)
                return False
            if cmd.type == "clear":
                self.border_active = False
                self.reticle = None
                self.caption = None
                return False
            if cmd.type == "quit":
                self.quit_requested = True
                return True
        return False

    def prune_expired(self, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        changed = False
        with self.lock:
            if self.reticle is not None and ts >= self.reticle[3]:
                self.reticle = None
                changed = True
            if self.caption is not None and ts >= self.caption[2]:
                self.caption = None
                changed = True
        return changed

    def snapshot(self, now: float | None = None) -> tuple[bool, str, tuple[float, float, str] | None, tuple[str, str] | None]:
        ts = time.monotonic() if now is None else now
        with self.lock:
            if self.reticle is not None and ts >= self.reticle[3]:
                self.reticle = None
            if self.caption is not None and ts >= self.caption[2]:
                self.caption = None
            ret = (self.reticle[0], self.reticle[1], self.reticle[2]) if self.reticle is not None else None
            cap = (self.caption[0], self.caption[1]) if self.caption is not None else None
            return self.border_active, self.border_color, ret, cap


def _start_stdin_reader(
    state: _OverlayState,
    on_update: Any,
    on_quit: Any,
) -> threading.Thread:
    def _reader() -> None:
        try:
            stream: Any = getattr(sys.stdin, "buffer", None)
            if stream is None:
                stream = sys.stdin
            for line in stream:
                cmd = decode_command(line)
                if cmd is None:
                    continue
                should_quit = state.apply(cmd)
                if should_quit:
                    on_quit()
                    return
                on_update()
        except Exception:
            pass
        with state.lock:
            state.quit_requested = True
        on_quit()
    t = threading.Thread(target=_reader, name="swoop-overlay-stdin", daemon=True)
    t.start()
    return t


def _run_win32_overlay(state: _OverlayState) -> int:
    """Pure ctypes Win32 layered transparent click-through topmost overlay."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    kernel32 = ctypes.windll.kernel32

    # Enable Per-Monitor V2 DPI awareness so coordinates match physical screen pixels
    try:
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                user32.SetProcessDPIAware()
            except Exception:
                pass

    # Win32 constants
    WS_POPUP = 0x80000000
    WS_EX_LAYERED = 0x00080000
    WS_EX_TRANSPARENT = 0x00000020
    WS_EX_TOPMOST = 0x00000008
    WS_EX_TOOLWINDOW = 0x00000080
    WS_EX_NOACTIVATE = 0x08000000
    LWA_COLORKEY = 0x00000001
    SW_SHOWNOACTIVATE = 4

    SM_CXSCREEN = 0
    SM_CYSCREEN = 1
    SM_XVIRTUALSCREEN = 76
    SM_YVIRTUALSCREEN = 77
    SM_CXVIRTUALSCREEN = 78
    SM_CYVIRTUALSCREEN = 79

    WM_DESTROY = 0x0002
    WM_PAINT = 0x000F
    WM_ERASEBKGND = 0x0014
    WM_TIMER = 0x0113
    WM_APP = 0x8000
    WM_OVERLAY_UPDATE = WM_APP + 1
    WM_OVERLAY_QUIT = WM_APP + 2

    PS_SOLID = 0
    NULL_BRUSH = 5
    TRANSPARENT = 1
    SRCCOPY = 0x00CC0020
    DT_CENTER = 0x00000001
    DT_VCENTER = 0x00000004
    DT_SINGLELINE = 0x00000020
    DT_NOPREFIX = 0x00000800
    DT_CALCRECT = 0x00000400
    FW_SEMIBOLD = 600
    DEFAULT_CHARSET = 1
    OUT_DEFAULT_PRECIS = 0
    CLIP_DEFAULT_PRECIS = 0
    CLEARTYPE_QUALITY = 5
    DEFAULT_PITCH = 0

    TIMER_ID = 1
    COLORKEY = 0x00FF00FF  # RGB(255, 0, 255)

    LRESULT = ctypes.c_ssize_t
    WPARAM = ctypes.c_size_t
    LPARAM = ctypes.c_ssize_t
    WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, WPARAM, LPARAM)

    class WNDCLASSEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.UINT),
            ("style", wintypes.UINT),
            ("lpfnWndProc", WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wintypes.HINSTANCE),
            ("hIcon", wintypes.HICON),
            ("hCursor", wintypes.HICON),
            ("hbrBackground", wintypes.HBRUSH),
            ("lpszMenuName", wintypes.LPCWSTR),
            ("lpszClassName", wintypes.LPCWSTR),
            ("hIconSm", wintypes.HICON),
        ]

    class PAINTSTRUCT(ctypes.Structure):
        _fields_ = [
            ("hdc", wintypes.HDC),
            ("fErase", wintypes.BOOL),
            ("rcPaint", wintypes.RECT),
            ("fRestore", wintypes.BOOL),
            ("fIncUpdate", wintypes.BOOL),
            ("rgbReserved", ctypes.c_byte * 32),
        ]

    # Configure signatures for 64-bit pointer safety
    user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, WPARAM, LPARAM]
    user32.DefWindowProcW.restype = LRESULT
    user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
    user32.RegisterClassExW.restype = wintypes.ATOM
    user32.CreateWindowExW.argtypes = [
        wintypes.DWORD,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HWND,
        wintypes.HMENU,
        wintypes.HINSTANCE,
        wintypes.LPVOID,
    ]
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.SetLayeredWindowAttributes.argtypes = [wintypes.HWND, wintypes.COLORREF, ctypes.c_ubyte, wintypes.DWORD]
    user32.SetLayeredWindowAttributes.restype = wintypes.BOOL
    user32.BeginPaint.argtypes = [wintypes.HWND, ctypes.POINTER(PAINTSTRUCT)]
    user32.BeginPaint.restype = wintypes.HDC
    user32.EndPaint.argtypes = [wintypes.HWND, ctypes.POINTER(PAINTSTRUCT)]
    user32.EndPaint.restype = wintypes.BOOL
    user32.InvalidateRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT), wintypes.BOOL]
    user32.InvalidateRect.restype = wintypes.BOOL
    user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, WPARAM, LPARAM]
    user32.PostMessageW.restype = wintypes.BOOL
    user32.SetTimer.argtypes = [wintypes.HWND, ctypes.c_size_t, wintypes.UINT, ctypes.c_void_p]
    user32.SetTimer.restype = ctypes.c_size_t
    user32.KillTimer.argtypes = [wintypes.HWND, ctypes.c_size_t]
    user32.KillTimer.restype = wintypes.BOOL
    user32.FillRect.argtypes = [wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.HBRUSH]
    user32.FillRect.restype = ctypes.c_int
    user32.DrawTextW.argtypes = [wintypes.HDC, wintypes.LPCWSTR, ctypes.c_int, ctypes.POINTER(wintypes.RECT), wintypes.UINT]
    user32.DrawTextW.restype = ctypes.c_int
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int
    user32.DestroyWindow.argtypes = [wintypes.HWND]
    user32.DestroyWindow.restype = wintypes.BOOL
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wintypes.BOOL
    user32.PostQuitMessage.argtypes = [ctypes.c_int]
    user32.PostQuitMessage.restype = None
    user32.GetMessageW.argtypes = [
        ctypes.POINTER(wintypes.MSG),
        wintypes.HWND,
        wintypes.UINT,
        wintypes.UINT,
    ]
    user32.GetMessageW.restype = wintypes.BOOL
    user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    user32.TranslateMessage.restype = wintypes.BOOL
    user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
    user32.DispatchMessageW.restype = LRESULT
    kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    kernel32.GetModuleHandleW.restype = wintypes.HMODULE

    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL
    gdi32.CreateSolidBrush.argtypes = [wintypes.COLORREF]
    gdi32.CreateSolidBrush.restype = wintypes.HBRUSH
    gdi32.CreatePen.argtypes = [ctypes.c_int, ctypes.c_int, wintypes.COLORREF]
    gdi32.CreatePen.restype = wintypes.HPEN
    gdi32.GetStockObject.argtypes = [ctypes.c_int]
    gdi32.GetStockObject.restype = wintypes.HGDIOBJ
    gdi32.Ellipse.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    gdi32.Ellipse.restype = wintypes.BOOL
    gdi32.RoundRect.argtypes = [
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    gdi32.RoundRect.restype = wintypes.BOOL
    gdi32.BitBlt.argtypes = [
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.DWORD,
    ]
    gdi32.BitBlt.restype = wintypes.BOOL
    gdi32.SetBkMode.argtypes = [wintypes.HDC, ctypes.c_int]
    gdi32.SetBkMode.restype = ctypes.c_int
    gdi32.SetTextColor.argtypes = [wintypes.HDC, wintypes.COLORREF]
    gdi32.SetTextColor.restype = wintypes.COLORREF
    gdi32.CreateFontW.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPCWSTR,
    ]
    gdi32.CreateFontW.restype = wintypes.HFONT

    def _colorref(hex_color: str) -> int:
        r, g, b = _parse_hex_color(hex_color)
        return (b << 16) | (g << 8) | r

    vx = int(user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
    vy = int(user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
    vw = int(user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
    vh = int(user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
    primary_w = int(user32.GetSystemMetrics(SM_CXSCREEN)) or vw
    primary_h = int(user32.GetSystemMetrics(SM_CYSCREEN)) or vh
    if vw <= 0 or vh <= 0:
        vx, vy, vw, vh = 0, 0, max(primary_w, 1), max(primary_h, 1)

    font_caption = gdi32.CreateFontW(
        -18, 0, 0, 0, FW_SEMIBOLD, 0, 0, 0, DEFAULT_CHARSET,
        OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH, "Segoe UI",
    )
    font_label = gdi32.CreateFontW(
        -14, 0, 0, 0, FW_SEMIBOLD, 0, 0, 0, DEFAULT_CHARSET,
        OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH, "Segoe UI",
    )

    def _paint(hwnd: Any) -> None:
        ps = PAINTSTRUCT()
        hdc = user32.BeginPaint(hwnd, ctypes.byref(ps))
        if not hdc:
            return

        mem_dc = gdi32.CreateCompatibleDC(hdc)
        mem_bmp = gdi32.CreateCompatibleBitmap(hdc, vw, vh)
        old_bmp = gdi32.SelectObject(mem_dc, mem_bmp)

        try:
            # Clear with transparent chroma-key color
            bg_brush = gdi32.CreateSolidBrush(COLORKEY)
            full_rc = wintypes.RECT(0, 0, vw, vh)
            user32.FillRect(mem_dc, ctypes.byref(full_rc), bg_brush)
            gdi32.DeleteObject(bg_brush)

            border_active, border_color, reticle, caption = state.snapshot()

            # 1. Subtle 3px screen-edge border on primary display
            if border_active:
                b_brush = gdi32.CreateSolidBrush(_colorref(border_color))
                bx = -vx
                by = -vy
                t = 3
                for rect in (
                    wintypes.RECT(bx, by, bx + primary_w, by + t),
                    wintypes.RECT(bx, by + primary_h - t, bx + primary_w, by + primary_h),
                    wintypes.RECT(bx, by, bx + t, by + primary_h),
                    wintypes.RECT(bx + primary_w - t, by, bx + primary_w, by + primary_h),
                ):
                    user32.FillRect(mem_dc, ctypes.byref(rect), b_brush)
                gdi32.DeleteObject(b_brush)

            # 2. Target reticle ring
            if reticle is not None:
                rx, ry, label = reticle
                cx = int(round(rx)) - vx
                cy = int(round(ry)) - vy
                ring_pen = gdi32.CreatePen(PS_SOLID, 3, _colorref(border_color))
                null_brush = gdi32.GetStockObject(NULL_BRUSH)
                old_pen = gdi32.SelectObject(mem_dc, ring_pen)
                old_brush = gdi32.SelectObject(mem_dc, null_brush)
                r_outer = 18
                gdi32.Ellipse(mem_dc, cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer)
                gdi32.SelectObject(mem_dc, old_pen)
                gdi32.SelectObject(mem_dc, old_brush)
                gdi32.DeleteObject(ring_pen)

                dot_brush = gdi32.CreateSolidBrush(_colorref(border_color))
                dot_pen = gdi32.CreatePen(PS_SOLID, 1, _colorref(border_color))
                old_pen = gdi32.SelectObject(mem_dc, dot_pen)
                old_brush = gdi32.SelectObject(mem_dc, dot_brush)
                gdi32.Ellipse(mem_dc, cx - 3, cy - 3, cx + 3, cy + 3)
                gdi32.SelectObject(mem_dc, old_pen)
                gdi32.SelectObject(mem_dc, old_brush)
                gdi32.DeleteObject(dot_brush)
                gdi32.DeleteObject(dot_pen)

                if label:
                    old_font = gdi32.SelectObject(mem_dc, font_label)
                    calc_rc = wintypes.RECT(0, 0, 0, 0)
                    user32.DrawTextW(mem_dc, label, -1, ctypes.byref(calc_rc), DT_SINGLELINE | DT_NOPREFIX | DT_CALCRECT)
                    pad_x, pad_y = 8, 4
                    lw = (calc_rc.right - calc_rc.left) + pad_x * 2
                    lh = (calc_rc.bottom - calc_rc.top) + pad_y * 2
                    lx = min(max(cx + 22, 4), vw - lw - 4)
                    ly = min(max(cy - lh // 2, 4), vh - lh - 4)

                    pill_brush = gdi32.CreateSolidBrush(0x001E1818)
                    pill_pen = gdi32.CreatePen(PS_SOLID, 1, _colorref(border_color))
                    old_pen = gdi32.SelectObject(mem_dc, pill_pen)
                    old_brush = gdi32.SelectObject(mem_dc, pill_brush)
                    gdi32.RoundRect(mem_dc, lx, ly, lx + lw, ly + lh, 10, 10)
                    gdi32.SelectObject(mem_dc, old_pen)
                    gdi32.SelectObject(mem_dc, old_brush)
                    gdi32.DeleteObject(pill_brush)
                    gdi32.DeleteObject(pill_pen)

                    gdi32.SetBkMode(mem_dc, TRANSPARENT)
                    gdi32.SetTextColor(mem_dc, 0x00FAF5F5)
                    txt_rc = wintypes.RECT(lx, ly, lx + lw, ly + lh)
                    user32.DrawTextW(
                        mem_dc, label, -1, ctypes.byref(txt_rc), DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX
                    )
                    gdi32.SelectObject(mem_dc, old_font)

            # 3. Bottom rounded caption pill on primary display
            if caption is not None:
                text, tone = caption
                accent = _colorref(_TONE_COLORS.get(tone, DEFAULT_BORDER_COLOR))
                old_font = gdi32.SelectObject(mem_dc, font_caption)
                calc_rc = wintypes.RECT(0, 0, 0, 0)
                user32.DrawTextW(mem_dc, text, -1, ctypes.byref(calc_rc), DT_SINGLELINE | DT_NOPREFIX | DT_CALCRECT)
                pad_x, pad_y = 18, 10
                max_w = max(primary_w - 80, 200)
                pw = min((calc_rc.right - calc_rc.left) + pad_x * 2, max_w)
                ph = (calc_rc.bottom - calc_rc.top) + pad_y * 2
                px = -vx + (primary_w - pw) // 2
                py = -vy + primary_h - ph - 48

                pill_brush = gdi32.CreateSolidBrush(0x001E1818)
                pill_pen = gdi32.CreatePen(PS_SOLID, 2, accent)
                old_pen = gdi32.SelectObject(mem_dc, pill_pen)
                old_brush = gdi32.SelectObject(mem_dc, pill_brush)
                gdi32.RoundRect(mem_dc, px, py, px + pw, py + ph, 18, 18)
                gdi32.SelectObject(mem_dc, old_pen)
                gdi32.SelectObject(mem_dc, old_brush)
                gdi32.DeleteObject(pill_brush)
                gdi32.DeleteObject(pill_pen)

                gdi32.SetBkMode(mem_dc, TRANSPARENT)
                gdi32.SetTextColor(mem_dc, 0x00FAF5F5)
                txt_rc = wintypes.RECT(px + pad_x // 2, py, px + pw - pad_x // 2, py + ph)
                user32.DrawTextW(
                    mem_dc, text, -1, ctypes.byref(txt_rc), DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX
                )
                gdi32.SelectObject(mem_dc, old_font)

            gdi32.BitBlt(hdc, 0, 0, vw, vh, mem_dc, 0, 0, SRCCOPY)
        finally:
            gdi32.SelectObject(mem_dc, old_bmp)
            gdi32.DeleteObject(mem_bmp)
            gdi32.DeleteDC(mem_dc)
            user32.EndPaint(hwnd, ctypes.byref(ps))

    def _wndproc(hwnd: Any, msg: int, wparam: int, lparam: int) -> int:
        if msg == WM_ERASEBKGND:
            return 1
        if msg == WM_PAINT:
            _paint(hwnd)
            return 0
        if msg == WM_OVERLAY_UPDATE:
            user32.InvalidateRect(hwnd, None, False)
            return 0
        if msg == WM_TIMER:
            if state.prune_expired():
                user32.InvalidateRect(hwnd, None, False)
            return 0
        if msg == WM_OVERLAY_QUIT:
            user32.DestroyWindow(hwnd)
            return 0
        if msg == WM_DESTROY:
            user32.KillTimer(hwnd, TIMER_ID)
            user32.PostQuitMessage(0)
            return 0
        return int(user32.DefWindowProcW(hwnd, msg, wparam, lparam))

    wndproc_cb = WNDPROC(_wndproc)
    hinstance = kernel32.GetModuleHandleW(None)
    class_name = "SwoopScreenOverlayWindow"

    wc = WNDCLASSEXW()
    wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
    wc.lpfnWndProc = wndproc_cb
    wc.hInstance = hinstance
    wc.lpszClassName = class_name
    atom = user32.RegisterClassExW(ctypes.byref(wc))
    if not atom:
        gdi32.DeleteObject(font_caption)
        gdi32.DeleteObject(font_label)
        return 0

    ex_style = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
    hwnd = user32.CreateWindowExW(
        ex_style,
        class_name,
        "SwoopOverlay",
        WS_POPUP,
        vx,
        vy,
        vw,
        vh,
        None,
        None,
        hinstance,
        None,
    )
    if not hwnd:
        gdi32.DeleteObject(font_caption)
        gdi32.DeleteObject(font_label)
        return 0

    if not user32.SetLayeredWindowAttributes(hwnd, COLORKEY, 0, LWA_COLORKEY):
        user32.DestroyWindow(hwnd)
        gdi32.DeleteObject(font_caption)
        gdi32.DeleteObject(font_label)
        return 0

    user32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)
    user32.SetTimer(hwnd, TIMER_ID, 100, None)

    _start_stdin_reader(
        state,
        on_update=lambda: user32.PostMessageW(hwnd, WM_OVERLAY_UPDATE, 0, 0),
        on_quit=lambda: user32.PostMessageW(hwnd, WM_OVERLAY_QUIT, 0, 0),
    )

    sys.stdout.write("READY\n")
    sys.stdout.flush()

    msg = wintypes.MSG()
    while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
        user32.TranslateMessage(ctypes.byref(msg))
        user32.DispatchMessageW(ctypes.byref(msg))

    gdi32.DeleteObject(font_caption)
    gdi32.DeleteObject(font_label)
    return 0


def _run_macos_overlay(state: _OverlayState) -> int:
    """macOS AppKit transparent click-through overlay; exits 0 cleanly if unavailable/headless."""
    try:
        import AppKit  # type: ignore[import-not-found]
        import Foundation  # type: ignore[import-not-found]
        import objc  # type: ignore[import-not-found]
    except Exception:
        return 0

    try:
        app = AppKit.NSApplication.sharedApplication()
        app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
        screen = AppKit.NSScreen.mainScreen()
        if screen is None:
            screens = AppKit.NSScreen.screens()
            screen = screens[0] if screens else None
        if screen is None:
            return 0
    except Exception:
        return 0

    frame = screen.frame()
    screen_w = float(frame.size.width)
    screen_h = float(frame.size.height)

    def _nscolor(hex_color: str, alpha: float = 1.0) -> Any:
        r, g, b = _parse_hex_color(hex_color)
        return AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(r / 255.0, g / 255.0, b / 255.0, alpha)

    class _SwoopOverlayView(AppKit.NSView):  # type: ignore[misc]
        def isFlipped(self) -> bool:
            return True

        def drawRect_(self, _dirty_rect: Any) -> None:
            AppKit.NSColor.clearColor().set()
            AppKit.NSRectFill(self.bounds())

            border_active, border_color, reticle, caption = state.snapshot()

            if border_active:
                _nscolor(border_color, 0.85).set()
                t = 3.0
                AppKit.NSRectFill(Foundation.NSMakeRect(0, 0, screen_w, t))
                AppKit.NSRectFill(Foundation.NSMakeRect(0, screen_h - t, screen_w, t))
                AppKit.NSRectFill(Foundation.NSMakeRect(0, 0, t, screen_h))
                AppKit.NSRectFill(Foundation.NSMakeRect(screen_w - t, 0, t, screen_h))

            if reticle is not None:
                rx, ry, label = reticle
                _nscolor(border_color, 0.95).set()
                ring = AppKit.NSBezierPath.bezierPathWithOvalInRect_(Foundation.NSMakeRect(rx - 18, ry - 18, 36, 36))
                ring.setLineWidth_(3.0)
                ring.stroke()

                dot = AppKit.NSBezierPath.bezierPathWithOvalInRect_(Foundation.NSMakeRect(rx - 3, ry - 3, 6, 6))
                dot.fill()

                if label:
                    attrs = {
                        AppKit.NSFontAttributeName: AppKit.NSFont.systemFontOfSize_weight_(13.0, AppKit.NSFontWeightSemibold),
                        AppKit.NSForegroundColorAttributeName: AppKit.NSColor.whiteColor(),
                    }
                    ns_str = Foundation.NSString.stringWithString_(label)
                    sz = ns_str.sizeWithAttributes_(attrs)
                    lw, lh = sz.width + 16, sz.height + 8
                    lx = min(max(rx + 22, 4), screen_w - lw - 4)
                    ly = min(max(ry - lh / 2, 4), screen_h - lh - 4)
                    pill = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                        Foundation.NSMakeRect(lx, ly, lw, lh), 8, 8
                    )
                    AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.09, 0.09, 0.12, 0.9).set()
                    pill.fill()
                    _nscolor(border_color, 0.9).set()
                    pill.setLineWidth_(1.0)
                    pill.stroke()
                    ns_str.drawAtPoint_withAttributes_(Foundation.NSMakePoint(lx + 8, ly + 4), attrs)

            if caption is not None:
                text, tone = caption
                accent = _TONE_COLORS.get(tone, DEFAULT_BORDER_COLOR)
                attrs = {
                    AppKit.NSFontAttributeName: AppKit.NSFont.systemFontOfSize_weight_(15.0, AppKit.NSFontWeightSemibold),
                    AppKit.NSForegroundColorAttributeName: AppKit.NSColor.whiteColor(),
                }
                ns_str = Foundation.NSString.stringWithString_(text)
                sz = ns_str.sizeWithAttributes_(attrs)
                pw = min(sz.width + 36, max(screen_w - 80, 200))
                ph = sz.height + 18
                px = (screen_w - pw) / 2.0
                py = screen_h - ph - 48.0
                pill = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                    Foundation.NSMakeRect(px, py, pw, ph), 14, 14
                )
                AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.09, 0.09, 0.12, 0.92).set()
                pill.fill()
                _nscolor(accent, 0.95).set()
                pill.setLineWidth_(2.0)
                pill.stroke()
                ns_str.drawAtPoint_withAttributes_(Foundation.NSMakePoint(px + 18, py + 9), attrs)

    class _OverlayDelegate(Foundation.NSObject):  # type: ignore[misc]
        def initWithView_(self, view: Any) -> Any:
            self = objc.super(_OverlayDelegate, self).init()
            if self is not None:
                self._view = view
            return self

        def refresh_(self, _sender: Any) -> None:
            self._view.setNeedsDisplay_(True)

        def onTimer_(self, _timer: Any) -> None:
            if state.prune_expired():
                self._view.setNeedsDisplay_(True)

        def stopApp_(self, _sender: Any) -> None:
            AppKit.NSApp.terminate_(None)

    try:
        window = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            frame,
            AppKit.NSWindowStyleMaskBorderless,
            AppKit.NSBackingStoreBuffered,
            False,
        )
        window.setOpaque_(False)
        window.setBackgroundColor_(AppKit.NSColor.clearColor())
        window.setIgnoresMouseEvents_(True)
        window.setHasShadow_(False)
        window.setLevel_(AppKit.NSScreenSaverWindowLevel)
        window.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorStationary
            | AppKit.NSWindowCollectionBehaviorIgnoresCycle
        )

        view = _SwoopOverlayView.alloc().initWithFrame_(Foundation.NSMakeRect(0, 0, screen_w, screen_h))
        window.setContentView_(view)
        window.orderFrontRegardless()

        delegate = _OverlayDelegate.alloc().initWithView_(view)
        Foundation.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            0.1, delegate, "onTimer:", None, True
        )

        _start_stdin_reader(
            state,
            on_update=lambda: delegate.performSelectorOnMainThread_withObject_waitUntilDone_("refresh:", None, False),
            on_quit=lambda: delegate.performSelectorOnMainThread_withObject_waitUntilDone_("stopApp:", None, False),
        )

        sys.stdout.write("READY\n")
        sys.stdout.flush()
        app.run()
    except Exception:
        return 0
    return 0


def _run_overlay_worker() -> int:
    """Entrypoint for `python -m swoop.overlay`."""
    state = _OverlayState()
    if sys.platform == "win32":
        try:
            return _run_win32_overlay(state)
        except Exception:
            return 0
    if sys.platform == "darwin":
        return _run_macos_overlay(state)
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_overlay_worker())
