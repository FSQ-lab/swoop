from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import ctypes
import logging
import math
import os
import sys
import threading
import time

logger = logging.getLogger(__name__)

# Windows low-level hook constants
WH_KEYBOARD_LL = 13
WH_MOUSE_LL = 14
WM_MOUSEMOVE = 0x0200
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_SYSKEYDOWN = 0x0104
WM_SYSKEYUP = 0x0105
WM_QUIT = 0x0012
VK_ESCAPE = 0x1B
LLMHF_INJECTED = 0x00000001
LLKHF_INJECTED = 0x00000010

# macOS CoreGraphics event tap constants
kCGSessionEventTap = 1
kCGHeadInsertEventTap = 0
kCGEventTapOptionListenOnly = 1
kCGEventMouseMoved = 5
kCGEventLeftMouseDragged = 6
kCGEventRightMouseDragged = 7
kCGEventKeyDown = 10
kCGEventKeyUp = 11
kCGEventOtherMouseDragged = 27
kCGEventTapDisabledByTimeout = 0xFFFFFFFE
kCGEventTapDisabledByUserInput = 0xFFFFFFFF
kCGKeyboardEventAutorepeat = 8
kCGKeyboardEventKeycode = 9
kCGEventSourceUnixProcessID = 41
MACOS_KEYCODE_ESCAPE = 53


class TakeoverDetector:
    """Pure, thread-safe state machine for human-first takeover detection."""

    def __init__(
        self,
        *,
        mouse_threshold_px: float = 28.0,
        esc_window_s: float = 0.6,
        suppress_grace_s: float = 0.15,
        idle_reset_s: float = 0.8,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.mouse_threshold_px = float(mouse_threshold_px)
        self.esc_window_s = float(esc_window_s)
        self.suppress_grace_s = float(suppress_grace_s)
        self.idle_reset_s = float(idle_reset_s)
        self._clock = clock

        self._lock = threading.RLock()
        self._suppress_until: float = 0.0
        self._suppress_depth: int = 0
        self._mouse_anchor: tuple[float, float] | None = None
        self._last_mouse_ts: float | None = None
        self._last_esc_ts: float | None = None
        self._triggered: bool = False

    def _is_suppressed_locked(self, ts: float) -> bool:
        return self._suppress_depth > 0 or ts < self._suppress_until

    def suppress(self, duration_s: float, *, now: float | None = None) -> None:
        """Mark a synthetic agent input window during which events are ignored."""
        ts = self._clock() if now is None else float(now)
        until = ts + max(0.0, float(duration_s))
        with self._lock:
            if until > self._suppress_until:
                self._suppress_until = until
            self._mouse_anchor = None
            self._last_mouse_ts = None

    @contextmanager
    def suppressed(self, grace_s: float | None = None) -> Iterator[None]:
        """Suppress takeover detection for the duration of a synthetic action plus grace."""
        grace = self.suppress_grace_s if grace_s is None else max(0.0, float(grace_s))
        with self._lock:
            self._suppress_depth += 1
            self._mouse_anchor = None
            self._last_mouse_ts = None
        try:
            yield
        finally:
            end_ts = self._clock()
            with self._lock:
                self._suppress_depth = max(0, self._suppress_depth - 1)
                until = end_ts + grace
                if until > self._suppress_until:
                    self._suppress_until = until
                self._mouse_anchor = None
                self._last_mouse_ts = None

    def on_mouse_move(
        self,
        x: float,
        y: float,
        *,
        injected: bool = False,
        authoritative_provenance: bool = False,
        now: float | None = None,
    ) -> str | None:
        ts = self._clock() if now is None else float(now)
        with self._lock:
            if self._triggered:
                return None
            if injected or (not authoritative_provenance and self._is_suppressed_locked(ts)):
                self._mouse_anchor = None
                self._last_mouse_ts = None
                return None

            if (
                self._mouse_anchor is None
                or self._last_mouse_ts is None
                or (ts - self._last_mouse_ts) > self.idle_reset_s
            ):
                self._mouse_anchor = (float(x), float(y))
                self._last_mouse_ts = ts
                return None

            self._last_mouse_ts = ts
            ax, ay = self._mouse_anchor
            displacement = math.hypot(float(x) - ax, float(y) - ay)
            if displacement >= self.mouse_threshold_px:
                self._triggered = True
                return "mouse_takeover"
            return None

    def on_key_down(
        self,
        key: str,
        *,
        injected: bool = False,
        repeat: bool = False,
        authoritative_provenance: bool = False,
        now: float | None = None,
    ) -> str | None:
        ts = self._clock() if now is None else float(now)
        with self._lock:
            if self._triggered:
                return None
            if injected or repeat or (not authoritative_provenance and self._is_suppressed_locked(ts)):
                return None
            if key.lower() != "escape":
                return None
            if (
                self._last_esc_ts is not None
                and 0.0 <= (ts - self._last_esc_ts) <= self.esc_window_s
            ):
                self._triggered = True
                self._last_esc_ts = None
                return "global_esc"

            self._last_esc_ts = ts
            return None

    def reset(self) -> None:
        """Reset mouse anchor, Esc timestamps, and triggered debounce state."""
        with self._lock:
            self._mouse_anchor = None
            self._last_mouse_ts = None
            self._last_esc_ts = None
            self._triggered = False


class _InterruptBackend:
    name: str = "noop"

    def start(self) -> bool:
        return False

    def stop(self) -> None:
        return None


class _NoopBackend(_InterruptBackend):
    name: str = "noop"


class _EscRepeatTracker:
    """Track physical Esc held state without letting injected events corrupt it."""

    def __init__(self) -> None:
        self._held = False

    def on_event(self, *, is_down: bool, injected: bool) -> tuple[bool, bool]:
        """Return (should_forward, is_repeat) for an Esc key event."""
        if injected:
            return False, False
        if not is_down:
            self._held = False
            return False, False
        is_repeat = self._held
        self._held = True
        return True, is_repeat


class _Win32HookBackend(_InterruptBackend):
    """Windows WH_MOUSE_LL + WH_KEYBOARD_LL backend using pure ctypes."""

    name: str = "win32_hooks"

    def __init__(
        self,
        detector: TakeoverDetector,
        emit: Callable[[str], None],
    ) -> None:
        self._detector = detector
        self._emit = emit
        self._lock = threading.Lock()
        self._stop_requested = False
        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._ready = threading.Event()
        self._started_ok = False
        self._user32 = None
        self._kernel32 = None
        self._mouse_proc = None
        self._kbd_proc = None

    def start(self) -> bool:
        win_dll = getattr(ctypes, "WinDLL", None)
        win_functype = getattr(ctypes, "WINFUNCTYPE", None)
        if win_dll is None or win_functype is None:
            return False

        with self._lock:
            self._stop_requested = False
            self._ready.clear()
            self._started_ok = False
            self._thread = threading.Thread(
                target=self._run,
                args=(win_dll, win_functype),
                name="swoop-interrupt-win32",
                daemon=True,
            )
            thread = self._thread
        thread.start()
        self._ready.wait(timeout=2.0)
        if not self._started_ok:
            self.stop()
            return False
        return True

    def _run(self, win_dll, win_functype) -> None:
        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        class MSLLHOOKSTRUCT(ctypes.Structure):
            _fields_ = [
                ("pt", POINT),
                ("mouseData", ctypes.c_uint32),
                ("flags", ctypes.c_uint32),
                ("time", ctypes.c_uint32),
                ("dwExtraInfo", ctypes.c_size_t),
            ]

        class KBDLLHOOKSTRUCT(ctypes.Structure):
            _fields_ = [
                ("vkCode", ctypes.c_uint32),
                ("scanCode", ctypes.c_uint32),
                ("flags", ctypes.c_uint32),
                ("time", ctypes.c_uint32),
                ("dwExtraInfo", ctypes.c_size_t),
            ]

        class MSG(ctypes.Structure):
            _fields_ = [
                ("hwnd", ctypes.c_void_p),
                ("message", ctypes.c_uint32),
                ("wParam", ctypes.c_size_t),
                ("lParam", ctypes.c_ssize_t),
                ("time", ctypes.c_uint32),
                ("pt", POINT),
                ("lPrivate", ctypes.c_uint32),
            ]

        LRESULT = ctypes.c_ssize_t
        WPARAM = ctypes.c_size_t
        LPARAM = ctypes.c_ssize_t
        HOOKPROC = win_functype(LRESULT, ctypes.c_int, WPARAM, LPARAM)

        mouse_hook = None
        kbd_hook = None
        try:
            user32 = win_dll("user32", use_last_error=True)
            kernel32 = win_dll("kernel32", use_last_error=True)
            self._user32 = user32
            self._kernel32 = kernel32

            user32.SetWindowsHookExW.argtypes = [
                ctypes.c_int,
                HOOKPROC,
                ctypes.c_void_p,
                ctypes.c_uint32,
            ]
            user32.SetWindowsHookExW.restype = ctypes.c_void_p

            user32.CallNextHookEx.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                WPARAM,
                LPARAM,
            ]
            user32.CallNextHookEx.restype = LRESULT

            user32.UnhookWindowsHookEx.argtypes = [ctypes.c_void_p]
            user32.UnhookWindowsHookEx.restype = ctypes.c_int

            user32.GetMessageW.argtypes = [
                ctypes.POINTER(MSG),
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
            ]
            user32.GetMessageW.restype = ctypes.c_int

            user32.PeekMessageW.argtypes = [
                ctypes.POINTER(MSG),
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
            ]
            user32.PeekMessageW.restype = ctypes.c_int

            user32.PostThreadMessageW.argtypes = [
                ctypes.c_uint32,
                ctypes.c_uint32,
                WPARAM,
                LPARAM,
            ]
            user32.PostThreadMessageW.restype = ctypes.c_int

            kernel32.GetCurrentThreadId.argtypes = []
            kernel32.GetCurrentThreadId.restype = ctypes.c_uint32

            tid = int(kernel32.GetCurrentThreadId())

            # Ensure this thread's message queue exists before PostThreadMessageW can be called.
            msg = MSG()
            user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)
            with self._lock:
                self._thread_id = tid
                if self._stop_requested:
                    self._started_ok = False
                    self._ready.set()
                    return
            def _mouse_cb(n_code: int, w_param: int, l_param: int) -> int:
                try:
                    if n_code >= 0 and w_param == WM_MOUSEMOVE and l_param:
                        info = ctypes.cast(l_param, ctypes.POINTER(MSLLHOOKSTRUCT)).contents
                        injected = bool(info.flags & LLMHF_INJECTED)
                        reason = self._detector.on_mouse_move(
                            float(info.pt.x),
                            float(info.pt.y),
                            injected=injected,
                            authoritative_provenance=True,
                        )
                        if reason is not None:
                            self._emit(reason)
                except Exception:
                    logger.debug("Error inside Win32 mouse hook callback", exc_info=True)
                return int(user32.CallNextHookEx(None, n_code, w_param, l_param))

            esc_tracker = _EscRepeatTracker()

            def _kbd_cb(n_code: int, w_param: int, l_param: int) -> int:
                try:
                    if n_code >= 0 and l_param:
                        info = ctypes.cast(l_param, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                        if info.vkCode == VK_ESCAPE and w_param in (
                            WM_KEYDOWN,
                            WM_SYSKEYDOWN,
                            WM_KEYUP,
                            WM_SYSKEYUP,
                        ):
                            injected = bool(info.flags & LLKHF_INJECTED)
                            is_down = w_param in (WM_KEYDOWN, WM_SYSKEYDOWN)
                            should_forward, is_repeat = esc_tracker.on_event(
                                is_down=is_down,
                                injected=injected,
                            )
                            if should_forward:
                                reason = self._detector.on_key_down(
                                    "escape",
                                    injected=False,
                                    repeat=is_repeat,
                                    authoritative_provenance=True,
                                )
                                if reason is not None:
                                    self._emit(reason)
                except Exception:
                    logger.debug("Error inside Win32 keyboard hook callback", exc_info=True)
                return int(user32.CallNextHookEx(None, n_code, w_param, l_param))

            self._mouse_proc = HOOKPROC(_mouse_cb)
            self._kbd_proc = HOOKPROC(_kbd_cb)

            mouse_hook = user32.SetWindowsHookExW(WH_MOUSE_LL, self._mouse_proc, None, 0)
            if not mouse_hook:
                self._started_ok = False
                self._ready.set()
                return

            kbd_hook = user32.SetWindowsHookExW(WH_KEYBOARD_LL, self._kbd_proc, None, 0)
            if not kbd_hook:
                self._started_ok = False
                self._ready.set()
                return

            with self._lock:
                if self._stop_requested:
                    self._started_ok = False
                    self._ready.set()
                    return
                self._started_ok = True
                self._ready.set()

            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                with self._lock:
                    if self._stop_requested:
                        break
        except Exception:
            logger.debug("Win32 interrupt hook thread failed", exc_info=True)
            self._started_ok = False
            self._ready.set()
        finally:
            if self._user32 is not None:
                if mouse_hook:
                    try:
                        self._user32.UnhookWindowsHookEx(mouse_hook)
                    except Exception:
                        pass
                if kbd_hook:
                    try:
                        self._user32.UnhookWindowsHookEx(kbd_hook)
                    except Exception:
                        pass
            self._mouse_proc = None
            self._kbd_proc = None

    def stop(self) -> None:
        with self._lock:
            self._stop_requested = True
            thread = self._thread

        deadline = time.monotonic() + 2.0
        while (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
            and time.monotonic() < deadline
        ):
            with self._lock:
                thread_id = self._thread_id
                user32 = self._user32
            if user32 is not None and thread_id is not None:
                try:
                    user32.PostThreadMessageW(thread_id, WM_QUIT, 0, 0)
                except Exception:
                    pass
            thread.join(timeout=0.05)

        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = None
                self._thread_id = None


class _CGPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


def _load_macos_frameworks() -> tuple[ctypes.CDLL, ctypes.CDLL]:
    cg = ctypes.CDLL(
        "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
    )
    cf = ctypes.CDLL(
        "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
    )
    return cg, cf


class _MacOSEventTapBackend(_InterruptBackend):
    """macOS CoreGraphics CGEventTap listen-only backend using pure ctypes."""

    name: str = "macos_cgeventtap"

    def __init__(
        self,
        detector: TakeoverDetector,
        emit: Callable[[str], None],
    ) -> None:
        self._detector = detector
        self._emit = emit
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._stop_requested = False
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._started_ok = False
        self._cf = None
        self._cg = None
        self._run_loop = None
        self._tap = None
        self._callback = None

    def start(self) -> bool:
        with self._lock:
            self._stop_requested = False
            self._ready.clear()
            self._started_ok = False
            self._thread = threading.Thread(
                target=self._run,
                name="swoop-interrupt-macos",
                daemon=True,
            )
            thread = self._thread
        thread.start()
        self._ready.wait(timeout=2.0)
        if not self._started_ok:
            self.stop()
            return False
        return True

    def _run(self) -> None:
        CGEventTapCallBack = ctypes.CFUNCTYPE(
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )

        tap = None
        source = None
        run_loop = None
        common_modes = None
        try:
            cg, cf = _load_macos_frameworks()
            self._cg = cg
            self._cf = cf

            cg.CGEventTapCreate.argtypes = [
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint64,
                CGEventTapCallBack,
                ctypes.c_void_p,
            ]
            cg.CGEventTapCreate.restype = ctypes.c_void_p

            cg.CGEventTapEnable.argtypes = [ctypes.c_void_p, ctypes.c_bool]
            cg.CGEventTapEnable.restype = None

            cg.CGEventGetLocation.argtypes = [ctypes.c_void_p]
            cg.CGEventGetLocation.restype = _CGPoint

            cg.CGEventGetIntegerValueField.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            cg.CGEventGetIntegerValueField.restype = ctypes.c_int64

            cf.CFMachPortCreateRunLoopSource.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_long,
            ]
            cf.CFMachPortCreateRunLoopSource.restype = ctypes.c_void_p

            cf.CFMachPortInvalidate.argtypes = [ctypes.c_void_p]
            cf.CFMachPortInvalidate.restype = None

            cf.CFRunLoopGetCurrent.argtypes = []
            cf.CFRunLoopGetCurrent.restype = ctypes.c_void_p

            cf.CFRunLoopAddSource.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            cf.CFRunLoopAddSource.restype = None

            cf.CFRunLoopRemoveSource.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            cf.CFRunLoopRemoveSource.restype = None

            cf.CFRunLoopRun.argtypes = []
            cf.CFRunLoopRun.restype = None

            cf.CFRunLoopStop.argtypes = [ctypes.c_void_p]
            cf.CFRunLoopStop.restype = None

            cf.CFRelease.argtypes = [ctypes.c_void_p]
            cf.CFRelease.restype = None
            cf.CFRetain.argtypes = [ctypes.c_void_p]
            cf.CFRetain.restype = ctypes.c_void_p

            common_modes = ctypes.c_void_p.in_dll(cf, "kCFRunLoopCommonModes").value

            def _event_cb(proxy, event_type: int, event, refcon):
                try:
                    if event_type in (
                        kCGEventTapDisabledByTimeout,
                        kCGEventTapDisabledByUserInput,
                    ):
                        if self._tap:
                            cg.CGEventTapEnable(self._tap, True)
                        return event

                    if not event:
                        return event

                    source_pid = int(
                        cg.CGEventGetIntegerValueField(event, kCGEventSourceUnixProcessID)
                    )
                    injected = source_pid == self._pid

                    if event_type in (
                        kCGEventMouseMoved,
                        kCGEventLeftMouseDragged,
                        kCGEventRightMouseDragged,
                        kCGEventOtherMouseDragged,
                    ):
                        pt = cg.CGEventGetLocation(event)
                        reason = self._detector.on_mouse_move(
                            float(pt.x),
                            float(pt.y),
                            injected=injected,
                            authoritative_provenance=True,
                        )
                        if reason is not None:
                            self._emit(reason)
                    elif event_type == kCGEventKeyDown:
                        keycode = int(
                            cg.CGEventGetIntegerValueField(event, kCGKeyboardEventKeycode)
                        )
                        if keycode == MACOS_KEYCODE_ESCAPE:
                            is_repeat = bool(
                                cg.CGEventGetIntegerValueField(event, kCGKeyboardEventAutorepeat)
                            )
                            reason = self._detector.on_key_down(
                                "escape",
                                injected=injected,
                                repeat=is_repeat,
                                authoritative_provenance=True,
                            )
                            if reason is not None:
                                self._emit(reason)
                except Exception:
                    logger.debug("Error inside macOS CGEventTap callback", exc_info=True)
                return event

            with self._lock:
                if self._stop_requested:
                    self._started_ok = False
                    self._ready.set()
                    return

            self._callback = CGEventTapCallBack(_event_cb)
            mask = (
                (1 << kCGEventMouseMoved)
                | (1 << kCGEventLeftMouseDragged)
                | (1 << kCGEventRightMouseDragged)
                | (1 << kCGEventOtherMouseDragged)
                | (1 << kCGEventKeyDown)
            )
            tap = cg.CGEventTapCreate(
                kCGSessionEventTap,
                kCGHeadInsertEventTap,
                kCGEventTapOptionListenOnly,
                mask,
                self._callback,
                None,
            )
            if not tap:
                self._started_ok = False
                self._ready.set()
                return

            source = cf.CFMachPortCreateRunLoopSource(None, tap, 0)
            if not source:
                self._started_ok = False
                self._ready.set()
                return

            run_loop = cf.CFRunLoopGetCurrent()
            cf.CFRunLoopAddSource(run_loop, source, common_modes)
            cg.CGEventTapEnable(tap, True)

            with self._lock:
                if self._stop_requested:
                    self._started_ok = False
                    self._ready.set()
                    return
                if run_loop:
                    cf.CFRetain(run_loop)
                self._tap = tap
                self._run_loop = run_loop
                self._started_ok = True
                self._ready.set()

            cf.CFRunLoopRun()
        except Exception:
            logger.debug("macOS CGEventTap thread failed", exc_info=True)
            self._started_ok = False
            self._ready.set()
        finally:
            with self._lock:
                retained_rl = self._run_loop
                self._run_loop = None
                self._tap = None
            if self._cf is not None:
                if run_loop and source and common_modes:
                    try:
                        self._cf.CFRunLoopRemoveSource(run_loop, source, common_modes)
                    except Exception:
                        pass
                if tap:
                    try:
                        self._cf.CFMachPortInvalidate(tap)
                    except Exception:
                        pass
                if source:
                    try:
                        self._cf.CFRelease(source)
                    except Exception:
                        pass
                if tap:
                    try:
                        self._cf.CFRelease(tap)
                    except Exception:
                        pass
                if retained_rl:
                    try:
                        self._cf.CFRelease(retained_rl)
                    except Exception:
                        pass
            self._callback = None

    def stop(self) -> None:
        with self._lock:
            self._stop_requested = True
            thread = self._thread

        deadline = time.monotonic() + 2.0
        while (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
            and time.monotonic() < deadline
        ):
            with self._lock:
                cf = self._cf
                cg = self._cg
                tap = self._tap
                run_loop = self._run_loop
                if cg is not None and tap:
                    try:
                        cg.CGEventTapEnable(tap, False)
                    except Exception:
                        pass
                if cf is not None and run_loop:
                    try:
                        cf.CFRunLoopStop(run_loop)
                    except Exception:
                        pass
            thread.join(timeout=0.05)

        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = None


def _create_backend(
    platform: str,
    detector: TakeoverDetector,
    emit: Callable[[str], None],
) -> _InterruptBackend:
    if platform == "win32":
        return _Win32HookBackend(detector, emit)
    if platform == "darwin":
        return _MacOSEventTapBackend(detector, emit)
    return _NoopBackend()



class _GenerationDetectorProxy:
    """Generation-scoped proxy preventing retired backends from mutating the active detector."""

    def __init__(self, monitor: GlobalInterruptMonitor, gen: int) -> None:
        self._monitor = monitor
        self._gen = gen

    def on_mouse_move(
        self,
        x: float,
        y: float,
        *,
        injected: bool = False,
        authoritative_provenance: bool = False,
        now: float | None = None,
    ) -> str | None:
        with self._monitor._lock:
            if not self._monitor._is_generation_active(self._gen):
                return None
            return self._monitor._detector.on_mouse_move(
                x,
                y,
                injected=injected,
                authoritative_provenance=authoritative_provenance,
                now=now,
            )

    def on_key_down(
        self,
        key: str,
        *,
        injected: bool = False,
        repeat: bool = False,
        authoritative_provenance: bool = False,
        now: float | None = None,
    ) -> str | None:
        with self._monitor._lock:
            if not self._monitor._is_generation_active(self._gen):
                return None
            return self._monitor._detector.on_key_down(
                key,
                injected=injected,
                repeat=repeat,
                authoritative_provenance=authoritative_provenance,
                now=now,
            )

class GlobalInterruptMonitor:
    """Cross-platform global input monitor for human-first takeover interrupts."""

    def __init__(
        self,
        on_interrupt: Callable[[str], None],
        *,
        enabled: bool = True,
        detector: TakeoverDetector | None = None,
    ) -> None:
        self._on_interrupt = on_interrupt
        self._enabled = bool(enabled)
        self._detector = detector if detector is not None else TakeoverDetector()

        self._lock = threading.RLock()
        self._started = False
        self._is_active = False
        self._generation = 0
        self._backend: _InterruptBackend = _NoopBackend()

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._is_active

    @property
    def backend_name(self) -> str:
        with self._lock:
            return self._backend.name if self._is_active else "noop"

    @property
    def detector(self) -> TakeoverDetector:
        return self._detector

    def _safe_emit(self, reason: str) -> None:
        try:
            self._on_interrupt(reason)
        except Exception:
            logger.debug("on_interrupt callback raised", exc_info=True)

    def _is_generation_active(self, gen: int) -> bool:
        return self._started and self._generation == gen

    def _make_gen_emitter(self, gen: int) -> Callable[[str], None]:
        def _emit(reason: str) -> None:
            with self._lock:
                if not self._is_generation_active(gen):
                    return
                cb = self._on_interrupt
            try:
                cb(reason)
            except Exception:
                logger.debug("on_interrupt callback raised", exc_info=True)

        return _emit

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
            self._generation += 1
            gen = self._generation

            if not self._enabled:
                self._backend = _NoopBackend()
                self._is_active = False
                return

            backend = _create_backend(
                sys.platform,
                _GenerationDetectorProxy(self, gen),  # type: ignore[arg-type]
                self._make_gen_emitter(gen),
            )
            try:
                ok = bool(backend.start())
            except Exception:
                logger.debug("Interrupt backend failed to start", exc_info=True)
                ok = False

            if ok:
                self._backend = backend
                self._is_active = True
            else:
                self._generation += 1
                try:
                    backend.stop()
                except Exception:
                    pass
                self._backend = _NoopBackend()
                self._is_active = False

    def stop(self) -> None:
        with self._lock:
            if not self._started:
                return
            self._generation += 1
            backend = self._backend
            self._backend = _NoopBackend()
            self._is_active = False
            self._started = False

        try:
            backend.stop()
        except Exception:
            logger.debug("Interrupt backend failed to stop cleanly", exc_info=True)

    def reset(self) -> None:
        self._detector.reset()

    def suppress(self, duration_s: float = 0.25) -> None:
        self._detector.suppress(duration_s)

    @contextmanager
    def suppressed(self, grace_s: float | None = None) -> Iterator[None]:
        with self._detector.suppressed(grace_s):
            yield
