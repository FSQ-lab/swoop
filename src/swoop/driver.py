from __future__ import annotations

import asyncio
import base64
import ctypes
from dataclasses import dataclass
import inspect
from io import BytesIO
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from typing import Any

from PIL import Image

from swoop.types import (
    ActionOutcome,
    Command,
    DesktopSnapshot,
    ElementInfo,
    ScreenFrame,
    WindowInfo,
)

_THUMB_SIZE = (64, 36)
_DEFAULT_DISPLAY_ID = "primary"
_AX_TIMEOUT_S = 0.35 if sys.platform == "darwin" else 1.5
_MAX_ELEMENTS = 60


def compute_frame_diff(prev: bytes | None, curr: bytes) -> float:
    """Return normalized mean abs grayscale diff in [0.0, 1.0] on a 64x36 thumbnail."""
    if prev is None:
        return 1.0
    if prev == curr:
        return 0.0
    try:
        resampling = getattr(Image, "Resampling", Image).BILINEAR
        with Image.open(BytesIO(prev)) as img_prev, Image.open(BytesIO(curr)) as img_curr:
            b_prev = img_prev.convert("L").resize(_THUMB_SIZE, resampling).tobytes()
            b_curr = img_curr.convert("L").resize(_THUMB_SIZE, resampling).tobytes()
    except Exception:
        return 1.0
    if not b_prev or len(b_prev) != len(b_curr):
        return 1.0
    total = sum(abs(a - b) for a, b in zip(b_prev, b_curr))
    return total / (len(b_prev) * 255.0)


# ---------------------------------------------------------------------------
# Lazy cua_driver SDK loader with pure-Python fallback for unit tests
# ---------------------------------------------------------------------------


class _FallbackEnum:
    pass


class _FallbackCaptureScope(_FallbackEnum):
    DESKTOP = "DESKTOP"


class _FallbackClickButton(_FallbackEnum):
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    MIDDLE = "MIDDLE"


class _FallbackInputDeliveryMode(_FallbackEnum):
    BACKGROUND = "BACKGROUND"
    FOREGROUND = "FOREGROUND"


class _FallbackDesktopScope(_FallbackEnum):
    DESKTOP = "DESKTOP"


class _FallbackScrollDirection(_FallbackEnum):
    UP = "UP"
    DOWN = "DOWN"
    LEFT = "LEFT"
    RIGHT = "RIGHT"


class _FallbackScrollBy(_FallbackEnum):
    LINE = "LINE"
    PIXEL = "PIXEL"
    PAGE = "PAGE"


class _FallbackActionTarget:
    @staticmethod
    def DESKTOP(*, display_id: str = _DEFAULT_DISPLAY_ID) -> dict[str, Any]:
        return {"kind": "DESKTOP", "display_id": display_id}

    @staticmethod
    def WINDOW(*, pid: int, window_id: int) -> dict[str, Any]:
        return {"kind": "WINDOW", "pid": pid, "window_id": window_id}


class _FallbackClickPosition:
    @staticmethod
    def COORDINATES(*, x: float, y: float) -> dict[str, Any]:
        return {"kind": "COORDINATES", "x": x, "y": y}

    @staticmethod
    def ELEMENT(*, element_token: str) -> dict[str, Any]:
        return {"kind": "ELEMENT", "element_token": element_token}


@dataclass(slots=True)
class _StartSessionInput:
    session: str | None = None
    capture_scope: Any = None
    cursor_theme: Any = None
    cursor_motion: Any = None
    cursor_badge: Any = None


@dataclass(slots=True)
class _EndSessionInput:
    session: str | None = None


@dataclass(slots=True)
class _GetScreenSizeInput:
    session: str | None = None


@dataclass(slots=True)
class _GetCursorPositionInput:
    session: str | None = None


@dataclass(slots=True)
class _GetDesktopStateInput:
    session: str | None = None
    screenshot_out_file: str | None = None
    max_image_dimension: int | None = 1280


@dataclass(slots=True)
class _ListAppsInput:
    pass


@dataclass(slots=True)
class _ListWindowsInput:
    pid: int | None = None
    on_screen_only: bool = True


@dataclass(slots=True)
class _GetWindowStateInput:
    pid: int
    window_id: int
    session: str | None = None
    query: str | None = None
    include_accessibility_tree: bool = True
    include_screenshot: bool = False
    screenshot_out_file: str | None = None
    max_elements: int = _MAX_ELEMENTS
    max_depth: int = 8
    max_dimension: int | None = None
    max_image_dimension: int | None = None


@dataclass(slots=True)
class _ClickInput:
    target: Any
    position: Any
    delivery_mode: Any
    session: str | None = None
    button: Any = None
    count: int = 1


@dataclass(slots=True)
class _MoveCursorInput:
    x: float
    y: float
    target: Any = None
    scope: Any = None
    session: str | None = None


@dataclass(slots=True)
class _DragInput:
    from_x: float
    from_y: float
    to_x: float
    to_y: float
    target: Any = None
    scope: Any = None
    session: str | None = None
    duration_ms: int = 300
    steps: int = 15
    button: Any = None
    modifier: Any = None


@dataclass(slots=True)
class _ScrollInput:
    x: float
    y: float
    direction: Any
    target: Any = None
    scope: Any = None
    session: str | None = None
    by: Any = None
    amount: int = 3
    delivery_mode: Any = None


@dataclass(slots=True)
class _TypeTextInput:
    text: str
    target: Any = None
    scope: Any = None
    session: str | None = None


@dataclass(slots=True)
class _PressKeyInput:
    key: str
    target: Any = None
    scope: Any = None
    session: str | None = None
    modifiers: Any = None


@dataclass(slots=True)
class _HotkeyInput:
    keys: list[str]
    target: Any = None
    scope: Any = None
    session: str | None = None


class _FallbackSDK:
    CaptureScope = _FallbackCaptureScope
    ActionTarget = _FallbackActionTarget
    ClickPosition = _FallbackClickPosition
    ClickButton = _FallbackClickButton
    InputDeliveryMode = _FallbackInputDeliveryMode
    DesktopScope = _FallbackDesktopScope
    ScrollDirection = _FallbackScrollDirection
    ScrollBy = _FallbackScrollBy

    StartSessionInput = _StartSessionInput
    EndSessionInput = _EndSessionInput
    GetScreenSizeInput = _GetScreenSizeInput
    GetCursorPositionInput = _GetCursorPositionInput
    GetDesktopStateInput = _GetDesktopStateInput
    ListAppsInput = _ListAppsInput
    ListWindowsInput = _ListWindowsInput
    GetWindowStateInput = _GetWindowStateInput
    ClickInput = _ClickInput
    MoveCursorInput = _MoveCursorInput
    DragInput = _DragInput
    ScrollInput = _ScrollInput
    TypeTextInput = _TypeTextInput
    PressKeyInput = _PressKeyInput
    HotkeyInput = _HotkeyInput

    class CuaDriver:
        @staticmethod
        def create(*, embedded: bool = True) -> Any:
            raise RuntimeError(
                "cua-driver is not installed. Install cua-driver==0.73.7 or pass a raw_driver."
            )


def _load_sdk() -> Any:
    try:
        import cua_driver  # type: ignore[import-not-found]

        return cua_driver
    except ImportError:
        return _FallbackSDK


# ---------------------------------------------------------------------------
# Parsing helpers for ToolResult, images, windows, and AX/UIA elements
# ---------------------------------------------------------------------------


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _parse_result_json(result: Any) -> dict[str, Any]:
    if result is None:
        return {}
    if isinstance(result, dict):
        for k in ("structured_json", "raw_json"):
            val = result.get(k)
            parsed = _coerce_json_dict(val)
            if parsed is not None:
                return parsed
        return result
    for attr in ("structured_json", "raw_json", "text"):
        val = getattr(result, attr, None)
        parsed = _coerce_json_dict(val)
        if parsed is not None:
            return parsed
    return {}


def _coerce_json_dict(val: Any) -> dict[str, Any] | None:
    if val is None:
        return None
    if isinstance(val, dict):
        return val
    if isinstance(val, (bytes, bytearray)):
        val = val.decode("utf-8", errors="ignore")
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            obj = json.loads(s)
        except Exception:
            return None
        if isinstance(obj, dict):
            return obj
    return None


def _decode_image_item(item: Any) -> bytes | None:
    if item is None:
        return None
    if isinstance(item, (bytes, bytearray, memoryview)):
        return bytes(item)
    if isinstance(item, str):
        s = item.strip()
        if s.startswith("data:") and "," in s:
            s = s.split(",", 1)[1]
        return base64.b64decode(s)
    for key in ("data_base64", "data", "bytes", "base64", "content"):
        val = _get(item, key, None)
        if val is not None:
            decoded = _decode_image_item(val)
            if decoded:
                return decoded
    return None


def _to_jpeg(raw: bytes, *, quality: int = 72) -> bytes:
    if raw.startswith(b"\xff\xd8\xff"):
        return raw
    with Image.open(BytesIO(raw)) as img:
        buf = BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        return buf.getvalue()


def _extract_jpeg_bytes(result: Any, *, quality: int = 72) -> bytes:
    images = _get(result, "images", None)
    if images:
        for item in images:
            raw = _decode_image_item(item)
            if raw:
                return _to_jpeg(raw, quality=quality)
    raise RuntimeError("get_desktop_state returned no screenshot image")


def _discover_display_id(meta: dict[str, Any], fallback: str = _DEFAULT_DISPLAY_ID) -> str:
    for key in ("display_id", "primary_display_id"):
        val = meta.get(key)
        if isinstance(val, str) and val:
            return val
    disp = meta.get("display")
    if isinstance(disp, str) and disp:
        return disp
    if isinstance(disp, dict):
        for key in ("id", "display_id"):
            val = disp.get(key)
            if isinstance(val, str) and val:
                return val
    displays = meta.get("displays")
    if isinstance(displays, list) and displays:
        primary = next(
            (d for d in displays if isinstance(d, dict) and (d.get("is_primary") or d.get("primary"))),
            displays[0],
        )
        if isinstance(primary, dict):
            for key in ("id", "display_id"):
                val = primary.get(key)
                if isinstance(val, str) and val:
                    return val
    return fallback


def _extract_screen_metrics(meta: dict[str, Any], jpeg_bytes: bytes) -> tuple[int, int, float]:
    width = 0
    height = 0
    scale = 1.0

    candidates: list[dict[str, Any]] = [meta]
    for k in ("screen_size", "display"):
        sub = meta.get(k)
        if isinstance(sub, dict):
            candidates.append(sub)
    displays = meta.get("displays")
    if isinstance(displays, list) and displays:
        primary = next(
            (d for d in displays if isinstance(d, dict) and (d.get("is_primary") or d.get("primary"))),
            displays[0],
        )
        if isinstance(primary, dict):
            candidates.append(primary)

    for src in candidates:
        if width <= 0:
            w = (
                src.get("screenshot_width")
                or src.get("logical_width")
                or src.get("screen_width")
                or src.get("width")
            )
            if isinstance(w, (int, float)) and w > 0:
                width = int(round(w))
        if height <= 0:
            h = (
                src.get("screenshot_height")
                or src.get("logical_height")
                or src.get("screen_height")
                or src.get("height")
            )
            if isinstance(h, (int, float)) and h > 0:
                height = int(round(h))
        sf = src.get("scale_factor") or src.get("scale")
        if isinstance(sf, (int, float)) and sf > 0:
            scale = float(sf)

    if width <= 0 or height <= 0:
        with Image.open(BytesIO(jpeg_bytes)) as img:
            width, height = img.size

    return width, height, scale


def _extract_element_coord_scale(
    meta: dict[str, Any],
    frame_width: int,
    frame_height: int,
) -> tuple[float, float]:
    """Scale UIA/AX element coordinates from physical screen space into screenshot space."""
    if frame_width <= 0 or frame_height <= 0:
        return 1.0, 1.0
    shot_w = meta.get("screenshot_width")
    shot_h = meta.get("screenshot_height")
    if not (isinstance(shot_w, (int, float)) and shot_w > 0 and isinstance(shot_h, (int, float)) and shot_h > 0):
        return 1.0, 1.0
    orig_w = meta.get("screenshot_original_width") or meta.get("screen_width")
    orig_h = meta.get("screenshot_original_height") or meta.get("screen_height")
    if isinstance(orig_w, (int, float)) and orig_w > 0 and isinstance(orig_h, (int, float)) and orig_h > 0:
        return float(frame_width) / float(orig_w), float(frame_height) / float(orig_h)
    return 1.0, 1.0


def _parse_windows(raw_output: Any, meta: dict[str, Any]) -> tuple[list[WindowInfo], WindowInfo | None]:
    raw_list = _get(raw_output, "windows", None)
    if not raw_list:
        return [], None

    windows: list[WindowInfo] = []
    focused_win: WindowInfo | None = None
    for item in raw_list:
        pid = int(_get(item, "pid", 0) or 0)
        wid = int(_get(item, "window_id", None) or _get(item, "id", 0) or 0)
        app_name = str(
            _get(item, "app_name", None)
            or _get(item, "owner_name", None)
            or _get(item, "app", None)
            or _get(item, "process_name", None)
            or ""
        )
        title = str(_get(item, "title", None) or _get(item, "name", None) or "")
        info = WindowInfo(pid=pid, window_id=wid, app_name=app_name, title=title)
        windows.append(info)
        if focused_win is None and (
            _get(item, "is_focused", False)
            or _get(item, "focused", False)
            or _get(item, "is_active", False)
            or _get(item, "active", False)
        ):
            focused_win = info

    if focused_win is None:
        active_meta = meta.get("active_window") or meta.get("focused_window")
        if isinstance(active_meta, dict):
            target_wid = active_meta.get("window_id") or active_meta.get("id")
            target_pid = active_meta.get("pid")
            for w in windows:
                if target_wid is not None and w.window_id == int(target_wid):
                    focused_win = w
                    break
                if target_wid is None and target_pid is not None and w.pid == int(target_pid):
                    focused_win = w
                    break

    if focused_win is None and sys.platform == "win32":
        fg_hwnd = _get_win32_foreground_hwnd()
        if fg_hwnd:
            for w in windows:
                if w.window_id == fg_hwnd:
                    focused_win = w
                    break

    if focused_win is None and windows:
        focused_win = windows[0]

    return windows, focused_win


def _set_win32_clipboard_text(text: str) -> bool:
    if sys.platform != "win32":
        return False
    cf_unicodetext = 13
    gmem_moveable = 0x0002
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32

        kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
        kernel32.GlobalAlloc.restype = ctypes.c_void_p
        kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalUnlock.restype = ctypes.c_int
        kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
        kernel32.GlobalFree.restype = ctypes.c_void_p

        user32.OpenClipboard.argtypes = [ctypes.c_void_p]
        user32.OpenClipboard.restype = ctypes.c_int
        user32.EmptyClipboard.argtypes = []
        user32.EmptyClipboard.restype = ctypes.c_int
        user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
        user32.SetClipboardData.restype = ctypes.c_void_p
        user32.CloseClipboard.argtypes = []
        user32.CloseClipboard.restype = ctypes.c_int

        encoded = (text + "\x00").encode("utf-16-le")
        hmem = kernel32.GlobalAlloc(gmem_moveable, len(encoded))
        if not hmem:
            return False
        ptr = kernel32.GlobalLock(hmem)
        if not ptr:
            kernel32.GlobalFree(hmem)
            return False
        try:
            ctypes.memmove(ptr, encoded, len(encoded))
        finally:
            kernel32.GlobalUnlock(hmem)

        opened = False
        for _ in range(5):
            if user32.OpenClipboard(None):
                opened = True
                break
            time.sleep(0.02)
        if not opened:
            kernel32.GlobalFree(hmem)
            return False
        try:
            user32.EmptyClipboard()
            if not user32.SetClipboardData(cf_unicodetext, hmem):
                kernel32.GlobalFree(hmem)
                return False
            return True
        finally:
            user32.CloseClipboard()
    except Exception:
        return False


def _set_macos_clipboard_text(text: str) -> bool:
    if sys.platform != "darwin":
        return False
    try:
        proc = subprocess.run(
            ["pbcopy"],
            input=text.encode("utf-8"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _get_win32_foreground_hwnd() -> int | None:
    if sys.platform != "win32":
        return None
    try:
        hwnd = int(ctypes.windll.user32.GetForegroundWindow())
        return hwnd if hwnd > 0 else None
    except Exception:
        return None


def _is_foreground_unavailable_error(err: Any) -> bool:
    return "foreground_unavailable" in str(err or "").lower()


def _is_win32_non_activating_popup_at(
    x: float,
    y: float,
    frame_w: int,
    frame_h: int,
) -> bool:
    """Return True if *(x, y)* lies on a non-activating Windows popup/menu HWND.

    `cua-driver` attempts `SetForegroundWindow` on the target HWND before clicking,
    which both fails (`foreground_unavailable`) and dismisses Chromium/Win32 popups
    marked `WS_EX_NOACTIVATE` or owned by the already-foreground process.
    """
    if sys.platform != "win32" or frame_w <= 1 or frame_h <= 1:
        return False
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass
        sw = int(user32.GetSystemMetrics(0))
        sh = int(user32.GetSystemMetrics(1))
        if sw <= 0 or sh <= 0:
            return False
        px = int(round(x * sw / float(frame_w)))
        py = int(round(y * sh / float(frame_h)))
        hwnd = int(user32.WindowFromPoint(wintypes.POINT(px, py)) or 0)
        if not hwnd:
            return False
        root = int(user32.GetAncestor(hwnd, 2) or 0)  # GA_ROOT = 2
        fg = int(user32.GetForegroundWindow() or 0)
        if not root or not fg or root == fg:
            return False
        exstyle = int(user32.GetWindowLongW(root, -20) or 0)  # GWL_EXSTYLE = -20
        if exstyle & 0x08000000:  # WS_EX_NOACTIVATE
            return True
        pid_r = wintypes.DWORD()
        pid_f = wintypes.DWORD()
        user32.GetWindowThreadProcessId(root, ctypes.byref(pid_r))
        user32.GetWindowThreadProcessId(fg, ctypes.byref(pid_f))
        return bool(pid_r.value and pid_r.value == pid_f.value)
    except Exception:
        return False


def _send_win32_mouse_click(
    x: float,
    y: float,
    frame_w: int,
    frame_h: int,
    *,
    button: str = "left",
    count: int = 1,
) -> bool:
    """Send a DPI-independent absolute Win32 SendInput mouse click.

    Used as a fallback when `cua-driver` rejects clicks on non-activating
    Windows popup/context menus (`WS_EX_NOACTIVATE`) with `foreground_unavailable`.
    """
    if sys.platform != "win32" or frame_w <= 1 or frame_h <= 1:
        return False
    try:
        import ctypes
        from ctypes import wintypes

        class _MouseInput(ctypes.Structure):
            _fields_ = [
                ("dx", wintypes.LONG),
                ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
            ]

        class _InputUnion(ctypes.Union):
            _fields_ = [("mi", _MouseInput)]

        class _Input(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("union", _InputUnion)]

        nx = int(round(max(0.0, min(1.0, x / float(frame_w - 1))) * 65535))
        ny = int(round(max(0.0, min(1.0, y / float(frame_h - 1))) * 65535))
        if button == "right":
            down_flag, up_flag = 0x0008, 0x0010
        elif button == "middle":
            down_flag, up_flag = 0x0020, 0x0040
        else:
            down_flag, up_flag = 0x0002, 0x0004

        abs_flag = 0x8000
        move_flag = 0x0001
        events: list[_Input] = [
            _Input(
                type=0,
                union=_InputUnion(
                    mi=_MouseInput(
                        dx=nx, dy=ny, mouseData=0, dwFlags=move_flag | abs_flag, time=0, dwExtraInfo=None
                    )
                ),
            )
        ]
        for _ in range(max(1, count)):
            events.append(
                _Input(
                    type=0,
                    union=_InputUnion(
                        mi=_MouseInput(
                            dx=nx, dy=ny, mouseData=0, dwFlags=down_flag | abs_flag, time=0, dwExtraInfo=None
                        )
                    ),
                )
            )
            events.append(
                _Input(
                    type=0,
                    union=_InputUnion(
                        mi=_MouseInput(
                            dx=nx, dy=ny, mouseData=0, dwFlags=up_flag | abs_flag, time=0, dwExtraInfo=None
                        )
                    ),
                )
            )

        arr = (_Input * len(events))(*events)
        sent = ctypes.windll.user32.SendInput(len(events), arr, ctypes.sizeof(_Input))
        return sent == len(events)
    except Exception:
        return False


def _focus_win32_hwnd(hwnd: int) -> bool:
    if sys.platform != "win32" or hwnd <= 0:
        return False
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        if not user32.IsWindow(hwnd):
            return False
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        fg_hwnd = int(user32.GetForegroundWindow())
        if fg_hwnd == hwnd:
            return True
        fg_tid = int(user32.GetWindowThreadProcessId(fg_hwnd, None)) if fg_hwnd else 0
        target_tid = int(user32.GetWindowThreadProcessId(hwnd, None))
        curr_tid = int(kernel32.GetCurrentThreadId())
        attached_fg = False
        attached_target = False
        try:
            if fg_tid and fg_tid != curr_tid:
                attached_fg = bool(user32.AttachThreadInput(curr_tid, fg_tid, True))
            if target_tid and target_tid != curr_tid:
                attached_target = bool(user32.AttachThreadInput(curr_tid, target_tid, True))
            user32.BringWindowToTop(hwnd)
            ok = bool(user32.SetForegroundWindow(hwnd))
        finally:
            if attached_target:
                user32.AttachThreadInput(curr_tid, target_tid, False)
            if attached_fg:
                user32.AttachThreadInput(curr_tid, fg_tid, False)
        return ok or int(user32.GetForegroundWindow()) == hwnd
    except Exception:
        return False


def _strip_vendor_prefix(name: str) -> str:
    for prefix in ("microsoft ", "windows "):
        if name.startswith(prefix):
            return name[len(prefix) :].strip()
    return name


def _split_win_cmdline(cmdline: str) -> list[str]:
    try:
        parts = shlex.split(cmdline, posix=False)
    except ValueError:
        parts = [cmdline]
    cleaned: list[str] = []
    for part in parts:
        if len(part) >= 2 and part[0] == '"' and part[-1] == '"':
            cleaned.append(part[1:-1])
        else:
            cleaned.append(part)
    return cleaned


def _match_windows_app(query: str, apps: list[Any]) -> Any | None:
    q = query.strip().lower()
    if not q:
        return None
    q_short = _strip_vendor_prefix(q)

    best_key: tuple[int, int, int, int] | None = None
    best_app: Any | None = None

    for item in apps:
        name = str(_get(item, "name", "") or "").strip()
        name_l = name.lower()
        name_short = _strip_vendor_prefix(name_l)
        launch_path = str(_get(item, "launch_path", "") or "").strip()
        bundle_id = str(_get(item, "bundle_id", "") or "").strip()
        running = bool(_get(item, "running", False))
        pid = int(_get(item, "pid", 0) or 0)
        kind = str(_get(item, "kind", "") or "").lower()

        if not launch_path and not bundle_id and not (running and pid > 0):
            continue

        exe_stem = ""
        if bundle_id and (bundle_id.lower().endswith(".exe") or "\\" in bundle_id):
            exe_stem = os.path.splitext(os.path.basename(bundle_id))[0].lower()

        tier: int | None = None
        if name_l == q:
            tier = 0
        elif name_short == q_short:
            tier = 1
        elif exe_stem and (exe_stem == q or exe_stem == q_short):
            tier = 2
        elif name_l.startswith(q + " ") or name_short.startswith(q_short + " "):
            tier = 3

        if tier is None:
            continue

        has_existing_exe = kind == "desktop" and bool(bundle_id) and os.path.isfile(bundle_id)
        is_uwp_launch = launch_path.lower().startswith("shell:appsfolder\\")
        launch_rank = 0 if has_existing_exe else (1 if is_uwp_launch else 2)
        key = (tier, 0 if (running and pid > 0) else 1, launch_rank, len(name_l))
        if best_key is None or key < best_key:
            best_key = key
            best_app = item

    return best_app


def _extract_element_coords(item: Any) -> tuple[float, float, float, float] | None:
    cx = _get(item, "center_x", None)
    cy = _get(item, "center_y", None)
    w = float(_get(item, "width", 0.0) or 0.0)
    h = float(_get(item, "height", 0.0) or 0.0)

    if cx is not None and cy is not None:
        return float(cx), float(cy), w, h

    for box_key in ("bounds", "frame", "rect"):
        box = _get(item, box_key, None)
        if box is not None:
            bx = _get(box, "x", None)
            by = _get(box, "y", None)
            bw = _get(box, "width", None)
            if bw is None:
                bw = _get(box, "w", None)
            bh = _get(box, "height", None)
            if bh is None:
                bh = _get(box, "h", None)
            if bx is not None and by is not None and bw is not None and bh is not None:
                bw_f = float(bw)
                bh_f = float(bh)
                return float(bx) + bw_f / 2.0, float(by) + bh_f / 2.0, bw_f, bh_f
            left = _get(box, "left", None)
            top = _get(box, "top", None)
            right = _get(box, "right", None)
            bottom = _get(box, "bottom", None)
            if left is not None and top is not None and right is not None and bottom is not None:
                bw_f = float(right) - float(left)
                bh_f = float(bottom) - float(top)
                return (float(left) + float(right)) / 2.0, (float(top) + float(bottom)) / 2.0, bw_f, bh_f

    x = _get(item, "x", None)
    y = _get(item, "y", None)
    if x is not None and y is not None:
        return float(x), float(y), w, h

    return None


def _parse_elements(
    win_state: Any,
    *,
    max_elements: int = _MAX_ELEMENTS,
    coord_scale: tuple[float, float] = (1.0, 1.0),
) -> list[ElementInfo]:
    if win_state is None:
        return []

    raw_nodes: list[Any] = []
    direct = _get(win_state, "elements", None)
    if isinstance(direct, list):
        raw_nodes = direct
    else:
        tree = _get(win_state, "accessibility_tree", None)
        if tree is not None:
            raw_nodes = _flatten_tree(tree)
        else:
            parsed = _parse_result_json(win_state)
            if isinstance(parsed.get("elements"), list):
                raw_nodes = parsed["elements"]
            elif parsed.get("accessibility_tree") is not None:
                raw_nodes = _flatten_tree(parsed["accessibility_tree"])

    elements: list[ElementInfo] = []
    for node in raw_nodes:
        if len(elements) >= max_elements:
            break
        coords = _extract_element_coords(node)
        if coords is None:
            continue
        sx, sy = coord_scale
        x, y, w, h = coords[0] * sx, coords[1] * sy, coords[2] * sx, coords[3] * sy
        role = str(
            _get(node, "role", None)
            or _get(node, "control_type", None)
            or _get(node, "type", None)
            or "element"
        )
        name = str(
            _get(node, "name", None)
            or _get(node, "title", None)
            or _get(node, "label", None)
            or _get(node, "text", None)
            or ""
        )
        token_raw = _get(node, "element_token", None) or _get(node, "token", None)
        token = str(token_raw) if token_raw else None
        elements.append(
            ElementInfo(
                ref=len(elements) + 1,
                role=role,
                name=name,
                x=x,
                y=y,
                width=w,
                height=h,
                token=token,
            )
        )
    return elements


def _flatten_tree(root: Any) -> list[Any]:
    out: list[Any] = []
    stack: list[Any] = root if isinstance(root, list) else [root]
    while stack:
        node = stack.pop(0)
        if node is None:
            continue
        out.append(node)
        children = _get(node, "children", None)
        if isinstance(children, list):
            stack[0:0] = children
    return out


def _result_error_message(res: Any) -> str | None:
    if res is None:
        return None
    if _get(res, "is_error", False) or _get(res, "ok", True) is False:
        err = _get(res, "error", None) or _get(res, "text", None)
        return str(err) if err else "driver returned error result"
    return None


def _extract_session_id(sess: Any) -> str | None:
    if sess is None:
        return None
    state = _get(sess, "state", None)
    sid = (
        _get(state, "session", None)
        or _get(state, "session_id", None)
        or _get(sess, "session", None)
        or _get(sess, "session_id", None)
    )
    return str(sid) if sid is not None else None


# ---------------------------------------------------------------------------
# DesktopDriver
# ---------------------------------------------------------------------------


class DesktopDriver:
    def __init__(
        self,
        raw_driver: Any | None = None,
        *,
        max_image_dimension: int = 1280,
        app_launcher: Callable[[str], bool] | None = None,
    ) -> None:
        self._raw: Any | None = raw_driver
        self._owns_driver: bool = raw_driver is None
        self._max_image_dimension: int = max_image_dimension
        self._app_launcher: Callable[[str], bool] | None = app_launcher
        self._session_id: str | None = None
        self._started: bool = False
        self._display_id: str = _DEFAULT_DISPLAY_ID
        self._last_screen_size: tuple[int, int] = (1280, 720)
        self._last_coord_scale: tuple[float, float] = (1.0, 1.0)

    async def start(self) -> None:
        if self._started:
            return
        sdk = _load_sdk()
        if self._raw is None:
            created = sdk.CuaDriver.create(embedded=True)
            self._raw = await created if inspect.isawaitable(created) else created
            self._owns_driver = True
        sess = await self._raw.start_session(
            sdk.StartSessionInput(
                session=None,
                capture_scope=sdk.CaptureScope.DESKTOP,
                cursor_theme=None,
                cursor_motion=None,
                cursor_badge=None,
            )
        )
        self._session_id = _extract_session_id(sess)
        self._started = True

    async def close(self) -> None:
        sdk = _load_sdk()
        if self._raw is not None and self._session_id is not None:
            try:
                await self._raw.end_session(sdk.EndSessionInput(session=self._session_id))
            except Exception:
                pass
        self._session_id = None
        self._started = False
        if self._owns_driver and self._raw is not None:
            for teardown_name in ("shutdown", "close"):
                teardown = getattr(self._raw, teardown_name, None)
                if callable(teardown):
                    try:
                        res = teardown()
                        if inspect.isawaitable(res):
                            await res
                    except Exception:
                        pass
                    break

    def _require_raw(self) -> Any:
        if self._raw is None:
            raise RuntimeError("DesktopDriver not started; call await driver.start() first")
        return self._raw

    async def snapshot(self, *, include_elements: bool = True) -> DesktopSnapshot:
        raw = self._require_raw()
        sdk = _load_sdk()

        async def _capture_desktop() -> Any:
            return await raw.get_desktop_state(
                sdk.GetDesktopStateInput(
                    session=self._session_id,
                    screenshot_out_file=None,
                    max_image_dimension=self._max_image_dimension,
                )
            )

        async def _fetch_windows_and_ax() -> tuple[Any | None, Any | None, tuple[int, int] | None]:
            try:
                win_out = await raw.list_windows(
                    sdk.ListWindowsInput(pid=None, on_screen_only=True)
                )
            except Exception:
                return None, None, None
            if not include_elements:
                return win_out, None, None
            _, active_hint = _parse_windows(win_out, {})
            if active_hint is None:
                return win_out, None, None
            attempted_key = (active_hint.pid, active_hint.window_id)
            try:
                win_state = await asyncio.wait_for(
                    raw.get_window_state(
                        sdk.GetWindowStateInput(
                            pid=active_hint.pid,
                            window_id=active_hint.window_id,
                            session=self._session_id,
                            query=None,
                            include_accessibility_tree=True,
                            include_screenshot=False,
                            screenshot_out_file=None,
                            max_elements=_MAX_ELEMENTS,
                            max_depth=8,
                            max_dimension=None,
                            max_image_dimension=None,
                        )
                    ),
                    timeout=_AX_TIMEOUT_S,
                )
                return win_out, win_state, attempted_key
            except Exception:
                return win_out, None, attempted_key

        state_res, (win_out, win_state, attempted_ax_key) = await asyncio.gather(
            _capture_desktop(),
            _fetch_windows_and_ax(),
        )
        meta = _parse_result_json(state_res)
        jpeg_bytes = _extract_jpeg_bytes(state_res)
        self._display_id = _discover_display_id(meta, fallback=self._display_id)
        width, height, scale_factor = _extract_screen_metrics(meta, jpeg_bytes)
        self._last_screen_size = (width, height)
        capture_id_raw = meta.get("capture_id")
        capture_id = str(capture_id_raw) if capture_id_raw is not None else None

        frame = ScreenFrame(
            jpeg_bytes=jpeg_bytes,
            width=width,
            height=height,
            scale_factor=scale_factor,
            capture_id=capture_id,
        )

        windows: list[WindowInfo] = []
        active_window: WindowInfo | None = None
        if win_out is not None:
            try:
                windows, active_window = _parse_windows(win_out, meta)
            except Exception:
                windows, active_window = [], None

        elements: list[ElementInfo] = []
        if include_elements and active_window is not None:
            coord_scale = _extract_element_coord_scale(meta, width, height)
            self._last_coord_scale = coord_scale
            if (active_window.pid, active_window.window_id) != attempted_ax_key:
                try:
                    win_state = await asyncio.wait_for(
                        raw.get_window_state(
                            sdk.GetWindowStateInput(
                                pid=active_window.pid,
                                window_id=active_window.window_id,
                                session=self._session_id,
                                query=None,
                                include_accessibility_tree=True,
                                include_screenshot=False,
                                screenshot_out_file=None,
                                max_elements=_MAX_ELEMENTS,
                                max_depth=8,
                                max_dimension=None,
                                max_image_dimension=None,
                            )
                        ),
                        timeout=_AX_TIMEOUT_S,
                    )
                except Exception:
                    win_state = None
            if win_state is not None:
                try:
                    elements = _parse_elements(
                        win_state,
                        max_elements=_MAX_ELEMENTS,
                        coord_scale=coord_scale,
                    )
                except Exception:
                    elements = []

        return DesktopSnapshot(
            frame=frame,
            active_window=active_window,
            windows=windows,
            elements=elements,
        )

    async def capture_frame(self) -> ScreenFrame:
        """Capture only the desktop screenshot frame (skipping window/AX enumeration)."""
        raw = self._require_raw()
        sdk = _load_sdk()
        state_res = await raw.get_desktop_state(
            sdk.GetDesktopStateInput(
                session=self._session_id,
                screenshot_out_file=None,
                max_image_dimension=self._max_image_dimension,
            )
        )
        meta = _parse_result_json(state_res)
        jpeg_bytes = _extract_jpeg_bytes(state_res)
        self._display_id = _discover_display_id(meta, fallback=self._display_id)
        width, height, scale_factor = _extract_screen_metrics(meta, jpeg_bytes)
        self._last_screen_size = (width, height)
        self._last_coord_scale = _extract_element_coord_scale(meta, width, height)
        capture_id_raw = meta.get("capture_id")
        capture_id = str(capture_id_raw) if capture_id_raw is not None else None
        return ScreenFrame(
            jpeg_bytes=jpeg_bytes,
            width=width,
            height=height,
            scale_factor=scale_factor,
            capture_id=capture_id,
        )

    async def snapshot_from_frame(
        self,
        frame: ScreenFrame,
        *,
        include_elements: bool = True,
    ) -> DesktopSnapshot:
        """Pair an already-captured *frame* with optional window/AX metadata."""
        if not include_elements or self._raw is None:
            return DesktopSnapshot(frame=frame)

        raw = self._raw
        sdk = _load_sdk()
        windows: list[WindowInfo] = []
        active_window: WindowInfo | None = None
        try:
            win_out = await raw.list_windows(
                sdk.ListWindowsInput(pid=None, on_screen_only=True)
            )
            windows, active_window = _parse_windows(win_out, {})
        except Exception:
            windows = []
            active_window = None

        elements: list[ElementInfo] = []
        if active_window is not None:
            try:
                win_state = await asyncio.wait_for(
                    raw.get_window_state(
                        sdk.GetWindowStateInput(
                            pid=active_window.pid,
                            window_id=active_window.window_id,
                            session=self._session_id,
                            query=None,
                            include_accessibility_tree=True,
                            include_screenshot=False,
                            screenshot_out_file=None,
                            max_elements=_MAX_ELEMENTS,
                            max_depth=8,
                            max_dimension=None,
                            max_image_dimension=None,
                        )
                    ),
                    timeout=_AX_TIMEOUT_S,
                )
                elements = _parse_elements(
                    win_state,
                    max_elements=_MAX_ELEMENTS,
                    coord_scale=self._last_coord_scale,
                )
            except Exception:
                elements = []

        return DesktopSnapshot(
            frame=frame,
            active_window=active_window,
            windows=windows,
            elements=elements,
        )

    async def execute(
        self,
        cmd: Command,
        snapshot: DesktopSnapshot | None = None,
    ) -> ActionOutcome:
        t0 = time.perf_counter()
        verb = cmd.verb
        try:
            if verb in ("note", "done"):
                text = str(cmd.args.get("text") or cmd.args.get("message") or "")
                return ActionOutcome(
                    command=cmd,
                    ok=True,
                    via="noop",
                    detail=text,
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )
            if verb == "wait":
                return await self._exec_wait(cmd, t0)
            if verb == "open":
                return await self._exec_open(cmd, t0)
            if verb in ("click", "double", "right_click"):
                return await self._exec_click(cmd, snapshot, t0)
            if verb == "hover":
                return await self._exec_hover(cmd, snapshot, t0)
            if verb == "drag":
                return await self._exec_drag(cmd, t0)
            if verb == "scroll":
                return await self._exec_scroll(cmd, snapshot, t0)
            if verb == "type":
                return await self._exec_type(cmd, t0)
            if verb == "press":
                return await self._exec_press(cmd, t0)
            return ActionOutcome(
                command=cmd,
                ok=False,
                via="noop",
                error=f"Unsupported command verb: {verb}",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as exc:
            return ActionOutcome(
                command=cmd,
                ok=False,
                via="foreground",
                error=str(exc),
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

    async def _exec_wait(self, cmd: Command, t0: float) -> ActionOutcome:
        if "ms" in cmd.args and cmd.args["ms"] is not None:
            seconds = float(cmd.args["ms"]) / 1000.0
        elif "seconds" in cmd.args and cmd.args["seconds"] is not None:
            seconds = float(cmd.args["seconds"])
        else:
            seconds = 0.5
        seconds = max(0.0, seconds)
        await asyncio.sleep(seconds)
        return ActionOutcome(
            command=cmd,
            ok=True,
            via="noop",
            detail=f"waited {int(round(seconds * 1000))}ms",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    async def _exec_open(self, cmd: Command, t0: float) -> ActionOutcome:
        app = str(
            cmd.args.get("app")
            or cmd.args.get("target")
            or cmd.args.get("name")
            or cmd.args.get("url")
            or ""
        ).strip()
        if not app:
            return ActionOutcome(
                command=cmd,
                ok=False,
                via="os",
                error="open command requires an application or target name",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if self._app_launcher is not None and await asyncio.to_thread(self._app_launcher, app):
            await asyncio.sleep(0.35)
            return ActionOutcome(
                command=cmd,
                ok=True,
                via="os",
                detail=f"opened {app}",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if sys.platform == "win32":
            return await self._exec_open_windows(cmd, app, t0)
        elif sys.platform == "darwin":
            is_url = "://" in app
            target = app
            while True:
                argv = ["/usr/bin/open", "--", target] if is_url else ["/usr/bin/open", "-a", target]
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE,
                )
                _, stderr = await proc.communicate()
                if proc.returncode == 0 or is_url or target != app or "/" in app:
                    break
                # LaunchServices can know a system app by its bundle filename,
                # not its localized Finder label (e.g. Voice Memos → VoiceMemos.app).
                stem = "".join(app.split())
                if stem == app:
                    break
                bundle = f"/System/Applications/{stem}.app"
                if not os.path.isdir(bundle):
                    break
                target = bundle
            if proc.returncode != 0:
                err_text = stderr.decode("utf-8", errors="replace").strip() or f"open exited {proc.returncode}"
                return ActionOutcome(
                    command=cmd,
                    ok=False,
                    via="os",
                    error=err_text,
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )
        else:
            subprocess.Popen(
                ["xdg-open", app],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        await asyncio.sleep(0.12 if sys.platform == "darwin" else 0.35)
        return ActionOutcome(
            command=cmd,
            ok=True,
            via="os",
            detail=f"opened {app}",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    async def _focus_pid_window(self, pid: int) -> bool:
        if pid <= 0 or self._raw is None:
            return False
        sdk = _load_sdk()
        try:
            win_out = await self._raw.list_windows(
                sdk.ListWindowsInput(pid=pid, on_screen_only=True)
            )
            wins, _ = _parse_windows(win_out, {})
        except Exception:
            return False
        # Skip transient popup hosts when a real titled window exists for this pid.
        candidates = [w for w in wins if w.title.lower() != "popuphost"] or wins
        for w in candidates:
            if _focus_win32_hwnd(w.window_id):
                return True
        return False

    async def _exec_open_windows(self, cmd: Command, app: str, t0: float) -> ActionOutcome:
        # 1. URLs or existing local paths launch directly via ShellExecute.
        if "://" in app or os.path.exists(app):
            try:
                os.startfile(app)  # type: ignore[attr-defined]
            except OSError as exc:
                return ActionOutcome(
                    command=cmd,
                    ok=False,
                    via="os",
                    error=f"Failed to open {app!r}: {exc}",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )
            await asyncio.sleep(0.35)
            return ActionOutcome(
                command=cmd,
                ok=True,
                via="os",
                detail=f"opened {app}",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 2. Resolve installed/running app display name via cua_driver.list_apps().
        matched: Any | None = None
        if self._raw is not None and hasattr(self._raw, "list_apps"):
            sdk = _load_sdk()
            try:
                apps_res = await self._raw.list_apps(sdk.ListAppsInput())
                apps_list = _get(apps_res, "apps", None) or []
                matched = _match_windows_app(app, list(apps_list))
            except Exception:
                matched = None

        if matched is not None:
            pid = int(_get(matched, "pid", 0) or 0)
            running = bool(_get(matched, "running", False))
            if running and pid > 0 and await self._focus_pid_window(pid):
                await asyncio.sleep(0.2)
                return ActionOutcome(
                    command=cmd,
                    ok=True,
                    via="os",
                    detail=f"focused {app}",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )

            bundle_id = str(_get(matched, "bundle_id", "") or "").strip()
            launch_path = str(_get(matched, "launch_path", "") or "").strip()
            kind = str(_get(matched, "kind", "") or "").lower()
            launched_pid: int | None = None
            prev_fg = _get_win32_foreground_hwnd()

            try:
                if kind == "desktop" and bundle_id and os.path.isfile(bundle_id):
                    proc = subprocess.Popen(
                        [bundle_id],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    launched_pid = proc.pid
                elif launch_path.lower().startswith("shell:appsfolder\\"):
                    os.startfile(launch_path)  # type: ignore[attr-defined]
                elif launch_path:
                    argv = _split_win_cmdline(launch_path)
                    if argv and os.path.isfile(argv[0]):
                        proc = subprocess.Popen(
                            argv,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                        launched_pid = proc.pid
                    else:
                        os.startfile(launch_path)  # type: ignore[attr-defined]
                else:
                    os.startfile(app)  # type: ignore[attr-defined]
            except OSError as exc:
                return ActionOutcome(
                    command=cmd,
                    ok=False,
                    via="os",
                    error=f"Failed to launch {app!r}: {exc}",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )

            # Wait briefly for the launched app window to appear and gain focus.
            deadline = time.perf_counter() + 1.5
            while time.perf_counter() < deadline:
                await asyncio.sleep(0.15)
                if launched_pid and await self._focus_pid_window(launched_pid):
                    break
                curr_fg = _get_win32_foreground_hwnd()
                if curr_fg and curr_fg != prev_fg:
                    break

            return ActionOutcome(
                command=cmd,
                ok=True,
                via="os",
                detail=f"opened {app}",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 3. Executable on PATH or direct ShellExecute fallback.
        which_path = shutil.which(app)
        if which_path:
            try:
                subprocess.Popen(
                    [which_path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError as exc:
                return ActionOutcome(
                    command=cmd,
                    ok=False,
                    via="os",
                    error=f"Failed to open {app!r}: {exc}",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )
            await asyncio.sleep(0.35)
            return ActionOutcome(
                command=cmd,
                ok=True,
                via="os",
                detail=f"opened {app}",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

        try:
            os.startfile(app)  # type: ignore[attr-defined]
        except OSError as exc:
            return ActionOutcome(
                command=cmd,
                ok=False,
                via="os",
                error=f"Failed to open {app!r}: {exc}",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

        await asyncio.sleep(0.35)
        return ActionOutcome(
            command=cmd,
            ok=True,
            via="os",
            detail=f"opened {app}",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    async def _exec_click(
        self,
        cmd: Command,
        snapshot: DesktopSnapshot | None,
        t0: float,
    ) -> ActionOutcome:
        raw = self._require_raw()
        sdk = _load_sdk()

        if cmd.verb == "right_click":
            button = sdk.ClickButton.RIGHT
            btn_name = "right"
            count = 1
        elif cmd.verb == "double":
            button = sdk.ClickButton.LEFT
            btn_name = "left"
            count = 2
        else:
            button = sdk.ClickButton.LEFT
            btn_name = "left"
            count = 1

        target = sdk.ActionTarget.DESKTOP(display_id=self._display_id)
        frame_w, frame_h = (
            (snapshot.frame.width, snapshot.frame.height)
            if snapshot is not None
            else self._last_screen_size
        )

        async def _click_coords(
            cx: float,
            cy: float,
            *,
            via: str,
            detail: str,
        ) -> ActionOutcome:
            if (
                sys.platform == "win32"
                and self._owns_driver
                and _is_win32_non_activating_popup_at(cx, cy, frame_w, frame_h)
                and _send_win32_mouse_click(cx, cy, frame_w, frame_h, button=btn_name, count=count)
            ):
                return ActionOutcome(
                    command=cmd,
                    ok=True,
                    via="fallback_px",
                    detail=f"{detail} (win32 popup SendInput)",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )

            try:
                res_c = await raw.click(
                    sdk.ClickInput(
                        target=target,
                        position=sdk.ClickPosition.COORDINATES(x=cx, y=cy),
                        delivery_mode=sdk.InputDeliveryMode.FOREGROUND,
                        session=self._session_id,
                        button=button,
                        count=count,
                    )
                )
                err_c = _result_error_message(res_c)
            except Exception as exc:
                if (
                    sys.platform == "win32"
                    and _is_foreground_unavailable_error(exc)
                    and _send_win32_mouse_click(cx, cy, frame_w, frame_h, button=btn_name, count=count)
                ):
                    return ActionOutcome(
                        command=cmd,
                        ok=True,
                        via="fallback_px",
                        detail=f"{detail} (win32 SendInput)",
                        duration_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                raise

            if (
                err_c is not None
                and sys.platform == "win32"
                and _is_foreground_unavailable_error(err_c)
                and _send_win32_mouse_click(cx, cy, frame_w, frame_h, button=btn_name, count=count)
            ):
                return ActionOutcome(
                    command=cmd,
                    ok=True,
                    via="fallback_px",
                    detail=f"{detail} (win32 SendInput)",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )

            return ActionOutcome(
                command=cmd,
                ok=err_c is None,
                via=via,
                detail=detail,
                error=err_c,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if "ref" in cmd.args and cmd.args["ref"] is not None:
            ref = int(cmd.args["ref"])
            if snapshot is None:
                return ActionOutcome(
                    command=cmd,
                    ok=False,
                    via="foreground",
                    error=f"Cannot resolve element #{ref}: no snapshot provided",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )
            el = next((e for e in snapshot.elements if e.ref == ref), None)
            if el is None:
                return ActionOutcome(
                    command=cmd,
                    ok=False,
                    via="foreground",
                    error=f"Element #{ref} not found in current snapshot",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )

            window = snapshot.active_window
            if el.token:
                use_mac_window_ax = sys.platform == "darwin" and window is not None
                ax_target = (
                    sdk.ActionTarget.WINDOW(pid=window.pid, window_id=window.window_id)
                    if use_mac_window_ax
                    else target
                )
                ax_delivery = (
                    sdk.InputDeliveryMode.BACKGROUND
                    if use_mac_window_ax
                    else sdk.InputDeliveryMode.FOREGROUND
                )
                try:
                    res = await raw.click(
                        sdk.ClickInput(
                            target=ax_target,
                            position=sdk.ClickPosition.ELEMENT(element_token=el.token),
                            delivery_mode=ax_delivery,
                            session=self._session_id,
                            button=button,
                            count=count,
                        )
                    )
                    err = _result_error_message(res)
                    if err is None:
                        return ActionOutcome(
                            command=cmd,
                            ok=True,
                            via="ax",
                            detail=f"{cmd.verb} #{ref} ({el.name or el.role})",
                            duration_ms=(time.perf_counter() - t0) * 1000.0,
                        )
                    if "security_prompt_protected" in err.lower():
                        return ActionOutcome(
                            command=cmd,
                            ok=False,
                            via="ax",
                            detail=f"{cmd.verb} #{ref} ({el.name or el.role})",
                            error=err,
                            duration_ms=(time.perf_counter() - t0) * 1000.0,
                        )
                except Exception as exc:
                    if "security_prompt_protected" in str(exc).lower():
                        raise

                # Automatic fallback to coordinates for non-security AX failures
                return await _click_coords(
                    el.x,
                    el.y,
                    via="fallback_px",
                    detail=f"{cmd.verb} #{ref} at ({el.x:.0f}, {el.y:.0f}) via fallback",
                )
            return await _click_coords(
                el.x,
                el.y,
                via="foreground",
                detail=f"{cmd.verb} #{ref} at ({el.x:.0f}, {el.y:.0f})",
            )

        x = float(cmd.args["x"])
        y = float(cmd.args["y"])
        return await _click_coords(
            x,
            y,
            via="foreground",
            detail=f"{cmd.verb} at ({x:.0f}, {y:.0f})",
        )

    async def _exec_hover(
        self,
        cmd: Command,
        snapshot: DesktopSnapshot | None,
        t0: float,
    ) -> ActionOutcome:
        raw = self._require_raw()
        sdk = _load_sdk()

        if "ref" in cmd.args and cmd.args["ref"] is not None:
            ref = int(cmd.args["ref"])
            if snapshot is None:
                return ActionOutcome(
                    command=cmd,
                    ok=False,
                    via="foreground",
                    error=f"Cannot resolve element #{ref}: no snapshot provided",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )
            el = next((e for e in snapshot.elements if e.ref == ref), None)
            if el is None:
                return ActionOutcome(
                    command=cmd,
                    ok=False,
                    via="foreground",
                    error=f"Element #{ref} not found in current snapshot",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )
            x, y = float(el.x), float(el.y)
            detail = f"hover #{ref} at ({x:.0f}, {y:.0f})"
        else:
            x = float(cmd.args["x"])
            y = float(cmd.args["y"])
            detail = f"hover at ({x:.0f}, {y:.0f})"

        res = await raw.move_cursor(
            sdk.MoveCursorInput(
                x=x,
                y=y,
                target=None,
                scope=sdk.DesktopScope.DESKTOP,
                session=self._session_id,
            )
        )
        err = _result_error_message(res)
        return ActionOutcome(
            command=cmd,
            ok=err is None,
            via="foreground",
            detail=detail,
            error=err,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    async def _exec_drag(self, cmd: Command, t0: float) -> ActionOutcome:
        raw = self._require_raw()
        sdk = _load_sdk()

        from_x = float(cmd.args["from_x"] if "from_x" in cmd.args else cmd.args["x1"])
        from_y = float(cmd.args["from_y"] if "from_y" in cmd.args else cmd.args["y1"])
        to_x = float(cmd.args["to_x"] if "to_x" in cmd.args else cmd.args["x2"])
        to_y = float(cmd.args["to_y"] if "to_y" in cmd.args else cmd.args["y2"])
        duration_ms = int(cmd.args.get("duration_ms", 300))
        steps = int(cmd.args.get("steps", 15))

        res = await raw.drag(
            sdk.DragInput(
                from_x=from_x,
                from_y=from_y,
                to_x=to_x,
                to_y=to_y,
                target=None,
                scope=sdk.DesktopScope.DESKTOP,
                session=self._session_id,
                duration_ms=duration_ms,
                steps=steps,
                button=sdk.ClickButton.LEFT,
                modifier=None,
            )
        )
        err = _result_error_message(res)
        return ActionOutcome(
            command=cmd,
            ok=err is None,
            via="foreground",
            detail=f"drag ({from_x:.0f},{from_y:.0f})->({to_x:.0f},{to_y:.0f})",
            error=err,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    async def _exec_scroll(
        self,
        cmd: Command,
        snapshot: DesktopSnapshot | None,
        t0: float,
    ) -> ActionOutcome:
        raw = self._require_raw()
        sdk = _load_sdk()

        dir_str = str(cmd.args.get("direction", "down")).strip().lower()
        dir_map = {
            "up": sdk.ScrollDirection.UP,
            "down": sdk.ScrollDirection.DOWN,
            "left": sdk.ScrollDirection.LEFT,
            "right": sdk.ScrollDirection.RIGHT,
        }
        if dir_str not in dir_map:
            return ActionOutcome(
                command=cmd,
                ok=False,
                via="foreground",
                error=f"Invalid scroll direction: {dir_str}",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

        amount = max(1, int(cmd.args.get("amount", 3)))
        if "x" in cmd.args and cmd.args["x"] is not None and "y" in cmd.args and cmd.args["y"] is not None:
            x = float(cmd.args["x"])
            y = float(cmd.args["y"])
        elif snapshot is not None:
            x = snapshot.frame.width / 2.0
            y = snapshot.frame.height / 2.0
        else:
            x = self._last_screen_size[0] / 2.0
            y = self._last_screen_size[1] / 2.0

        res = await raw.scroll(
            sdk.ScrollInput(
                x=x,
                y=y,
                direction=dir_map[dir_str],
                target=None,
                scope=sdk.DesktopScope.DESKTOP,
                session=self._session_id,
                by=sdk.ScrollBy.LINE,
                amount=amount,
                delivery_mode=sdk.InputDeliveryMode.FOREGROUND,
            )
        )
        err = _result_error_message(res)
        return ActionOutcome(
            command=cmd,
            ok=err is None,
            via="foreground",
            detail=f"scroll {dir_str} {amount} at ({x:.0f}, {y:.0f})",
            error=err,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    async def _exec_type(self, cmd: Command, t0: float) -> ActionOutcome:
        raw = self._require_raw()
        sdk = _load_sdk()

        text = str(cmd.args.get("text", "")).replace("\r\n", "\n")
        # On Windows, long/multiline/non-ASCII SendInput bursts can be mangled by active
        # IMEs or dropped by WinUI 3 RichEditBox (e.g. Windows 11 Notepad). Paste atomically.
        if (
            sys.platform == "win32"
            and self._owns_driver
            and ("\n" in text or len(text) > 20 or any(ord(c) > 127 for c in text))
            and _set_win32_clipboard_text(text.replace("\n", "\r\n"))
        ):
            res = await raw.hotkey(
                sdk.HotkeyInput(
                    keys=["ctrl", "v"],
                    target=None,
                    scope=sdk.DesktopScope.DESKTOP,
                    session=self._session_id,
                )
            )
            err = _result_error_message(res)
            if err is None:
                return ActionOutcome(
                    command=cmd,
                    ok=True,
                    via="foreground",
                    detail=f"pasted {len(text)} chars",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )

        # On macOS, character-by-character typing is slow (~25ms/char) and fragile for
        # multiline/non-ASCII text; paste atomically via pbcopy + cmd+v.
        if (
            sys.platform == "darwin"
            and self._owns_driver
            and ("\n" in text or len(text) > 20 or any(ord(c) > 127 for c in text))
            and _set_macos_clipboard_text(text)
        ):
            res = await raw.hotkey(
                sdk.HotkeyInput(
                    keys=["cmd", "v"],
                    target=None,
                    scope=sdk.DesktopScope.DESKTOP,
                    session=self._session_id,
                )
            )
            err = _result_error_message(res)
            if err is None:
                return ActionOutcome(
                    command=cmd,
                    ok=True,
                    via="foreground",
                    detail=f"pasted {len(text)} chars",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )

        if "\n" not in text:
            res = await raw.type_text(
                sdk.TypeTextInput(
                    text=text,
                    target=None,
                    scope=sdk.DesktopScope.DESKTOP,
                    session=self._session_id,
                )
            )
            err = _result_error_message(res)
            return ActionOutcome(
                command=cmd,
                ok=err is None,
                via="foreground",
                detail=f"typed {len(text)} chars",
                error=err,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

        lines = text.split("\n")
        for idx, line in enumerate(lines):
            if line:
                res = await raw.type_text(
                    sdk.TypeTextInput(
                        text=line,
                        target=None,
                        scope=sdk.DesktopScope.DESKTOP,
                        session=self._session_id,
                    )
                )
                err = _result_error_message(res)
                if err is not None:
                    return ActionOutcome(
                        command=cmd,
                        ok=False,
                        via="foreground",
                        error=err,
                        duration_ms=(time.perf_counter() - t0) * 1000.0,
                    )
            if idx < len(lines) - 1:
                res_enter = await raw.press_key(
                    sdk.PressKeyInput(
                        key="enter",
                        target=None,
                        scope=sdk.DesktopScope.DESKTOP,
                        session=self._session_id,
                        modifiers=None,
                    )
                )
                err = _result_error_message(res_enter)
                if err is not None:
                    return ActionOutcome(
                        command=cmd,
                        ok=False,
                        via="foreground",
                        error=err,
                        duration_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                await asyncio.sleep(0.03)

        return ActionOutcome(
            command=cmd,
            ok=True,
            via="foreground",
            detail=f"typed {len(text)} chars",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    async def _exec_press(self, cmd: Command, t0: float) -> ActionOutcome:
        raw = self._require_raw()
        sdk = _load_sdk()

        keys: list[str] = []
        raw_keys = cmd.args.get("keys")
        if isinstance(raw_keys, (list, tuple)):
            keys = [str(k).strip() for k in raw_keys if str(k).strip()]
        elif "key" in cmd.args and cmd.args["key"] is not None:
            raw_key = str(cmd.args["key"]).strip()
            if "+" in raw_key and raw_key != "+":
                keys = [k.strip() for k in raw_key.split("+") if k.strip()]
            elif raw_key:
                keys = [raw_key]

        if not keys:
            return ActionOutcome(
                command=cmd,
                ok=False,
                via="foreground",
                error="press command requires at least one key",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if len(keys) == 1:
            res = await raw.press_key(
                sdk.PressKeyInput(
                    key=keys[0],
                    target=None,
                    scope=sdk.DesktopScope.DESKTOP,
                    session=self._session_id,
                    modifiers=None,
                )
            )
            detail = f"press {keys[0]}"
        else:
            res = await raw.hotkey(
                sdk.HotkeyInput(
                    keys=keys,
                    target=None,
                    scope=sdk.DesktopScope.DESKTOP,
                    session=self._session_id,
                )
            )
            detail = f"hotkey {'+'.join(keys)}"

        err = _result_error_message(res)
        return ActionOutcome(
            command=cmd,
            ok=err is None,
            via="foreground",
            detail=detail,
            error=err,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    async def smoke_info(self) -> dict[str, Any]:
        raw = self._require_raw()
        sdk = _load_sdk()

        screen_res = await raw.get_screen_size(sdk.GetScreenSizeInput(session=self._session_id))
        cursor_res = await raw.get_cursor_position(sdk.GetCursorPositionInput(session=self._session_id))
        apps_res = await raw.list_apps(sdk.ListAppsInput())

        screen_size = _parse_result_json(screen_res)
        cursor_position = _parse_result_json(cursor_res)
        apps = _get(apps_res, "apps", None) or []

        return {
            "screen_size": screen_size,
            "cursor_position": cursor_position,
            "apps_count": len(apps),
            "platform": sys.platform,
        }
