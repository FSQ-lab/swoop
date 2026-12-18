from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(slots=True)
class ScreenFrame:
    jpeg_bytes: bytes
    width: int           # logical points / pixels matching click coordinates
    height: int
    scale_factor: float = 1.0
    capture_id: str | None = None


@dataclass(slots=True)
class ElementInfo:
    ref: int             # 1-based ref id (#1, #2, ...)
    role: str
    name: str
    x: float             # center x in screen coords
    y: float             # center y in screen coords
    width: float = 0.0
    height: float = 0.0
    token: str | None = None  # optional cua-driver element_token


@dataclass(slots=True)
class WindowInfo:
    pid: int
    window_id: int
    app_name: str
    title: str


@dataclass(slots=True)
class DesktopSnapshot:
    frame: ScreenFrame
    active_window: WindowInfo | None = None
    windows: list[WindowInfo] = field(default_factory=list)
    elements: list[ElementInfo] = field(default_factory=list)


@dataclass(slots=True)
class Command:
    verb: Literal["open", "click", "double", "right_click", "hover", "drag", "scroll", "type", "press", "wait", "note", "done"]
    args: dict[str, Any] = field(default_factory=dict)
    raw: str = ""


@dataclass(slots=True)
class ActionOutcome:
    command: Command
    ok: bool
    via: str = "foreground"   # "ax" | "foreground" | "fallback_px" | "noop" | "os"
    detail: str = ""
    error: str | None = None
    duration_ms: float = 0.0


@dataclass(slots=True)
class ModelMessage:
    role: Literal["system", "user", "assistant"]
    text: str
    images: list[ScreenFrame] = field(default_factory=list)


@dataclass(slots=True)
class StepTiming:
    turn: int
    obs_ms: float = 0.0
    net_ms: float = 0.0
    inf_ms: float = 0.0
    disp_ms: float = 0.0
    app_ms: float = 0.0
    fb_ms: float = 0.0
    actions: list[str] = field(default_factory=list)
    frame_diff: float = 0.0
    note: str = ""


@dataclass(slots=True)
class ConfirmRequest:
    command: Command
    reason: str
