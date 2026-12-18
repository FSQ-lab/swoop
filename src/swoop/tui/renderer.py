"""Borderless omp / Claude Code style Rich renderers for Swoop's primary-screen stream."""

from __future__ import annotations

import re
from typing import Any, Literal

from rich.text import Text

from swoop.tui.completer import SLASH_COMMANDS

CLOCK_KEYS: tuple[tuple[str, str], ...] = (
    ("obs_ms", "obs"),
    ("ax_ms", "ax"),
    ("net_ms", "net"),
    ("disp_ms", "disp"),
    ("app_ms", "app"),
    ("exec_overhead_ms", "ovhd"),
)

_REF_TOKEN_RE = re.compile(r"(#\d+)")

# omp-inspired dark palette (auto-downgrades cleanly on 256/16-color terminals)
_ACCENT = "#7aa2f7"
_CYAN = "#7dcfff"
_SUCCESS = "#9ece6a"
_WARNING = "#e0af68"
_ERROR = "#f7768e"
_MUTED = "#6c7086"

def format_bar(value_ms: float, max_ms: float, width: int = 12) -> str:
    if max_ms <= 0:
        return "░" * width
    ratio = max(0.0, min(1.0, value_ms / max_ms))
    filled = int(round(ratio * width))
    if value_ms > 0 and filled == 0:
        filled = 1
    return "█" * filled + "░" * (width - filled)


def join_lines(lines: list[Text]) -> Text:
    out = Text()
    for idx, line in enumerate(lines):
        if idx > 0:
            out.append("\n")
        out.append_text(line)
    return out


def render_startup_header(
    *,
    provider: str,
    model: str,
    overlay_on: bool,
    takeover_on: bool,
    needs_login: bool,
) -> Text:
    parts: list[tuple[str, str]] = [
        ("◆ swoop", f"bold {_ACCENT}"),
        ("  ", ""),
        (f"{provider}/{model}" if provider and provider != "auto" else model, _MUTED),
        (" · ", _MUTED),
        ("hud ", _MUTED),
        ("on" if overlay_on else "off", _SUCCESS if overlay_on else _MUTED),
        (" · ", _MUTED),
        ("guard ", _MUTED),
        ("on" if takeover_on else "off", _ACCENT if takeover_on else _MUTED),
    ]
    if needs_login:
        parts.extend(
            [
                ("\n  ", ""),
                ("No model credentials configured — run ", _WARNING),
                ("/login", f"bold {_CYAN}"),
                (" to sign in.", _WARNING),
            ]
        )
    return Text.assemble(*parts)


def render_user_prompt(task_text: str) -> Text:
    return Text.assemble(
        ("\n┃ ", f"bold {_ACCENT}"),
        ("❯ ", f"bold {_ACCENT}"),
        (task_text, "bold #c0caf5"),
    )


def render_note_line(note_text: str) -> Text:
    return Text.assemble(
        ("  ", ""),
        ("note ", _CYAN),
        (note_text, _MUTED),
    )


def render_action_line(action_text: str) -> Text:
    raw = action_text.strip()
    parts = raw.split(maxsplit=1)
    verb = parts[0] if parts else raw
    rest = parts[1] if len(parts) > 1 else ""

    out = Text()
    out.append("● ", style=f"bold {_WARNING}")
    out.append(verb, style="bold #c0caf5")
    if rest:
        out.append(" ")
        last = 0
        for match in _REF_TOKEN_RE.finditer(rest):
            if match.start() > last:
                out.append(rest[last : match.start()])
            out.append(match.group(1), style=_CYAN)
            last = match.end()
        if last < len(rest):
            out.append(rest[last:])
    return out


def render_outcome_line(ok: bool, text: str) -> Text:
    icon = "✓" if ok else "✗"
    style = _SUCCESS if ok else _ERROR
    return Text.assemble(
        ("  ⎿  ", _MUTED),
        (f"{icon} ", style),
        (text, _MUTED if ok else _ERROR),
    )


def render_confirm_event_line(text: str) -> Text:
    return Text.assemble(
        ("  ⎿  ", _MUTED),
        ("? ", f"bold {_WARNING}"),
        (text, _WARNING),
    )

def render_turn_timing(
    turn: int,
    elapsed_s: float,
    timing_data: dict[str, Any],
    fallback_text: str = "",
) -> Text:
    summary_parts: list[str] = []
    for key, label in CLOCK_KEYS:
        if key in timing_data:
            summary_parts.append(f"{label} {float(timing_data[key]):.0f}ms")
    detail = " · ".join(summary_parts) if summary_parts else fallback_text
    suffix = f" · {detail}" if detail else ""
    return Text(
        f"  ⎿  turn {turn} · {elapsed_s:.1f}s{suffix}",
        style="dim",
    )


def render_task_summary(
    status: Literal["DONE", "STOPPED", "ERROR"],
    text: str,
    *,
    turns: int,
    ttfa_s: float | None,
    total_s: float,
) -> Text:
    badge_style = {
        "DONE": f"bold {_SUCCESS}",
        "STOPPED": f"bold {_WARNING}",
        "ERROR": f"bold {_ERROR}",
    }[status]
    bar_style = {
        "DONE": _SUCCESS,
        "STOPPED": _WARNING,
        "ERROR": _ERROR,
    }[status]
    ttfa_str = f"{ttfa_s:.2f}s" if ttfa_s is not None else "—"
    body = text.strip() or status.lower()
    return Text.assemble(
        ("┃ ", bar_style),
        (status, badge_style),
        ("  ", ""),
        (body, ""),
        ("\n", ""),
        ("┃ ", bar_style),
        (f"turns: {turns}  ·  TTFA: {ttfa_str}  ·  total: {total_s:.2f}s", "dim"),
    )


def render_telemetry_dump(
    last_timing: dict[str, Any],
    last_observe: dict[str, Any],
) -> Text:
    lines: list[Text] = [Text("━ Telemetry & Context (Ctrl+O) ━", style=f"bold {_ACCENT}")]

    if last_timing:
        turn = last_timing.get("turn", "?")
        values = [
            (label, float(last_timing.get(key, 0.0) or 0.0))
            for key, label in CLOCK_KEYS
        ]
        max_ms = max((v for _, v in values), default=0.0)
        total_ms = sum(v for _, v in values)
        lines.append(Text(f"  Turn {turn} · total {total_ms:.0f}ms", style="dim"))
        for label, ms in values:
            bar = format_bar(ms, max_ms, width=14)
            lines.append(
                Text.assemble(
                    ("  ", ""),
                    (f"{label:<4}", "cyan"),
                    (f" {bar} ", ""),
                    (f"{ms:5.0f}ms", "dim"),
                )
            )
    else:
        lines.append(Text("  No timing data yet.", style="dim"))

    if last_observe:
        win = str(last_observe.get("active_window") or "—")
        screen = str(last_observe.get("screen") or "—")
        diff = last_observe.get("frame_diff")
        diff_str = f"{float(diff):.4f}" if diff is not None else "—"
        lines.append(Text(""))
        lines.append(Text.assemble(("  Window: ", "bold"), (win, "")))
        lines.append(Text(f"  Screen: {screen} · diff={diff_str}", style="dim"))
        elements = last_observe.get("elements") or []
        if elements:
            lines.append(Text("  Top AX Refs:", style="bold"))
            for el in elements[:12]:
                ref = el.get("ref", "?")
                role = str(el.get("role") or "")
                name = str(el.get("name") or "")
                if len(name) > 40:
                    name = name[:39] + "…"
                label = f'{role} "{name}"' if name else role
                lines.append(Text.assemble(("    ", ""), (f"#{ref}", "cyan"), (f" {label}", "")))
    else:
        lines.append(Text("  No observation yet.", style="dim"))

    return join_lines(lines)


def render_system_note(content: Text | str) -> Text:
    if isinstance(content, Text):
        return Text.assemble(("  ", ""), content)
    return Text(f"  {content}", style="dim")


def render_session_divider() -> Text:
    return Text("\n──────────  new session  ──────────", style="dim")


def render_history_list(entries: list[str], *, max_items: int = 20) -> Text:
    start_idx = max(0, len(entries) - max_items)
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
    return join_lines(lines)


def render_help() -> Text:
    lines: list[Text] = [Text("Commands", style="bold")]
    for cmd in SLASH_COMMANDS:
        label = f"{cmd.name} {cmd.args}".strip()
        lines.append(
            Text.assemble(
                ("  ", ""),
                (f"{label:<22}", "cyan"),
                (cmd.description, ""),
            )
        )
    lines.append(Text(""))
    lines.append(Text("Keybindings", style="bold"))
    keys = (
        ("Enter", "Send task (or queue follow-up while running)"),
        ("Alt+Enter / Ctrl+J", "Insert newline in prompt"),
        ("Ctrl+S", "Send current input as live steer while running"),
        ("Up / Down", "Navigate prompt history at top/bottom line"),
        ("Ctrl+O", "Print 6-clock telemetry & AX refs"),
        ("Ctrl+T", "Push-to-talk voice input"),
        ("Esc × 2 / Ctrl+C", "Stop running agent immediately"),
    )
    for k, desc in keys:
        lines.append(Text.assemble(("  ", ""), (f"{k:<22}", "yellow"), (desc, "")))
    return join_lines(lines)
