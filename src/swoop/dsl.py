from __future__ import annotations

import re
from typing import Any, Literal

from .types import Command

Verb = Literal[
    "open",
    "click",
    "double",
    "right_click",
    "hover",
    "drag",
    "scroll",
    "type",
    "press",
    "wait",
    "note",
    "done",
]

_VERB_ALIASES: dict[str, Verb] = {
    "open": "open",
    "click": "click",
    "double": "double",
    "double_click": "double",
    "dblclick": "double",
    "right_click": "right_click",
    "rclick": "right_click",
    "right": "right_click",
    "hover": "hover",
    "move": "hover",
    "move_cursor": "hover",
    "drag": "drag",
    "scroll": "scroll",
    "type": "type",
    "press": "press",
    "hotkey": "press",
    "wait": "wait",
    "note": "note",
    "done": "done",
}

_SCROLL_DIRECTIONS = frozenset({"up", "down", "left", "right"})

_SMART_QUOTES = str.maketrans(
    {
        "\u201c": '"',
        "\u201d": '"',
        "\u2018": "'",
        "\u2019": "'",
    }
)

_BULLET_PREFIX_RE = re.compile(r"^(?:[-*\u2022]\s+|\d+[.)]\s+)")
_VERB_HEAD_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:(\s+)|(\()|$)")
_REF_RE = re.compile(r"^#(\d+)$")
_WAIT_MS_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)(ms|s)?$", re.IGNORECASE)

_ESCAPE_MAP = {
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "\\": "\\",
    '"': '"',
    "'": "'",
}

_WAIT_MIN_MS = 100
_WAIT_MAX_MS = 5000
_WAIT_DEFAULT_MS = 500
_SCROLL_DEFAULT_AMOUNT = 3
_MAX_PRESS_KEYS = 4
_KEY_NAME_RE = re.compile(r"^[a-z0-9_.\-/,;=\\\[\]`'+]{1,20}$")


def _clean_line(line: str) -> str | None:
    s = line.strip()
    if not s:
        return None
    if s.startswith("```"):
        return None

    # Strip leading bullets / numbered list prefixes and wrapping backticks.
    for _ in range(2):
        s = _BULLET_PREFIX_RE.sub("", s).strip()
        if len(s) >= 2 and s[0] == "`" and s[-1] == "`":
            s = s[1:-1].strip()

    if not s or s.startswith("#") or s.startswith("//"):
        return None

    return s.translate(_SMART_QUOTES)


def _unwrap_parens(text: str) -> str:
    s = text.strip()
    if len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        return s[1:-1].strip()
    return s


def _unescape_quoted(inner: str) -> str:
    out: list[str] = []
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if ch == "\\" and i + 1 < n:
            nxt = inner[i + 1]
            out.append(_ESCAPE_MAP.get(nxt, nxt))
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _parse_text_arg(rest: str, *, allow_empty: bool = False) -> str | None:
    s = rest.strip()
    if not s:
        return "" if allow_empty else None

    if len(s) >= 2 and s[0] in ('"', "'") and s[-1] == s[0]:
        value = _unescape_quoted(s[1:-1])
        if not value and not allow_empty:
            return None
        return value

    return s


def _tokenize_simple(rest: str) -> list[str]:
    cleaned = rest.replace(",", " ").replace("(", " ").replace(")", " ")
    return cleaned.split()


def _parse_float(token: str) -> float | None:
    try:
        return float(token)
    except ValueError:
        return None


def _parse_click_args(rest: str) -> dict[str, Any] | None:
    tokens = _tokenize_simple(rest)
    if len(tokens) == 1:
        m = _REF_RE.match(tokens[0])
        if m:
            ref = int(m.group(1))
            if ref >= 1:
                return {"ref": ref}
        return None
    if len(tokens) == 2:
        x = _parse_float(tokens[0])
        y = _parse_float(tokens[1])
        if x is not None and y is not None:
            return {"x": x, "y": y}
    return None


def _parse_drag_args(rest: str) -> dict[str, Any] | None:
    tokens = _tokenize_simple(rest)
    if len(tokens) == 5 and tokens[2].lower() in ("to", "->"):
        tokens = [tokens[0], tokens[1], tokens[3], tokens[4]]
    if len(tokens) != 4:
        return None
    nums = [_parse_float(t) for t in tokens]
    if any(v is None for v in nums):
        return None
    return {
        "from_x": nums[0],
        "from_y": nums[1],
        "to_x": nums[2],
        "to_y": nums[3],
    }


def _parse_scroll_args(rest: str) -> dict[str, Any] | None:
    tokens = _tokenize_simple(rest)
    if not tokens:
        return None

    direction = tokens[0].lower()
    if direction not in _SCROLL_DIRECTIONS:
        return None

    idx = 1
    amount = _SCROLL_DEFAULT_AMOUNT
    if idx < len(tokens) and tokens[idx].lower() != "at":
        try:
            amount = int(tokens[idx])
        except ValueError:
            return None
        if amount <= 0:
            return None
        idx += 1

    x: float | None = None
    y: float | None = None
    remaining = tokens[idx:]
    if remaining:
        if remaining[0].lower() == "at":
            remaining = remaining[1:]
        if len(remaining) != 2:
            return None
        x = _parse_float(remaining[0])
        y = _parse_float(remaining[1])
        if x is None or y is None:
            return None

    return {"direction": direction, "amount": amount, "x": x, "y": y}


def _split_key_token(token: str) -> list[str]:
    t = token.strip().strip("\"'").lower()
    if not t:
        return []
    if t == "+":
        return ["+"]
    keys: list[str] = []
    # Preserve trailing '+' in combos like "ctrl++".
    trailing_plus = t.endswith("++")
    if trailing_plus:
        t = t[:-1]
    for part in t.split("+"):
        if part:
            keys.append(part)
    if trailing_plus:
        keys.append("+")
    return keys


def _parse_press_args(rest: str) -> dict[str, Any] | None:
    s = rest.strip()
    if not s:
        return None
    # Preserve literal comma key (e.g. `press cmd+,` or `press ,`) while still
    # allowing comma-separated function-style args like `press(cmd, l)`.
    if s == ",":
        tokens = [","]
    else:
        s = s.replace("(", " ").replace(")", " ")
        raw_tokens = s.split()
        tokens = []
        for tok in raw_tokens:
            if tok == "," or tok.endswith("+,"):
                tokens.append(tok)
            else:
                tokens.extend(part for part in tok.split(",") if part)
    if not tokens:
        return None
    keys: list[str] = []
    for tok in tokens:
        keys.extend(_split_key_token(tok))
    if not keys or len(keys) > _MAX_PRESS_KEYS:
        return None
    if any(not _KEY_NAME_RE.match(k) or (k.isdigit() and len(k) > 1) for k in keys):
        return None
    return {"keys": keys}


def _parse_wait_args(rest: str) -> dict[str, Any] | None:
    tokens = _tokenize_simple(rest)
    if not tokens:
        return {"ms": _WAIT_DEFAULT_MS}
    if len(tokens) != 1:
        return None
    m = _WAIT_MS_RE.match(tokens[0])
    if not m:
        return None
    value = float(m.group(1))
    unit = (m.group(2) or "ms").lower()
    ms = int(round(value * 1000.0)) if unit == "s" else int(round(value))
    ms = max(_WAIT_MIN_MS, min(_WAIT_MAX_MS, ms))
    return {"ms": ms}


def parse_line(line: str) -> Command | None:
    """Parse a single DSL line into a Command, or return None if ignored/invalid."""
    raw = line.strip()
    cleaned = _clean_line(line)
    if cleaned is None:
        return None

    m = _VERB_HEAD_RE.match(cleaned)
    if not m:
        return None

    verb_token = m.group(1).lower()
    verb = _VERB_ALIASES.get(verb_token)
    if verb is None:
        return None

    if m.group(3) == "(":
        rest = _unwrap_parens(cleaned[m.start(3) :])
    else:
        rest = cleaned[m.end() :].strip()

    args: dict[str, Any] | None
    if verb == "open":
        app = _parse_text_arg(rest, allow_empty=False)
        args = {"app": app} if app is not None else None
    elif verb in ("click", "double", "right_click", "hover"):
        args = _parse_click_args(rest)
    elif verb == "drag":
        args = _parse_drag_args(rest)
    elif verb == "scroll":
        args = _parse_scroll_args(rest)
    elif verb == "type":
        text = _parse_text_arg(rest, allow_empty=False)
        args = {"text": text} if text is not None else None
    elif verb == "press":
        args = _parse_press_args(rest)
    elif verb == "wait":
        args = _parse_wait_args(rest)
    elif verb == "note":
        text = _parse_text_arg(rest, allow_empty=False)
        args = {"text": text} if text is not None else None
    elif verb == "done":
        text = _parse_text_arg(rest, allow_empty=True)
        args = {"text": text} if text is not None else None
    else:
        args = None

    if args is None:
        return None

    return Command(verb=verb, args=args, raw=raw)


class LineParser:
    """Incremental line-buffered parser for streaming model chunks."""

    def __init__(self) -> None:
        self._buf: str = ""

    def feed(self, chunk: str) -> list[Command]:
        if not chunk:
            return []
        self._buf += chunk
        commands: list[Command] = []
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            cmd = parse_line(line.rstrip("\r"))
            if cmd is not None:
                commands.append(cmd)
        return commands

    def flush(self) -> list[Command]:
        if not self._buf:
            return []
        tail = self._buf
        self._buf = ""
        commands: list[Command] = []
        for line in tail.splitlines():
            cmd = parse_line(line)
            if cmd is not None:
                commands.append(cmd)
        return commands


def format_action_reference() -> str:
    """Return a concise DSL grammar reference for the agent system prompt."""
    return (
        "Emit one command per line (no markdown fences or prose):\n"
        '  open "App Name"              # launch or focus an application\n'
        "  click <x> <y> | click #<ref> # left-click coordinates or element ref\n"
        "  double <x> <y> | double #<ref>\n"
        "  right_click <x> <y> | right_click #<ref>\n"
        "  hover <x> <y> | hover #<ref> # move cursor without clicking (reveal hover UI)\n"
        "  drag <x1> <y1> <x2> <y2>     # drag from (x1,y1) to (x2,y2)\n"
        "  scroll <up|down|left|right> <amount> [at <x> <y>]\n"
        '  type "text"                  # type literal text\n'
        "  press <key|mod+key>          # e.g. press enter, press ctrl+c\n"
        "  wait <ms>                    # pause 100..5000 ms (default 500)\n"
        '  note "status"                # brief progress note for the user\n'
        '  done "result"                # finish task and report final result'
    )
