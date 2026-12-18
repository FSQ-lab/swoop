"""Inline slash-command completion for the Swoop prompt_toolkit composer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.document import Document

from swoop.auth import PROVIDER_MODELS


@dataclass(frozen=True, slots=True)
class SlashCommand:
    name: str
    args: str
    description: str


SLASH_COMMANDS: tuple[SlashCommand, ...] = (
    SlashCommand("/login", "", "Configure provider credentials (OAuth / API key)"),
    SlashCommand("/logout", "[provider]", "Remove saved credentials (all or one)"),
    SlashCommand("/model", "[name]", "Switch model or open inline model picker"),
    SlashCommand("/steer", "<guidance>", "Send live steering hint to the running task"),
    SlashCommand("/queue", "[clear]", "Show or clear queued follow-up tasks"),
    SlashCommand("/auto", "[on|off]", "Toggle auto-approve for high-risk actions"),
    SlashCommand("/overlay", "[on|off]", "Toggle transparent screen overlay HUD"),
    SlashCommand("/takeover", "[on|off]", "Toggle global mouse / Esc×2 takeover guard"),
    SlashCommand("/voice", "", "Toggle push-to-talk voice input (Ctrl+T)"),
    SlashCommand("/telemetry", "", "Print latest 6-clock telemetry & AX refs (Ctrl+O)"),
    SlashCommand("/rerun", "", "Re-run the last task"),
    SlashCommand("/new", "", "Start a fresh multi-turn session"),
    SlashCommand("/reset", "", "Alias for /new"),
    SlashCommand("/clear", "", "Clear screen while keeping session memory"),
    SlashCommand("/history", "[N]", "Show recent tasks or re-run task #N"),
    SlashCommand("/help", "", "Show commands and keybindings"),
    SlashCommand("/quit", "", "Exit swoop"),
)

_BOOL_COMMANDS: frozenset[str] = frozenset({"/auto", "/overlay", "/takeover"})


class SlashCompleter(Completer):
    """Provides borderless inline completion when the composer starts with `/`."""

    def get_completions(
        self,
        document: Document,
        complete_event: object,
    ) -> Iterable[Completion]:
        text = document.text_before_cursor
        if not text.startswith("/"):
            return

        # Completing the command name itself (no whitespace yet).
        if " " not in text:
            prefix = text.lower()
            for cmd in SLASH_COMMANDS:
                if cmd.name.startswith(prefix):
                    meta = f"{cmd.args} — {cmd.description}" if cmd.args else cmd.description
                    yield Completion(
                        cmd.name,
                        start_position=-len(text),
                        display=cmd.name,
                        display_meta=meta,
                    )
            return

        # Completing known sub-arguments.
        parts = text.split(maxsplit=1)
        cmd_name = parts[0].lower()
        arg_prefix = parts[1].lstrip() if len(parts) > 1 else ""
        if " " in arg_prefix:
            return

        if cmd_name in _BOOL_COMMANDS:
            for opt, desc in (("on", "Enable"), ("off", "Disable")):
                if opt.startswith(arg_prefix.lower()):
                    yield Completion(
                        opt,
                        start_position=-len(arg_prefix),
                        display=opt,
                        display_meta=desc,
                    )
            return

        if cmd_name == "/queue":
            if "clear".startswith(arg_prefix.lower()):
                yield Completion(
                    "clear",
                    start_position=-len(arg_prefix),
                    display="clear",
                    display_meta="Clear all queued follow-up tasks",
                )
            return

        if cmd_name == "/logout":
            for prov in PROVIDER_MODELS:
                if prov.startswith(arg_prefix.lower()):
                    yield Completion(
                        prov,
                        start_position=-len(arg_prefix),
                        display=prov,
                        display_meta=f"Remove {prov} credentials",
                    )
            return

        if cmd_name == "/model":
            seen: set[str] = set()
            lower_prefix = arg_prefix.lower()
            for prov, models in PROVIDER_MODELS.items():
                for model_name in models:
                    if model_name in seen:
                        continue
                    seen.add(model_name)
                    if lower_prefix in model_name.lower():
                        yield Completion(
                            model_name,
                            start_position=-len(arg_prefix),
                            display=model_name,
                            display_meta=prov,
                        )
