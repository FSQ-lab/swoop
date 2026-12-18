"""CLI entry point and headless commands for swoop."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

from swoop.agent import AgentEvent, DesktopAgent
from swoop.auth import has_any_credentials, load_config
from swoop.driver import DesktopDriver
from swoop.model import create_model_client
from swoop.tui.app import SwoopApp, canonical_provider as _canonical_provider
from swoop.types import ConfirmRequest

__all__ = [
    "SwoopApp",
    "_build_parser",
    "_canonical_provider",
    "_print_cli_event",
    "_run_once",
    "_run_smoke",
    "_stdin_confirm",
    "has_any_credentials",
    "main",
]


async def _run_smoke() -> int:
    driver = DesktopDriver()
    await driver.start()
    try:
        info = await driver.smoke_info()
    finally:
        await driver.close()
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


async def _stdin_confirm(req: ConfirmRequest) -> bool:
    if not sys.stdin.isatty():
        return False
    label = req.command.raw.strip() or req.command.verb
    prompt = f"\n[CONFIRM] {label} — {req.reason} [y/N]: "
    answer = await asyncio.to_thread(input, prompt)
    return answer.strip().lower() in ("y", "yes")


def _print_cli_event(event: AgentEvent) -> None:
    prefix = event.kind.upper()
    print(f"[{prefix}] {event.text}", flush=True)


async def _run_once(args: argparse.Namespace) -> int:
    cfg = load_config()
    provider = args.provider if args.provider is not None else (cfg.provider or "auto")
    same_provider = args.provider is None or provider == cfg.provider
    model = args.model if args.model is not None else (cfg.model if same_provider else None)
    effort = args.effort if args.effort is not None else (cfg.reasoning_effort or "none")
    auto_confirm = args.auto_confirm if args.auto_confirm is not None else cfg.auto_confirm
    stream_mode = (
        (not args.no_stream) if args.no_stream is not None else cfg.stream_mode
    ) or args.live

    driver = DesktopDriver()
    await driver.start()
    try:
        model_client = create_model_client(
            provider=provider,
            model=model,
            base_url=args.base_url,
            reasoning_effort=effort,
            live=args.live,
        )
        try:
            agent = DesktopAgent(
                driver,
                model_client,
                max_turns=args.max_turns,
                log_path=Path(args.log) if args.log else None,
                on_event=_print_cli_event,
                on_confirm=None if auto_confirm else _stdin_confirm,
                stream_mode=stream_mode,
                capture_fps=args.fps,
            )
            result = await agent.run(args.once)
            print(f"\nResult: {result}", flush=True)
            return 0
        finally:
            await model_client.aclose()
    finally:
        await driver.close()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="swoop",
        description="Swoop: cross-platform desktop computer-use agent with cua-driver and streaming line-DSL.",
    )
    parser.add_argument(
        "--provider",
        choices=("auto", "copilot", "openai", "openai-compat", "gemini"),
        default=None,
        help="Model provider (default: saved config or auto)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name (defaults depend on provider / saved config)",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Custom OpenAI-compatible base URL (for --provider openai-compat)",
    )
    parser.add_argument(
        "--effort",
        choices=("none", "minimal", "low", "medium", "high"),
        default=None,
        help="Reasoning effort for Responses API models (default: saved config or none)",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=20,
        help="Max observe-plan-act turns per task (default: 20)",
    )
    parser.add_argument(
        "--log",
        default=None,
        help="Optional JSONL path to record 6-clock timings per turn",
    )
    parser.add_argument(
        "--auto-confirm",
        action="store_true",
        default=None,
        help="Skip confirmation prompts for high-risk actions",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        default=None,
        help="Disable background CaptureRing + visual settle (use single-shot snapshot per turn)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=4.0,
        help="Background capture FPS in stream mode (default: 4.0)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use Gemini Live WebSocket API (bidirectional continuous frame stream)",
    )
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="Disable transparent click-through screen overlay HUD",
    )
    parser.add_argument(
        "--no-takeover",
        action="store_true",
        help="Disable global physical mouse / Esc×2 takeover interrupt",
    )
    parser.add_argument(
        "--once",
        default=None,
        help="Run a single task headlessly and print events to stdout",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Verify desktop capture & accessibility snapshot then exit",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.smoke:
        return asyncio.run(_run_smoke())
    if args.once:
        return asyncio.run(_run_once(args))

    stream_mode = (not args.no_stream) if args.no_stream is not None else None
    app = SwoopApp(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        effort=args.effort,
        max_turns=args.max_turns,
        log_path=Path(args.log) if args.log else None,
        auto_confirm=args.auto_confirm,
        stream_mode=stream_mode,
        capture_fps=args.fps,
        live=args.live,
        overlay_enabled=not args.no_overlay,
        takeover_enabled=not args.no_takeover,
    )
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
