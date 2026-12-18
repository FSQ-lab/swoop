# Contributing to Swoop

Contributions are welcome — from bug fixes and driver improvements to provider adapters and test coverage.

## Development Setup

Swoop requires **Python 3.11+**.

```bash
git clone https://github.com/houlianpi/swoop.git
cd swoop
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Running Tests

Run the full test suite:

```bash
.venv/bin/pytest -v
```

Run a focused test file while iterating:

```bash
.venv/bin/pytest tests/test_dsl.py -v
```

Verify local desktop driver connectivity (requires Accessibility / Screen Recording permissions on macOS):

```bash
swoop --smoke
```

## Project Layout

- `src/swoop/types.py` — Core dataclasses (`ScreenFrame`, `DesktopSnapshot`, `Command`, `StepTiming`, etc.)
- `src/swoop/dsl.py` — Streaming line-oriented action DSL parser (`LineParser`, `parse_line`)
- `src/swoop/stream.py` — `CaptureRing` continuous frame buffer and visual-settle detection
- `src/swoop/driver.py` — Cross-platform desktop automation via `cua-driver` (AX/UIA + coordinate fallback)
- `src/swoop/agent.py` — Observe-plan-act loop, stale-burst abort, and high-risk action guardrails
- `src/swoop/model.py` & `src/swoop/live_model.py` — Streaming HTTP SSE and live WebSocket model adapters
- `src/swoop/auth.py` — Multi-provider credentials (`0600` `auth.json`) and GitHub Copilot OAuth Device Flow
- `src/swoop/ui.py` — Minimalist Textual TUI, Turn Timeline, and 6-clock telemetry sidebar
- `tests/` — Unit and contract tests

## Pull Request Guidelines

1. **Keep PRs focused**: One coherent behavior, fix, or feature per PR.
2. **Add tests**: Include deterministic, isolated tests for new behavior or bug fixes (mocking OS/network I/O so CI stays fast and cross-platform).
3. **Preserve safety invariants**: Any change touching `agent.py` or `driver.py` must maintain high-risk confirmation guardrails and clean cancellation.
4. **Verify before opening**: Ensure `.venv/bin/pytest -v` passes with zero failures and zero warnings.
