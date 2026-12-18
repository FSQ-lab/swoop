from __future__ import annotations

import asyncio
import io
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from textual.widgets import Button, Input, OptionList, Static

from swoop.auth import (
    DeviceCodeInfo,
    ProviderCredential,
    SwoopConfig,
    load_auth,
    load_config,
    load_history,
    save_config,
    save_credential,
)
from swoop.types import (
    ActionOutcome,
    Command,
    DesktopSnapshot,
    ElementInfo,
    ModelMessage,
    ScreenFrame,
    WindowInfo,
)
from swoop.ui import (
    LoginModal,
    ModelModal,
    PromptComposer,
    SwoopApp,
    TaskBlock,
    TelemetrySidebar,
    TurnCard,
    _build_parser,
)


def _make_jpeg(rgb: tuple[int, int, int] = (20, 40, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=rgb).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


class FakeDriver:
    def __init__(self, *, elements: list[ElementInfo] | None = None) -> None:
        self._frame = _make_jpeg()
        self._elements = (
            elements
            if elements is not None
            else [
                ElementInfo(ref=1, role="button", name="Settings", x=100, y=100),
                ElementInfo(ref=2, role="button", name="Delete Account", x=200, y=200),
            ]
        )
        self._window = WindowInfo(pid=1, window_id=10, app_name="TestApp", title="Workspace")
        self.executed: list[Command] = []
        self.started = False
        self.closed = False

    async def start(self) -> None:
        self.started = True

    async def close(self) -> None:
        self.closed = True

    async def capture_frame(self) -> ScreenFrame:
        return ScreenFrame(jpeg_bytes=self._frame, width=1280, height=720, scale_factor=2.0)

    async def snapshot_from_frame(
        self, frame: ScreenFrame, *, include_elements: bool = True
    ) -> DesktopSnapshot:
        return DesktopSnapshot(
            frame=frame,
            active_window=self._window,
            windows=[self._window],
            elements=self._elements if include_elements else [],
        )

    async def snapshot(self, *, include_elements: bool = True) -> DesktopSnapshot:
        frame = await self.capture_frame()
        return await self.snapshot_from_frame(frame, include_elements=include_elements)

    async def execute(
        self, cmd: Command, snapshot: DesktopSnapshot | None = None
    ) -> ActionOutcome:
        self.executed.append(cmd)
        return ActionOutcome(command=cmd, ok=True, via="ax", detail=f"executed {cmd.verb}")


class ScriptedModel:
    def __init__(
        self,
        turns: list[list[str]],
        *,
        model_name: str = "fake-model",
        delay_s: float = 0.0,
    ) -> None:
        self.model_name = model_name
        self._turns = list(turns)
        self._delay_s = delay_s
        self.calls: list[list[ModelMessage]] = []
        self.closed = False

    async def stream(
        self, messages: list[ModelMessage], *, max_tokens: int = 512
    ) -> AsyncIterator[str]:
        self.calls.append(messages)
        idx = min(len(self.calls) - 1, len(self._turns) - 1)
        lines = self._turns[idx]
        for line in lines:
            if self._delay_s > 0:
                await asyncio.sleep(self._delay_s)
            yield line + "\n"

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cfg_dir = tmp_path / "swoop_cfg"
    monkeypatch.setenv("SWOOP_CONFIG_DIR", str(cfg_dir))
    for var in (
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GITHUB_COPILOT_TOKEN",
        "GH_TOKEN",
    ):
        monkeypatch.delenv(var, raising=False)
    return cfg_dir


async def _wait_for_idle(app: SwoopApp, pilot: Any, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if app._run_task is None or app._run_task.done():
            await pilot.pause()
            return
        await asyncio.sleep(0.02)
    raise TimeoutError("Agent task did not finish in time")


async def _submit_prompt(app: SwoopApp, pilot: Any, text: str) -> None:
    composer = app.query_one("#task-input", PromptComposer)
    composer.focus()
    composer.load_text(text)
    await pilot.press("enter")
    await pilot.pause()


def test_cli_parser_defaults() -> None:
    parser = _build_parser()
    args = parser.parse_args([])
    assert args.stream is None  # omitted -> uses saved SwoopConfig.stream_mode (default True)
    assert args.provider is None
    assert args.effort is None
    assert args.fps == 4.0
    assert args.live is False
    assert args.once is None
    assert args.smoke is False

    with_stream = parser.parse_args(["--stream"])
    assert with_stream.stream is True

    no_stream = parser.parse_args(
        ["--no-stream", "--fps", "2.0", "--live", "--once", "hi", "--effort", "none"]
    )
    assert no_stream.stream is False
    assert no_stream.fps == 2.0
    assert no_stream.live is True
    assert no_stream.once == "hi"
    assert no_stream.effort == "none"

@pytest.mark.asyncio
async def test_timeline_rendering_and_summary_card(isolated_config: Path) -> None:
    driver = FakeDriver()
    model = ScriptedModel(
        [
            [
                'note "Checking settings button"',
                "click #1",
            ],
            [
                'done "Opened settings"',
            ],
        ]
    )
    app = SwoopApp(driver=driver, model=model, auto_confirm=True, stream_mode=False)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await _submit_prompt(app, pilot, "Open settings")
        await _wait_for_idle(app, pilot)

        blocks = list(app.query(TaskBlock))
        assert len(blocks) == 1
        block = blocks[0]
        assert block.task_text == "Open settings"
        assert block.ttfa_s is not None

        turns = list(block.query(TurnCard))
        assert len(turns) == 2
        assert turns[0].turn_number == 1
        assert turns[1].turn_number == 2
        assert not turns[0].active
        assert not turns[1].active

        body_text = str(turns[0].query_one(".turn-body", Static).render())
        assert "Checking settings button" in body_text
        assert "click #1" in body_text

        summary_widget = block.query_one(".task-summary", Static)
        assert summary_widget.has_class("visible")
        assert summary_widget.has_class("status-done")
        summary_text = str(summary_widget.render())
        assert "DONE" in summary_text
        assert "Opened settings" in summary_text
        assert "TTFA:" in summary_text
        assert "total:" in summary_text


@pytest.mark.asyncio
async def test_double_esc_hint_and_stop(isolated_config: Path) -> None:
    driver = FakeDriver()
    model = ScriptedModel(
        [
            ["wait 500", "wait 500", 'done "Too late"'],
        ],
        delay_s=0.35,
    )
    app = SwoopApp(driver=driver, model=model, auto_confirm=True, stream_mode=False)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await _submit_prompt(app, pilot, "Long running task")
        await asyncio.sleep(0.08)

        # First Esc shows transient hint
        await pilot.press("escape")
        await pilot.pause()
        hint = app.query_one("#hint-bar", Static)
        assert hint.has_class("visible")
        assert "Press Esc again to stop" in str(hint.render())

        # Second Esc within 1s stops agent
        await pilot.press("escape")
        await _wait_for_idle(app, pilot)

        blocks = list(app.query(TaskBlock))
        assert len(blocks) == 1
        summary = blocks[0].query_one(".task-summary", Static)
        assert summary.has_class("status-stopped")
        assert "STOPPED" in str(summary.render())


@pytest.mark.asyncio
async def test_sidebar_toggle_and_narrow_auto_hide(isolated_config: Path) -> None:
    driver = FakeDriver()
    model = ScriptedModel([["click #1", 'done "Clicked"']])
    app = SwoopApp(driver=driver, model=model, auto_confirm=True, stream_mode=False)

    # Wide terminal: hidden by default, Ctrl+B reveals it with telemetry & AX refs
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        sidebar = app.query_one("#sidebar", TelemetrySidebar)
        assert not sidebar.has_class("visible")

        await _submit_prompt(app, pilot, "Click settings")
        await _wait_for_idle(app, pilot)

        await pilot.press("ctrl+b")
        await pilot.pause()
        assert sidebar.has_class("visible")

        clocks_text = str(sidebar.query_one("#telemetry-clocks", Static).render())
        assert "obs" in clocks_text
        assert "net" in clocks_text
        assert "inf" in clocks_text
        assert "fb" in clocks_text

        context_text = str(sidebar.query_one("#telemetry-context", Static).render())
        assert "TestApp" in context_text
        assert "#1" in context_text
        assert "Settings" in context_text

        # Toggle back off
        await pilot.press("ctrl+b")
        await pilot.pause()
        assert not sidebar.has_class("visible")

    # Narrow terminal (< 100 cols): sidebar remains hidden even on Ctrl+B
    app_narrow = SwoopApp(driver=FakeDriver(), model=ScriptedModel([['done "ok"']]), stream_mode=False)
    async with app_narrow.run_test(size=(80, 30)) as pilot:
        await pilot.pause()
        sidebar = app_narrow.query_one("#sidebar", TelemetrySidebar)
        assert not sidebar.has_class("visible")
        await pilot.press("ctrl+b")
        await pilot.pause()
        assert not sidebar.has_class("visible")


@pytest.mark.asyncio
async def test_multiline_composer_and_history_navigation(isolated_config: Path) -> None:
    driver = FakeDriver()
    model = ScriptedModel([['done "first"'], ['done "second"']])
    app = SwoopApp(driver=driver, model=model, auto_confirm=True, stream_mode=False)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        composer = app.query_one("#task-input", PromptComposer)
        composer.focus()

        # Shift+Enter / Ctrl+J inserts newline without submitting
        composer.load_text("line1")
        composer.move_cursor(composer.document.end)
        await pilot.press("ctrl+j")
        await pilot.pause()
        assert "\n" in composer.text
        assert len(list(app.query(TaskBlock))) == 0

        # Submit two tasks
        await _submit_prompt(app, pilot, "first task")
        await _wait_for_idle(app, pilot)
        await _submit_prompt(app, pilot, "second task")
        await _wait_for_idle(app, pilot)

        assert load_history() == ["first task", "second task"]

        # Cycle Up / Down through history, preserving draft
        composer.focus()
        composer.load_text("my draft")
        composer.move_cursor((0, 0))
        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "second task"

        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "first task"

        await pilot.press("down")
        await pilot.pause()
        assert composer.text == "second task"

        await pilot.press("down")
        await pilot.pause()
        assert composer.text == "my draft"


@pytest.mark.asyncio
async def test_slash_commands(isolated_config: Path) -> None:
    driver = FakeDriver()
    model = ScriptedModel([['done "ok1"'], ['done "ok2"'], ['done "ok3"']])
    app = SwoopApp(driver=driver, model=model, auto_confirm=False, stream_mode=False)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()

        # /help renders command list and excludes /stream and /fps
        await _submit_prompt(app, pilot, "/help")
        notes = [str(w.render()) for w in app.query(".system-note")]
        help_text = "\n".join(notes)
        assert "/login" in help_text
        assert "/model" in help_text
        assert "/auto" in help_text
        assert "/history" in help_text
        assert "/stream" not in help_text
        assert "/fps" not in help_text

        # /stream and /fps are rejected as unknown
        await _submit_prompt(app, pilot, "/stream")
        notes = [str(w.render()) for w in app.query(".system-note")]
        assert any("Unknown command: /stream" in n for n in notes)

        # /auto on & off persist to config
        await _submit_prompt(app, pilot, "/auto on")
        assert app._auto_confirm is True
        assert load_config().auto_confirm is True
        await _submit_prompt(app, pilot, "/auto off")
        assert app._auto_confirm is False
        assert load_config().auto_confirm is False

        # Run a task to populate session & history
        await _submit_prompt(app, pilot, "task alpha")
        await _wait_for_idle(app, pilot)
        assert app._agent is not None
        assert app._agent.session_step_count == 1

        # /clear clears timeline widgets but keeps session memory
        await _submit_prompt(app, pilot, "/clear")
        assert len(list(app.query(TaskBlock))) == 0
        assert app._agent.session_step_count == 1

        # /rerun runs "task alpha" again
        await _submit_prompt(app, pilot, "/rerun")
        await _wait_for_idle(app, pilot)
        assert len(list(app.query(TaskBlock))) == 1
        assert app._agent.session_step_count == 2

        # /history lists tasks, /history 1 re-runs #1
        await _submit_prompt(app, pilot, "/history")
        notes = [str(w.render()) for w in app.query(".system-note")]
        assert any("task alpha" in n for n in notes)

        await _submit_prompt(app, pilot, "/history 1")
        await _wait_for_idle(app, pilot)
        assert app._agent.session_step_count == 3

        # /new resets session memory and adds divider
        await _submit_prompt(app, pilot, "/new")
        assert app._agent.session_step_count == 0
        assert len(list(app.query(".session-divider"))) == 1

        # /logout clears saved credentials
        save_credential(ProviderCredential(provider="openai", api_key="sk-test-123"))
        assert "openai" in load_auth()
        await _submit_prompt(app, pilot, "/logout openai")
        assert "openai" not in load_auth()


@pytest.mark.asyncio
async def test_login_modal_openai_and_hot_swap_preserves_session(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created_clients: list[ScriptedModel] = []

    def fake_create_model_client(**kwargs: Any) -> ScriptedModel:
        client = ScriptedModel([['done "after login"']], model_name=kwargs.get("model") or "gpt-5.4-mini")
        created_clients.append(client)
        return client

    monkeypatch.setattr("swoop.ui.create_model_client", fake_create_model_client)
    monkeypatch.setattr("swoop.ui.discover_github_oauth_token", lambda: None)

    driver = FakeDriver()
    initial_model = ScriptedModel([['done "before login"']], model_name="initial-model")
    app = SwoopApp(driver=driver, model=initial_model, auto_confirm=True, stream_mode=False)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await _submit_prompt(app, pilot, "first turn")
        await _wait_for_idle(app, pilot)
        assert app._agent is not None
        assert app._agent.session_step_count == 1

        # Open /login modal
        await _submit_prompt(app, pilot, "/login")
        assert isinstance(app.screen, LoginModal)

        modal = app.screen
        modal.query_one("#openai-key", Input).value = "sk-live-secret-999"
        modal.query_one("#openai-model", Input).value = "gpt-5.4"
        modal.query_one("#openai-save", Button).press()
        await pilot.pause()
        await asyncio.sleep(0.05)

        # Modal dismissed, credential & config persisted, model hot-swapped, session preserved
        assert not isinstance(app.screen, LoginModal)
        auth = load_auth()
        assert "openai" in auth
        assert auth["openai"].api_key == "sk-live-secret-999"
        assert load_config().provider == "openai"
        assert load_config().model == "gpt-5.4"
        assert len(created_clients) == 1
        assert app._agent.model is created_clients[0]
        assert app._agent.session_step_count == 1
        assert initial_model.closed is True


@pytest.mark.asyncio
async def test_login_modal_copilot_import_and_device_flow(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "swoop.ui.create_model_client",
        lambda **kw: ScriptedModel([['done "ok"']], model_name=kw.get("model") or "gpt-5.6-sol-fast"),
    )

    # 1. Test 1-click import when discover_github_oauth_token finds a token
    monkeypatch.setattr("swoop.ui.discover_github_oauth_token", lambda: "gho_existing_token_123456")
    app = SwoopApp(driver=FakeDriver(), model=ScriptedModel([['done "ok"']]), stream_mode=False)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await _submit_prompt(app, pilot, "/login")
        assert isinstance(app.screen, LoginModal)
        import_btn = app.screen.query_one("#copilot-import-btn", Button)
        assert import_btn.display is True
        import_btn.press()
        await pilot.pause()
        await asyncio.sleep(0.05)

        auth = load_auth()
        assert "copilot" in auth
        assert auth["copilot"].oauth_token == "gho_existing_token_123456"

    # 2. Test OAuth Device Flow
    monkeypatch.setattr("swoop.ui.discover_github_oauth_token", lambda: None)

    async def fake_start_device_flow(**kwargs: Any) -> DeviceCodeInfo:
        return DeviceCodeInfo(
            device_code="dev_123",
            user_code="ABCD-1234",
            verification_uri="https://github.com/login/device",
            expires_in=900,
            interval=1,
        )

    async def fake_poll_device_token(info: DeviceCodeInfo, **kwargs: Any) -> str:
        await asyncio.sleep(0.02)
        return "gho_device_flow_token_999"

    monkeypatch.setattr("swoop.ui.start_github_device_flow", fake_start_device_flow)
    monkeypatch.setattr("swoop.ui.poll_github_device_token", fake_poll_device_token)

    app2 = SwoopApp(driver=FakeDriver(), model=ScriptedModel([['done "ok"']]), stream_mode=False)
    async with app2.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await _submit_prompt(app2, pilot, "/login")
        assert isinstance(app2.screen, LoginModal)
        app2.screen.query_one("#copilot-device-btn", Button).press()
        await asyncio.sleep(0.1)
        await pilot.pause()

        assert not isinstance(app2.screen, LoginModal)
        auth = load_auth()
        assert auth["copilot"].oauth_token == "gho_device_flow_token_999"


@pytest.mark.asyncio
async def test_model_modal_and_direct_switch(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    swapped: list[str] = []

    def fake_create_model_client(**kwargs: Any) -> ScriptedModel:
        name = kwargs.get("model") or "default-model"
        swapped.append(name)
        return ScriptedModel([['done "ok"']], model_name=name)

    monkeypatch.setattr("swoop.ui.create_model_client", fake_create_model_client)

    app = SwoopApp(driver=FakeDriver(), model=ScriptedModel([['done "ok"']]), stream_mode=False)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()

        # Direct /model <name>
        await _submit_prompt(app, pilot, "/model gpt-5.4-mini")
        await asyncio.sleep(0.05)
        assert swapped[-1] == "gpt-5.4-mini"
        assert load_config().model == "gpt-5.4-mini"

        # /model without args opens ModelModal -> custom model input
        await _submit_prompt(app, pilot, "/model")
        assert isinstance(app.screen, ModelModal)
        opt_list = app.screen.query_one("#model-list", OptionList)
        assert opt_list.option_count > 0

        app.screen.query_one("#custom-model-input", Input).value = "my-custom-vlm"
        app.screen.query_one("#model-apply", Button).press()
        await pilot.pause()
        await asyncio.sleep(0.05)

        assert not isinstance(app.screen, ModelModal)
        assert swapped[-1] == "my-custom-vlm"
        assert load_config().model == "my-custom-vlm"


@pytest.mark.asyncio
async def test_confirm_flow_deny_allow_and_auto_session(isolated_config: Path) -> None:
    # Element #2 is "Delete Account", which triggers is_risky_command
    driver = FakeDriver()
    model = ScriptedModel(
        [
            ["click #2"],
            ['done "Cancelled after deny"'],
            ["click #2"],
            ['done "Deleted with auto-approve"'],
            ["click #2"],
            ['done "Deleted without prompt"'],
        ]
    )
    app = SwoopApp(driver=driver, model=model, auto_confirm=False, stream_mode=False)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()

        # 1. Deny via 'n'
        await _submit_prompt(app, pilot, "Delete account 1")
        for _ in range(50):
            if app._pending_confirm is not None:
                break
            await asyncio.sleep(0.02)
        assert app._pending_confirm is not None
        assert app.query_one("#confirm-bar").has_class("visible")

        await pilot.press("n")
        await _wait_for_idle(app, pilot)
        assert len(driver.executed) == 0

        # 2. Allow + Auto-approve session via 'a'
        await _submit_prompt(app, pilot, "Delete account 2")
        for _ in range(50):
            if app._pending_confirm is not None:
                break
            await asyncio.sleep(0.02)
        assert app._pending_confirm is not None

        await pilot.press("a")
        await _wait_for_idle(app, pilot)
        assert len(driver.executed) == 1
        assert app._auto_confirm is True

        # 3. Subsequent risky command runs without prompting
        await _submit_prompt(app, pilot, "Delete account 3")
        await _wait_for_idle(app, pilot)
        assert len(driver.executed) == 2


@pytest.mark.asyncio
async def test_onboarding_notice_when_no_credentials(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("swoop.ui.has_any_credentials", lambda: False)
    app = SwoopApp(driver=FakeDriver(), stream_mode=False)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        notes = [str(w.render()) for w in app.query(".system-note")]
        assert any("/login" in n for n in notes)


class BlockingModel:
    """Model whose stream() blocks indefinitely until cancelled."""

    def __init__(self, *, model_name: str = "blocking-model") -> None:
        self.model_name = model_name
        self.started = asyncio.Event()
        self.stream_cleaned_up = False
        self.closed = False
        self.closed_before_cleanup = False

    async def stream(
        self, messages: list[ModelMessage], *, max_tokens: int = 512
    ) -> AsyncIterator[str]:
        self.started.set()
        try:
            await asyncio.Event().wait()
            yield 'done "unreachable"\n'
        finally:
            self.stream_cleaned_up = True

    async def aclose(self) -> None:
        if self.started.is_set() and not self.stream_cleaned_up:
            self.closed_before_cleanup = True
        self.closed = True


@pytest.mark.asyncio
async def test_provider_switch_clears_previous_base_url(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_create_model_client(**kwargs: Any) -> ScriptedModel:
        calls.append(dict(kwargs))
        return ScriptedModel([['done "ok"']], model_name=kwargs.get("model") or "m")

    monkeypatch.setattr("swoop.ui.create_model_client", fake_create_model_client)
    monkeypatch.setattr("swoop.ui.discover_github_oauth_token", lambda: None)

    app = SwoopApp(
        driver=FakeDriver(),
        model=ScriptedModel([['done "init"']], model_name="init"),
        provider="openai-compat",
        base_url="https://custom.local/v1",
        stream_mode=False,
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert app._base_url == "https://custom.local/v1"

        # Switch from openai-compat -> openai via /login
        await _submit_prompt(app, pilot, "/login")
        assert isinstance(app.screen, LoginModal)
        app.screen.query_one("#openai-key", Input).value = "sk-openai-new"
        app.screen.query_one("#openai-model", Input).value = "gpt-5.4"
        app.screen.query_one("#openai-save", Button).press()
        await pilot.pause()
        await asyncio.sleep(0.05)

        assert len(calls) == 1
        assert calls[0]["provider"] == "openai"
        assert calls[0]["api_key"] == "sk-openai-new"
        assert calls[0]["base_url"] is None
        assert app._base_url is None
        assert load_config().base_url is None


@pytest.mark.asyncio
async def test_session_auto_confirm_does_not_persist_across_model_switch(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "swoop.ui.create_model_client",
        lambda **kw: ScriptedModel([['done "ok"']], model_name=kw.get("model") or "gpt-5.4"),
    )
    driver = FakeDriver()
    model = ScriptedModel([["click #2"], ['done "approved"']])
    app = SwoopApp(driver=driver, model=model, auto_confirm=False, stream_mode=False)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await _submit_prompt(app, pilot, "Delete account")
        for _ in range(50):
            if app._pending_confirm is not None:
                break
            await asyncio.sleep(0.02)
        assert app._pending_confirm is not None

        # Press [A] for session-only auto-approve
        await pilot.press("a")
        await _wait_for_idle(app, pilot)
        assert app._auto_confirm is True
        assert app._session_auto_confirm is True
        assert app._persisted_auto_confirm is False
        assert load_config().auto_confirm is False

        # Even after /model persists config, auto_confirm MUST remain False in config.json
        await _submit_prompt(app, pilot, "/model gpt-5.4")
        await asyncio.sleep(0.05)
        assert load_config().model == "gpt-5.4"
        assert load_config().auto_confirm is False


@pytest.mark.asyncio
async def test_blocked_stream_double_esc_stops_and_reenables_composer(
    isolated_config: Path,
) -> None:
    driver = FakeDriver()
    model = BlockingModel()
    app = SwoopApp(driver=driver, model=model, auto_confirm=True, stream_mode=False)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await _submit_prompt(app, pilot, "Hang forever")
        await asyncio.wait_for(model.started.wait(), timeout=2.0)

        # First Esc shows hint, second Esc cancels blocked stream immediately
        await pilot.press("escape")
        await pilot.pause()
        assert app.query_one("#hint-bar", Static).has_class("visible")

        await pilot.press("escape")
        await _wait_for_idle(app, pilot, timeout=2.0)

        assert model.stream_cleaned_up is True
        composer = app.query_one("#task-input", PromptComposer)
        assert composer.disabled is False
        blocks = list(app.query(TaskBlock))
        assert len(blocks) == 1
        assert blocks[0].query_one(".task-summary", Static).has_class("status-stopped")


@pytest.mark.asyncio
async def test_mid_run_unmount_joins_task_before_closing_resources(
    isolated_config: Path,
) -> None:
    driver = FakeDriver()
    model = BlockingModel()
    app = SwoopApp(driver=driver, model=model, auto_confirm=True, stream_mode=False)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await _submit_prompt(app, pilot, "Blocked while exiting")
        await asyncio.wait_for(model.started.wait(), timeout=2.0)
        # Exit context manager mid-run without stopping first

    assert model.stream_cleaned_up is True
    assert model.closed is True
    assert model.closed_before_cleanup is False
    assert driver.closed is True


@pytest.mark.asyncio
async def test_logout_retires_active_model_client(isolated_config: Path) -> None:
    save_credential(ProviderCredential(provider="openai", api_key="sk-secret"))
    driver = FakeDriver()
    model = ScriptedModel([['done "ok"']], model_name="gpt-5.4")
    app = SwoopApp(
        driver=driver,
        model=model,
        provider="openai",
        auto_confirm=True,
        stream_mode=False,
    )

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert app._model_client is model
        assert app._agent is not None

        await _submit_prompt(app, pilot, "/logout openai")
        await pilot.pause()

        assert "openai" not in load_auth()
        assert model.closed is True
        assert app._model_client is None
        assert app._agent is None


@pytest.mark.asyncio
async def test_literal_markup_rendering_and_no_token_leak(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_token = "gho_PREFIX1234567890SUFFIX"
    monkeypatch.setattr("swoop.ui.discover_github_oauth_token", lambda: secret_token)

    driver = FakeDriver()
    model = ScriptedModel([['note "literal [RED] and [ red] tags"', 'done "ok [RED]"']])
    app = SwoopApp(driver=driver, model=model, auto_confirm=True, stream_mode=False)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()

        # /help must preserve literal [provider], [name], [on|off], [N]
        await _submit_prompt(app, pilot, "/help")
        help_text = "\n".join(str(w.render()) for w in app.query(".system-note"))
        assert "[provider]" in help_text
        assert "[name]" in help_text
        assert "[on|off]" in help_text
        assert "[N]" in help_text

        # Untrusted dynamic text with [RED] / [ red] must render literally
        await _submit_prompt(app, pilot, "Task with [RED] and [ red]")
        await _wait_for_idle(app, pilot)
        block = list(app.query(TaskBlock))[0]
        assert "[RED]" in str(block.query_one(".task-prompt", Static).render())
        assert "[ red]" in str(block.query_one(".task-prompt", Static).render())
        turn_body = str(list(block.query(TurnCard))[0].query_one(".turn-body", Static).render())
        assert "[RED]" in turn_body
        assert "[ red]" in turn_body

        # LoginModal must NOT expose raw prefix/suffix of discovered GitHub token
        await _submit_prompt(app, pilot, "/login")
        assert isinstance(app.screen, LoginModal)
        status_text = str(app.screen.query_one("#copilot-status", Static).render())
        assert "gho_" not in status_text
        assert "PREFIX" not in status_text
        assert "SUFFIX" not in status_text


@pytest.mark.asyncio
async def test_config_precedence_stream_mode_effort_and_provider_scoping(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_config(
        SwoopConfig(
            provider="openai-compat",
            model="custom-model",
            base_url="https://compat.local/v1",
            reasoning_effort="high",
            auto_confirm=False,
            stream_mode=False,
        )
    )

    # 1. Omitted stream_mode respects saved stream_mode=False
    app1 = SwoopApp(driver=FakeDriver(), model=ScriptedModel([['done "ok"']]))
    async with app1.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert app1._stream_mode is False
        assert app1._effort == "high"

    # 2. Explicit effort="none" overrides saved "high", and explicit provider="openai"
    #    does NOT inherit openai-compat's saved base_url or model
    app2 = SwoopApp(
        driver=FakeDriver(),
        model=ScriptedModel([['done "ok"']]),
        provider="openai",
        effort="none",
    )
    async with app2.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert app2._effort == "none"
        assert app2._provider == "openai"
        assert app2._base_url is None
        assert app2._model_arg is None


@pytest.mark.asyncio
async def test_model_switch_without_cli_base_url_passes_none(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_config(
        SwoopConfig(
            provider="openai-compat",
            model="m1",
            base_url="https://old-endpoint.local/v1",
        )
    )
    save_credential(
        ProviderCredential(
            provider="openai-compat",
            base_url="https://new-endpoint.local/v1",
            api_key="sk-new",
            model="m1",
        )
    )
    calls: list[dict[str, Any]] = []

    def fake_create_model_client(**kwargs: Any) -> ScriptedModel:
        calls.append(dict(kwargs))
        return ScriptedModel([['done "ok"']], model_name=kwargs.get("model") or "m")

    monkeypatch.setattr("swoop.ui.create_model_client", fake_create_model_client)

    app = SwoopApp(driver=FakeDriver(), stream_mode=False)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert calls[0]["base_url"] is None

        await _submit_prompt(app, pilot, "/model m2")
        await asyncio.sleep(0.05)
        assert calls[-1]["model"] == "m2"
        assert calls[-1]["base_url"] is None


@pytest.mark.asyncio
async def test_stop_before_agent_run_prevents_model_call(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    driver = FakeDriver()
    model = ScriptedModel([['done "should not run"']])
    app = SwoopApp(driver=driver, model=model, auto_confirm=True, stream_mode=False)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        timeline = app.query_one("#timeline")
        orig_mount = timeline.mount
        mount_entered = asyncio.Event()
        release_mount = asyncio.Event()

        def gated_mount(*widgets: Any, **kwargs: Any) -> Any:
            awaitable = orig_mount(*widgets, **kwargs)

            async def _wait_and_mount() -> Any:
                mount_entered.set()
                await release_mount.wait()
                return await awaitable

            return _wait_and_mount()

        monkeypatch.setattr(timeline, "mount", gated_mount)

        await _submit_prompt(app, pilot, "Stop before start")
        await asyncio.wait_for(mount_entered.wait(), timeout=2.0)

        # Stop while mount is still pending (before agent.run() begins)
        app._stop_agent()
        release_mount.set()
        await _wait_for_idle(app, pilot, timeout=2.0)

        assert len(model.calls) == 0
        blocks = list(app.query(TaskBlock))
        assert len(blocks) == 1
        assert blocks[0].query_one(".task-summary", Static).has_class("status-stopped")


@pytest.mark.asyncio
async def test_unmount_waits_for_slow_stream_cleanup_before_closing_client(
    isolated_config: Path,
) -> None:
    class SlowCleanupModel(BlockingModel):
        async def stream(
            self, messages: list[ModelMessage], *, max_tokens: int = 512
        ) -> AsyncIterator[str]:
            self.started.set()
            try:
                await asyncio.Event().wait()
                yield 'done "unreachable"\n'
            finally:
                await asyncio.sleep(1.2)
                self.stream_cleaned_up = True

    driver = FakeDriver()
    model = SlowCleanupModel()
    app = SwoopApp(driver=driver, model=model, auto_confirm=True, stream_mode=False)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await _submit_prompt(app, pilot, "Slow cleanup")
        await asyncio.wait_for(model.started.wait(), timeout=2.0)

    assert model.stream_cleaned_up is True
    assert model.closed is True
    assert model.closed_before_cleanup is False


@pytest.mark.asyncio
async def test_logout_canonicalizes_provider_alias(isolated_config: Path) -> None:
    save_credential(ProviderCredential(provider="copilot", oauth_token="gho_tok"))
    model = ScriptedModel([['done "ok"']], model_name="gpt-5.6-sol-fast")
    app = SwoopApp(
        driver=FakeDriver(),
        model=model,
        provider="github-copilot",
        auto_confirm=True,
        stream_mode=False,
    )

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await _submit_prompt(app, pilot, "/logout copilot")
        await pilot.pause()
        assert "copilot" not in load_auth()
        assert model.closed is True
        assert app._model_client is None
        assert app._agent is None


@pytest.mark.asyncio
async def test_new_and_reset_clear_session_auto_confirm_only(
    isolated_config: Path,
) -> None:
    driver = FakeDriver()
    model = ScriptedModel([["click #2"], ['done "approved"']])
    app = SwoopApp(driver=driver, model=model, auto_confirm=False, stream_mode=False)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await _submit_prompt(app, pilot, "Delete account")
        for _ in range(50):
            if app._pending_confirm is not None:
                break
            await asyncio.sleep(0.02)
        await pilot.press("a")
        await _wait_for_idle(app, pilot)
        assert app._session_auto_confirm is True
        assert app._agent is not None and app._agent.on_confirm is None

        # /new resets session override and restores on_confirm
        await _submit_prompt(app, pilot, "/new")
        await pilot.pause()
        assert app._session_auto_confirm is False
        assert app._auto_confirm is False
        assert app._agent.on_confirm is not None

        # Persisted /auto on survives /reset
        await _submit_prompt(app, pilot, "/auto on")
        await _submit_prompt(app, pilot, "/reset")
        assert app._persisted_auto_confirm is True
        assert app._auto_confirm is True
        assert app._agent.on_confirm is None


@pytest.mark.asyncio
async def test_run_once_forwards_omitted_vs_explicit_effort(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from swoop.ui import _run_once

    captured: list[dict[str, Any]] = []

    def fake_create_model_client(**kwargs: Any) -> ScriptedModel:
        captured.append(dict(kwargs))
        return ScriptedModel([['done "ok"']], model_name="m")

    monkeypatch.setattr("swoop.ui.DesktopDriver", FakeDriver)
    monkeypatch.setattr("swoop.ui.create_model_client", fake_create_model_client)

    parser = _build_parser()
    await _run_once(parser.parse_args(["--once", "task 1", "--no-stream"]))
    assert captured[-1]["reasoning_effort"] is None

    await _run_once(parser.parse_args(["--once", "task 2", "--no-stream", "--effort", "none"]))
    assert captured[-1]["reasoning_effort"] == "none"


@pytest.mark.asyncio
async def test_same_provider_login_clears_cli_base_url(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_create_model_client(**kwargs: Any) -> ScriptedModel:
        calls.append(dict(kwargs))
        return ScriptedModel([['done "ok"']], model_name=kwargs.get("model") or "m")

    monkeypatch.setattr("swoop.ui.create_model_client", fake_create_model_client)
    monkeypatch.setattr("swoop.ui.discover_github_oauth_token", lambda: None)

    app = SwoopApp(
        driver=FakeDriver(),
        model=ScriptedModel([['done "init"']], model_name="init"),
        provider="openai",
        base_url="https://cli-proxy.local/v1",
        stream_mode=False,
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert app._cli_base_url == "https://cli-proxy.local/v1"

        # Re-login to the SAME provider ("openai") -> must clear _cli_base_url
        await _submit_prompt(app, pilot, "/login")
        assert isinstance(app.screen, LoginModal)
        app.screen.query_one("#openai-key", Input).value = "sk-fresh-key"
        app.screen.query_one("#openai-model", Input).value = "gpt-5.4"
        app.screen.query_one("#openai-save", Button).press()
        await pilot.pause()
        await asyncio.sleep(0.05)

        assert app._cli_base_url is None
        assert calls[-1]["provider"] == "openai"
        assert calls[-1]["base_url"] is None

        # Subsequent /model switch must also pass base_url=None (not old CLI URL)
        await _submit_prompt(app, pilot, "/model gpt-5.4-mini")
        await asyncio.sleep(0.05)
        assert calls[-1]["model"] == "gpt-5.4-mini"
        assert calls[-1]["base_url"] is None


def test_cli_parser_overlay_and_takeover_flags() -> None:
    parser = _build_parser()
    default_args = parser.parse_args([])
    assert default_args.no_overlay is False
    assert default_args.no_takeover is False

    disabled_args = parser.parse_args(["--no-overlay", "--no-takeover"])
    assert disabled_args.no_overlay is True
    assert disabled_args.no_takeover is True


@pytest.mark.asyncio
async def test_slash_overlay_and_takeover_commands(isolated_config: Path) -> None:
    app = SwoopApp(
        driver=FakeDriver(),
        model=ScriptedModel([['done "ok"']]),
        stream_mode=False,
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert app._overlay_enabled is True
        assert app._takeover_enabled is True

        await _submit_prompt(app, pilot, "/overlay off")
        assert app._overlay_enabled is False
        assert app._overlay.enabled is False
        assert app._agent is not None and app._agent.overlay is app._overlay

        await _submit_prompt(app, pilot, "/overlay on")
        assert app._overlay_enabled is True
        assert app._overlay.enabled is True

        await _submit_prompt(app, pilot, "/overlay")
        assert app._overlay_enabled is False

        await _submit_prompt(app, pilot, "/takeover off")
        assert app._takeover_enabled is False
        assert app._agent is not None and app._agent.interrupt_monitor is app._interrupt_monitor

        await _submit_prompt(app, pilot, "/takeover on")
        assert app._takeover_enabled is True

        await _submit_prompt(app, pilot, "/takeover")
        assert app._takeover_enabled is False


@pytest.mark.asyncio
async def test_slash_voice_graceful_unavailable_hint(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from swoop.voice import VoiceUnavailableError

    def fake_import_sd() -> Any:
        raise VoiceUnavailableError("missing sounddevice")

    monkeypatch.setattr("swoop.ui._import_sounddevice", fake_import_sd)

    app = SwoopApp(
        driver=FakeDriver(),
        model=ScriptedModel([['done "ok"']]),
        stream_mode=False,
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await _submit_prompt(app, pilot, "/voice")
        await pilot.pause()
        notes = [str(w.render()) for w in app.query(".system-note")]
        assert any("pip install 'swoop[voice]'" in n for n in notes)


@pytest.mark.asyncio
async def test_unmount_stops_overlay_and_interrupt_monitor(isolated_config: Path) -> None:
    stopped: list[str] = []
    app = SwoopApp(
        driver=FakeDriver(),
        model=ScriptedModel([['done "ok"']]),
        stream_mode=False,
    )
    orig_overlay_stop = app._overlay.stop
    orig_monitor_stop = app._interrupt_monitor.stop

    def track_overlay_stop() -> None:
        stopped.append("overlay")
        orig_overlay_stop()

    def track_monitor_stop() -> None:
        stopped.append("monitor")
        orig_monitor_stop()

    app._overlay.stop = track_overlay_stop  # type: ignore[method-assign]
    app._interrupt_monitor.stop = track_monitor_stop  # type: ignore[method-assign]

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()

    assert "overlay" in stopped
    assert "monitor" in stopped


@pytest.mark.asyncio
async def test_global_interrupt_callback_is_nonblocking_and_run_scoped(
    isolated_config: Path,
) -> None:
    import threading

    app = SwoopApp(
        driver=FakeDriver(),
        model=ScriptedModel([['done "ok"']], delay_s=0.05),
        stream_mode=False,
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        # Stale generation must be ignored
        stale_gen = app._run_generation
        app._run_generation += 1
        app._apply_global_interrupt_ui(stale_gen)
        assert app._stop_requested is False

        # Calling _on_global_interrupt from a background OS-hook thread must return immediately
        # without blocking on call_from_thread
        done = threading.Event()

        def hook_thread() -> None:
            app._on_global_interrupt("mouse_takeover")
            done.set()

        t = threading.Thread(target=hook_thread, daemon=True)
        t.start()
        assert done.wait(timeout=1.0) is True
        t.join(timeout=1.0)


@pytest.mark.asyncio
async def test_voice_transcription_runs_in_cancellable_task_and_cancels_on_unmount(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_credential(ProviderCredential(provider="openai", api_key="sk-voice"))
    started = asyncio.Event()
    cancelled = False

    class FakeRecorder:
        def __init__(self) -> None:
            self.is_recording = False

        def start(self) -> None:
            self.is_recording = True

        def stop(self) -> bytes:
            self.is_recording = False
            return b"RIFFfakewav"

    async def slow_transcribe(*_args: Any, **_kwargs: Any) -> str:
        nonlocal cancelled
        started.set()
        try:
            await asyncio.Event().wait()
            return "never"
        except asyncio.CancelledError:
            cancelled = True
            raise

    monkeypatch.setattr("swoop.ui._import_sounddevice", lambda: object())
    monkeypatch.setattr("swoop.ui.VoiceRecorder", FakeRecorder)
    monkeypatch.setattr("swoop.ui.transcribe_audio", slow_transcribe)

    app = SwoopApp(
        driver=FakeDriver(),
        model=ScriptedModel([['done "ok"']]),
        stream_mode=False,
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await _submit_prompt(app, pilot, "/voice")
        assert app._voice_recorder is not None and app._voice_recorder.is_recording is True
        # Stopping /voice must return immediately (non-blocking) while transcription runs in _voice_task
        await _submit_prompt(app, pilot, "/voice")
        await asyncio.wait_for(started.wait(), timeout=2.0)
        assert app._voice_task is not None and not app._voice_task.done()
        assert app._voice_transcribing is True

    # Exiting run_test triggers on_unmount, cancelling the in-flight transcription task cleanly
    assert cancelled is True


@pytest.mark.asyncio
async def test_slash_overlay_reports_unavailable_reason(
    monkeypatch: pytest.MonkeyPatch,
    isolated_config: Path,
) -> None:
    """Regression (Blocker 5): /overlay on shows install hint when overlay is unavailable."""
    from swoop.overlay import MACOS_OVERLAY_INSTALL_HINT, ScreenOverlay

    monkeypatch.setattr(
        ScreenOverlay,
        "unavailable_reason",
        property(lambda self: MACOS_OVERLAY_INSTALL_HINT),
    )
    app = SwoopApp(
        driver=FakeDriver(),
        model=ScriptedModel([['done "ok"\n']]),
        overlay_enabled=False,
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await _submit_prompt(app, pilot, "/overlay on")
        notes = [str(w.render()) for w in app.query(".system-note")]
        assert any(
            "Overlay unavailable:" in n and "swoop[macos-overlay]" in n for n in notes
        )
        assert not any("Screen overlay: ON" in n for n in notes)


@pytest.mark.asyncio
async def test_mount_surfaces_overlay_unavailable_reason_once(
    monkeypatch: pytest.MonkeyPatch,
    isolated_config: Path,
) -> None:
    """Regression (v3 Warning 1): default-enabled overlay surfaces install hint on mount when unavailable."""
    from swoop.overlay import MACOS_OVERLAY_INSTALL_HINT, ScreenOverlay

    monkeypatch.setattr(
        ScreenOverlay,
        "unavailable_reason",
        property(lambda self: MACOS_OVERLAY_INSTALL_HINT),
    )
    app = SwoopApp(
        driver=FakeDriver(),
        model=ScriptedModel([['done "ok"\n']]),
        overlay_enabled=True,
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        notes = [str(w.render()) for w in app.query(".system-note")]
        matching = [
            n for n in notes if "Overlay unavailable:" in n and "swoop[macos-overlay]" in n
        ]
        assert len(matching) == 1


@pytest.mark.asyncio
async def test_stale_expected_gen_global_interrupt_does_not_affect_run2(
    isolated_config: Path,
) -> None:
    """Regression (v6 Blocker): delayed _on_global_interrupt(expected_gen=1) during run 2 must be ignored."""
    import contextlib

    app = SwoopApp(
        driver=FakeDriver(),
        model=ScriptedModel([['done "ok"\n']]),
        stream_mode=False,
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        loop = asyncio.get_running_loop()
        app._run_generation = 2
        app._stop_requested = False
        pending: asyncio.Future[bool] = loop.create_future()
        app._pending_confirm = pending
        dummy_run = asyncio.create_task(asyncio.sleep(10))
        app._run_task = dummy_run
        try:
            app._on_global_interrupt("mouse_takeover", expected_gen=1)
            await pilot.pause()
            assert pending.done() is False
            assert app._stop_requested is False
            assert app._agent is not None
            assert app._agent._stop_event.is_set() is False
        finally:
            app._pending_confirm = None
            dummy_run.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await dummy_run
            app._run_task = None
