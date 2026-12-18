from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import Any, AsyncIterator

from PIL import Image
from prompt_toolkit.document import Document
import pytest
from rich.console import Console

from swoop.auth import (
    DeviceCodeInfo,
    ProviderCredential,
    SwoopConfig,
    load_auth,
    load_config,
    save_config,
    save_credential,
)
from swoop.tui.completer import SlashCompleter
from swoop.tui.osc import format_osc_7501
from swoop.types import (
    ActionOutcome,
    Command,
    DesktopSnapshot,
    ElementInfo,
    ScreenFrame,
    WindowInfo,
)
from swoop.ui import SwoopApp, _build_parser, _run_once


def _make_jpeg(rgb: tuple[int, int, int] = (20, 40, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=rgb).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


class FakeDriver:
    def __init__(self, *, elements: list[ElementInfo] | None = None) -> None:
        self.started = False
        self.closed = False
        self.executed: list[Command] = []
        self._elements = elements or [
            ElementInfo(ref=1, role="button", name="Continue", x=100, y=100, width=80, height=30),
            ElementInfo(ref=2, role="button", name="Delete Account", x=200, y=100, width=100, height=30),
        ]

    async def start(self) -> None:
        self.started = True

    async def close(self) -> None:
        self.closed = True

    async def capture_frame(self) -> ScreenFrame:
        return ScreenFrame(
            jpeg_bytes=_make_jpeg(),
            width=1280,
            height=800,
            scale_factor=2.0,
        )

    async def snapshot(self, *, include_elements: bool = True) -> DesktopSnapshot:
        frame = await self.capture_frame()
        return await self.snapshot_from_frame(frame, include_elements=include_elements)

    async def snapshot_from_frame(
        self, frame: ScreenFrame, *, include_elements: bool = True
    ) -> DesktopSnapshot:
        return DesktopSnapshot(
            frame=frame,
            active_window=WindowInfo(pid=1, window_id=10, app_name="TestApp", title="Main"),
            windows=[WindowInfo(pid=1, window_id=10, app_name="TestApp", title="Main")],
            elements=list(self._elements) if include_elements else [],
        )

    async def execute(self, cmd: Command, snapshot: DesktopSnapshot | None = None) -> ActionOutcome:
        self.executed.append(cmd)
        return ActionOutcome(command=cmd, ok=True, via="ax", detail=f"executed {cmd.verb}")


class ScriptedModel:
    def __init__(
        self,
        turns: list[str],
        *,
        model_name: str = "fake-model",
        delay_s: float = 0.0,
    ) -> None:
        self.model_name = model_name
        self._turns = list(turns)
        self._delay_s = delay_s
        self.calls = 0
        self.closed = False
        self.seen_messages: list[list[str]] = []

    async def stream(self, messages: list[Any]) -> AsyncIterator[str]:
        idx = min(self.calls, len(self._turns) - 1)
        self.calls += 1
        self.seen_messages.append([m.text for m in messages])
        text = self._turns[idx]
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        yield text

    async def aclose(self) -> None:
        self.closed = True


class BlockingModel:
    """Model whose stream() blocks indefinitely until cancelled."""

    def __init__(self, *, model_name: str = "blocking-model") -> None:
        self.model_name = model_name
        self.started = asyncio.Event()
        self.closed = False
        self.closed_while_running = False
        self._in_stream = False

    async def stream(self, messages: list[Any]) -> AsyncIterator[str]:
        self._in_stream = True
        self.started.set()
        try:
            await asyncio.sleep(60)
            yield ""
        finally:
            self._in_stream = False

    async def aclose(self) -> None:
        if self._in_stream:
            self.closed_while_running = True
        self.closed = True


@pytest.fixture
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cfg_dir = tmp_path / "swoop_cfg"
    monkeypatch.setenv("SWOOP_CONFIG_DIR", str(cfg_dir))
    for var in (
        "GITHUB_COPILOT_TOKEN",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_BASE_URL",
    ):
        monkeypatch.delenv(var, raising=False)
    return cfg_dir


def _make_console() -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    return Console(file=buf, force_terminal=False, width=120, highlight=False), buf


def _make_app(
    *,
    osc_stream: io.StringIO | None = None,
    **kwargs: Any,
) -> tuple[SwoopApp, io.StringIO]:
    console, buf = _make_console()
    kwargs.setdefault("headless", True)
    kwargs.setdefault("stream_mode", False)
    app = SwoopApp(console=console, osc_stream=osc_stream, **kwargs)
    return app, buf


async def _wait_for_idle(app: SwoopApp, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if not app.is_running and not app.queued_tasks:
            await asyncio.sleep(0.02)
            if not app.is_running and not app.queued_tasks:
                return
        await asyncio.sleep(0.02)
    raise TimeoutError("Agent task did not finish in time")


def test_cli_parser_defaults() -> None:
    parser = _build_parser()
    args = parser.parse_args([])
    assert args.provider is None
    assert args.model is None
    assert args.base_url is None
    assert args.effort is None
    assert args.auto_confirm is None
    assert args.no_stream is None
    assert args.fps == 4.0
    assert args.once is None
    assert args.smoke is False

    no_stream = parser.parse_args(["--no-stream", "--provider", "openai", "--effort", "none"])
    assert no_stream.no_stream is True
    assert no_stream.provider == "openai"
    assert no_stream.effort == "none"


def test_cli_parser_overlay_and_takeover_flags() -> None:
    parser = _build_parser()
    defaults = parser.parse_args([])
    assert defaults.no_overlay is False
    assert defaults.no_takeover is False

    disabled = parser.parse_args(["--no-overlay", "--no-takeover"])
    assert disabled.no_overlay is True
    assert disabled.no_takeover is True


def test_slash_completer_commands_and_subargs() -> None:
    completer = SlashCompleter()

    # Bare slash lists all commands
    all_cmds = [c.text for c in completer.get_completions(Document("/"), None)]
    assert "/login" in all_cmds
    assert "/model" in all_cmds
    assert "/steer" in all_cmds
    assert "/telemetry" in all_cmds

    # Prefix filtering
    mo_cmds = [c.text for c in completer.get_completions(Document("/mo"), None)]
    assert mo_cmds == ["/model"]

    # Boolean sub-args
    auto_args = [c.text for c in completer.get_completions(Document("/auto "), None)]
    assert auto_args == ["on", "off"]

    # Model sub-arg filtering
    model_args = [c.text for c in completer.get_completions(Document("/model gpt-5.4"), None)]
    assert any("gpt-5.4" in m for m in model_args)

    # Non-slash text yields nothing
    assert list(completer.get_completions(Document("open safari"), None)) == []


@pytest.mark.asyncio
async def test_primary_screen_stream_and_osc_7501(isolated_config: Path) -> None:
    osc_buf = io.StringIO()
    driver = FakeDriver()
    model = ScriptedModel(
        [
            "note clicking continue\nclick #1\n",
            'done "Clicked Continue"\n',
        ]
    )
    app, _buf = _make_app(driver=driver, model=model, osc_stream=osc_buf)

    async with app.lifecycle():
        await app.submit_input("Click the Continue button")
        await _wait_for_idle(app)

        joined = "\n".join(app.transcript)
        assert "❯ Click the Continue button" in joined
        assert "note clicking continue" in joined
        assert "● click #1" in joined
        assert "DONE" in joined
        assert "Clicked Continue" in joined
        assert "TTFA:" in joined
        assert "total:" in joined

        # OSC 7501 transitions: idle -> working -> done
        osc_out = osc_buf.getvalue()
        assert format_osc_7501("idle") in osc_out
        assert format_osc_7501("working") in osc_out
        assert format_osc_7501("done") in osc_out


@pytest.mark.asyncio
async def test_telemetry_dump_via_slash_command(isolated_config: Path) -> None:
    driver = FakeDriver()
    model = ScriptedModel(["click #1\n", 'done "ok"\n'])
    app, _buf = _make_app(driver=driver, model=model)

    async with app.lifecycle():
        await app.submit_input("Do work")
        await _wait_for_idle(app)

        await app.submit_input("/telemetry")
        joined = "\n".join(app.transcript)
        assert "Telemetry & Context" in joined
        assert "TestApp — Main" in joined
        assert "#1" in joined
        assert "Continue" in joined


@pytest.mark.asyncio
async def test_double_esc_hint_and_stop(isolated_config: Path) -> None:
    driver = FakeDriver()
    model = ScriptedModel(["wait 50\n"] * 5, delay_s=0.15)
    app, _buf = _make_app(driver=driver, model=model)

    async with app.lifecycle():
        await app.submit_input("Slow task")
        await asyncio.sleep(0.04)

        app.handle_escape()
        assert app._esc_hint_visible is True

        app.handle_escape()
        await _wait_for_idle(app)
        assert app._esc_hint_visible is False
        assert any("STOPPED" in line for line in app.transcript)


@pytest.mark.asyncio
async def test_queue_and_live_steer_while_running(isolated_config: Path) -> None:
    driver = FakeDriver()
    turn1_started = asyncio.Event()
    allow_turn1_finish = asyncio.Event()

    class CoordinatedModel:
        def __init__(self) -> None:
            self.model_name = "coord-model"
            self.calls = 0
            self.seen_messages: list[list[str]] = []

        async def stream(self, messages: list[Any]) -> AsyncIterator[str]:
            self.calls += 1
            self.seen_messages.append([m.text for m in messages])
            if self.calls == 1:
                turn1_started.set()
                await allow_turn1_finish.wait()
                yield "click #1\n"
            elif self.calls == 2:
                yield 'done "first finished with steer"\n'
            else:
                yield 'done "queued task finished"\n'

        async def aclose(self) -> None:
            pass

    model = CoordinatedModel()
    app, _buf = _make_app(driver=driver, model=model)

    async with app.lifecycle():
        await app.submit_input("First task")
        await asyncio.wait_for(turn1_started.wait(), timeout=2.0)

        # Live steer during running task
        await app.submit_input("/steer Focus on Dark mode")
        # Queue follow-up task while running
        await app.submit_input("Second queued task")
        assert app.queued_tasks == ["Second queued task"]

        allow_turn1_finish.set()
        await _wait_for_idle(app)

        # Verify steer reached turn 2 of task 1
        assert len(model.seen_messages) == 3
        assert any("Focus on Dark mode" in t for t in model.seen_messages[1])
        # Verify queued task 2 auto-ran after task 1 finished
        assert any("queued task finished" in line for line in app.transcript)


@pytest.mark.asyncio
async def test_queue_cleared_on_stop(isolated_config: Path) -> None:
    driver = FakeDriver()
    model = BlockingModel()
    app, _buf = _make_app(driver=driver, model=model)

    async with app.lifecycle():
        await app.submit_input("Blocking task")
        await asyncio.wait_for(model.started.wait(), timeout=2.0)

        await app.submit_input("Queued follow-up")
        assert app.queued_tasks == ["Queued follow-up"]

        app.handle_escape()
        app.handle_escape()
        await _wait_for_idle(app)

        assert app.queued_tasks == []
        assert any("Cleared 1 queued task(s)" in line for line in app.transcript)


@pytest.mark.asyncio
async def test_multiline_composer_and_history_navigation(isolated_config: Path) -> None:
    driver = FakeDriver()
    model = ScriptedModel(['done "ok"\n'])
    app, _buf = _make_app(driver=driver, model=model)

    async with app.lifecycle():
        await app.submit_input("first task")
        await _wait_for_idle(app)
        await app.submit_input("second task")
        await _wait_for_idle(app)

        app._input_buffer.text = "my draft"
        app._input_buffer.cursor_position = 0

        assert app.history_up() is True
        assert app._input_buffer.text == "second task"
        assert app.history_up() is True
        assert app._input_buffer.text == "first task"
        assert app.history_down() is True
        assert app._input_buffer.text == "second task"
        assert app.history_down() is True
        assert app._input_buffer.text == "my draft"


@pytest.mark.asyncio
async def test_slash_commands(isolated_config: Path) -> None:
    save_credential(ProviderCredential(provider="openai", api_key="sk-test"))
    driver = FakeDriver()
    model = ScriptedModel(['done "done!"\n'])
    app, _buf = _make_app(driver=driver, model=model)

    async with app.lifecycle():
        await app.submit_input("/help")
        assert any("/login" in n for n in app.transcript)

        await app.submit_input("/auto on")
        assert app._auto_confirm is True
        assert load_config().auto_confirm is True

        await app.submit_input("/auto off")
        assert app._auto_confirm is False
        assert load_config().auto_confirm is False

        await app.submit_input("Task A")
        await _wait_for_idle(app)
        assert app._agent is not None
        assert app._agent.session_step_count == 1

        await app.submit_input("/rerun")
        await _wait_for_idle(app)
        assert app._agent.session_step_count == 2

        await app.submit_input("/history")
        assert any("Task A" in n for n in app.transcript)

        await app.submit_input("/new")
        assert app._agent.session_step_count == 0
        assert any("new session" in n for n in app.transcript)

        await app.submit_input("/clear")
        assert any("Screen cleared" in n for n in app.transcript)

        await app.submit_input("/logout openai")
        assert "openai" not in load_auth()


@pytest.mark.asyncio
async def test_login_wizard_openai_and_hot_swap_preserves_session(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created_clients: list[ScriptedModel] = []

    def fake_create_client(**kwargs: Any) -> ScriptedModel:
        client = ScriptedModel(['done "ok"\n'], model_name=kwargs.get("model") or "gpt-5.4-mini")
        created_clients.append(client)
        return client

    monkeypatch.setattr("swoop.tui.app.create_model_client", fake_create_client)

    driver = FakeDriver()
    initial_model = ScriptedModel(['done "step1"\n'], model_name="initial-model")
    app, _buf = _make_app(driver=driver, model=initial_model)

    async with app.lifecycle():
        await app.submit_input("Run step 1")
        await _wait_for_idle(app)
        assert app._agent is not None
        assert app._agent.session_step_count == 1

        await app.submit_input("/login")
        wiz = app._login_wizard
        assert wiz is not None
        wiz.select_provider("openai")
        wiz.submit_field("sk-live-test-key")
        wiz.submit_field("gpt-5.4")
        await asyncio.sleep(0.05)

        auth = load_auth()
        assert "openai" in auth
        assert auth["openai"].api_key == "sk-live-test-key"
        assert len(created_clients) == 1
        assert app._agent.model is created_clients[0]
        assert app._agent.session_step_count == 1
        assert initial_model.closed is True


@pytest.mark.asyncio
async def test_login_wizard_copilot_import_and_device_flow(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "swoop.tui.menus.discover_github_oauth_token",
        lambda: "gho_existing_token_123",
    )
    monkeypatch.setattr(
        "swoop.tui.app.create_model_client",
        lambda **kwargs: ScriptedModel(['done "ok"\n'], model_name=kwargs.get("model") or "gpt-5.4-mini"),
    )

    driver = FakeDriver()
    app, _buf = _make_app(driver=driver, model=ScriptedModel(['done "ok"\n']))

    async with app.lifecycle():
        # 1) Import existing token
        await app.submit_input("/login")
        wiz = app._login_wizard
        assert wiz is not None
        wiz.select_provider("copilot")
        assert wiz.copilot_methods[0][0] == "import"
        wiz.selected = 0
        wiz.activate_selected()
        await asyncio.sleep(0.05)

        auth = load_auth()
        assert auth["copilot"].oauth_token == "gho_existing_token_123"

        # 2) Device Flow
        async def fake_start_device() -> DeviceCodeInfo:
            return DeviceCodeInfo(
                device_code="dev-1",
                user_code="ABCD-1234",
                verification_uri="https://github.com/login/device",
                expires_in=900,
                interval=1,
            )

        async def fake_poll(info: DeviceCodeInfo, *, cancel_event: Any = None) -> str:
            return "gho_device_flow_token_999"

        monkeypatch.setattr("swoop.tui.menus.start_github_device_flow", fake_start_device)
        monkeypatch.setattr("swoop.tui.menus.poll_github_device_token", fake_poll)

        await app.submit_input("/login")
        wiz2 = app._login_wizard
        assert wiz2 is not None
        wiz2.select_provider("copilot")
        device_idx = [i for i, (k, _) in enumerate(wiz2.copilot_methods) if k == "device"][0]
        wiz2.selected = device_idx
        wiz2.activate_selected()
        await asyncio.sleep(0.08)

        auth = load_auth()
        assert auth["copilot"].oauth_token == "gho_device_flow_token_999"


@pytest.mark.asyncio
async def test_model_picker_and_direct_switch(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    swapped: list[str] = []

    def fake_create_client(**kwargs: Any) -> ScriptedModel:
        name = kwargs.get("model") or "default"
        swapped.append(name)
        return ScriptedModel(['done "ok"\n'], model_name=name)

    monkeypatch.setattr("swoop.tui.app.create_model_client", fake_create_client)

    driver = FakeDriver()
    app, _buf = _make_app(driver=driver, model=ScriptedModel(['done "ok"\n'], model_name="old"))

    async with app.lifecycle():
        await app.submit_input("/model gpt-5.4")
        assert "gpt-5.4" in swapped
        assert load_config().model == "gpt-5.4"

        # Inline model picker -> custom model entry
        await app.submit_input("/model")
        menu = app._model_menu
        assert menu is not None
        menu.selected = len(menu.entries) - 1
        assert menu.activate_selected() == "custom"
        await app._apply_model_selection(None, "my-custom-vlm")
        assert "my-custom-vlm" in swapped
        assert load_config().model == "my-custom-vlm"


@pytest.mark.asyncio
async def test_confirm_flow_deny_allow_and_auto_session(isolated_config: Path) -> None:
    osc_buf = io.StringIO()
    driver = FakeDriver()
    model = ScriptedModel(
        [
            "click #2\n",
            'done "done after deny"\n',
            "click #2\n",
            'done "done after allow"\n',
            "click #2\n",
            'done "done after auto"\n',
        ]
    )
    app, _buf = _make_app(driver=driver, model=model, osc_stream=osc_buf)

    async with app.lifecycle():
        # 1) Deny with 'n'
        await app.submit_input("First risky task")
        for _ in range(50):
            if app._confirm_menu is not None:
                break
            await asyncio.sleep(0.02)
        assert app._confirm_menu is not None
        assert format_osc_7501("blocked", kind="permission") in osc_buf.getvalue()
        app.handle_confirm_key("n")
        await _wait_for_idle(app)
        assert len(driver.executed) == 0

        # 2) Allow with 'y'
        await app.submit_input("Second risky task")
        for _ in range(50):
            if app._confirm_menu is not None:
                break
            await asyncio.sleep(0.02)
        assert app._confirm_menu is not None
        app.handle_confirm_key("y")
        await _wait_for_idle(app)
        assert len(driver.executed) == 1

        # 3) Auto-approve session with '2'
        await app.submit_input("Third risky task")
        for _ in range(50):
            if app._confirm_menu is not None:
                break
            await asyncio.sleep(0.02)
        assert app._confirm_menu is not None
        app.handle_confirm_key("2")
        await _wait_for_idle(app)
        assert app._auto_confirm is True
        assert len(driver.executed) == 2


@pytest.mark.asyncio
async def test_onboarding_notice_when_no_credentials(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("swoop.tui.app.has_any_credentials", lambda: False)
    driver = FakeDriver()
    app, _buf = _make_app(driver=driver)

    async with app.lifecycle():
        assert any("/login" in n for n in app.transcript)


@pytest.mark.asyncio
async def test_provider_switch_clears_previous_base_url(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_create_client(**kwargs: Any) -> ScriptedModel:
        calls.append(dict(kwargs))
        return ScriptedModel(['done "ok"\n'], model_name=kwargs.get("model") or "m")

    monkeypatch.setattr("swoop.tui.app.create_model_client", fake_create_client)

    driver = FakeDriver()
    app, _buf = _make_app(
        driver=driver,
        provider="openai-compat",
        model="local-vlm",
        base_url="http://localhost:11434/v1",
    )

    async with app.lifecycle():
        await app._apply_model_selection("openai", "gpt-5.4-mini")
        assert calls[-1]["provider"] == "openai"
        assert calls[-1]["base_url"] is None
        assert load_config().base_url is None


@pytest.mark.asyncio
async def test_session_auto_confirm_does_not_persist_across_model_switch(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "swoop.tui.app.create_model_client",
        lambda **kwargs: ScriptedModel(['done "ok"\n'], model_name=kwargs.get("model") or "m"),
    )
    driver = FakeDriver()
    app, _buf = _make_app(driver=driver, model=ScriptedModel(['done "ok"\n']))

    async with app.lifecycle():
        app._enable_auto_confirm_session()
        assert app._auto_confirm is True
        await app.submit_input("/model gpt-5.4")
        assert load_config().auto_confirm is False


@pytest.mark.asyncio
async def test_blocked_stream_double_esc_stops(isolated_config: Path) -> None:
    driver = FakeDriver()
    model = BlockingModel()
    app, _buf = _make_app(driver=driver, model=model)

    async with app.lifecycle():
        await app.submit_input("Blocked task")
        await asyncio.wait_for(model.started.wait(), timeout=2.0)

        app.handle_escape()
        app.handle_escape()
        await _wait_for_idle(app)
        assert any("STOPPED" in line for line in app.transcript)


@pytest.mark.asyncio
async def test_mid_run_shutdown_joins_task_before_closing_resources(
    isolated_config: Path,
) -> None:
    driver = FakeDriver()
    model = BlockingModel()
    app, _buf = _make_app(driver=driver, model=model)

    async with app.lifecycle():
        await app.submit_input("Mid-run shutdown task")
        await asyncio.wait_for(model.started.wait(), timeout=2.0)

    assert model.closed is True
    assert model.closed_while_running is False
    assert driver.closed is True


@pytest.mark.asyncio
async def test_logout_retires_active_model_client(isolated_config: Path) -> None:
    save_credential(ProviderCredential(provider="openai", api_key="sk-secret"))
    driver = FakeDriver()
    model = ScriptedModel(['done "ok"\n'])
    app, _buf = _make_app(driver=driver, provider="openai", model=model)

    async with app.lifecycle():
        await app.submit_input("/logout openai")
        assert model.closed is True
        assert app._model_client is None
        assert app._agent is None


@pytest.mark.asyncio
async def test_literal_markup_rendering_and_no_token_leak(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_token = "gho_PREFIX1234567890SUFFIX"
    save_credential(ProviderCredential(provider="copilot", oauth_token=secret_token))

    driver = FakeDriver()
    model = ScriptedModel(['note [bold red]literal[/bold red]\ndone "ok [brackets]"\n'])
    app, _buf = _make_app(driver=driver, provider="copilot", model=model)

    async with app.lifecycle():
        await app.submit_input("Check [markup]")
        await _wait_for_idle(app)

        joined = "\n".join(app.transcript)
        assert "[bold red]literal[/bold red]" in joined
        assert "PREFIX" not in joined
        assert "SUFFIX" not in joined

        status_text = "".join(frag for _style, frag in app.render_status_text())
        assert "PREFIX" not in status_text
        assert "SUFFIX" not in status_text


@pytest.mark.asyncio
async def test_config_precedence_stream_mode_effort_and_provider_scoping(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_config(
        SwoopConfig(
            provider="openai",
            model="gpt-5.4",
            base_url="https://saved.example/v1",
            reasoning_effort="high",
            auto_confirm=True,
            stream_mode=False,
        )
    )
    monkeypatch.setattr("swoop.tui.app.has_any_credentials", lambda: False)

    app1, _ = _make_app(driver=FakeDriver(), stream_mode=None)
    async with app1.lifecycle():
        assert app1._provider == "openai"
        assert app1._model_arg == "gpt-5.4"
        assert app1._effort == "high"
        assert app1._auto_confirm is True
        assert app1._stream_mode is False

    app2, _ = _make_app(driver=FakeDriver(), provider="gemini", stream_mode=None)
    async with app2.lifecycle():
        assert app2._provider == "gemini"
        assert app2._model_arg is None
        assert app2._base_url is None


@pytest.mark.asyncio
async def test_model_switch_without_cli_base_url_passes_none(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_config(SwoopConfig(provider="openai-compat", base_url="http://saved:11434/v1"))
    calls: list[dict[str, Any]] = []

    def fake_create_client(**kwargs: Any) -> ScriptedModel:
        calls.append(dict(kwargs))
        return ScriptedModel(['done "ok"\n'], model_name=kwargs.get("model") or "m")

    monkeypatch.setattr("swoop.tui.app.create_model_client", fake_create_client)

    app, _ = _make_app(driver=FakeDriver(), provider="openai-compat", model=ScriptedModel(['done "ok"\n']))
    async with app.lifecycle():
        await app.submit_input("/model custom-local")
        assert calls[-1]["base_url"] is None


@pytest.mark.asyncio
async def test_stop_before_agent_run_prevents_model_call(
    isolated_config: Path,
) -> None:
    driver = FakeDriver()
    model = ScriptedModel(['done "should not run"\n'])
    app, _ = _make_app(driver=driver, model=model)

    async with app.lifecycle():
        app._start_task("Cancel immediately")
        app._stop_agent()
        await _wait_for_idle(app)
        assert model.calls == 0
        assert any("STOPPED" in line for line in app.transcript)


@pytest.mark.asyncio
async def test_shutdown_waits_for_slow_stream_cleanup_before_closing_client(
    isolated_config: Path,
) -> None:
    class SlowCleanupModel(BlockingModel):
        def __init__(self) -> None:
            super().__init__()
            self.cleanup_finished = False
            self.closed_before_cleanup = False

        async def stream(self, messages: list[Any]) -> AsyncIterator[str]:
            self.started.set()
            try:
                await asyncio.sleep(60)
                yield ""
            finally:
                await asyncio.sleep(0.05)
                self.cleanup_finished = True

        async def aclose(self) -> None:
            if not self.cleanup_finished:
                self.closed_before_cleanup = True
            self.closed = True

    driver = FakeDriver()
    model = SlowCleanupModel()
    app, _ = _make_app(driver=driver, model=model)

    async with app.lifecycle():
        await app.submit_input("Slow cleanup task")
        await asyncio.wait_for(model.started.wait(), timeout=2.0)

    assert model.cleanup_finished is True
    assert model.closed_before_cleanup is False


@pytest.mark.asyncio
async def test_logout_canonicalizes_provider_alias(isolated_config: Path) -> None:
    save_credential(ProviderCredential(provider="copilot", oauth_token="gho_tok"))
    driver = FakeDriver()
    model = ScriptedModel(['done "ok"\n'])
    app, _ = _make_app(driver=driver, provider="copilot", model=model)

    async with app.lifecycle():
        await app.submit_input("/logout github-copilot")
        assert "copilot" not in load_auth()
        assert app._agent is None


@pytest.mark.asyncio
async def test_new_and_reset_clear_session_auto_confirm_only(
    isolated_config: Path,
) -> None:
    driver = FakeDriver()
    model = ScriptedModel(['done "ok"\n'])
    app, _ = _make_app(driver=driver, model=model)

    async with app.lifecycle():
        app._enable_auto_confirm_session()
        assert app._agent is not None
        assert app._agent.on_confirm is None

        await app.submit_input("/new")
        assert app._session_auto_confirm is False
        assert app._agent.on_confirm is not None

        await app.submit_input("/auto on")
        await app.submit_input("/reset")
        assert app._persisted_auto_confirm is True
        assert app._agent.on_confirm is None


@pytest.mark.asyncio
async def test_run_once_forwards_omitted_vs_explicit_effort(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_config(SwoopConfig(reasoning_effort="medium"))
    captured: list[dict[str, Any]] = []

    monkeypatch.setattr("swoop.ui.DesktopDriver", FakeDriver)

    def fake_create(**kwargs: Any) -> ScriptedModel:
        captured.append(dict(kwargs))
        return ScriptedModel(['done "ok"\n'])

    monkeypatch.setattr("swoop.ui.create_model_client", fake_create)

    parser = _build_parser()
    await _run_once(parser.parse_args(["--once", "hello"]))
    assert captured[-1]["reasoning_effort"] == "medium"

    await _run_once(parser.parse_args(["--once", "hello", "--effort", "none"]))
    assert captured[-1]["reasoning_effort"] == "none"


@pytest.mark.asyncio
async def test_same_provider_login_clears_cli_base_url(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_create_client(**kwargs: Any) -> ScriptedModel:
        calls.append(dict(kwargs))
        return ScriptedModel(['done "ok"\n'], model_name=kwargs.get("model") or "m")

    monkeypatch.setattr("swoop.tui.app.create_model_client", fake_create_client)

    app, _ = _make_app(
        driver=FakeDriver(),
        provider="openai",
        model=ScriptedModel(['done "ok"\n']),
        base_url="https://cli-override.example/v1",
    )

    async with app.lifecycle():
        await app._apply_login_result(
            {"provider": "openai", "model": "gpt-5.4", "base_url": None, "api_key": "sk-new"}
        )
        assert calls[-1]["base_url"] is None


@pytest.mark.asyncio
async def test_slash_overlay_and_takeover_commands(isolated_config: Path) -> None:
    app, _ = _make_app(driver=FakeDriver(), model=ScriptedModel(['done "ok"\n']))

    async with app.lifecycle():
        await app.submit_input("/overlay off")
        assert app._overlay_enabled is False
        await app.submit_input("/takeover off")
        assert app._takeover_enabled is False
        await app.submit_input("/takeover on")
        assert app._takeover_enabled is True


@pytest.mark.asyncio
async def test_slash_voice_graceful_unavailable_hint(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from swoop.voice import VoiceUnavailableError

    def raise_unavail() -> None:
        raise VoiceUnavailableError("missing sounddevice")

    monkeypatch.setattr("swoop.tui.app._import_sounddevice", raise_unavail)
    app, _ = _make_app(driver=FakeDriver(), model=ScriptedModel(['done "ok"\n']))

    async with app.lifecycle():
        await app.submit_input("/voice")
        assert any("pip install 'swoop[voice]'" in n for n in app.transcript)


@pytest.mark.asyncio
async def test_shutdown_stops_overlay_and_interrupt_monitor(isolated_config: Path) -> None:
    stopped: list[str] = []
    app, _ = _make_app(driver=FakeDriver(), model=ScriptedModel(['done "ok"\n']))

    async with app.lifecycle():
        app._overlay.stop = lambda: stopped.append("overlay")  # type: ignore[method-assign]
        app._interrupt_monitor.stop = lambda: stopped.append("monitor")  # type: ignore[method-assign]

    assert "overlay" in stopped
    assert "monitor" in stopped


@pytest.mark.asyncio
async def test_global_interrupt_callback_is_nonblocking_and_run_scoped(
    isolated_config: Path,
) -> None:
    import threading

    driver = FakeDriver()
    model = BlockingModel()
    app, _ = _make_app(driver=driver, model=model)

    async with app.lifecycle():
        await app.submit_input("Interruptible task")
        await asyncio.wait_for(model.started.wait(), timeout=2.0)

        t = threading.Thread(
            target=lambda: app._on_global_interrupt("mouse_takeover", app._run_generation),
            daemon=True,
        )
        t.start()
        t.join(timeout=1.0)
        assert not t.is_alive()
        await asyncio.sleep(0.05)
        assert app._stop_requested is True


@pytest.mark.asyncio
async def test_voice_transcription_runs_in_cancellable_task_and_cancels_on_shutdown(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_credential(ProviderCredential(provider="openai", api_key="sk-voice"))
    cancelled = False
    started = asyncio.Event()

    class FakeRecorder:
        def __init__(self) -> None:
            self.is_recording = False

        def start(self) -> None:
            self.is_recording = True

        def stop(self) -> bytes:
            self.is_recording = False
            return b"RIFF0000WAVE"

    async def slow_transcribe(*args: Any, **kwargs: Any) -> str:
        nonlocal cancelled
        started.set()
        try:
            await asyncio.sleep(60)
            return "never"
        except asyncio.CancelledError:
            cancelled = True
            raise

    monkeypatch.setattr("swoop.tui.app._import_sounddevice", lambda: None)
    monkeypatch.setattr("swoop.tui.app.VoiceRecorder", FakeRecorder)
    monkeypatch.setattr("swoop.tui.app.transcribe_audio", slow_transcribe)

    app, _ = _make_app(driver=FakeDriver(), model=ScriptedModel(['done "ok"\n']))
    async with app.lifecycle():
        await app.submit_input("/voice")  # start
        await app.submit_input("/voice")  # stop -> transcribe
        await asyncio.wait_for(started.wait(), timeout=2.0)

    assert cancelled is True


@pytest.mark.asyncio
async def test_slash_overlay_and_start_surface_unavailable_reason(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class UnavailOverlay:
        unavailable_reason = "install pyobjc-framework-Cocoa"

        def __init__(self, *, enabled: bool = True, spawn: bool = True) -> None:
            self._spawn = spawn

        def stop(self) -> None:
            pass

    monkeypatch.setattr("swoop.tui.app.ScreenOverlay", UnavailOverlay)
    app, _ = _make_app(driver=FakeDriver(), model=ScriptedModel(['done "ok"\n']))

    async with app.lifecycle():
        matching = [n for n in app.transcript if "pyobjc-framework-Cocoa" in n]
        assert len(matching) == 1

        await app.submit_input("/overlay on")
        assert not any("Screen overlay: ON" in n for n in app.transcript)


@pytest.mark.asyncio
async def test_stale_expected_gen_global_interrupt_does_not_affect_run2(
    isolated_config: Path,
) -> None:
    app, _ = _make_app(driver=FakeDriver(), model=ScriptedModel(['done "ok"\n']))

    async with app.lifecycle():
        app._run_generation = 2
        app._stop_requested = False
        app._run_task = asyncio.create_task(asyncio.sleep(10))
        try:
            app._apply_global_interrupt_ui(expected_gen=1, reason="mouse_takeover")
            assert app._stop_requested is False
        finally:
            app._run_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await app._run_task
            app._run_task = None


@pytest.mark.asyncio
async def test_herdr_envelope_unwraps_slash_commands_only(isolated_config: Path) -> None:
    driver = FakeDriver()
    model = ScriptedModel(['done "ran task"\n'])
    app, _ = _make_app(driver=driver, model=model)

    async with app.lifecycle():
        await app.submit_input('<hc from="t1h">/telemetry</hc>')
        assert any("Telemetry & Context" in line for line in app.transcript)
        assert model.calls == 0

        await app.submit_input('<hc from="t1h" reach="hc send t1h">/auto on</hc>')
        assert app._auto_confirm is True

        # Regular non-slash Herdr task still runs the agent
        await app.submit_input('<hc from="t1h">Click Continue</hc>')
        await _wait_for_idle(app)
        assert model.calls == 1
