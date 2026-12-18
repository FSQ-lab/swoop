from __future__ import annotations

import asyncio
import io
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from swoop.agent import AgentEvent, DesktopAgent, is_risky_command
from swoop.types import (
    ActionOutcome,
    Command,
    ConfirmRequest,
    DesktopSnapshot,
    ElementInfo,
    ModelMessage,
    ScreenFrame,
    WindowInfo,
)


def _make_jpeg(rgb: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=rgb).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


class FakeDriver:
    def __init__(
        self,
        *,
        frames: list[bytes] | None = None,
        elements: list[ElementInfo] | None = None,
        active_window: WindowInfo | None = None,
        fail_verbs: set[str] | None = None,
        on_execute: Callable[[Command], None] | None = None,
    ) -> None:
        self._frames = frames or [_make_jpeg((10, 20, 30)), _make_jpeg((200, 180, 160))]
        self._elements = elements if elements is not None else [
            ElementInfo(ref=1, role="button", name="Settings", x=100, y=100),
            ElementInfo(ref=2, role="button", name="Delete Account", x=200, y=200),
        ]
        self._active_window = active_window or WindowInfo(
            pid=1, window_id=10, app_name="TestApp", title="Workspace"
        )
        self._fail_verbs = fail_verbs or set()
        self._on_execute = on_execute
        self.snapshot_count = 0
        self.executed: list[Command] = []

    async def start(self) -> None:
        pass

    async def close(self) -> None:
        pass

    async def snapshot(self, *, include_elements: bool = True) -> DesktopSnapshot:
        idx = min(self.snapshot_count, len(self._frames) - 1)
        self.snapshot_count += 1
        frame = ScreenFrame(jpeg_bytes=self._frames[idx], width=1280, height=720)
        return DesktopSnapshot(
            frame=frame,
            active_window=self._active_window,
            windows=[self._active_window],
            elements=list(self._elements) if include_elements else [],
        )

    async def execute(
        self, cmd: Command, snapshot: DesktopSnapshot | None = None
    ) -> ActionOutcome:
        self.executed.append(cmd)
        if self._on_execute is not None:
            self._on_execute(cmd)
        if cmd.verb in self._fail_verbs:
            return ActionOutcome(
                command=cmd,
                ok=False,
                via="foreground",
                error=f"{cmd.verb} failed",
                duration_ms=4.0,
            )
        return ActionOutcome(
            command=cmd,
            ok=True,
            via="ax",
            detail="executed",
            duration_ms=3.0,
        )

    async def smoke_info(self) -> dict[str, Any]:
        return {"screen_size": (1280, 720), "cursor_position": (0, 0), "apps_count": 1, "platform": "test"}


class FakeModel:
    model_name = "fake-vlm-1"

    def __init__(
        self,
        turns: list[list[str]],
        *,
        on_turn: Callable[[int, list[ModelMessage]], None] | None = None,
    ) -> None:
        self._turns = turns
        self._on_turn = on_turn
        self.calls: list[list[ModelMessage]] = []

    async def stream(
        self, messages: list[ModelMessage], *, max_tokens: int = 512
    ) -> AsyncIterator[str]:
        turn_idx = len(self.calls)
        self.calls.append(list(messages))
        if self._on_turn is not None:
            self._on_turn(turn_idx, messages)
        chunks = self._turns[min(turn_idx, len(self._turns) - 1)]
        for chunk in chunks:
            await asyncio.sleep(0)
            yield chunk

    async def aclose(self) -> None:
        pass


def test_streaming_burst_execution_and_done() -> None:
    events: list[AgentEvent] = []
    driver = FakeDriver()
    model = FakeModel(
        turns=[
            [
                "note opening settings\ncli",
                "ck #1\ntype hello",
                " world\n",
            ],
            ["done All set\n"],
        ]
    )
    agent = DesktopAgent(driver, model, on_event=events.append)

    result = asyncio.run(agent.run("Open settings and type hello world"))

    assert result == "All set"
    assert [c.verb for c in driver.executed] == ["click", "type"]
    kinds = [e.kind for e in events]
    assert "note" in kinds
    assert "action" in kinds
    assert "outcome" in kinds
    assert "done" in kinds
    assert "timing" in kinds


def test_burst_aborts_on_action_failure() -> None:
    driver = FakeDriver(fail_verbs={"click"})
    model = FakeModel(
        turns=[
            ["click #1\ntype should_not_run\n"],
            ["done Recovered\n"],
        ]
    )
    agent = DesktopAgent(driver, model)

    result = asyncio.run(agent.run("Try clicking"))

    assert result == "Recovered"
    assert [c.verb for c in driver.executed] == ["click"]
    assert len(model.calls) == 2
    turn2_text = "\n".join(m.text for m in model.calls[1])
    assert "FAIL" in turn2_text


def test_sliding_window_caps_history_images() -> None:
    frames = [
        _make_jpeg((20 * i, 255 - 20 * i, 100))
        for i in range(1, 6)
    ]
    driver = FakeDriver(frames=frames)
    model = FakeModel(
        turns=[
            ["click #1\n"],
            ["click #1\n"],
            ["click #1\n"],
            ["click #1\n"],
            ["done Finished 5 turns\n"],
        ]
    )
    agent = DesktopAgent(driver, model, max_turns=6, max_history_images=2)

    result = asyncio.run(agent.run("Multi-turn task"))

    assert result == "Finished 5 turns"
    assert len(model.calls) == 5

    image_counts = [sum(len(m.images) for m in call) for call in model.calls]
    assert image_counts == [1, 2, 2, 2, 2]

    # Turn 4 & 5 must compress older turns into text summary without images.
    turn5_texts = [m.text for m in model.calls[4]]
    assert any("Earlier turns summary:" in t for t in turn5_texts)


def test_anti_stuck_hint_after_two_no_change_turns() -> None:
    same_frame = _make_jpeg((80, 80, 80))
    driver = FakeDriver(frames=[same_frame, same_frame, same_frame, same_frame])
    model = FakeModel(
        turns=[
            ["click #1\n"],
            ["click #1\n"],
            ["done Unstuck\n"],
        ]
    )
    agent = DesktopAgent(driver, model, max_turns=5)

    result = asyncio.run(agent.run("Click unresponsive button"))

    assert result == "Unstuck"
    assert len(model.calls) == 3

    turn2_text = "\n".join(m.text for m in model.calls[1])
    turn3_text = "\n".join(m.text for m in model.calls[2])
    assert "did not change" not in turn2_text.lower()
    assert "did not change" in turn3_text.lower()


def test_anti_stuck_hint_after_two_wait_only_turns() -> None:
    frames = [_make_jpeg((10, 10, 10)), _make_jpeg((100, 100, 100)), _make_jpeg((200, 200, 200))]
    driver = FakeDriver(frames=frames)
    model = FakeModel(
        turns=[
            ["wait 10\n"],
            ["wait 10\n"],
            ["done Stopped waiting\n"],
        ]
    )
    agent = DesktopAgent(driver, model, max_turns=5)

    result = asyncio.run(agent.run("Wait loop"))

    assert result == "Stopped waiting"
    turn3_text = "\n".join(m.text for m in model.calls[2])
    assert "waited for 2 consecutive turns" in turn3_text.lower()


def test_high_risk_confirm_approve_and_deny() -> None:
    # 1. Approve path
    seen_requests: list[ConfirmRequest] = []

    async def approve(req: ConfirmRequest) -> bool:
        seen_requests.append(req)
        return True

    driver_ok = FakeDriver()
    model_ok = FakeModel(turns=[["click #2\n"], ["done Deleted\n"]])
    agent_ok = DesktopAgent(driver_ok, model_ok, on_confirm=approve)

    res_ok = asyncio.run(agent_ok.run("Delete account"))
    assert res_ok == "Deleted"
    assert len(seen_requests) == 1
    assert seen_requests[0].command.verb == "click"
    assert [c.verb for c in driver_ok.executed] == ["click"]

    # 2. Deny path
    async def deny(req: ConfirmRequest) -> bool:
        return False

    driver_deny = FakeDriver()
    model_deny = FakeModel(
        turns=[
            ["click #2\ntype should_not_execute\n"],
            ["done Cancelled safely\n"],
        ]
    )
    agent_deny = DesktopAgent(driver_deny, model_deny, on_confirm=deny)

    res_deny = asyncio.run(agent_deny.run("Delete account"))
    assert res_deny == "Cancelled safely"
    assert driver_deny.executed == []
    turn2_text = "\n".join(m.text for m in model_deny.calls[1])
    assert "DENIED" in turn2_text


def test_is_risky_command_low_false_positives() -> None:
    snap = DesktopSnapshot(
        frame=ScreenFrame(jpeg_bytes=b"", width=1280, height=720),
        active_window=WindowInfo(pid=1, window_id=1, app_name="Notepad", title="notes.txt"),
        elements=[
            ElementInfo(ref=1, role="button", name="Settings", x=10, y=10),
            ElementInfo(ref=2, role="button", name="Send Email", x=20, y=20),
        ],
    )
    assert is_risky_command(Command(verb="click", args={"ref": 1}, raw="click #1"), snap) is None
    assert is_risky_command(Command(verb="type", args={"text": "hello display"}, raw="type hello display"), snap) is None
    assert is_risky_command(Command(verb="press", args={"keys": "enter"}, raw="press enter"), snap) is None

    assert is_risky_command(Command(verb="click", args={"ref": 2}, raw="click #2"), snap) is not None
    assert is_risky_command(Command(verb="type", args={"text": "rm -rf /tmp/x"}, raw="type rm -rf /tmp/x"), snap) is not None
    assert is_risky_command(Command(verb="press", args={"keys": "alt+f4"}, raw="press alt+f4"), snap) is not None
    assert is_risky_command(Command(verb="press", args={"keys": "ctrl+w"}, raw="press ctrl+w"), snap) is not None


def test_agent_stop_cancels_mid_run() -> None:
    holder: dict[str, DesktopAgent] = {}

    def stop_on_first_action(_cmd: Command) -> None:
        holder["agent"].stop()

    driver = FakeDriver(on_execute=stop_on_first_action)
    model = FakeModel(
        turns=[
            ["click #1\ntype should_be_skipped\n"],
            ["done Should never reach turn 2\n"],
        ]
    )
    agent = DesktopAgent(driver, model, max_turns=5)
    holder["agent"] = agent

    result = asyncio.run(agent.run("Long task"))

    assert result == "Stopped by user"
    assert [c.verb for c in driver.executed] == ["click"]
    assert len(model.calls) == 1


def test_six_clock_jsonl_log_output(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "timings.jsonl"
    driver = FakeDriver()
    model = FakeModel(
        turns=[
            ["note step one\nclick #1\n"],
            ["done All done\n"],
        ]
    )
    agent = DesktopAgent(driver, model, log_path=log_path)

    result = asyncio.run(agent.run("Log timings"))

    assert result == "All done"
    assert log_path.exists()
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2

    required_clocks = ("obs_ms", "net_ms", "inf_ms", "disp_ms", "app_ms", "fb_ms")
    for idx, line in enumerate(lines, start=1):
        record = json.loads(line)
        assert record["turn"] == idx
        for clock in required_clocks:
            assert clock in record
            assert isinstance(record[clock], (int, float))
            assert record[clock] >= 0.0
        assert isinstance(record["actions"], list)
        assert isinstance(record["frame_diff"], (int, float))
        assert isinstance(record["note"], str)
    assert json.loads(lines[0])["note"] == "step one"


def test_swoop_app_mounts_cleanly() -> None:
    from swoop.ui import SwoopApp

    fake_driver = FakeDriver()
    fake_model = FakeModel(turns=[["done ok\n"]])

    async def _run() -> None:
        app = SwoopApp(driver=fake_driver, model=fake_model, headless=True)
        async with app.lifecycle():
            assert app._desktop_driver is fake_driver
            assert app._model_client is fake_model
            assert app._agent is not None
    asyncio.run(_run())


@pytest.mark.asyncio
async def test_stream_mode_zero_wait_obs_visual_settle_and_live_push() -> None:
    dark = _make_jpeg((20, 20, 20))
    bright = _make_jpeg((230, 230, 230))
    driver = FakeDriver(frames=[dark, dark, bright, bright])

    class LiveFakeModel(FakeModel):
        def __init__(self, turns: list[list[str]]) -> None:
            super().__init__(turns)
            self.pushed: list[ScreenFrame] = []

        async def push_frame(self, frame: ScreenFrame, *, ts: float | None = None) -> None:
            del ts
            self.pushed.append(frame)

    model = LiveFakeModel(
        turns=[
            ["click #1\n"],
            ["done streamed\n"],
        ]
    )
    timings: list[dict[str, Any]] = []
    agent = DesktopAgent(
        driver,  # type: ignore[arg-type]
        model,
        stream_mode=True,
        capture_fps=10.0,
        settle_min_ms=40.0,
        settle_quiet_ms=80.0,
        settle_max_ms=250.0,
        on_event=lambda ev: timings.append(ev.data) if ev.kind == "timing" else None,
    )

    result = await agent.run("Streamed click")
    assert result == "streamed"
    assert len(timings) == 2
    # Zero-wait latest_frame() keeps obs_ms well under 10ms.
    assert timings[0]["obs_ms"] < 10.0
    assert timings[1]["obs_ms"] < 10.0
    # Visual settle ran on the mutating turn.
    assert timings[0]["fb_ms"] >= 35.0
    # Live model received pushed frames from CaptureRing.
    assert len(model.pushed) >= 1


@pytest.mark.asyncio
async def test_stream_mode_aborts_stale_burst_on_big_screen_change() -> None:
    from swoop.stream import CaptureRing

    dark = _make_jpeg((15, 15, 15))
    bright = _make_jpeg((245, 245, 245))
    current_frame = [dark]

    async def capture_fn() -> ScreenFrame:
        return ScreenFrame(jpeg_bytes=current_frame[0], width=1280, height=720)

    ring = CaptureRing(capture_fn, fps=10.0)
    await ring.start(warm=True)
    try:
        def flip_screen(cmd: Command) -> None:
            if cmd.verb == "click":
                current_frame[0] = bright
                # Force immediate ring update before next burst command.

        driver = FakeDriver(frames=[dark, bright], on_execute=flip_screen)

        # Wrap driver.execute to also trigger capture_once so the ring reflects the screen flip immediately.
        orig_execute = driver.execute

        async def exec_and_flip(cmd: Command, snapshot: DesktopSnapshot | None = None) -> ActionOutcome:
            out = await orig_execute(cmd, snapshot)
            if cmd.verb == "click":
                await ring.capture_once()
            return out

        driver.execute = exec_and_flip  # type: ignore[method-assign]

        model = FakeModel(
            turns=[
                ['click #1\ntype "stale text"\nclick #2\n'],
                ["done recovered\n"],
            ]
        )
        events: list[AgentEvent] = []
        agent = DesktopAgent(
            driver,  # type: ignore[arg-type]
            model,
            capture_ring=ring,
            settle_min_ms=20.0,
            settle_quiet_ms=40.0,
            settle_max_ms=100.0,
            big_change_threshold=0.12,
            on_event=events.append,
        )
        result = await agent.run("Test burst abort")
        assert result == "recovered"
        # Planned typing continues after click, while stale coordinate/pointer click #2 is aborted.
        assert [c.verb for c in driver.executed] == ["click", "type"]
        assert any(ev.data.get("burst_aborted") for ev in events)
    finally:
        await ring.stop()


def test_defers_premature_same_turn_fail_done_after_mutating_actions() -> None:
    events: list[AgentEvent] = []
    driver = FakeDriver()
    model = FakeModel(
        turns=[
            [
                'type "cat"\npress enter\nwait 100\n'
                'done "FAIL: Unable to verify because no post-navigation observation was available."\n'
            ],
            ['done "PASS: Verified Bing results"\n'],
        ]
    )
    agent = DesktopAgent(driver, model, max_turns=5, on_event=events.append)

    result = asyncio.run(agent.run("Search cat"))

    assert result == "PASS: Verified Bing results"
    assert len(model.calls) == 2
    assert [c.verb for c in driver.executed] == ["type", "press", "wait"]
    assert any(ev.data.get("deferred_done") for ev in events)
    turn2_text = "\n".join(m.text for m in model.calls[1])
    assert "Deferred premature same-turn done" in turn2_text

    # Standalone FAIL done without prior mutating actions in the same turn is NOT deferred.
    driver2 = FakeDriver()
    model2 = FakeModel(turns=[['done "FAIL: genuinely missing"\n']])
    agent2 = DesktopAgent(driver2, model2, max_turns=5)
    assert asyncio.run(agent2.run("Verify missing")) == "FAIL: genuinely missing"
    assert len(model2.calls) == 1


def test_defers_premature_same_turn_pass_done_after_mutating_actions() -> None:
    events: list[AgentEvent] = []
    driver = FakeDriver()
    model = FakeModel(
        turns=[
            [
                'type "www.apple.com"\npress enter\nwait 100\n'
                'done "PASS: Apple loaded"\n'
            ],
            ['done "PASS: Verified Apple page loaded"\n'],
        ]
    )
    agent = DesktopAgent(driver, model, max_turns=5, on_event=events.append)

    result = asyncio.run(agent.run("Open Apple"))

    assert result == "PASS: Verified Apple page loaded"
    assert len(model.calls) == 2
    assert [c.verb for c in driver.executed] == ["type", "press", "wait"]
    assert any(ev.data.get("deferred_done") for ev in events)
    turn2_text = "\n".join(m.text for m in model.calls[1])
    assert "Deferred premature same-turn done" in turn2_text


def test_phase_and_observe_events_emitted() -> None:
    events: list[AgentEvent] = []
    driver = FakeDriver()
    model = FakeModel(
        turns=[
            ["click #1\n"],
            ['done "All set"\n'],
        ]
    )
    agent = DesktopAgent(driver, model, max_turns=5, on_event=events.append)

    result = asyncio.run(agent.run("Click submit"))
    assert result == "All set"

    phases = [(ev.data.get("turn"), ev.data.get("phase")) for ev in events if ev.kind == "phase"]
    assert (1, "observing") in phases
    assert (1, "streaming") in phases
    assert (1, "settling") in phases
    assert (2, "observing") in phases
    assert (2, "streaming") in phases

    observes = [ev for ev in events if ev.kind == "observe"]
    assert len(observes) == 2
    first_obs = observes[0]
    assert first_obs.data["turn"] == 1
    assert "frame_diff" in first_obs.data
    assert first_obs.data["screen"] == "1280x720@1.0x"
    assert first_obs.data["active_window"] == "TestApp — Workspace"
    assert isinstance(first_obs.data["elements"], list)
    assert first_obs.data["elements"][0]["ref"] == 1


def test_continue_session_multi_turn_context_reset_and_cap() -> None:
    # Default continue_session=False does not accumulate steps
    driver0 = FakeDriver()
    model0 = FakeModel(turns=[['done "ok"\n'], ['done "ok2"\n']])
    agent0 = DesktopAgent(driver0, model0, max_turns=3)
    assert agent0.session_step_count == 0
    asyncio.run(agent0.run("Task A"))
    assert agent0.session_step_count == 0
    asyncio.run(agent0.run("Task B"))
    assert not any("Previous conversation context:" in m.text for m in model0.calls[1])

    # continue_session=True records done, max_turns, error, and caps context to last 10 steps
    driver = FakeDriver()
    turns = [['done "ok"\n'] for _ in range(13)]
    model = FakeModel(turns=turns)
    agent = DesktopAgent(driver, model, max_turns=2, continue_session=True)

    for i in range(1, 13):
        res = asyncio.run(agent.run(f"Task {i}"))
        assert res == "ok"
        assert agent.session_step_count == i

    # 13th run should see Previous conversation context with only last 10 tasks (Task 3..Task 12)
    asyncio.run(agent.run("Task 13"))
    call13 = model.calls[-1]
    ctx_msgs = [m for m in call13 if m.text.startswith("Previous conversation context:\n")]
    assert len(ctx_msgs) == 1
    assert ctx_msgs[0].role == "user"
    assert ctx_msgs[0].images == []
    ctx_text = ctx_msgs[0].text
    assert "Task 1 " not in ctx_text
    assert "Task 2 " not in ctx_text
    assert "Task 3" in ctx_text
    assert "Task 12" in ctx_text
    # Separate text-only context message appears immediately before the current Task message
    ctx_idx = call13.index(ctx_msgs[0])
    assert call13[ctx_idx + 1].text == "Task: Task 13"
    # reset_session clears recorded steps
    agent.reset_session()
    assert agent.session_step_count == 0


def test_continue_session_records_interrupted_outcomes() -> None:
    driver = FakeDriver()

    # 1. max_turns exhaustion
    model_max = FakeModel(turns=[["wait 10\n"]])
    agent = DesktopAgent(driver, model_max, max_turns=1, continue_session=True)
    res_max = asyncio.run(agent.run("Never finishes"))
    assert "max_turns" in res_max
    assert agent.session_step_count == 1

    # 2. model exception -> error recorded
    class BrokenModel:
        model_name = "broken"

        async def stream(self, messages, *, max_tokens=256):
            raise RuntimeError("boom")
            yield ""  # pragma: no cover

        async def aclose(self) -> None:
            pass

    agent.model = BrokenModel()  # type: ignore[assignment]
    res_err = asyncio.run(agent.run("Triggers error"))
    assert "boom" in res_err
    assert agent.session_step_count == 2

    # 3. Stopped by user recorded
    holder: dict[str, DesktopAgent] = {}

    class StoppingModel:
        model_name = "stop-model"

        async def stream(self, messages, *, max_tokens=256):
            holder["agent"].stop()
            yield "click #1\n"

        async def aclose(self) -> None:
            pass

    holder["agent"] = agent
    agent.model = StoppingModel()  # type: ignore[assignment]
    res_stop = asyncio.run(agent.run("Cancelled task"))
    assert res_stop == "Stopped by user"
    assert agent.session_step_count == 3


def test_agent_stop_immediately_interrupts_blocked_stream() -> None:
    driver = FakeDriver()
    stream_started = asyncio.Event()
    stream_closed = False

    class HangingModel:
        model_name = "hanging-model"

        async def stream(self, messages, *, max_tokens=256):
            nonlocal stream_closed
            stream_started.set()
            try:
                await asyncio.Event().wait()  # blocks forever unless cancelled
                yield "done unreachable\n"
            finally:
                stream_closed = True

        async def aclose(self) -> None:
            pass

    async def run() -> str:
        agent = DesktopAgent(driver, HangingModel(), max_turns=3, continue_session=True)
        task = asyncio.create_task(agent.run("Hang forever"))
        await asyncio.wait_for(stream_started.wait(), timeout=2.0)
        agent.stop()
        res = await asyncio.wait_for(task, timeout=2.0)
        assert agent.session_step_count == 1
        return res

    result = asyncio.run(run())
    assert result == "Stopped by user"
    assert stream_closed is True


def test_continue_session_preserves_executed_actions_on_error_and_excludes_denied() -> None:
    driver = FakeDriver()

    class FailMidStreamModel:
        model_name = "fail-mid-stream"

        async def stream(self, messages, *, max_tokens=256):
            yield "click #1\n"
            raise RuntimeError("stream broke after click")

        async def aclose(self) -> None:
            pass

    async def deny_all(req: ConfirmRequest) -> bool:
        return False

    agent = DesktopAgent(
        driver,
        FailMidStreamModel(),
        max_turns=3,
        continue_session=True,
        on_confirm=deny_all,
    )

    res_err = asyncio.run(agent.run("Click then crash"))
    assert "stream broke after click" in res_err
    assert agent.session_step_count == 1

    # Second run has a risky click (#2 -> Delete) that gets denied, then finishes
    model2 = FakeModel(
        turns=[
            ["click #2\n"],
            ['done "done after deny"\n'],
        ]
    )
    agent.model = model2  # type: ignore[assignment]
    res2 = asyncio.run(agent.run("Attempt risky click"))
    assert res2 == "done after deny"
    assert agent.session_step_count == 2

    # Inspect context injected into a 3rd run
    model3 = FakeModel(turns=[['done "third"\n']])
    agent.model = model3  # type: ignore[assignment]
    asyncio.run(agent.run("Check history"))
    ctx = next(
        m.text for m in model3.calls[0] if m.text.startswith("Previous conversation context:\n")
    )
    # Step 1 preserved the executed click #1 despite the mid-stream exception
    assert "1. Task: Click then crash [interrupted] | Actions: click #1 |" in ctx
    # Step 2 excluded the denied click #2 and only kept the executed done
    step2_line = next(line for line in ctx.splitlines() if line.startswith("2. Task: Attempt risky click"))
    assert "click #2" not in step2_line
    assert 'done "done after deny"' in step2_line


def test_external_task_cancellation_joins_children_before_aclose() -> None:
    driver = FakeDriver()
    stream_started = asyncio.Event()
    aclose_called = False
    aclose_error: list[Exception] = []

    class HangingModel:
        model_name = "hanging-ext-cancel"

        async def stream(self, messages, *, max_tokens=256):
            nonlocal aclose_called
            stream_started.set()
            try:
                await asyncio.Event().wait()
                yield "done unreachable\n"
            finally:
                aclose_called = True

        async def aclose(self) -> None:
            pass

    async def run() -> None:
        agent = DesktopAgent(driver, HangingModel(), max_turns=3)
        task = asyncio.create_task(agent.run("Externally cancelled"))
        await asyncio.wait_for(stream_started.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2.0)

    asyncio.run(run())
    assert aclose_called is True
    assert aclose_error == []


@pytest.mark.asyncio
async def test_gemini_live_model_multi_turn_preserves_current_task() -> None:
    from swoop.live_model import GeminiLiveModel

    sent_payloads: list[dict] = []

    class FakeGeminiWS:
        def __init__(self) -> None:
            self._incoming = [
                json.dumps({"setupComplete": {}}),
                json.dumps(
                    {
                        "serverContent": {
                            "modelTurn": {"parts": [{"text": 'done "first ok"\n'}]},
                            "turnComplete": True,
                        }
                    }
                ),
                json.dumps(
                    {
                        "serverContent": {
                            "modelTurn": {"parts": [{"text": 'done "second ok"\n'}]},
                            "turnComplete": True,
                        }
                    }
                ),
            ]

        async def send(self, data: str | bytes) -> None:
            text = data.decode("utf-8") if isinstance(data, bytes) else data
            sent_payloads.append(json.loads(text))

        async def recv(self) -> str:
            return self._incoming.pop(0)

        async def close(self) -> None:
            pass

    ws = FakeGeminiWS()

    async def factory(_url: str, _headers: dict[str, str], _timeout: float) -> FakeGeminiWS:
        return ws

    model = GeminiLiveModel(api_key="test-key", ws_factory=factory)
    agent = DesktopAgent(FakeDriver(), model, max_turns=2, continue_session=True)

    assert await agent.run("First task") == "first ok"
    assert await agent.run("Second task") == "second ok"

    # The 3rd sent payload is the 2nd run's clientContent (0: setup, 1: turn 1, 2: turn 2)
    second_turn = sent_payloads[2]
    parts = second_turn["clientContent"]["turns"][0]["parts"]
    combined_text = "\n".join(p["text"] for p in parts if "text" in p)
    assert "Previous conversation context:" in combined_text
    assert "Task: Second task" in combined_text
    await model.aclose()


@pytest.mark.asyncio
async def test_agent_executes_driver_inside_interrupt_monitor_suppressed() -> None:
    from swoop.interrupt import GlobalInterruptMonitor, TakeoverDetector

    detector = TakeoverDetector(suppress_grace_s=0.05)
    monitor = GlobalInterruptMonitor(lambda _r: None, enabled=False, detector=detector)
    suppressed_during_execute: list[bool] = []

    def on_exec(_cmd: Command) -> None:
        # Large mouse jump during driver.execute must be ignored because suppressed() is active
        assert detector.on_mouse_move(0.0, 0.0) is None
        assert detector.on_mouse_move(500.0, 500.0) is None
        suppressed_during_execute.append(detector._suppress_depth > 0)

    driver = FakeDriver(on_execute=on_exec)
    model = FakeModel(turns=[["click #1\n"], ['done "clicked"\n']])
    agent = DesktopAgent(driver, model, max_turns=3, interrupt_monitor=monitor)

    result = await agent.run("Click settings")
    assert result == "clicked"
    assert suppressed_during_execute == [True]


@pytest.mark.asyncio
async def test_agent_stops_on_mouse_takeover_and_emits_message() -> None:
    from swoop.interrupt import GlobalInterruptMonitor
    from swoop.overlay import ScreenOverlay

    events: list[AgentEvent] = []
    monitor = GlobalInterruptMonitor(lambda _r: None, enabled=False)
    overlay = ScreenOverlay(enabled=True, spawn=False)
    stream_started = asyncio.Event()

    class SlowModel:
        model_name = "slow-model"

        async def stream(self, messages: list[ModelMessage], *, max_tokens: int = 256):
            stream_started.set()
            await asyncio.Event().wait()
            yield 'done "unreachable"\n'

        async def aclose(self) -> None:
            pass

    agent = DesktopAgent(
        FakeDriver(),
        SlowModel(),
        max_turns=3,
        on_event=events.append,
        overlay=overlay,
        interrupt_monitor=monitor,
    )

    run_task = asyncio.create_task(agent.run("Long task"))
    await asyncio.wait_for(stream_started.wait(), timeout=2.0)
    # Simulate global interrupt monitor emitting mouse_takeover
    monitor._safe_emit("mouse_takeover")
    result = await asyncio.wait_for(run_task, timeout=2.0)

    assert "Paused by user (mouse takeover)" in result
    status_texts = [e.text for e in events if e.kind == "status"]
    assert any("Paused by user (mouse takeover)" in t for t in status_texts)
    # Overlay received warn caption and was cleaned up in finally
    cmds = overlay.recorded_commands
    assert any(c.type == "caption" and c.tone == "warn" and "mouse takeover" in (c.text or "") for c in cmds)
    assert cmds[-2].type == "border" and cmds[-2].active is False
    assert cmds[-1].type == "clear"


@pytest.mark.asyncio
async def test_agent_overlay_lifecycle_and_action_reticle() -> None:
    from swoop.overlay import ScreenOverlay

    overlay = ScreenOverlay(enabled=True, spawn=False)
    driver = FakeDriver()
    model = FakeModel(turns=[["click #1\n"], ['done "all good"\n']])
    agent = DesktopAgent(driver, model, max_turns=3, overlay=overlay)

    result = await agent.run("Open Settings")
    assert result == "all good"

    cmds = overlay.recorded_commands
    # Active border set True at start
    assert cmds[0].type == "border" and cmds[0].active is True
    assert cmds[1].type == "caption" and cmds[1].text == "Task: Open Settings"
    # Reticle + caption emitted for click #1 (x=100, y=100)
    assert any(c.type == "reticle" and c.x == 100.0 and c.y == 100.0 for c in cmds)
    assert any(c.type == "caption" and "click #1" in (c.text or "") for c in cmds)
    # Cleaned up in finally: set_active(False) + clear()
    assert cmds[-2].type == "border" and cmds[-2].active is False
    assert cmds[-1].type == "clear"


@pytest.mark.asyncio
async def test_agent_physical_mouse_takeover_succeeds_during_wait() -> None:
    from swoop.interrupt import GlobalInterruptMonitor, TakeoverDetector

    detector = TakeoverDetector(mouse_threshold_px=28.0, suppress_grace_s=0.15)
    monitor = GlobalInterruptMonitor(lambda _r: None, enabled=False, detector=detector)
    takeover_triggered: list[str | None] = []

    def on_exec(cmd: Command) -> None:
        if cmd.verb == "wait":
            # During wait, detector must NOT be suppressed so physical mouse movement triggers takeover
            assert detector.on_mouse_move(0.0, 0.0) is None
            reason = detector.on_mouse_move(100.0, 0.0)
            takeover_triggered.append(reason)
            if reason is not None:
                monitor._safe_emit(reason)

    driver = FakeDriver(on_execute=on_exec)
    model = FakeModel(turns=[["wait 500\n", "click #1\n"], ['done "unreachable"\n']])
    agent = DesktopAgent(driver, model, max_turns=3, interrupt_monitor=monitor)

    result = await agent.run("Wait then click")
    assert takeover_triggered == ["mouse_takeover"]
    assert "Paused by user (mouse takeover)" in result
    # Subsequent click in the same turn must not execute
    assert [c.verb for c in driver.executed] == ["wait"]


@pytest.mark.asyncio
async def test_agent_cleanup_stops_monitor_and_overlay_even_if_ring_stop_raises() -> None:
    from swoop.interrupt import GlobalInterruptMonitor
    from swoop.overlay import ScreenOverlay

    class FailingRing:
        is_running = True

        def latest_frame(self):
            return None

        async def wait_for_frame(self, after_seq: int = 0, timeout_s: float = 1.0):
            return None

        async def start(self, warm: bool = True) -> None:
            pass

        async def stop(self) -> None:
            raise RuntimeError("ring stop boom")

    monitor_stopped = False
    monitor = GlobalInterruptMonitor(lambda _r: None, enabled=False)
    orig_stop = monitor.stop

    def track_stop() -> None:
        nonlocal monitor_stopped
        monitor_stopped = True
        orig_stop()

    monitor.stop = track_stop  # type: ignore[method-assign]
    overlay = ScreenOverlay(enabled=True, spawn=False)

    agent = DesktopAgent(
        FakeDriver(),
        FakeModel(turns=[['done "ok"\n']]),
        max_turns=2,
        stream_mode=True,
        capture_ring=FailingRing(),  # type: ignore[arg-type]
        overlay=overlay,
        interrupt_monitor=monitor,
    )
    # Force started_ring path by starting with is_running=False
    agent._external_ring.is_running = False  # type: ignore[union-attr]

    with pytest.raises(RuntimeError, match="ring stop boom"):
        await agent.run("Test cleanup isolation")

    assert monitor_stopped is True
    cmds = overlay.recorded_commands
    assert cmds[-2].type == "border" and cmds[-2].active is False
    assert cmds[-1].type == "clear"


@pytest.mark.asyncio
async def test_agent_click_wait_click_stops_on_physical_mouse_takeover() -> None:
    """Regression (Blocker 3): physical mouse takeover during/after click stops before second click."""
    from swoop.interrupt import GlobalInterruptMonitor, TakeoverDetector

    detector = TakeoverDetector(mouse_threshold_px=28.0, suppress_grace_s=0.15)
    monitor = GlobalInterruptMonitor(lambda _r: None, enabled=False, detector=detector)

    def on_exec(cmd: Command) -> None:
        if cmd.verb == "click":
            # Physical hardware mouse motion (authoritative_provenance=True, injected=False)
            # must NOT be dropped even while suppressed() is active for click.
            assert (
                detector.on_mouse_move(0.0, 0.0, injected=False, authoritative_provenance=True)
                is None
            )
            reason = detector.on_mouse_move(
                80.0, 0.0, injected=False, authoritative_provenance=True
            )
            assert reason == "mouse_takeover"
            monitor._safe_emit(reason)

    driver = FakeDriver(on_execute=on_exec)
    model = FakeModel(
        turns=[
            ["click #1\n", "wait 200\n", "click #1\n"],
            ['done "unreachable"\n'],
        ]
    )
    agent = DesktopAgent(driver, model, max_turns=3, interrupt_monitor=monitor)

    result = await agent.run("Click wait click")
    assert "Paused by user (mouse takeover)" in result
    # Only the first click executed; wait and second click were prevented
    assert [c.verb for c in driver.executed] == ["click"]


@pytest.mark.asyncio
async def test_delayed_interrupt_callback_from_run1_does_not_stop_run2() -> None:
    """Regression (v4 Blocker 2): delayed callback from run 1 resuming during run 2 must not stop run 2."""
    import threading
    from swoop.interrupt import GlobalInterruptMonitor

    forwarded: list[str] = []
    monitor = GlobalInterruptMonitor(forwarded.append, enabled=False)
    run1_stop_entered = threading.Event()
    allow_run1_stop = threading.Event()
    run2_started = threading.Event()

    real_stop = DesktopAgent.stop
    delayed_thread: list[threading.Thread] = []

    def intercept_stop(self: DesktopAgent, reason: str | None = None, *, run_id: int | None = None) -> bool:
        if reason == "mouse_takeover" and run_id == 1:
            run1_stop_entered.set()
            allow_run1_stop.wait(timeout=3.0)
        return real_stop(self, reason=reason, run_id=run_id)

    driver = FakeDriver()
    model1 = FakeModel(turns=[['done "run1 done"\n']])
    agent = DesktopAgent(driver, model1, max_turns=2, interrupt_monitor=monitor)
    agent.stop = lambda reason=None, *, run_id=None: intercept_stop(agent, reason=reason, run_id=run_id)  # type: ignore[method-assign]

    # Trigger run 1's monitor callback from a background thread during run 1, paused right at stop()
    orig_reset = monitor.reset

    def trigger_during_run1() -> None:
        orig_reset()
        if not delayed_thread:
            cb = monitor._on_interrupt
            t = threading.Thread(target=lambda: cb("mouse_takeover"), daemon=True)
            delayed_thread.append(t)
            t.start()
            assert run1_stop_entered.wait(timeout=2.0)

    monitor.reset = trigger_during_run1  # type: ignore[method-assign]
    res1 = await agent.run("First run")
    assert res1 == "run1 done"

    # Start run 2; release run 1's paused stop(run_id=1) while run 2 is mid-execution
    def on_exec_run2(_cmd: Command) -> None:
        run2_started.set()
        allow_run1_stop.set()
        delayed_thread[0].join(timeout=2.0)

    agent.driver = FakeDriver(on_execute=on_exec_run2)
    agent.model = FakeModel(turns=[["click #1\n", 'done "run2 done"\n']])
    res2 = await agent.run("Second run")
    assert run2_started.is_set()
    assert res2 == "run2 done"
    assert forwarded == []


@pytest.mark.asyncio
async def test_live_steer_injects_into_next_turn() -> None:
    """DesktopAgent.steer() injects live user guidance into the next turn's prompt messages."""
    seen_messages: list[list[str]] = []

    class SteerCapturingModel(FakeModel):
        async def stream(self, messages: list[Any]):  # type: ignore[override]
            seen_messages.append([m.text for m in messages])
            async for chunk in super().stream(messages):
                yield chunk

    driver = FakeDriver()
    model = SteerCapturingModel(
        turns=[
            ["click #1\n"],
            ['done "used steered target"\n'],
        ]
    )
    agent = DesktopAgent(driver, model, max_turns=4)

    def _steer_after_turn1(_cmd: Command) -> None:
        assert agent.steer("Actually switch to Light mode instead") is True

    driver._on_execute = _steer_after_turn1
    res = await agent.run("Change theme")
    assert res == "used steered target"
    assert len(seen_messages) == 2
    assert not any("Light mode" in t for t in seen_messages[0])
    assert any("Live user steering updates" in t and "Light mode" in t for t in seen_messages[1])
