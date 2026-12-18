from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from swoop.overlay import (
    DEFAULT_BORDER_COLOR,
    OverlayCommand,
    ScreenOverlay,
    _OverlayState,
    decode_command,
    encode_command,
    overlay_for_command,
)
from swoop.types import Command, DesktopSnapshot, ElementInfo, ScreenFrame


# ---------------------------------------------------------------------------
# Protocol encode_command / decode_command tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cmd",
    [
        OverlayCommand(type="border", active=True, color="#00D4FF"),
        OverlayCommand(type="border", active=False, color="#FF3366"),
        OverlayCommand(type="reticle", x=420.5, y=310.25, label="click #3", ttl_ms=900),
        OverlayCommand(type="reticle", x=0.0, y=0.0, label="", ttl_ms=0),
        OverlayCommand(type="caption", text="Clicking Submit", tone="info", ttl_ms=2500),
        OverlayCommand(type="caption", text="Done ✓", tone="ok", ttl_ms=1500),
        OverlayCommand(type="caption", text="Retrying", tone="warn", ttl_ms=2000),
        OverlayCommand(type="caption", text="Failed", tone="error", ttl_ms=3000),
        OverlayCommand(type="clear"),
        OverlayCommand(type="quit"),
    ],
)
def test_encode_decode_roundtrip(cmd: OverlayCommand) -> None:
    encoded = encode_command(cmd)
    assert encoded.endswith("\n")
    assert "\n" not in encoded[:-1]
    decoded = decode_command(encoded)
    assert decoded == cmd
    assert decode_command(encoded.encode("utf-8")) == cmd


def test_encode_invalid_type_raises() -> None:
    with pytest.raises(ValueError):
        encode_command(OverlayCommand(type="unknown"))  # type: ignore[arg-type]


def test_encode_nonfinite_reticle_raises() -> None:
    with pytest.raises(ValueError):
        encode_command(OverlayCommand(type="reticle", x=float("nan"), y=10.0))
    with pytest.raises(ValueError):
        encode_command(OverlayCommand(type="reticle", x=10.0, y=float("inf")))


@pytest.mark.parametrize(
    "bad_line",
    [
        "",
        "   \n",
        "{not json",
        "[]",
        "123",
        '"hello"',
        "{}",
        '{"type": "unknown"}',
        '{"type": "border", "active": "yes", "color": "#00D4FF"}',
        '{"type": "border", "active": 1, "color": "#00D4FF"}',
        '{"type": "border", "active": true, "color": ""}',
        '{"type": "reticle", "x": "10", "y": 20}',
        '{"type": "reticle", "x": true, "y": 20}',
        '{"type": "reticle", "x": 10, "y": 20, "ttl_ms": -1}',
        '{"type": "reticle", "x": 10, "y": 20, "ttl_ms": true}',
        '{"type": "reticle", "x": 10, "y": 20, "label": 123}',
        '{"type": "caption", "text": 123, "tone": "info"}',
        '{"type": "caption", "text": "hi", "tone": "bogus"}',
        '{"type": "caption", "text": "hi", "tone": "info", "ttl_ms": -5}',
        b"\xff\xfe\xfd",
    ],
)
def test_decode_malformed_returns_none(bad_line: str | bytes) -> None:
    assert decode_command(bad_line) is None


def test_decode_defaults_for_optional_fields() -> None:
    assert decode_command('{"type":"border","active":true}\n') == OverlayCommand(
        type="border", active=True, color=DEFAULT_BORDER_COLOR
    )
    assert decode_command('{"type":"reticle","x":12,"y":34}\n') == OverlayCommand(
        type="reticle", x=12.0, y=34.0, label="", ttl_ms=900
    )
    assert decode_command('{"type":"caption","text":"hello"}\n') == OverlayCommand(
        type="caption", text="hello", tone="info", ttl_ms=2500
    )


# ---------------------------------------------------------------------------
# ScreenOverlay disabled / noop / broken-pipe safety tests
# ---------------------------------------------------------------------------


def test_overlay_disabled_is_noop() -> None:
    ov = ScreenOverlay(enabled=False, spawn=True)
    assert ov.start() is False
    assert ov.is_running is False
    ov.set_active(True)
    ov.show_target(100, 200, "click")
    ov.show_caption("hello", tone="ok")
    ov.clear()
    ov.stop()
    ov.stop()  # idempotent
    assert ov.recorded_commands == []
    assert ov.is_running is False


def test_overlay_spawn_false_records_commands_without_subprocess() -> None:
    ov = ScreenOverlay(enabled=True, spawn=False)
    assert ov.start() is False
    assert ov.is_running is False
    ov.set_active(True)
    ov.show_target(150.5, 250.5, label="click #1", ttl_ms=800)
    ov.show_caption("Working", tone="info", ttl_ms=1200)
    ov.clear()
    ov.stop()

    assert ov.recorded_commands == [
        OverlayCommand(type="border", active=True, color=DEFAULT_BORDER_COLOR),
        OverlayCommand(type="reticle", x=150.5, y=250.5, label="click #1", ttl_ms=800),
        OverlayCommand(type="caption", text="Working", tone="info", ttl_ms=1200),
        OverlayCommand(type="clear"),
    ]


def test_overlay_failed_spawn_degrades_gracefully() -> None:
    ov = ScreenOverlay(
        enabled=True,
        spawn=True,
        worker_cmd=["/nonexistent_binary_for_swoop_overlay_test"],
    )
    assert ov.start() is False
    assert ov.is_running is False
    ov.set_active(True)
    ov.show_target(10, 20)
    ov.show_caption("still safe")
    ov.clear()
    ov.stop()


def test_overlay_broken_pipe_never_raises() -> None:
    # Child exits immediately after closing stdin, causing BrokenPipeError on subsequent writes.
    ov = ScreenOverlay(
        enabled=True,
        spawn=True,
        worker_cmd=[sys.executable, "-c", "import sys; sys.stdin.close()"],
    )
    assert ov.start() is True
    # Wait briefly for child to exit
    deadline = time.monotonic() + 2.0
    while ov.is_running and time.monotonic() < deadline:
        time.sleep(0.02)

    # All subsequent calls must silently degrade and never raise
    ov.set_active(True)
    ov.show_target(50, 60, "broken")
    ov.show_caption("after exit", tone="warn")
    ov.clear()
    ov.stop()
    ov.stop()
    assert ov.is_running is False


# ---------------------------------------------------------------------------
# ScreenOverlay real lightweight mock subprocess lifecycle test
# ---------------------------------------------------------------------------


def test_overlay_real_subprocess_lifecycle(tmp_path: Path) -> None:
    log_file = tmp_path / "overlay_events.jsonl"
    mock_worker = tmp_path / "mock_overlay_worker.py"
    mock_worker.write_text(
        "\n".join(
            [
                "import sys",
                "from pathlib import Path",
                "from swoop.overlay import decode_command, encode_command",
                f"out = Path({str(log_file)!r})",
                "with out.open('w', encoding='utf-8') as f:",
                "    for line in sys.stdin:",
                "        cmd = decode_command(line)",
                "        if cmd is None:",
                "            continue",
                "        f.write(encode_command(cmd))",
                "        f.flush()",
                "        if cmd.type == 'quit':",
                "            break",
            ]
        ),
        encoding="utf-8",
    )

    ov = ScreenOverlay(
        enabled=True,
        spawn=True,
        worker_cmd=[sys.executable, str(mock_worker)],
    )
    assert ov.is_running is False
    assert ov.start() is True
    assert ov.is_running is True
    # Calling start() again while running is idempotent
    assert ov.start() is True

    ov.set_active(True)
    ov.show_target(320.0, 240.0, label="click #2", ttl_ms=750)
    ov.show_caption("Clicking Login", tone="info", ttl_ms=1800)
    ov.clear()
    ov.stop()

    assert ov.is_running is False
    # Calling stop() again is idempotent
    ov.stop()

    lines = log_file.read_text(encoding="utf-8").splitlines()
    received = [decode_command(line) for line in lines]
    assert received == [
        OverlayCommand(type="border", active=True, color=DEFAULT_BORDER_COLOR),
        OverlayCommand(type="reticle", x=320.0, y=240.0, label="click #2", ttl_ms=750),
        OverlayCommand(type="caption", text="Clicking Login", tone="info", ttl_ms=1800),
        OverlayCommand(type="clear"),
        OverlayCommand(type="quit"),
    ]


def test_overlay_stop_terminates_unresponsive_worker() -> None:
    ov = ScreenOverlay(
        enabled=True,
        spawn=True,
        worker_cmd=[sys.executable, "-c", "import time; time.sleep(30)"],
    )
    assert ov.start() is True
    assert ov.is_running is True
    t0 = time.monotonic()
    ov.stop()
    elapsed = time.monotonic() - t0
    assert ov.is_running is False
    assert elapsed < 2.0


# ---------------------------------------------------------------------------
# overlay_for_command tests
# ---------------------------------------------------------------------------


def _sample_snapshot() -> DesktopSnapshot:
    return DesktopSnapshot(
        frame=ScreenFrame(jpeg_bytes=b"", width=1920, height=1080),
        elements=[
            ElementInfo(ref=1, role="button", name="Sign In", x=640.0, y=420.0, width=100, height=36),
            ElementInfo(ref=2, role="textbox", name="", x=500.0, y=300.0, width=200, height=30),
        ],
    )


def test_overlay_for_command_ref_lookup() -> None:
    ov = ScreenOverlay(enabled=True, spawn=False)
    snap = _sample_snapshot()

    overlay_for_command(ov, Command(verb="click", args={"ref": 1}, raw="click #1"), snap)
    assert ov.recorded_commands == [
        OverlayCommand(type="reticle", x=640.0, y=420.0, label="click #1", ttl_ms=900),
        OverlayCommand(type="caption", text="click #1 Sign In", tone="info", ttl_ms=2500),
    ]


def test_overlay_for_command_ref_without_name_and_missing_ref() -> None:
    ov = ScreenOverlay(enabled=True, spawn=False)
    snap = _sample_snapshot()

    overlay_for_command(ov, Command(verb="hover", args={"ref": 2}, raw="hover #2"), snap)
    overlay_for_command(ov, Command(verb="double", args={"ref": 99}, raw="double #99"), snap)

    assert ov.recorded_commands == [
        OverlayCommand(type="reticle", x=500.0, y=300.0, label="hover #2", ttl_ms=900),
        OverlayCommand(type="caption", text="hover #2", tone="info", ttl_ms=2500),
        OverlayCommand(type="caption", text="double #99", tone="info", ttl_ms=2500),
    ]


def test_overlay_for_command_explicit_coords_and_drag() -> None:
    ov = ScreenOverlay(enabled=True, spawn=False)

    overlay_for_command(ov, Command(verb="right_click", args={"x": 120.4, "y": 88.6}, raw="right_click 120.4 88.6"))
    overlay_for_command(
        ov,
        Command(
            verb="drag",
            args={"from_x": 10.0, "from_y": 20.0, "to_x": 300.0, "to_y": 400.0},
            raw="drag 10 20 300 400",
        ),
    )

    assert ov.recorded_commands == [
        OverlayCommand(type="reticle", x=120.4, y=88.6, label="right_click", ttl_ms=900),
        OverlayCommand(type="caption", text="right_click (120, 89)", tone="info", ttl_ms=2500),
        OverlayCommand(type="reticle", x=300.0, y=400.0, label="drag", ttl_ms=900),
        OverlayCommand(type="caption", text="drag (10, 20) -> (300, 400)", tone="info", ttl_ms=2500),
    ]


def test_overlay_for_command_none_overlay_is_safe() -> None:
    overlay_for_command(None, Command(verb="click", args={"x": 10, "y": 20}), _sample_snapshot())


# ---------------------------------------------------------------------------
# _OverlayState TTL expiry & clear/quit tests
# ---------------------------------------------------------------------------


def test_overlay_state_ttl_and_clear() -> None:
    st = _OverlayState()
    assert st.apply(OverlayCommand(type="border", active=True, color="#112233"), now=100.0) is False
    assert st.apply(OverlayCommand(type="reticle", x=10.0, y=20.0, label="go", ttl_ms=500), now=100.0) is False
    assert st.apply(OverlayCommand(type="caption", text="hi", tone="ok", ttl_ms=1000), now=100.0) is False

    border, color, ret, cap = st.snapshot(now=100.2)
    assert border is True
    assert color == "#112233"
    assert ret == (10.0, 20.0, "go")
    assert cap == ("hi", "ok")

    # Reticle expires at 100.5, caption still active
    assert st.prune_expired(now=100.6) is True
    border, _, ret, cap = st.snapshot(now=100.6)
    assert border is True
    assert ret is None
    assert cap == ("hi", "ok")

    # Clear resets all
    st.apply(OverlayCommand(type="clear"), now=100.7)
    assert st.snapshot(now=100.7) == (False, "#112233", None, None)

    # Quit returns True
    assert st.apply(OverlayCommand(type="quit"), now=100.8) is True
    assert st.quit_requested is True


def test_overlay_broken_pipe_reaps_still_alive_child(tmp_path: Path) -> None:
    """Regression: child closes fd 0 (stdin) and stays alive; stop() must terminate and reap it."""
    pid_file = tmp_path / "child.pid"
    script = (
        "import os, time; "
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
        "os.close(0); "
        "time.sleep(30)"
    )
    ov = ScreenOverlay(
        enabled=True,
        spawn=True,
        worker_cmd=[sys.executable, "-c", script],
    )
    assert ov.start() is True
    # Wait until child has written its PID and closed fd 0
    deadline = time.monotonic() + 2.0
    while not pid_file.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert pid_file.exists()
    time.sleep(0.05)
    proc = ov._proc
    assert proc is not None
    child_pid = int(pid_file.read_text().strip())

    # Trigger broken pipe via set_active, then stop()
    ov.set_active(True)
    time.sleep(0.1)
    ov.stop()
    assert ov.is_running is False

    # Verify OS process is gone (reaped) on both POSIX and Windows
    assert proc.poll() is not None
    if sys.platform != "win32":
        import os

        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)


def test_overlay_require_ready_distinguishes_native_readiness() -> None:
    # Worker that exits 0 without printing READY -> start() returns False, is_running False
    ov_no_ready = ScreenOverlay(
        enabled=True,
        spawn=True,
        worker_cmd=[sys.executable, "-c", "pass"],
        require_ready=True,
        ready_timeout_s=1.0,
    )
    assert ov_no_ready.start() is False
    assert ov_no_ready.is_running is False
    ov_no_ready.stop()

    # Worker that prints READY and waits on stdin -> start() returns True, is_running & is_ready True
    ov_ready = ScreenOverlay(
        enabled=True,
        spawn=True,
        worker_cmd=[
            sys.executable,
            "-c",
            "import sys; sys.stdout.write('READY\\n'); sys.stdout.flush(); sys.stdin.buffer.read()",
        ],
        require_ready=True,
        ready_timeout_s=2.0,
    )
    try:
        assert ov_ready.start() is True
        assert ov_ready.is_running is True
        assert ov_ready.is_ready is True
    finally:
        ov_ready.stop()
    assert ov_ready.is_running is False


def test_overlay_full_pipe_stop_does_not_deadlock_and_reaps_child(tmp_path: Path) -> None:
    """Regression (Blocker 1): READY worker never reads stdin, 2MB caption fills pipe; stop() < 1.0s & reaps."""
    import os

    pid_file = tmp_path / "stalled.pid"
    script = (
        "import os, sys, time; "
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
        "sys.stdout.write('READY\\n'); sys.stdout.flush(); "
        "time.sleep(10)"
    )
    ov = ScreenOverlay(
        enabled=True,
        spawn=True,
        worker_cmd=[sys.executable, "-c", script],
        require_ready=True,
        ready_timeout_s=2.0,
    )
    assert ov.start() is True
    assert pid_file.exists()
    proc = ov._proc
    assert proc is not None
    child_pid = int(pid_file.read_text().strip())

    # Send 2MB caption to saturate the OS pipe buffer
    ov.show_caption("X" * (2 * 1024 * 1024), tone="info")
    time.sleep(0.05)

    t0 = time.monotonic()
    ov.stop()
    elapsed = time.monotonic() - t0

    assert elapsed < 1.0
    assert ov.is_running is False
    assert proc.poll() is not None
    if sys.platform != "win32":
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)


def test_overlay_idle_exit_and_restart_does_not_leak_writer_thread() -> None:
    """Regression (Blocker 2): start -> child exits idle -> start -> stop -> first writer thread is dead."""
    ov = ScreenOverlay(
        enabled=True,
        spawn=True,
        worker_cmd=[
            sys.executable,
            "-c",
            "import sys, time; sys.stdout.write('READY\\n'); sys.stdout.flush(); time.sleep(0.05)",
        ],
        require_ready=True,
        ready_timeout_s=2.0,
    )
    assert ov.start() is True
    first_writer = ov._writer_thread
    assert first_writer is not None

    # Wait for child to exit while idle without sending any commands
    deadline = time.monotonic() + 2.0
    while ov.is_running and time.monotonic() < deadline:
        time.sleep(0.02)
    assert ov.is_running is False

    # Restart and stop
    assert ov.start() is True
    ov.stop()

    # First writer thread must have exited (no thread leak)
    first_writer.join(timeout=1.0)
    assert first_writer.is_alive() is False


def test_darwin_missing_appkit_sets_unavailable_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression (Blocker 5): Darwin without AppKit sets unavailable_reason and start() returns False."""
    import importlib.util

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "AppKit" else object())

    ov = ScreenOverlay(enabled=True, spawn=True)
    assert ov.unavailable_reason is not None
    assert "swoop[macos-overlay]" in ov.unavailable_reason
    assert ov.start() is False
    assert ov.is_running is False
    ov.stop()


def test_overlay_concurrent_stop_during_popen_terminates_and_reaps_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression (v3 Blocker 1 / v4 Warning 1): stop() during in-flight Popen aborts and reaps child."""
    import subprocess
    import threading

    script = (
        "import sys, time; "
        "sys.stdout.write('READY\\n'); sys.stdout.flush(); "
        "time.sleep(10)"
    )
    real_popen = subprocess.Popen
    popen_entered = threading.Event()
    allow_popen_return = threading.Event()
    spawned: list[subprocess.Popen[bytes]] = []

    def delayed_popen(*args, **kwargs):
        popen_entered.set()
        allow_popen_return.wait(timeout=2.0)
        p = real_popen(*args, **kwargs)
        spawned.append(p)
        return p

    monkeypatch.setattr(subprocess, "Popen", delayed_popen)

    ov = ScreenOverlay(
        enabled=True,
        spawn=True,
        worker_cmd=[sys.executable, "-c", script],
        require_ready=True,
        ready_timeout_s=2.0,
    )
    start_result: list[bool] = []
    t = threading.Thread(target=lambda: start_result.append(ov.start()))
    t.start()

    assert popen_entered.wait(timeout=2.0)
    # Stop concurrently while Popen is still in flight
    ov.stop()
    allow_popen_return.set()
    t.join(timeout=2.0)

    assert start_result == [False]
    assert ov.is_running is False
    assert len(spawned) == 1
    assert spawned[0].poll() is not None
