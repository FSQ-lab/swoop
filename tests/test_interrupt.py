from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from swoop.interrupt import GlobalInterruptMonitor, TakeoverDetector, _InterruptBackend


class FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> float:
        self.now += delta
        return self.now


class TestTakeoverDetectorMouse:
    def test_mouse_displacement_below_threshold_does_not_trigger(self) -> None:
        det = TakeoverDetector(mouse_threshold_px=28.0)
        assert det.on_mouse_move(100.0, 100.0, now=1.0) is None
        assert det.on_mouse_move(110.0, 110.0, now=1.1) is None  # ~14.14px
        assert det.on_mouse_move(119.0, 119.0, now=1.2) is None  # ~26.87px

    def test_mouse_displacement_reaches_threshold_triggers(self) -> None:
        det = TakeoverDetector(mouse_threshold_px=28.0)
        assert det.on_mouse_move(100.0, 100.0, now=1.0) is None
        assert det.on_mouse_move(115.0, 115.0, now=1.1) is None  # ~21.21px
        assert det.on_mouse_move(120.0, 120.0, now=1.2) == "mouse_takeover"  # ~28.28px

    def test_mouse_exact_threshold_triggers(self) -> None:
        det = TakeoverDetector(mouse_threshold_px=28.0)
        assert det.on_mouse_move(0.0, 0.0, now=1.0) is None
        assert det.on_mouse_move(28.0, 0.0, now=1.05) == "mouse_takeover"

    def test_mouse_idle_resets_anchor(self) -> None:
        det = TakeoverDetector(mouse_threshold_px=28.0)
        assert det.on_mouse_move(0.0, 0.0, now=1.0) is None
        assert det.on_mouse_move(20.0, 0.0, now=1.2) is None
        # Idle > 0.8s (1.2 -> 2.1 = 0.9s) resets anchor to (40.0, 0.0)
        assert det.on_mouse_move(40.0, 0.0, now=2.1) is None
        # Moving 20px from new anchor is still below 28px
        assert det.on_mouse_move(60.0, 0.0, now=2.2) is None
        # Moving to 68px from new anchor (40 -> 68 = 28px) triggers
        assert det.on_mouse_move(68.0, 0.0, now=2.3) == "mouse_takeover"


class TestTakeoverDetectorEsc:
    def test_double_esc_within_window_triggers(self) -> None:
        det = TakeoverDetector(esc_window_s=0.6)
        assert det.on_key_down("Escape", now=10.0) is None
        assert det.on_key_down("ESCAPE", now=10.55) == "global_esc"

    def test_double_esc_at_exact_window_boundary_triggers(self) -> None:
        det = TakeoverDetector(esc_window_s=0.6)
        assert det.on_key_down("escape", now=10.0) is None
        assert det.on_key_down("escape", now=10.6) == "global_esc"

    def test_double_esc_outside_window_does_not_trigger(self) -> None:
        det = TakeoverDetector(esc_window_s=0.6)
        assert det.on_key_down("escape", now=10.0) is None
        assert det.on_key_down("escape", now=10.65) is None
        # Third press within 0.6s of the second press DOES trigger
        assert det.on_key_down("escape", now=11.0) == "global_esc"

    def test_non_escape_keys_ignored(self) -> None:
        det = TakeoverDetector(esc_window_s=0.6)
        assert det.on_key_down("enter", now=1.0) is None
        assert det.on_key_down("enter", now=1.1) is None
        assert det.on_key_down("a", now=1.2) is None


class TestTakeoverDetectorInjectionAndSuppression:
    def test_injected_mouse_and_esc_ignored(self) -> None:
        det = TakeoverDetector(mouse_threshold_px=28.0, esc_window_s=0.6)
        assert det.on_mouse_move(0.0, 0.0, injected=True, now=1.0) is None
        assert det.on_mouse_move(500.0, 500.0, injected=True, now=1.05) is None
        assert det.on_key_down("escape", injected=True, now=1.1) is None
        assert det.on_key_down("escape", injected=True, now=1.2) is None

    def test_injected_mouse_clears_stale_anchor(self) -> None:
        det = TakeoverDetector(mouse_threshold_px=28.0)
        assert det.on_mouse_move(10.0, 10.0, now=1.0) is None
        # Agent warps cursor far away
        assert det.on_mouse_move(800.0, 600.0, injected=True, now=1.1) is None
        # Human tiny 2px jitter near new cursor position must not trigger
        assert det.on_mouse_move(801.0, 600.0, now=1.2) is None
        assert det.on_mouse_move(803.0, 600.0, now=1.25) is None

    def test_suppress_window_ignores_mouse_and_esc(self) -> None:
        clock = FakeClock(100.0)
        det = TakeoverDetector(mouse_threshold_px=28.0, esc_window_s=0.6, clock=clock)
        det.suppress(0.5)

        assert det.on_mouse_move(0.0, 0.0, now=100.1) is None
        assert det.on_mouse_move(200.0, 200.0, now=100.2) is None
        assert det.on_key_down("escape", now=100.3) is None
        assert det.on_key_down("escape", now=100.4) is None

        # After suppression expires (100.5), normal detection resumes
        assert det.on_mouse_move(200.0, 200.0, now=100.6) is None
        assert det.on_mouse_move(240.0, 200.0, now=100.7) == "mouse_takeover"

    def test_suppressed_context_manager_and_grace_window(self) -> None:
        clock = FakeClock(50.0)
        det = TakeoverDetector(
            mouse_threshold_px=28.0,
            esc_window_s=0.6,
            suppress_grace_s=0.15,
            clock=clock,
        )

        with det.suppressed():
            clock.advance(1.0)  # Even long actions stay suppressed inside block
            assert det.on_mouse_move(0.0, 0.0) is None
            assert det.on_mouse_move(500.0, 500.0) is None
            assert det.on_key_down("escape") is None
            assert det.on_key_down("escape") is None

        # Inside 0.15s grace window after exit (51.0 -> 51.15)
        clock.advance(0.10)
        assert det.on_mouse_move(0.0, 0.0) is None
        assert det.on_mouse_move(500.0, 500.0) is None
        assert det.on_key_down("escape") is None
        assert det.on_key_down("escape") is None

        # After grace window expires
        clock.advance(0.10)
        assert det.on_key_down("escape") is None
        clock.advance(0.10)
        assert det.on_key_down("escape") == "global_esc"

    def test_suppressed_context_manager_recovers_after_exception(self) -> None:
        clock = FakeClock(10.0)
        det = TakeoverDetector(suppress_grace_s=0.1, clock=clock)

        with pytest.raises(RuntimeError, match="boom"):
            with det.suppressed():
                raise RuntimeError("boom")

        clock.advance(0.2)
        assert det.on_key_down("escape") is None
        clock.advance(0.1)
        assert det.on_key_down("escape") == "global_esc"


class TestTakeoverDetectorDebounceAndReset:
    def test_debounce_until_reset(self) -> None:
        det = TakeoverDetector(mouse_threshold_px=28.0, esc_window_s=0.6)
        assert det.on_mouse_move(0.0, 0.0, now=1.0) is None
        assert det.on_mouse_move(50.0, 0.0, now=1.1) == "mouse_takeover"

        # Repeated mouse moves and double Esc are debounced
        assert det.on_mouse_move(200.0, 0.0, now=1.2) is None
        assert det.on_key_down("escape", now=1.3) is None
        assert det.on_key_down("escape", now=1.4) is None

        # After reset(), detection triggers again
        det.reset()
        assert det.on_key_down("escape", now=2.0) is None
        assert det.on_key_down("escape", now=2.2) == "global_esc"

        # Debounced again until next reset()
        assert det.on_mouse_move(0.0, 0.0, now=2.3) is None
        assert det.on_mouse_move(100.0, 0.0, now=2.4) is None

        det.reset()
        assert det.on_mouse_move(0.0, 0.0, now=3.0) is None
        assert det.on_mouse_move(100.0, 0.0, now=3.1) == "mouse_takeover"


class _FakeBackend(_InterruptBackend):
    def __init__(self, *, name: str = "fake_backend", start_ok: bool = True, raise_on_start: bool = False) -> None:
        self.name = name
        self.start_ok = start_ok
        self.raise_on_start = raise_on_start
        self.start_calls = 0
        self.stop_calls = 0

    def start(self) -> bool:
        self.start_calls += 1
        if self.raise_on_start:
            raise RuntimeError("backend init failed")
        return self.start_ok

    def stop(self) -> None:
        self.stop_calls += 1


class TestGlobalInterruptMonitor:
    def test_disabled_monitor_uses_noop_backend(self) -> None:
        events: list[str] = []
        monitor = GlobalInterruptMonitor(events.append, enabled=False)
        assert not monitor.is_active
        assert monitor.backend_name == "noop"

        monitor.start()
        assert not monitor.is_active
        assert monitor.backend_name == "noop"

        monitor.stop()
        assert not monitor.is_active
        assert monitor.backend_name == "noop"

    def test_unsupported_platform_degrades_to_noop(self) -> None:
        events: list[str] = []
        with patch("swoop.interrupt.sys.platform", "linux"):
            monitor = GlobalInterruptMonitor(events.append, enabled=True)
            monitor.start()
            assert not monitor.is_active
            assert monitor.backend_name == "noop"
            monitor.stop()

    def test_idempotent_start_and_stop(self) -> None:
        backend = _FakeBackend(name="mock_native", start_ok=True)
        events: list[str] = []

        with patch("swoop.interrupt._create_backend", return_value=backend):
            monitor = GlobalInterruptMonitor(events.append, enabled=True)
            # stop() before start() is a no-op
            monitor.stop()
            assert backend.stop_calls == 0

            monitor.start()
            monitor.start()
            assert backend.start_calls == 1
            assert monitor.is_active
            assert monitor.backend_name == "mock_native"

            monitor.stop()
            monitor.stop()
            assert backend.stop_calls == 1
            assert not monitor.is_active
            assert monitor.backend_name == "noop"

    def test_graceful_fallback_when_backend_fails_or_raises(self) -> None:
        for backend in (
            _FakeBackend(name="broken", start_ok=False),
            _FakeBackend(name="crashing", raise_on_start=True),
        ):
            with patch("swoop.interrupt._create_backend", return_value=backend):
                monitor = GlobalInterruptMonitor(lambda _: None, enabled=True)
                monitor.start()
                assert not monitor.is_active
                assert monitor.backend_name == "noop"
                monitor.stop()

    def test_macos_null_event_tap_degrades_gracefully(self) -> None:
        fake_cg = MagicMock()
        fake_cf = MagicMock()
        fake_cg.CGEventTapCreate.return_value = None

        with (
            patch("swoop.interrupt.sys.platform", "darwin"),
            patch("swoop.interrupt._load_macos_frameworks", return_value=(fake_cg, fake_cf)),
            patch("swoop.interrupt.ctypes.c_void_p.in_dll", return_value=MagicMock(value=1)),
        ):
            monitor = GlobalInterruptMonitor(lambda _: None, enabled=True)
            monitor.start()
            assert not monitor.is_active
            assert monitor.backend_name == "noop"
            monitor.stop()

    def test_callback_exception_is_caught(self) -> None:
        captured_emit = []

        def fake_create_backend(platform, detector, emit):
            captured_emit.append(emit)
            return _FakeBackend(name="mock_native", start_ok=True)

        def exploding_callback(reason: str) -> None:
            raise ValueError(f"boom: {reason}")

        with patch("swoop.interrupt._create_backend", side_effect=fake_create_backend):
            monitor = GlobalInterruptMonitor(exploding_callback, enabled=True)
            monitor.start()
            assert len(captured_emit) == 1
            # Must not propagate exception out of OS hook thread
            captured_emit[0]("mouse_takeover")
            monitor.stop()

    def test_monitor_suppress_and_reset_delegate_to_detector(self) -> None:
        clock = FakeClock(200.0)
        det = TakeoverDetector(mouse_threshold_px=28.0, clock=clock)
        monitor = GlobalInterruptMonitor(lambda _: None, enabled=False, detector=det)

        monitor.suppress(0.5)
        assert det.on_mouse_move(0.0, 0.0, now=200.1) is None
        assert det.on_mouse_move(100.0, 0.0, now=200.2) is None

        assert det.on_mouse_move(0.0, 0.0, now=201.0) is None
        assert det.on_mouse_move(50.0, 0.0, now=201.1) == "mouse_takeover"
        assert det.on_mouse_move(150.0, 0.0, now=201.2) is None

        monitor.reset()
        assert det.on_mouse_move(0.0, 0.0, now=201.3) is None
        assert det.on_mouse_move(50.0, 0.0, now=201.4) == "mouse_takeover"


def test_esc_autorepeat_does_not_trigger_double_esc() -> None:
    det = TakeoverDetector(esc_window_s=0.6)
    assert det.on_key_down("escape", now=1.0) is None
    # Held key autorepeat must be ignored
    assert det.on_key_down("escape", repeat=True, now=1.1) is None
    assert det.on_key_down("escape", repeat=True, now=1.2) is None
    # Second real press within window triggers
    assert det.on_key_down("escape", repeat=False, now=1.3) == "global_esc"


def test_authoritative_physical_input_not_dropped_during_suppressed() -> None:
    clock = FakeClock(100.0)
    det = TakeoverDetector(mouse_threshold_px=28.0, suppress_grace_s=0.15, clock=clock)

    with det.suppressed():
        # Non-authoritative input is still suppressed
        assert det.on_mouse_move(0.0, 0.0) is None
        assert det.on_mouse_move(100.0, 0.0) is None
        # Authoritative physical input (injected=False) is NOT dropped
        assert det.on_mouse_move(0.0, 0.0, injected=False, authoritative_provenance=True) is None
        assert (
            det.on_mouse_move(50.0, 0.0, injected=False, authoritative_provenance=True)
            == "mouse_takeover"
        )

    det.reset()
    with det.suppressed():
        # Authoritative physical Esc x2 triggers even while suppressed
        assert det.on_key_down("escape", injected=False, authoritative_provenance=True) is None
        assert (
            det.on_key_down("escape", injected=False, authoritative_provenance=True)
            == "global_esc"
        )
        # Injected Esc is still ignored even with authoritative_provenance=True
        det.reset()
        assert det.on_key_down("escape", injected=True, authoritative_provenance=True) is None
        assert det.on_key_down("escape", injected=True, authoritative_provenance=True) is None


def test_interleaved_physical_and_injected_esc_does_not_corrupt_repeat_state() -> None:
    from swoop.interrupt import _EscRepeatTracker

    tracker = _EscRepeatTracker()
    # Injected Esc down/up before physical press must not mark Esc as held
    assert tracker.on_event(is_down=True, injected=True) == (False, False)
    assert tracker.on_event(is_down=False, injected=True) == (False, False)

    # Physical Esc down -> fresh press
    assert tracker.on_event(is_down=True, injected=False) == (True, False)
    # Injected Esc up while physical Esc is still held must NOT clear held state
    assert tracker.on_event(is_down=False, injected=True) == (False, False)
    # Next physical Esc down while still held is still detected as autorepeat
    assert tracker.on_event(is_down=True, injected=False) == (True, True)
    # Physical Esc up clears held state
    assert tracker.on_event(is_down=False, injected=False) == (False, False)
    # Next physical Esc down is a fresh second press
    assert tracker.on_event(is_down=True, injected=False) == (True, False)


def test_retired_backend_emit_after_stop_and_restart_is_ignored() -> None:
    emitted: list[str] = []
    captured_emitters: list[object] = []

    class CapturingBackend(_InterruptBackend):
        name = "capturing"

        def __init__(self, emit):
            self.emit = emit
            captured_emitters.append(emit)

        def start(self) -> bool:
            return True

        def stop(self) -> None:
            pass

    monitor = GlobalInterruptMonitor(emitted.append, enabled=True)
    with patch(
        "swoop.interrupt._create_backend",
        side_effect=lambda _plat, _det, emit: CapturingBackend(emit),
    ):
        monitor.start()
        old_emit = captured_emitters[-1]
        monitor.stop()

        # Delayed emit after stop must be ignored
        old_emit("mouse_takeover")  # type: ignore[operator]
        assert emitted == []

        # Restart creates a new generation; old backend's delayed emit must NOT trigger new run
        monitor.start()
        new_emit = captured_emitters[-1]
        old_emit("mouse_takeover")  # type: ignore[operator]
        assert emitted == []

        # Current generation emit works normally
        new_emit("global_esc")  # type: ignore[operator]
        assert emitted == ["global_esc"]
        monitor.stop()


def test_retired_backend_cannot_mutate_active_detector() -> None:
    """Regression (v3 Blocker 2): retired backend running detector->emit must not disable active run."""
    emitted: list[str] = []
    captured: list[tuple[object, object]] = []

    class DetectorCapturingBackend(_InterruptBackend):
        name = "detector_capturing"

        def __init__(self, det, emit):
            self.det = det
            self.emit = emit
            captured.append((det, emit))

        def start(self) -> bool:
            return True

        def stop(self) -> None:
            pass

    monitor = GlobalInterruptMonitor(emitted.append, enabled=True)
    with patch(
        "swoop.interrupt._create_backend",
        side_effect=lambda _plat, det, emit: DetectorCapturingBackend(det, emit),
    ):
        # Run 1
        monitor.start()
        old_det, old_emit = captured[-1]
        monitor.stop()

        # Run 2
        monitor.reset()
        monitor.start()
        new_det, new_emit = captured[-1]

        # Retired backend runs detector-then-emit; must NOT trigger or mutate shared detector
        assert old_det.on_mouse_move(0.0, 0.0, authoritative_provenance=True) is None  # type: ignore[attr-defined]
        old_reason = old_det.on_mouse_move(100.0, 0.0, authoritative_provenance=True)  # type: ignore[attr-defined]
        assert old_reason is None
        old_emit("mouse_takeover")  # type: ignore[operator]
        assert emitted == []

        # Active backend must still detect and deliver takeover cleanly
        assert new_det.on_mouse_move(0.0, 0.0, authoritative_provenance=True) is None  # type: ignore[attr-defined]
        new_reason = new_det.on_mouse_move(100.0, 0.0, authoritative_provenance=True)  # type: ignore[attr-defined]
        assert new_reason == "mouse_takeover"
        new_emit(new_reason)  # type: ignore[operator]
        assert emitted == ["mouse_takeover"]
        monitor.stop()
