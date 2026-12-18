from __future__ import annotations

import asyncio
import io
import time

import pytest
from PIL import Image

from swoop.stream import (
    CaptureRing,
    FrameGate,
    compute_thumb_gray,
    thumb_diff,
)
from swoop.types import ScreenFrame


def _make_jpeg(rgb: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 36), color=rgb).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_frame_gate_skips_static_and_passes_changed_frames() -> None:
    t_dark = compute_thumb_gray(_make_jpeg((10, 10, 10)))
    t_bright = compute_thumb_gray(_make_jpeg((230, 230, 230)))
    assert len(t_dark) == 64 * 36
    assert thumb_diff(t_dark, t_dark) == 0.0
    assert thumb_diff(t_dark, t_bright) > 0.5

    gate = FrameGate(min_diff=0.01, max_silence_s=0.5)
    emit1, diff1 = gate.should_emit(t_dark, ts_monotonic=1.0)
    assert emit1 is True
    assert diff1 == 1.0

    # Static duplicate within max_silence_s is skipped.
    emit2, diff2 = gate.should_emit(t_dark, ts_monotonic=1.1)
    assert emit2 is False
    assert diff2 == 0.0

    # Changed frame passes immediately.
    emit3, diff3 = gate.should_emit(t_bright, ts_monotonic=1.2)
    assert emit3 is True
    assert diff3 > 0.5

    # Static frame after max_silence_s passes as heartbeat.
    emit4, _ = gate.should_emit(t_bright, ts_monotonic=1.8)
    assert emit4 is True


@pytest.mark.asyncio
async def test_capture_ring_zero_wait_latest_frame_and_eviction() -> None:
    colors = [(10, 10, 10), (10, 10, 10), (200, 200, 200), (50, 100, 150)]
    jpegs = [_make_jpeg(c) for c in colors]
    idx = 0

    async def fake_capture() -> ScreenFrame:
        nonlocal idx
        jpg = jpegs[min(idx, len(jpegs) - 1)]
        idx += 1
        return ScreenFrame(jpeg_bytes=jpg, width=1280, height=720)

    ring = CaptureRing(fake_capture, fps=10.0, max_frames=3)
    await ring.start(warm=True)
    try:
        # Wait briefly for a few frames to accumulate.
        await asyncio.sleep(0.35)
        t0 = time.perf_counter()
        latest = ring.latest_frame()
        obs_ms = (time.perf_counter() - t0) * 1000.0

        assert latest is not None
        assert obs_ms < 10.0
        assert len(ring.frames()) <= 3
        assert ring.stats["capture_count"] >= 3
        assert ring.latest_frame(max_age_ms=0.0) is None
    finally:
        await ring.stop()
        assert not ring.is_running


@pytest.mark.asyncio
async def test_wait_for_settle_returns_early_when_ui_is_quiet() -> None:
    static_jpg = _make_jpeg((40, 40, 40))

    async def fake_capture() -> ScreenFrame:
        return ScreenFrame(jpeg_bytes=static_jpg, width=1280, height=720)

    ring = CaptureRing(fake_capture, fps=10.0)
    await ring.start(warm=True)
    try:
        settled, elapsed_ms = await ring.wait_for_settle(
            min_ms=60.0,
            quiet_ms=100.0,
            max_ms=450.0,
        )
        assert settled is not None
        assert elapsed_ms >= 55.0
        # Should settle well before max_ms cap.
        assert elapsed_ms < 320.0
    finally:
        await ring.stop()


@pytest.mark.asyncio
async def test_wait_for_settle_waits_for_post_action_frame_at_low_fps() -> None:
    dark = _make_jpeg((20, 20, 20))
    bright = _make_jpeg((220, 220, 220))
    calls = 0

    async def fake_capture() -> ScreenFrame:
        nonlocal calls
        calls += 1
        # First frame (warm) is dark; subsequent post-action frames are bright.
        jpg = dark if calls == 1 else bright
        return ScreenFrame(jpeg_bytes=jpg, width=1280, height=720)

    # At 3 FPS (333ms/frame), wait_for_settle must wait for at least one
    # post-action frame rather than returning the stale pre-action frame at 120ms.
    ring = CaptureRing(fake_capture, fps=3.0)
    await ring.start(warm=True)
    try:
        before = ring.latest_frame()
        assert before is not None
        settled, elapsed_ms = await ring.wait_for_settle(
            min_ms=80.0,
            quiet_ms=120.0,
            max_ms=450.0,
        )
        assert settled is not None
        assert settled.seq > before.seq
        assert settled.frame.jpeg_bytes == bright
        assert elapsed_ms >= 120.0
    finally:
        await ring.stop()


@pytest.mark.asyncio
async def test_wait_for_settle_respects_max_ms_when_screen_keeps_changing() -> None:
    jpegs = [_make_jpeg((10, 10, 10)), _make_jpeg((240, 240, 240))]
    counter = 0

    async def changing_capture() -> ScreenFrame:
        nonlocal counter
        jpg = jpegs[counter % 2]
        counter += 1
        return ScreenFrame(jpeg_bytes=jpg, width=1280, height=720)

    ring = CaptureRing(changing_capture, fps=10.0)
    await ring.start(warm=True)
    try:
        settled, elapsed_ms = await ring.wait_for_settle(
            min_ms=40.0,
            quiet_ms=120.0,
            max_ms=220.0,
        )
        assert settled is not None
        assert elapsed_ms >= 200.0
    finally:
        await ring.stop()


@pytest.mark.asyncio
async def test_detect_big_change_and_iter_changed_frames() -> None:
    dark = _make_jpeg((15, 15, 15))
    bright = _make_jpeg((240, 240, 240))
    seq_frames = [dark, dark, bright, bright]
    pos = 0

    async def fake_capture() -> ScreenFrame:
        nonlocal pos
        jpg = seq_frames[min(pos, len(seq_frames) - 1)]
        pos += 1
        return ScreenFrame(jpeg_bytes=jpg, width=1280, height=720)

    ring = CaptureRing(fake_capture, fps=10.0)
    first = await ring.capture_once()
    baseline = first.thumb_gray

    changed, diff = ring.detect_big_change(baseline, threshold=0.12)
    assert changed is False
    assert diff == 0.0

    # Second capture is static duplicate.
    second = await ring.capture_once()
    assert second.gated is False

    # Third capture flips to bright -> big change detected.
    third = await ring.capture_once()
    assert third.gated is True
    changed, diff = ring.detect_big_change(baseline, threshold=0.12)
    assert changed is True
    assert diff > 0.5

    # Verify async iterator yields only changed frames and exits on stop().
    emitted: list[int] = []

    async def consumer() -> None:
        async for entry in ring.iter_changed_frames(since_seq=0):
            emitted.append(entry.seq)
            if len(emitted) >= 1:
                break

    await ring.start()
    try:
        await asyncio.wait_for(consumer(), timeout=1.0)
        assert len(emitted) == 1
    finally:
        await ring.stop()
