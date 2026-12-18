from __future__ import annotations

import asyncio
import contextlib
import inspect
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from io import BytesIO
from typing import Any

from PIL import Image

from swoop.types import ScreenFrame

_THUMB_SIZE = (64, 36)
DEFAULT_FPS = 4.0
MIN_FPS = 1.0
MAX_FPS = 10.0
DEFAULT_RING_SIZE = 30
DEFAULT_GATE_MIN_DIFF = 0.004
DEFAULT_BIG_CHANGE_THRESHOLD = 0.12


def compute_thumb_gray(jpeg_bytes: bytes) -> bytes:
    """Decode *jpeg_bytes* into a 64x36 8-bit grayscale signature (2,304 bytes)."""
    if not jpeg_bytes:
        return b""
    try:
        resampling = getattr(Image, "Resampling", Image).BILINEAR
        with Image.open(BytesIO(jpeg_bytes)) as img:
            return img.convert("L").resize(_THUMB_SIZE, resampling).tobytes()
    except Exception:
        return b""


def thumb_diff(prev: bytes | None, curr: bytes) -> float:
    """Return normalized mean abs grayscale diff in [0.0, 1.0] between 64x36 signatures."""
    if prev is None or not prev or not curr or len(prev) != len(curr):
        return 1.0
    if prev == curr:
        return 0.0
    total = sum(abs(a - b) for a, b in zip(prev, curr))
    return total / (len(prev) * 255.0)


@dataclass(slots=True)
class TimestampedFrame:
    frame: ScreenFrame
    ts_monotonic: float
    seq: int
    thumb_gray: bytes
    diff_from_prev: float
    gated: bool = True


class FrameGate:
    """Skips static duplicate frames using 64x36 grayscale thumbnail signatures."""

    def __init__(
        self,
        *,
        min_diff: float = DEFAULT_GATE_MIN_DIFF,
        max_silence_s: float | None = None,
    ) -> None:
        self.min_diff = max(0.0, float(min_diff))
        self.max_silence_s = max_silence_s
        self._last_thumb: bytes | None = None
        self._last_emit_ts: float = 0.0

    def reset(self) -> None:
        self._last_thumb = None
        self._last_emit_ts = 0.0

    def should_emit(
        self,
        thumb_gray: bytes,
        *,
        ts_monotonic: float | None = None,
        force: bool = False,
    ) -> tuple[bool, float]:
        """Return `(emit, diff)` deciding whether a frame should pass the gate."""
        now = time.monotonic() if ts_monotonic is None else ts_monotonic
        if self._last_thumb is None:
            self._last_thumb = thumb_gray
            self._last_emit_ts = now
            return True, 1.0

        diff = thumb_diff(self._last_thumb, thumb_gray)
        heartbeat_due = (
            self.max_silence_s is not None
            and (now - self._last_emit_ts) >= self.max_silence_s
        )
        if force or diff >= self.min_diff or heartbeat_due:
            self._last_thumb = thumb_gray
            self._last_emit_ts = now
            return True, diff
        return False, diff


class CaptureRing:
    """Background 2-5 FPS local video capture ring with FrameGate & visual settle."""

    def __init__(
        self,
        capture_fn: Callable[[], Awaitable[ScreenFrame]],
        *,
        fps: float = DEFAULT_FPS,
        max_frames: int = DEFAULT_RING_SIZE,
        gate_min_diff: float = DEFAULT_GATE_MIN_DIFF,
        gate_max_silence_s: float | None = None,
        on_frame: Callable[[TimestampedFrame], Any] | None = None,
    ) -> None:
        self._capture_fn = capture_fn
        self.fps = min(MAX_FPS, max(MIN_FPS, float(fps)))
        self.interval_s = 1.0 / self.fps
        self._ring: deque[TimestampedFrame] = deque(maxlen=max(1, max_frames))
        self._gate = FrameGate(min_diff=gate_min_diff, max_silence_s=gate_max_silence_s)
        self._on_frame = on_frame
        self._cond = asyncio.Condition()
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._seq = 0
        self._capture_count = 0
        self._gated_count = 0
        self._error_count = 0
        self._last_error: Exception | None = None

    @property
    def is_running(self) -> bool:
        return self._running and self._task is not None and not self._task.done()

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "running": self.is_running,
            "fps": self.fps,
            "seq": self._seq,
            "buffered": len(self._ring),
            "capture_count": self._capture_count,
            "gated_count": self._gated_count,
            "error_count": self._error_count,
        }

    def latest_frame(self, *, max_age_ms: float | None = None) -> TimestampedFrame | None:
        """Return the newest captured frame with zero wait (O(1))."""
        if not self._ring:
            return None
        latest = self._ring[-1]
        if max_age_ms is not None:
            age_ms = (time.monotonic() - latest.ts_monotonic) * 1000.0
            if age_ms > max_age_ms:
                return None
        return latest

    def frames(self) -> list[TimestampedFrame]:
        """Return a shallow copy of buffered frames from oldest to newest."""
        return list(self._ring)

    async def capture_once(self) -> TimestampedFrame:
        """Capture one frame immediately, update ring + FrameGate, and notify waiters."""
        screen_frame = await self._capture_fn()
        ts = time.monotonic()
        thumb = compute_thumb_gray(screen_frame.jpeg_bytes)
        prev_thumb = self._ring[-1].thumb_gray if self._ring else None
        diff_from_prev = thumb_diff(prev_thumb, thumb)
        gated, _ = self._gate.should_emit(thumb, ts_monotonic=ts)

        self._seq += 1
        self._capture_count += 1
        if gated:
            self._gated_count += 1

        entry = TimestampedFrame(
            frame=screen_frame,
            ts_monotonic=ts,
            seq=self._seq,
            thumb_gray=thumb,
            diff_from_prev=diff_from_prev,
            gated=gated,
        )
        self._ring.append(entry)

        async with self._cond:
            self._cond.notify_all()

        if gated and self._on_frame is not None:
            try:
                res = self._on_frame(entry)
                if inspect.isawaitable(res):
                    await res
            except Exception:
                pass

        return entry

    async def _loop(self) -> None:
        try:
            while self._running:
                t0 = time.monotonic()
                try:
                    await self.capture_once()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self._error_count += 1
                    self._last_error = exc
                elapsed = time.monotonic() - t0
                sleep_s = self.interval_s - elapsed
                if sleep_s > 0 and self._running:
                    await asyncio.sleep(sleep_s)
        except asyncio.CancelledError:
            pass
        finally:
            self._running = False
            async with self._cond:
                self._cond.notify_all()

    async def start(self, *, warm: bool = False, warm_timeout_s: float = 1.0) -> None:
        """Start the background capture loop (idempotent)."""
        if self.is_running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="swoop-capture-ring")
        if warm and not self._ring:
            await self.wait_for_frame(after_seq=0, timeout_s=warm_timeout_s)

    async def stop(self) -> None:
        """Stop the background capture loop cleanly."""
        self._running = False
        task = self._task
        self._task = None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        async with self._cond:
            self._cond.notify_all()

    async def wait_for_frame(
        self,
        *,
        after_seq: int = 0,
        timeout_s: float = 1.0,
    ) -> TimestampedFrame | None:
        """Wait until a frame with `seq > after_seq` arrives or *timeout_s* elapses."""
        deadline = time.monotonic() + max(0.0, timeout_s)
        async with self._cond:
            while self._seq <= after_seq:
                if not self._running:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    await asyncio.wait_for(self._cond.wait(), timeout=remaining)
                except asyncio.TimeoutError:
                    break
        latest = self.latest_frame()
        if latest is not None and latest.seq > after_seq:
            return latest
        return None

    async def iter_changed_frames(
        self,
        *,
        min_diff: float | None = None,
        max_silence_s: float | None = None,
        since_seq: int | None = None,
    ) -> AsyncIterator[TimestampedFrame]:
        """Yield FrameGate-filtered frames continuously while the ring runs."""
        gate = FrameGate(
            min_diff=self._gate.min_diff if min_diff is None else min_diff,
            max_silence_s=max_silence_s,
        )
        last_seq = self._seq if since_seq is None else since_seq

        # Yield latest frame immediately if it is newer than since_seq.
        latest = self.latest_frame()
        if latest is not None and latest.seq > last_seq:
            last_seq = latest.seq
            emit, _ = gate.should_emit(latest.thumb_gray, ts_monotonic=latest.ts_monotonic)
            if emit:
                yield latest

        while self._running:
            async with self._cond:
                while self._running and self._seq <= last_seq:
                    await self._cond.wait()
            if not self._running:
                break
            entry = self.latest_frame()
            if entry is None or entry.seq <= last_seq:
                continue
            last_seq = entry.seq
            emit, _ = gate.should_emit(entry.thumb_gray, ts_monotonic=entry.ts_monotonic)
            if emit:
                yield entry

    async def wait_for_settle(
        self,
        *,
        min_ms: float = 80.0,
        quiet_ms: float = 120.0,
        max_ms: float = 450.0,
        quiet_threshold: float = DEFAULT_GATE_MIN_DIFF,
    ) -> tuple[TimestampedFrame | None, float]:
        """Watch live frames after an action and return once the UI settles.

        Waits at least *min_ms*, then returns as soon as frames remain below
        *quiet_threshold* for *quiet_ms*, bounded by *max_ms*.
        """
        t0 = time.monotonic()
        min_s = max(0.0, min_ms / 1000.0)
        quiet_s = max(0.0, quiet_ms / 1000.0)
        max_s = max(min_s, max_ms / 1000.0)
        max_deadline = t0 + max_s

        if not self.is_running:
            if min_s > 0:
                await asyncio.sleep(min_s)
            return self.latest_frame(), (time.monotonic() - t0) * 1000.0

        initial_seq = self._seq
        seen_seq = initial_seq
        last_change_ts = t0

        while True:
            now = time.monotonic()
            elapsed_s = now - t0
            if elapsed_s >= max_s:
                break

            quiet_elapsed = now - last_change_ts
            has_post_action_frame = seen_seq > initial_seq
            if has_post_action_frame and elapsed_s >= min_s and quiet_elapsed >= quiet_s:
                break

            next_min_wait = max(0.0, (t0 + min_s) - now)
            next_quiet_wait = max(0.0, (last_change_ts + quiet_s) - now)
            remaining_max = max(0.0, max_deadline - now)
            if not has_post_action_frame:
                wait_s = remaining_max
            else:
                target_wait = max(next_min_wait, next_quiet_wait)
                wait_s = min(target_wait, remaining_max)
            if wait_s <= 0:
                break

            async with self._cond:
                if self._seq == seen_seq and self._running:
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(self._cond.wait(), timeout=wait_s)

            if self._seq > seen_seq:
                for entry in self._ring:
                    if entry.seq > seen_seq:
                        if entry.diff_from_prev >= quiet_threshold:
                            last_change_ts = entry.ts_monotonic
                        seen_seq = entry.seq

            if not self._running:
                break

        return self.latest_frame(), (time.monotonic() - t0) * 1000.0

    def detect_big_change(
        self,
        baseline_thumb: bytes | None,
        *,
        threshold: float = DEFAULT_BIG_CHANGE_THRESHOLD,
    ) -> tuple[bool, float]:
        """Return `(changed, diff)` if the latest frame diverged sharply from *baseline_thumb*."""
        latest = self.latest_frame()
        if latest is None or not baseline_thumb or not latest.thumb_gray:
            return False, 0.0
        diff = thumb_diff(baseline_thumb, latest.thumb_gray)
        return diff >= threshold, diff
