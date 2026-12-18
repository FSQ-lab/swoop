from __future__ import annotations

import builtins
import io
import sys
import types
import wave
from typing import Any

import httpx
import pytest

from swoop.voice import (
    VOICE_INSTALL_HINT,
    VoiceRecorder,
    VoiceUnavailableError,
    encode_wav_pcm16,
    transcribe_audio,
)


def test_encode_wav_pcm16_produces_valid_wav() -> None:
    # 4 samples of 16-bit mono PCM (8 bytes)
    pcm = b"\x00\x00\x01\x00\xff\x7f\x00\x80"
    wav_bytes = encode_wav_pcm16(pcm, sample_rate=16000, channels=1)

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.readframes(wf.getnframes()) == pcm


def test_encode_wav_pcm16_rejects_invalid_params() -> None:
    with pytest.raises(ValueError):
        encode_wav_pcm16(b"\x00\x00", sample_rate=0)
    with pytest.raises(ValueError):
        encode_wav_pcm16(b"\x00\x00", channels=0)


def test_voice_recorder_missing_sounddevice_raises_friendly_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "sounddevice":
            raise ImportError("No module named 'sounddevice'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    recorder = VoiceRecorder()
    assert recorder.is_recording is False
    with pytest.raises(VoiceUnavailableError) as exc_info:
        recorder.start()
    assert "pip install 'swoop[voice]'" in str(exc_info.value)
    assert VOICE_INSTALL_HINT in str(exc_info.value)
    assert recorder.is_recording is False


def test_voice_recorder_with_mocked_sounddevice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_streams: list[Any] = []

    class FakeRawInputStream:
        def __init__(
            self,
            *,
            samplerate: int,
            channels: int,
            dtype: str,
            callback: Any,
        ) -> None:
            self.samplerate = samplerate
            self.channels = channels
            self.dtype = dtype
            self.callback = callback
            self.started = False
            self.stopped = False
            self.closed = False
            created_streams.append(self)

        def start(self) -> None:
            self.started = True
            self.callback(b"\x01\x00\x02\x00", 2, None, None)
            self.callback(memoryview(b"\x03\x00\x04\x00"), 2, None, None)

        def stop(self) -> None:
            self.stopped = True

        def close(self) -> None:
            self.closed = True

    fake_sd = types.SimpleNamespace(RawInputStream=FakeRawInputStream)
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

    recorder = VoiceRecorder(sample_rate=16000, channels=1)
    assert recorder.is_recording is False

    recorder.start()
    assert recorder.is_recording is True
    # Idempotent start does not create a second stream
    recorder.start()
    assert len(created_streams) == 1
    assert created_streams[0].started is True
    assert created_streams[0].dtype == "int16"

    wav_bytes = recorder.stop()
    assert recorder.is_recording is False
    assert created_streams[0].stopped is True
    assert created_streams[0].closed is True

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.readframes(wf.getnframes()) == b"\x01\x00\x02\x00\x03\x00\x04\x00"

    # Idempotent stop returns empty bytes without raising
    assert recorder.stop() == b""


@pytest.mark.asyncio
async def test_transcribe_audio_success() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["content_type"] = request.headers.get("Content-Type", "")
        captured["body"] = request.read()
        return httpx.Response(200, json={"text": "  open settings and toggle wifi  "})

    transport = httpx.MockTransport(handler)
    wav_bytes = encode_wav_pcm16(b"\x00\x00\x01\x00")
    async with httpx.AsyncClient(transport=transport) as client:
        result = await transcribe_audio(
            wav_bytes,
            api_key="sk-test-123",
            base_url="https://api.example.test/v1/",
            model="whisper-1",
            client=client,
        )

    assert result == "open settings and toggle wifi"
    assert captured["url"] == "https://api.example.test/v1/audio/transcriptions"
    assert captured["auth"] == "Bearer sk-test-123"
    assert "multipart/form-data" in captured["content_type"]
    assert b'filename="audio.wav"' in captured["body"]
    assert b"audio/wav" in captured["body"]
    assert b"whisper-1" in captured["body"]


@pytest.mark.asyncio
async def test_transcribe_audio_http_error_and_empty_text() -> None:
    wav_bytes = encode_wav_pcm16(b"\x00\x00\x01\x00")

    err_transport = httpx.MockTransport(
        lambda _req: httpx.Response(401, json={"error": {"message": "invalid api key"}})
    )
    async with httpx.AsyncClient(transport=err_transport) as client:
        with pytest.raises(RuntimeError, match="HTTP 401"):
            await transcribe_audio(wav_bytes, api_key="bad-key", client=client)

    empty_transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, json={"text": "   "})
    )
    async with httpx.AsyncClient(transport=empty_transport) as client:
        with pytest.raises(RuntimeError, match="empty text"):
            await transcribe_audio(wav_bytes, api_key="sk-ok", client=client)


def test_voice_recorder_ignores_stale_generation_callbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    callbacks: list[Any] = []

    class FakeRawInputStream:
        def __init__(self, *, samplerate: int, channels: int, dtype: str, callback: Any) -> None:
            callbacks.append(callback)

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(RawInputStream=FakeRawInputStream))

    rec = VoiceRecorder()
    rec.start()
    old_cb = callbacks[0]
    old_cb(b"\x01\x00", 1, None, None)
    rec.stop()

    # Start a second recording; stale callback from recording #1 must not pollute recording #2
    rec.start()
    new_cb = callbacks[1]
    old_cb(b"\xaa\xaa", 1, None, None)
    new_cb(b"\x02\x00", 1, None, None)
    wav_bytes = rec.stop()

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.readframes(wf.getnframes()) == b"\x02\x00"
