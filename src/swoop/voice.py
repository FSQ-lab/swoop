"""Optional push-to-talk voice recording and Whisper audio transcription for Swoop."""

from __future__ import annotations

import contextlib
import importlib
import io
import threading
import wave
from typing import Any

import httpx

from swoop.model import DEFAULT_OPENAI_BASE_URL

VOICE_INSTALL_HINT = "Install voice support with: pip install 'swoop[voice]'"


class VoiceUnavailableError(RuntimeError):
    """Raised when optional voice dependencies (sounddevice) are not installed."""

    def __init__(self, message: str | None = None) -> None:
        super().__init__(message or VOICE_INSTALL_HINT)


def _import_sounddevice() -> Any:
    try:
        return importlib.import_module("sounddevice")
    except Exception as exc:
        raise VoiceUnavailableError(
            f"sounddevice is unavailable ({exc}). {VOICE_INSTALL_HINT}"
        ) from exc


def encode_wav_pcm16(
    pcm_bytes: bytes,
    sample_rate: int = 16000,
    channels: int = 1,
) -> bytes:
    """Wrap raw 16-bit signed little-endian PCM bytes in a standard WAV container."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if channels <= 0:
        raise ValueError(f"channels must be positive, got {channels}")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


class VoiceRecorder:
    """Thread-safe push-to-talk PCM16 microphone recorder using lazy-imported sounddevice."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        channels: int = 1,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")
        self.sample_rate = sample_rate
        self.channels = channels
        self._lifecycle_lock = threading.Lock()
        self._audio_lock = threading.Lock()
        self._chunks: list[bytes] = []
        self._stream: Any | None = None
        self._recording = False
        self._generation = 0

    @property
    def is_recording(self) -> bool:
        with self._audio_lock:
            return self._recording

    def _make_callback(self, gen: int) -> Any:
        def _on_audio(indata: Any, frames: int, time_info: Any, status: Any) -> None:
            del frames, time_info, status
            if hasattr(indata, "tobytes"):
                raw = indata.tobytes()
            else:
                raw = bytes(indata)
            if not raw:
                return
            with self._audio_lock:
                if self._recording and self._generation == gen:
                    self._chunks.append(raw)

        return _on_audio

    def start(self) -> None:
        """Start recording from the default microphone. Idempotent if already recording."""
        sd = _import_sounddevice()
        with self._lifecycle_lock:
            with self._audio_lock:
                if self._recording:
                    return
                gen = self._generation + 1
                self._generation = gen
                self._chunks = []
                self._recording = True

            stream = sd.RawInputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="int16",
                callback=self._make_callback(gen),
            )
            try:
                stream.start()
            except Exception:
                with self._audio_lock:
                    if self._generation == gen:
                        self._recording = False
                        self._chunks = []
                with contextlib.suppress(Exception):
                    stream.close()
                raise
            self._stream = stream

    def stop(self) -> bytes:
        """Stop recording and return WAV bytes. Idempotent when not recording."""
        with self._lifecycle_lock:
            with self._audio_lock:
                if not self._recording and self._stream is None:
                    return b""
                self._recording = False
                self._generation += 1
            stream = self._stream
            self._stream = None

            if stream is not None:
                with contextlib.suppress(Exception):
                    stream.stop()
                with contextlib.suppress(Exception):
                    stream.close()

            with self._audio_lock:
                chunks = self._chunks
                self._chunks = []

        return encode_wav_pcm16(
            b"".join(chunks),
            sample_rate=self.sample_rate,
            channels=self.channels,
        )

async def transcribe_audio(
    wav_bytes: bytes,
    *,
    api_key: str,
    base_url: str = DEFAULT_OPENAI_BASE_URL,
    model: str = "whisper-1",
    timeout: float = 30.0,
    client: httpx.AsyncClient | None = None,
) -> str:
    """POST WAV audio to an OpenAI-compatible /audio/transcriptions endpoint."""
    if not api_key or not api_key.strip():
        raise RuntimeError("Missing API key for audio transcription.")
    if not wav_bytes:
        raise RuntimeError("Audio buffer is empty.")

    url = f"{base_url.rstrip('/')}/audio/transcriptions"
    headers = {"Authorization": f"Bearer {api_key.strip()}"}
    files = {"file": ("audio.wav", wav_bytes, "audio/wav")}
    data = {"model": model}

    if client is None:
        async with httpx.AsyncClient(timeout=timeout) as owned_client:
            resp = await owned_client.post(url, headers=headers, files=files, data=data)
    else:
        resp = await client.post(
            url, headers=headers, files=files, data=data, timeout=timeout
        )

    if resp.status_code < 200 or resp.status_code >= 300:
        detail = resp.text.strip()[:300]
        raise RuntimeError(
            f"Audio transcription failed (HTTP {resp.status_code}): {detail or 'no details'}"
        )

    text = ""
    try:
        payload = resp.json()
    except ValueError:
        text = resp.text.strip()
    else:
        if isinstance(payload, dict):
            raw_text = payload.get("text")
            text = raw_text.strip() if isinstance(raw_text, str) else ""
        elif isinstance(payload, str):
            text = payload.strip()

    if not text:
        raise RuntimeError("Audio transcription returned empty text.")
    return text
