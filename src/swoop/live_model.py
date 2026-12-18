from __future__ import annotations

import asyncio
import base64
import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Protocol, runtime_checkable

from swoop.model import (
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_MODEL,
    ModelClient,
    ModelError,
    _build_responses_input,
    _encode_jpeg_data_url,
)
from swoop.types import ModelMessage, ScreenFrame

DEFAULT_GEMINI_LIVE_MODEL = "gemini-2.5-flash"
DEFAULT_GEMINI_WS_URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)


@runtime_checkable
class WebSocketTransport(Protocol):
    async def send(self, data: str | bytes) -> None: ...
    async def recv(self) -> str | bytes: ...
    async def close(self) -> None: ...


WSFactory = Callable[[str, dict[str, str], float], Awaitable[WebSocketTransport]]


@runtime_checkable
class LiveModelClient(ModelClient, Protocol):
    async def connect(self) -> None: ...
    async def push_frame(self, frame: ScreenFrame, *, ts: float | None = None) -> None: ...


async def _default_ws_factory(
    url: str,
    headers: dict[str, str],
    timeout: float,
) -> WebSocketTransport:
    try:
        import websockets
    except ImportError as exc:
        raise ModelError(
            "websockets package is required for live WebSocket streaming"
        ) from exc

    kwargs: dict[str, Any] = {
        "open_timeout": timeout,
        "max_size": 16 * 1024 * 1024,
    }
    if headers:
        kwargs["additional_headers"] = headers
    try:
        return await websockets.connect(url, **kwargs)
    except TypeError:
        # Compatibility fallback for older websockets versions using extra_headers.
        if "additional_headers" in kwargs:
            kwargs["extra_headers"] = kwargs.pop("additional_headers")
        return await websockets.connect(url, **kwargs)


def _http_to_ws_url(http_url: str, path: str) -> str:
    base = http_url.rstrip("/")
    if base.startswith("https://"):
        base = "wss://" + base[len("https://") :]
    elif base.startswith("http://"):
        base = "ws://" + base[len("http://") :]
    return f"{base}{path}"


def _decode_ws_json(raw: str | bytes) -> dict[str, Any] | None:
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


class GeminiLiveModel:
    """Persistent WebSocket client for Gemini Multimodal Live (`BidiGenerateContent`)."""

    def __init__(
        self,
        model: str = DEFAULT_GEMINI_LIVE_MODEL,
        *,
        api_key: str | None = None,
        ws_url: str | None = None,
        timeout: float = 30.0,
        ws_factory: WSFactory | None = None,
    ) -> None:
        self.model = model
        self.model_name = model
        self.api_key = (
            api_key
            if api_key is not None
            else (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "")
        )
        self.ws_url = ws_url or DEFAULT_GEMINI_WS_URL
        self.timeout = timeout
        self._ws_factory: WSFactory = ws_factory or _default_ws_factory
        self._ws: WebSocketTransport | None = None
        self._send_lock = asyncio.Lock()
        self._connected = False
        self._last_pushed_bytes: bytes | None = None

    @property
    def is_connected(self) -> bool:
        return self._connected and self._ws is not None

    def _build_ws_url(self) -> str:
        if not self.api_key or "key=" in self.ws_url:
            return self.ws_url
        sep = "&" if "?" in self.ws_url else "?"
        return f"{self.ws_url}{sep}key={self.api_key}"

    async def connect(self, *, system_instruction: str | None = None) -> None:
        if self.is_connected:
            return
        if not self.api_key and self._ws_factory is _default_ws_factory:
            raise ModelError(
                "Gemini API key not found. Set GEMINI_API_KEY or GOOGLE_API_KEY."
            )

        url = self._build_ws_url()
        try:
            ws = await self._ws_factory(url, {}, self.timeout)
        except Exception as exc:
            raise ModelError(f"Gemini Live WS connect failed: {exc}") from exc

        model_ref = self.model if self.model.startswith("models/") else f"models/{self.model}"
        setup_body: dict[str, Any] = {
            "model": model_ref,
            "generationConfig": {"responseModalities": ["TEXT"]},
        }
        if system_instruction:
            setup_body["systemInstruction"] = {
                "parts": [{"text": system_instruction}]
            }

        try:
            await ws.send(json.dumps({"setup": setup_body}))
            raw_ack = await asyncio.wait_for(ws.recv(), timeout=self.timeout)
            ack = _decode_ws_json(raw_ack)
            if ack is None or "error" in ack:
                raise ModelError(f"Gemini Live setup failed: {ack or raw_ack!r}")
        except Exception as exc:
            await self._safe_close(ws)
            if isinstance(exc, ModelError):
                raise
            raise ModelError(f"Gemini Live handshake failed: {exc}") from exc

        self._ws = ws
        self._connected = True

    async def push_frame(self, frame: ScreenFrame, *, ts: float | None = None) -> None:
        """Continuously push a changed JPEG frame over `realtimeInput.video`."""
        del ts
        if not self.is_connected or self._ws is None or not frame.jpeg_bytes:
            return
        payload = {
            "realtimeInput": {
                "video": {
                    "mimeType": "image/jpeg",
                    "data": base64.b64encode(frame.jpeg_bytes).decode("ascii"),
                }
            }
        }
        async with self._send_lock:
            if not self.is_connected or self._ws is None:
                return
            try:
                await self._ws.send(json.dumps(payload))
                self._last_pushed_bytes = frame.jpeg_bytes
            except Exception as exc:
                self._connected = False
                raise ModelError(f"Gemini Live frame push failed: {exc}") from exc

    async def stream(
        self,
        messages: list[ModelMessage],
        *,
        max_tokens: int = 512,
    ) -> AsyncIterator[str]:
        del max_tokens
        system_parts = [m.text for m in messages if m.role == "system" and m.text]
        system_text = "\n\n".join(system_parts) if system_parts else None
        if not self.is_connected:
            await self.connect(system_instruction=system_text)

        assert self._ws is not None
        user_messages = [m for m in messages if m.role == "user"]
        parts: list[dict[str, Any]] = []
        if user_messages:
            latest_user = user_messages[-1]
            # Include all leading text-only user messages (e.g. session context + Task).
            leading_texts: list[str] = []
            for msg in user_messages[:-1]:
                if msg.images:
                    break
                if msg.text:
                    leading_texts.append(msg.text)
            if leading_texts:
                parts.append({"text": "\n\n".join(leading_texts)})
            if latest_user.text:
                parts.append({"text": latest_user.text})
            for img in latest_user.images:
                if img.jpeg_bytes and img.jpeg_bytes != self._last_pushed_bytes:
                    parts.append(
                        {
                            "inlineData": {
                                "mimeType": "image/jpeg",
                                "data": base64.b64encode(img.jpeg_bytes).decode("ascii"),
                            }
                        }
                    )
        if not parts:
            parts.append({"text": "Next DSL commands:"})

        turn_payload = {
            "clientContent": {
                "turns": [{"role": "user", "parts": parts}],
                "turnComplete": True,
            }
        }
        turn_completed = False
        try:
            async with self._send_lock:
                try:
                    await self._ws.send(json.dumps(turn_payload))
                except Exception as exc:
                    self._connected = False
                    raise ModelError(f"Gemini Live send failed: {exc}") from exc

            while True:
                try:
                    raw = await asyncio.wait_for(self._ws.recv(), timeout=self.timeout)
                except Exception as exc:
                    self._connected = False
                    raise ModelError(f"Gemini Live recv failed: {exc}") from exc

                obj = _decode_ws_json(raw)
                if obj is None:
                    continue
                if "error" in obj:
                    raise ModelError(f"Gemini Live error: {obj['error']}")

                server_content = obj.get("serverContent")
                if not isinstance(server_content, dict):
                    continue

                if server_content.get("turnComplete"):
                    turn_completed = True

                model_turn = server_content.get("modelTurn")
                if isinstance(model_turn, dict):
                    turn_parts = model_turn.get("parts")
                    if isinstance(turn_parts, list):
                        for part in turn_parts:
                            if isinstance(part, dict):
                                text = part.get("text")
                                if isinstance(text, str) and text:
                                    yield text

                if turn_completed:
                    break
        finally:
            if not turn_completed:
                await self.aclose()

    async def _safe_close(self, ws: WebSocketTransport | None) -> None:
        if ws is None:
            return
        try:
            await ws.close()
        except Exception:
            pass

    async def aclose(self) -> None:
        ws = self._ws
        self._ws = None
        self._connected = False
        self._last_pushed_bytes = None
        await self._safe_close(ws)


class OpenAIRealtimeModel:
    """Persistent WebSocket client for OpenAI / Copilot WebSocket `/responses`."""

    def __init__(
        self,
        model: str = DEFAULT_OPENAI_MODEL,
        *,
        base_url: str | None = None,
        ws_url: str | None = None,
        api_key: str | None = None,
        reasoning_effort: str = "none",
        extra_headers: dict[str, str] | None = None,
        timeout: float = 30.0,
        ws_factory: WSFactory | None = None,
    ) -> None:
        self.model = model
        self.model_name = model
        raw_base = base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE_URL
        self.base_url = raw_base.rstrip("/")
        self.ws_url = ws_url or _http_to_ws_url(self.base_url, "/responses")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.reasoning_effort = reasoning_effort
        self._extra_headers = dict(extra_headers or {})
        self.timeout = timeout
        self._ws_factory: WSFactory = ws_factory or _default_ws_factory
        self._ws: WebSocketTransport | None = None
        self._send_lock = asyncio.Lock()
        self._connected = False
        self._pushed_frames: int = 0

    @property
    def is_connected(self) -> bool:
        return self._connected and self._ws is not None

    def _build_headers(self) -> dict[str, str]:
        headers = dict(self._extra_headers)
        if self.api_key and "Authorization" not in headers:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def connect(self) -> None:
        if self.is_connected:
            return
        try:
            self._ws = await self._ws_factory(
                self.ws_url, self._build_headers(), self.timeout
            )
            self._connected = True
        except Exception as exc:
            self._connected = False
            raise ModelError(f"OpenAI WS connect failed: {exc}") from exc

    async def push_frame(self, frame: ScreenFrame, *, ts: float | None = None) -> None:
        """Push a changed frame as an input image item over the persistent WebSocket."""
        del ts
        if not self.is_connected or self._ws is None or not frame.jpeg_bytes:
            return
        event = {
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": _encode_jpeg_data_url(frame.jpeg_bytes),
                    }
                ],
            },
        }
        async with self._send_lock:
            if not self.is_connected or self._ws is None:
                return
            try:
                await self._ws.send(json.dumps(event))
                self._pushed_frames += 1
            except Exception as exc:
                self._connected = False
                raise ModelError(f"OpenAI WS frame push failed: {exc}") from exc

    async def stream(
        self,
        messages: list[ModelMessage],
        *,
        max_tokens: int = 512,
    ) -> AsyncIterator[str]:
        if not self.is_connected:
            await self.connect()
        assert self._ws is not None

        response_body: dict[str, Any] = {
            "model": self.model,
            "input": _build_responses_input(messages),
            "max_output_tokens": max_tokens,
        }
        if self.reasoning_effort:
            response_body["reasoning"] = {"effort": self.reasoning_effort}

        req_event = {
            "type": "response.create",
            "response": response_body,
        }
        turn_completed = False
        try:
            async with self._send_lock:
                try:
                    await self._ws.send(json.dumps(req_event))
                except Exception as exc:
                    self._connected = False
                    raise ModelError(f"OpenAI WS send failed: {exc}") from exc

            while True:
                try:
                    raw = await asyncio.wait_for(self._ws.recv(), timeout=self.timeout)
                except Exception as exc:
                    self._connected = False
                    raise ModelError(f"OpenAI WS recv failed: {exc}") from exc

                obj = _decode_ws_json(raw)
                if obj is None:
                    continue
                ev_type = obj.get("type")
                if ev_type in ("response.output_text.delta", "response.text.delta"):
                    delta = obj.get("delta")
                    if isinstance(delta, str) and delta:
                        yield delta
                elif ev_type in ("response.completed", "response.done"):
                    turn_completed = True
                    break
                elif ev_type in ("error", "response.failed"):
                    msg = obj.get("message") or obj.get("error") or obj
                    raise ModelError(f"OpenAI WS stream error: {msg}")
        finally:
            if not turn_completed:
                await self.aclose()

    async def aclose(self) -> None:
        ws = self._ws
        self._ws = None
        self._connected = False
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass


class FallbackLiveModel:
    """Wraps a live WebSocket model with seamless fallback to an HTTP SSE ModelClient."""

    def __init__(
        self,
        live: LiveModelClient,
        fallback: ModelClient,
        *,
        on_fallback: Callable[[Exception], None] | None = None,
    ) -> None:
        self._live = live
        self._fallback = fallback
        self._on_fallback = on_fallback
        self._using_fallback = False
        self._fallback_reason: str | None = None

    @property
    def model_name(self) -> str:
        if self._using_fallback:
            return self._fallback.model_name
        return self._live.model_name

    @property
    def using_fallback(self) -> bool:
        return self._using_fallback

    @property
    def fallback_reason(self) -> str | None:
        return self._fallback_reason

    def _activate_fallback(self, exc: Exception) -> None:
        if not self._using_fallback:
            self._using_fallback = True
            self._fallback_reason = str(exc)
            if self._on_fallback is not None:
                self._on_fallback(exc)

    async def connect(self) -> None:
        if self._using_fallback:
            return
        try:
            await self._live.connect()
        except Exception as exc:
            self._activate_fallback(exc)
            await self._live.aclose()

    async def push_frame(self, frame: ScreenFrame, *, ts: float | None = None) -> None:
        if self._using_fallback:
            return
        try:
            await self._live.push_frame(frame, ts=ts)
        except Exception as exc:
            self._activate_fallback(exc)
            await self._live.aclose()

    async def stream(
        self,
        messages: list[ModelMessage],
        *,
        max_tokens: int = 512,
    ) -> AsyncIterator[str]:
        if not self._using_fallback:
            yielded = False
            try:
                async for chunk in self._live.stream(messages, max_tokens=max_tokens):
                    yielded = True
                    yield chunk
                return
            except Exception as exc:
                if yielded:
                    raise
                self._activate_fallback(exc)
                await self._live.aclose()

        async for chunk in self._fallback.stream(messages, max_tokens=max_tokens):
            yield chunk

    async def aclose(self) -> None:
        await self._live.aclose()
        await self._fallback.aclose()
