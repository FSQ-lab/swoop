from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

from swoop.live_model import (
    FallbackLiveModel,
    GeminiLiveModel,
    OpenAIRealtimeModel,
)
from swoop.model import ModelError, create_model_client
from swoop.types import ModelMessage, ScreenFrame


class FakeWS:
    def __init__(self, incoming: list[dict[str, Any]]) -> None:
        self.sent: list[dict[str, Any]] = []
        self._incoming = [json.dumps(m) for m in incoming]
        self.closed = False

    async def send(self, data: str | bytes) -> None:
        text = data.decode("utf-8") if isinstance(data, bytes) else data
        self.sent.append(json.loads(text))

    async def recv(self) -> str | bytes:
        if not self._incoming:
            raise RuntimeError("WS closed")
        return self._incoming.pop(0)

    async def close(self) -> None:
        self.closed = True


class FakeHTTPModel:
    model_name = "fallback-http-sse"

    def __init__(self, chunks: list[str]) -> None:
        self._chunks = chunks
        self.calls = 0
        self.closed = False

    async def stream(
        self, messages: list[ModelMessage], *, max_tokens: int = 512
    ) -> AsyncIterator[str]:
        del messages, max_tokens
        self.calls += 1
        for c in self._chunks:
            yield c

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_gemini_live_model_setup_push_frame_and_stream() -> None:
    fake_ws = FakeWS(
        incoming=[
            {"setupComplete": {}},
            {"serverContent": {"modelTurn": {"parts": [{"text": "click #1\n"}]}}},
            {
                "serverContent": {
                    "modelTurn": {"parts": [{"text": "done ok\n"}]},
                    "turnComplete": True,
                }
            },
        ]
    )
    seen_urls: list[str] = []

    async def ws_factory(url: str, headers: dict[str, str], timeout: float) -> FakeWS:
        del headers, timeout
        seen_urls.append(url)
        return fake_ws

    model = GeminiLiveModel(
        model="gemini-2.5-flash",
        api_key="gem-test-key",
        ws_factory=ws_factory,
    )
    frame = ScreenFrame(jpeg_bytes=b"\xff\xd8\xff\xd9", width=1280, height=720)
    messages = [
        ModelMessage(role="system", text="System instructions"),
        ModelMessage(role="user", text="Task: open settings"),
        ModelMessage(role="user", text="Turn 1 observation", images=[frame]),
    ]

    await model.connect(system_instruction="System instructions")
    await model.push_frame(frame)

    out: list[str] = []
    async for chunk in model.stream(messages):
        out.append(chunk)
    await model.aclose()

    assert "".join(out) == "click #1\ndone ok\n"
    assert seen_urls[0].endswith("key=gem-test-key")
    assert fake_ws.sent[0]["setup"]["model"] == "models/gemini-2.5-flash"
    assert fake_ws.sent[0]["setup"]["generationConfig"]["responseModalities"] == ["TEXT"]
    # Second sent payload is realtimeInput.video frame push.
    rt_video = fake_ws.sent[1]["realtimeInput"]["video"]
    assert rt_video["mimeType"] == "image/jpeg"
    assert rt_video["data"] == base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii")
    # Third payload is clientContent turn (without duplicating already-pushed frame).
    client_turn = fake_ws.sent[2]["clientContent"]
    assert client_turn["turnComplete"] is True
    assert all("inlineData" not in p for p in client_turn["turns"][0]["parts"])
    assert fake_ws.closed is True


@pytest.mark.asyncio
async def test_openai_realtime_model_ws_push_and_stream() -> None:
    fake_ws = FakeWS(
        incoming=[
            {"type": "response.output_text.delta", "delta": "press ctrl+l\n"},
            {"type": "response.output_text.delta", "delta": 'type "edge://settings"\n'},
            {"type": "response.completed"},
        ]
    )
    seen_headers: list[dict[str, str]] = []
    seen_urls: list[str] = []

    async def ws_factory(url: str, headers: dict[str, str], timeout: float) -> FakeWS:
        del timeout
        seen_urls.append(url)
        seen_headers.append(headers)
        return fake_ws

    model = OpenAIRealtimeModel(
        model="gpt-5.4-mini",
        base_url="https://api.example.test/v1",
        api_key="sk-live-test",
        ws_factory=ws_factory,
    )
    frame = ScreenFrame(jpeg_bytes=b"\xff\xd8\xff\xd9", width=1280, height=720)
    messages = [
        ModelMessage(role="system", text="sys"),
        ModelMessage(role="user", text="open settings", images=[frame]),
    ]

    await model.connect()
    await model.push_frame(frame)
    out = [chunk async for chunk in model.stream(messages, max_tokens=200)]
    await model.aclose()

    assert "".join(out) == 'press ctrl+l\ntype "edge://settings"\n'
    assert seen_urls[0] == "wss://api.example.test/v1/responses"
    assert seen_headers[0]["Authorization"] == "Bearer sk-live-test"
    assert fake_ws.sent[0]["type"] == "conversation.item.create"
    assert fake_ws.sent[1]["type"] == "response.create"
    assert fake_ws.sent[1]["response"]["max_output_tokens"] == 200
    assert fake_ws.closed is True


@pytest.mark.asyncio
async def test_fallback_live_model_switches_to_http_sse_on_ws_failure() -> None:
    async def failing_ws_factory(
        url: str, headers: dict[str, str], timeout: float
    ) -> FakeWS:
        del url, headers, timeout
        raise ConnectionRefusedError("WS upgrade 404")

    live = OpenAIRealtimeModel(
        model="gpt-5.4-mini",
        api_key="sk-test",
        ws_factory=failing_ws_factory,
    )
    fallback = FakeHTTPModel(["click #2\n", "done fallback\n"])
    reasons: list[str] = []
    wrapped = FallbackLiveModel(live, fallback, on_fallback=lambda e: reasons.append(str(e)))

    messages = [ModelMessage(role="user", text="do thing")]
    out = [chunk async for chunk in wrapped.stream(messages)]
    assert "".join(out) == "click #2\ndone fallback\n"
    assert wrapped.using_fallback is True
    assert wrapped.model_name == "fallback-http-sse"
    assert len(reasons) == 1
    assert fallback.calls == 1

    # Subsequent frame push is a safe no-op and stream goes straight to fallback.
    await wrapped.push_frame(ScreenFrame(jpeg_bytes=b"abc", width=10, height=10))
    out2 = [chunk async for chunk in wrapped.stream(messages)]
    assert "".join(out2) == "click #2\ndone fallback\n"
    assert fallback.calls == 2

    await wrapped.aclose()
    assert fallback.closed is True


def test_create_model_client_live_and_gemini_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    gem = create_model_client(provider="gemini-live", api_key="gem-key")
    assert isinstance(gem, GeminiLiveModel)

    live_openai = create_model_client(
        provider="openai",
        model="gpt-5.4-mini",
        api_key="sk-test",
        live=True,
    )
    assert isinstance(live_openai, FallbackLiveModel)
    assert live_openai.model_name == "gpt-5.4-mini"

    with pytest.raises(ModelError):
        # Sanity check: ModelError remains exported.
        raise ModelError("boom")


@pytest.mark.asyncio
async def test_gemini_live_model_resets_ws_on_early_stream_close() -> None:
    ws1 = FakeWS(
        [
            {"setupComplete": {}},
            {"serverContent": {"modelTurn": {"parts": [{"text": "click #1\n"}]}, "turnComplete": False}},
            {"serverContent": {"modelTurn": {"parts": [{"text": 'done "STALE_LATE_RESPONSE"\n'}]}, "turnComplete": True}},
        ]
    )
    ws2 = FakeWS(
        [
            {"setupComplete": {}},
            {"serverContent": {"modelTurn": {"parts": [{"text": 'done "FRESH_RESPONSE"\n'}]}, "turnComplete": True}},
        ]
    )
    created = [ws1, ws2]

    async def factory(_url: str, _headers: dict[str, str], _timeout: float) -> FakeWS:
        return created.pop(0)

    model = GeminiLiveModel(api_key="test-key", ws_factory=factory)
    msgs = [ModelMessage(role="user", text="Task: run 1")]

    # Start streaming, take 1 chunk, then close early (simulating stopped turn before turnComplete)
    gen1 = model.stream(msgs)
    first_chunk = await anext(gen1)
    assert first_chunk == "click #1\n"
    await gen1.aclose()

    assert ws1.closed is True
    assert model.is_connected is False

    # Next stream must reconnect on ws2 and NEVER see STALE_LATE_RESPONSE from ws1
    chunks2 = [c async for c in model.stream([ModelMessage(role="user", text="Task: run 2")])]
    assert "".join(chunks2) == 'done "FRESH_RESPONSE"\n'
    await model.aclose()


@pytest.mark.asyncio
async def test_openai_realtime_model_resets_ws_on_early_stream_close() -> None:
    ws1 = FakeWS(
        [
            {"type": "response.output_text.delta", "delta": "click #1\n"},
            {"type": "response.output_text.delta", "delta": 'done "STALE_LATE"\n'},
            {"type": "response.completed"},
        ]
    )
    ws2 = FakeWS(
        [
            {"type": "response.output_text.delta", "delta": 'done "FRESH"\n'},
            {"type": "response.completed"},
        ]
    )
    created = [ws1, ws2]

    async def factory(_url: str, _headers: dict[str, str], _timeout: float) -> FakeWS:
        return created.pop(0)

    model = OpenAIRealtimeModel(api_key="sk-test", ws_factory=factory)
    gen1 = model.stream([ModelMessage(role="user", text="Task: run 1")])
    assert await anext(gen1) == "click #1\n"
    await gen1.aclose()

    assert ws1.closed is True
    assert model.is_connected is False

    chunks2 = [c async for c in model.stream([ModelMessage(role="user", text="Task: run 2")])]
    assert "".join(chunks2) == 'done "FRESH"\n'
    await model.aclose()
