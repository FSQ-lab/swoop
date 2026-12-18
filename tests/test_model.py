from __future__ import annotations

import asyncio
import base64
import json
import time
from pathlib import Path

import httpx
import pytest

from swoop.model import (
    DEFAULT_COPILOT_MODEL,
    GitHubCopilotModel,
    ModelClient,
    OpenAICompatModel,
    create_model_client,
    discover_github_oauth_token,
)
from swoop.types import ModelMessage, ScreenFrame


async def _collect(client: ModelClient, messages: list[ModelMessage], max_tokens: int = 256) -> str:
    chunks: list[str] = []
    async for chunk in client.stream(messages, max_tokens=max_tokens):
        chunks.append(chunk)
    return "".join(chunks)


def _sse_bytes(events: list[str]) -> bytes:
    return ("\n".join(events) + "\n\n").encode("utf-8")


def test_responses_sse_streaming_and_reasoning_effort_none() -> None:
    captured: list[tuple[str, dict[str, str], dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append((str(request.url), dict(request.headers), body))
        sse = _sse_bytes(
            [
                "event: response.output_text.delta",
                'data: {"type":"response.output_text.delta","delta":"click #1\\n"}',
                "",
                "event: response.output_text.delta",
                'data: {"type":"response.output_text.delta","delta":"done ok"}',
                "",
                "event: response.completed",
                'data: {"type":"response.completed"}',
            ]
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    frame = ScreenFrame(jpeg_bytes=b"\xff\xd8\xff\xd9", width=100, height=100)
    messages = [
        ModelMessage(role="system", text="You are a desktop agent."),
        ModelMessage(role="user", text="Click the button", images=[frame]),
        ModelMessage(role="assistant", text="note thinking"),
    ]

    async def run() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            model = OpenAICompatModel(
                model="gpt-5.4-mini",
                base_url="https://api.example.test/v1",
                api_key="sk-test",
                reasoning_effort="none",
                client=http,
            )
            return await _collect(model, messages, max_tokens=128)

    result = asyncio.run(run())
    assert result == "click #1\ndone ok"
    assert len(captured) == 1
    url, headers, body = captured[0]
    assert url == "https://api.example.test/v1/responses"
    assert headers["authorization"] == "Bearer sk-test"
    assert body["model"] == "gpt-5.4-mini"
    assert body["stream"] is True
    assert body["max_output_tokens"] == 128
    assert body["reasoning"] == {"effort": "none"}

    # Check input structure: system input_text, user input_text + input_image, assistant output_text
    assert body["input"][0] == {
        "role": "system",
        "content": [{"type": "input_text", "text": "You are a desktop agent."}],
    }
    expected_b64 = base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii")
    assert body["input"][1] == {
        "role": "user",
        "content": [
            {"type": "input_text", "text": "Click the button"},
            {"type": "input_image", "image_url": f"data:image/jpeg;base64,{expected_b64}"},
        ],
    }
    assert body["input"][2] == {
        "role": "assistant",
        "content": [{"type": "output_text", "text": "note thinking"}],
    }


def test_responses_sse_inserts_newline_between_output_text_parts() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        sse = _sse_bytes(
            [
                "event: response.output_text.delta",
                'data: {"type":"response.output_text.delta","item_id":"msg_1","content_index":0,"delta":"press ctrl+w"}',
                "",
                "event: response.output_text.done",
                'data: {"type":"response.output_text.done","item_id":"msg_1","content_index":0}',
                "",
                "event: response.output_text.delta",
                'data: {"type":"response.output_text.delta","item_id":"msg_2","content_index":0,"delta":"wait 1000"}',
                "",
                "event: response.completed",
                'data: {"type":"response.completed"}',
            ]
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    async def run() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            model = OpenAICompatModel(
                model="gpt-5.4-mini",
                base_url="https://api.example.test/v1",
                api_key="sk-test",
                client=http,
            )
            return await _collect(model, [ModelMessage(role="user", text="hi")])

    assert asyncio.run(run()) == "press ctrl+w\nwait 1000"


def test_chat_completions_sse_streaming_with_image() -> None:
    captured: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append((str(request.url), body))
        sse = _sse_bytes(
            [
                'data: {"choices":[{"delta":{"role":"assistant"}}]}',
                'data: {"choices":[{"delta":{"content":"open "}}]}',
                'data: {"choices":[{"delta":{"content":"Calculator"}}]}',
                "data: [DONE]",
            ]
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    frame = ScreenFrame(jpeg_bytes=b"fakejpg", width=800, height=600)
    messages = [
        ModelMessage(role="system", text="sys"),
        ModelMessage(role="user", text="open calc", images=[frame]),
    ]

    async def run() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            model = OpenAICompatModel(
                model="gpt-4o-mini",
                base_url="https://api.example.test/v1",
                api_key="sk-chat",
                client=http,
            )
            return await _collect(model, messages, max_tokens=64)

    result = asyncio.run(run())
    assert result == "open Calculator"
    assert len(captured) == 1
    url, body = captured[0]
    assert url == "https://api.example.test/v1/chat/completions"
    assert body["max_tokens"] == 64
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    expected_b64 = base64.b64encode(b"fakejpg").decode("ascii")
    assert body["messages"][1] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "open calc"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{expected_b64}"}},
        ],
    }


def test_auto_endpoint_falls_back_from_responses_404_to_chat() -> None:
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path.endswith("/responses"):
            return httpx.Response(404, text="Not Found")
        sse = _sse_bytes(
            [
                'data: {"choices":[{"delta":{"content":"done fallback"}}]}',
                "data: [DONE]",
            ]
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    async def run() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            model = OpenAICompatModel(
                model="gpt-5-mini",
                base_url="https://api.example.test/v1",
                api_key="sk-test",
                client=http,
            )
            first = await _collect(model, [ModelMessage(role="user", text="hi")])
            second = await _collect(model, [ModelMessage(role="user", text="hi again")])
            return f"{first}|{second}"

    out = asyncio.run(run())
    assert out == "done fallback|done fallback"
    # Second call should remember the fallback endpoint and skip /responses
    assert seen_paths == ["/v1/responses", "/v1/chat/completions", "/v1/chat/completions"]


def test_empty_stream_retry() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            # First response completes cleanly with zero text deltas
            sse = _sse_bytes(['data: {"type":"response.completed"}'])
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        sse = _sse_bytes(
            [
                'data: {"type":"response.output_text.delta","delta":"done recovered"}',
                'data: {"type":"response.completed"}',
            ]
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    async def run() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            model = OpenAICompatModel(
                model="gpt-5.4-mini",
                base_url="https://api.example.test/v1",
                api_key="sk-test",
                client=http,
            )
            return await _collect(model, [ModelMessage(role="user", text="go")])

    result = asyncio.run(run())
    assert result == "done recovered"
    assert calls == 2


def test_copilot_token_exchange_and_vision_header() -> None:
    token_calls = 0
    model_headers: list[dict[str, str]] = []
    model_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal token_calls
        if str(request.url) == "https://api.github.com/copilot_internal/v2/token":
            token_calls += 1
            assert request.headers["authorization"] == "token ghu_test_oauth"
            return httpx.Response(
                200,
                json={
                    "token": "tid=copilot-jwt",
                    "expires_at": int(time.time()) + 3600,
                    "endpoints": {"api": "https://api.custom.githubcopilot.com"},
                },
            )
        model_urls.append(str(request.url))
        model_headers.append(dict(request.headers))
        sse = _sse_bytes(
            [
                'data: {"type":"response.output_text.delta","delta":"done vision"}',
                'data: {"type":"response.completed"}',
            ]
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    frame = ScreenFrame(jpeg_bytes=b"\xff\xd8\xff\xd9", width=640, height=480)

    async def run() -> tuple[str, str]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            model = GitHubCopilotModel(
                oauth_token="ghu_test_oauth",
                client=http,
            )
            assert model.model_name == DEFAULT_COPILOT_MODEL
            assert model.reasoning_effort == "none"
            with_img = await _collect(
                model, [ModelMessage(role="user", text="see screen", images=[frame])]
            )
            without_img = await _collect(
                model, [ModelMessage(role="user", text="text only")]
            )
            return with_img, without_img

    r1, r2 = asyncio.run(run())
    assert r1 == "done vision"
    assert r2 == "done vision"
    # Token exchange should be cached across both requests
    assert token_calls == 1
    assert model_urls == [
        "https://api.custom.githubcopilot.com/responses",
        "https://api.custom.githubcopilot.com/responses",
    ]
    # First request has images -> Copilot-Vision-Request: true
    assert model_headers[0]["authorization"] == "Bearer tid=copilot-jwt"
    assert model_headers[0]["copilot-vision-request"] == "true"
    assert model_headers[0]["copilot-integration-id"] == "vscode-chat"
    assert model_headers[0]["openai-intent"] == "conversation-panel"
    assert "editor-version" in model_headers[0]
    # Second request has no images -> Copilot-Vision-Request omitted
    assert "copilot-vision-request" not in model_headers[1]


def test_discover_github_oauth_token_priority(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("GITHUB_COPILOT_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    # Freefall fallback file
    ff_dir = tmp_path / ".config" / "freefall"
    ff_dir.mkdir(parents=True)
    (ff_dir / "copilot_token.json").write_text(
        json.dumps({"oauth_token": "ghu_from_freefall"}), encoding="utf-8"
    )
    assert discover_github_oauth_token() == "ghu_from_freefall"

    # github-copilot/apps.json takes precedence over freefall
    gh_dir = tmp_path / ".config" / "github-copilot"
    gh_dir.mkdir(parents=True)
    (gh_dir / "apps.json").write_text(
        json.dumps({"github.com:Iv1": {"oauth_token": "ghu_from_apps"}}), encoding="utf-8"
    )
    assert discover_github_oauth_token() == "ghu_from_apps"

    # Env var takes precedence over files
    monkeypatch.setenv("GH_TOKEN", "ghu_from_gh_env")
    assert discover_github_oauth_token() == "ghu_from_gh_env"
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN", "ghu_from_copilot_env")
    assert discover_github_oauth_token() == "ghu_from_copilot_env"


def test_create_model_client_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    # auto without OPENAI_API_KEY/api_key/base_url -> GitHubCopilotModel
    c1 = create_model_client("auto")
    assert isinstance(c1, GitHubCopilotModel)
    assert c1.model_name == DEFAULT_COPILOT_MODEL
    assert c1.reasoning_effort == "none"

    # auto with api_key -> OpenAICompatModel
    c2 = create_model_client("auto", api_key="sk-123")
    assert isinstance(c2, OpenAICompatModel)
    assert not isinstance(c2, GitHubCopilotModel)

    # auto with base_url -> OpenAICompatModel
    c3 = create_model_client("auto", base_url="http://localhost:11434/v1")
    assert isinstance(c3, OpenAICompatModel)
    assert not isinstance(c3, GitHubCopilotModel)

    # auto with OPENAI_API_KEY env var -> OpenAICompatModel
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    c4 = create_model_client("auto")
    assert isinstance(c4, OpenAICompatModel)
    assert not isinstance(c4, GitHubCopilotModel)

    # explicit providers
    assert isinstance(create_model_client("copilot"), GitHubCopilotModel)
    assert isinstance(create_model_client("github-copilot", model="gpt-5"), GitHubCopilotModel)
    c_oa = create_model_client("openai-compat", model="gpt-4o", reasoning_effort="low")
    assert isinstance(c_oa, OpenAICompatModel)
    assert not isinstance(c_oa, GitHubCopilotModel)
    assert c_oa.model_name == "gpt-4o"
    assert c_oa.reasoning_effort == "low"

    with pytest.raises(ValueError, match="Unknown model provider"):
        create_model_client("anthropic")

    async def close_all() -> None:
        for client in (c1, c2, c3, c4, c_oa):
            await client.aclose()

    asyncio.run(close_all())


def test_discover_github_oauth_token_uses_saved_auth_priority(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from swoop.auth import ProviderCredential, save_credential

    monkeypatch.delenv("GITHUB_COPILOT_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setenv("SWOOP_CONFIG_DIR", str(tmp_path / "swoop"))

    # Copilot apps.json present
    gh_dir = tmp_path / "home" / ".config" / "github-copilot"
    gh_dir.mkdir(parents=True)
    (gh_dir / "apps.json").write_text(
        json.dumps({"github.com:Iv1": {"oauth_token": "ghu_from_apps"}}), encoding="utf-8"
    )
    assert discover_github_oauth_token() == "ghu_from_apps"

    # Saved auth.json takes precedence over apps.json
    save_credential(ProviderCredential(provider="copilot", oauth_token="ghu_from_swoop_auth"))
    assert discover_github_oauth_token() == "ghu_from_swoop_auth"

    # Env var still takes precedence over saved auth.json
    monkeypatch.setenv("GH_TOKEN", "ghu_from_env")
    assert discover_github_oauth_token() == "ghu_from_env"


def test_create_model_client_loads_saved_config_and_auth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from swoop.auth import ProviderCredential, SwoopConfig, save_config, save_credential
    from swoop.live_model import GeminiLiveModel

    monkeypatch.setenv("SWOOP_CONFIG_DIR", str(tmp_path))
    for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    # 1. auth.json only (config.provider == "auto") -> picks first configured provider
    save_credential(
        ProviderCredential(
            provider="openai-compat",
            api_key="sk-saved-compat",
            base_url="http://localhost:8000/v1",
            model="qwen-vl",
        )
    )
    c_auth_only = create_model_client("auto")
    assert isinstance(c_auth_only, OpenAICompatModel)
    assert not isinstance(c_auth_only, GitHubCopilotModel)
    assert c_auth_only.api_key == "sk-saved-compat"
    assert c_auth_only.base_url == "http://localhost:8000/v1"
    assert c_auth_only.model_name == "qwen-vl"

    # 2. saved config.provider == "gemini" + saved gemini credential
    save_credential(ProviderCredential(provider="gemini", api_key="gem-saved"))
    save_config(SwoopConfig(provider="gemini", model="gemini-2.5-pro"))
    c_cfg_gem = create_model_client("auto")
    assert isinstance(c_cfg_gem, GeminiLiveModel)
    assert c_cfg_gem.api_key == "gem-saved"
    assert c_cfg_gem.model_name == "gemini-2.5-pro"

    # 3. Explicit provider fills missing fields from auth.json, but explicit args win
    c_explicit = create_model_client("openai-compat")
    assert isinstance(c_explicit, OpenAICompatModel)
    assert c_explicit.api_key == "sk-saved-compat"
    assert c_explicit.base_url == "http://localhost:8000/v1"
    assert c_explicit.model_name == "qwen-vl"

    c_override = create_model_client(
        "openai-compat",
        model="custom-model",
        base_url="http://127.0.0.1:9000/v1",
        api_key="sk-explicit",
    )
    assert isinstance(c_override, OpenAICompatModel)
    assert c_override.api_key == "sk-explicit"
    assert c_override.base_url == "http://127.0.0.1:9000/v1"
    assert c_override.model_name == "custom-model"

    # 4. Saved credential is used as a unit and NOT mixed with ambient env vars
    monkeypatch.setenv("OPENAI_API_KEY", "sk-ambient-env")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://ambient.example/v1")
    c_unit = create_model_client("openai-compat")
    assert isinstance(c_unit, OpenAICompatModel)
    assert c_unit.api_key == "sk-saved-compat"
    assert c_unit.base_url == "http://localhost:8000/v1"

    # Unauthenticated saved openai-compat endpoint must NOT pick up ambient OPENAI_API_KEY
    save_credential(
        ProviderCredential(
            provider="openai-compat",
            api_key="",
            base_url="http://localhost:11434/v1",
            model="llama-vision",
        )
    )
    c_local = create_model_client("openai-compat")
    assert isinstance(c_local, OpenAICompatModel)
    assert c_local.base_url == "http://localhost:11434/v1"
    assert c_local.api_key == ""

    # Saved openai credential without base_url must NOT pick up ambient OPENAI_BASE_URL
    save_credential(ProviderCredential(provider="openai", api_key="sk-saved-openai"))
    c_oa_saved = create_model_client("openai")
    assert isinstance(c_oa_saved, OpenAICompatModel)
    assert c_oa_saved.api_key == "sk-saved-openai"
    assert c_oa_saved.base_url == "https://api.openai.com/v1"

    # Legacy provider="auto" + OPENAI_API_KEY backward compatibility still uses env
    c_auto_env = create_model_client("auto")
    assert isinstance(c_auto_env, OpenAICompatModel)
    assert c_auto_env.api_key == "sk-ambient-env"
    assert c_auto_env.base_url == "https://ambient.example/v1"

    async def close_all() -> None:
        for client in (c_auth_only, c_explicit, c_override, c_unit, c_local, c_oa_saved, c_auto_env):
            await client.aclose()
    asyncio.run(close_all())


def test_create_model_client_explicit_reasoning_effort_none_overrides_saved_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from swoop.auth import SwoopConfig, save_config

    monkeypatch.setenv("SWOOP_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    save_config(SwoopConfig(provider="copilot", reasoning_effort="high"))

    # Omitted reasoning_effort (None) inherits saved "high"
    c_inherited = create_model_client("auto")
    assert isinstance(c_inherited, GitHubCopilotModel)
    assert c_inherited.reasoning_effort == "high"

    # Explicit reasoning_effort="none" overrides saved "high"
    c_explicit_none = create_model_client("auto", reasoning_effort="none")
    assert isinstance(c_explicit_none, GitHubCopilotModel)
    assert c_explicit_none.reasoning_effort == "none"

    async def close_all() -> None:
        await c_inherited.aclose()
        await c_explicit_none.aclose()

    asyncio.run(close_all())
