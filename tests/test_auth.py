from __future__ import annotations

import asyncio
import json
import os
import stat
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import pytest

from swoop.auth import (
    GITHUB_COPILOT_CLIENT_ID,
    PROVIDER_LABELS,
    PROVIDER_MODELS,
    DeviceCodeInfo,
    ProviderCredential,
    SwoopConfig,
    append_history,
    delete_credential,
    get_config_dir,
    has_any_credentials,
    load_auth,
    load_config,
    load_history,
    poll_github_device_token,
    save_config,
    save_credential,
    start_github_device_flow,
)


def test_get_config_dir_priority(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("SWOOP_CONFIG_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    assert get_config_dir() == tmp_path / ".config" / "swoop"

    env_dir = tmp_path / "env_swoop"
    monkeypatch.setenv("SWOOP_CONFIG_DIR", str(env_dir))
    assert get_config_dir() == env_dir

    explicit = tmp_path / "explicit_swoop"
    assert get_config_dir(explicit) == explicit


def test_provider_labels_and_models_metadata() -> None:
    expected = {"copilot", "openai", "gemini", "openai-compat"}
    assert set(PROVIDER_LABELS.keys()) == expected
    assert set(PROVIDER_MODELS.keys()) == expected
    for prov in expected:
        assert PROVIDER_LABELS[prov]
        assert len(PROVIDER_MODELS[prov]) >= 1


def test_auth_persistence_permissions_and_delete(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SWOOP_CONFIG_DIR", str(tmp_path))
    assert load_auth() == {}

    save_credential(ProviderCredential(provider="openai", api_key="sk-test", model="gpt-4o"))
    save_credential(ProviderCredential(provider="copilot", oauth_token="ghu_saved"))

    auth_file = tmp_path / "auth.json"
    assert auth_file.is_file()
    if os.name == "posix":
        mode = stat.S_IMODE(auth_file.stat().st_mode)
        assert mode == 0o600

    loaded = load_auth()
    assert set(loaded.keys()) == {"openai", "copilot"}
    assert loaded["openai"].api_key == "sk-test"
    assert loaded["openai"].model == "gpt-4o"
    assert loaded["copilot"].oauth_token == "ghu_saved"

    assert delete_credential("nonexistent") == []
    assert delete_credential("openai") == ["openai"]
    assert list(load_auth().keys()) == ["copilot"]

    assert delete_credential(None) == ["copilot"]
    assert load_auth() == {}


def test_config_persistence_roundtrip(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SWOOP_CONFIG_DIR", str(tmp_path))
    default_cfg = load_config()
    assert default_cfg == SwoopConfig()

    custom = SwoopConfig(
        provider="openai-compat",
        model="qwen2.5-vl-72b-instruct",
        base_url="http://localhost:11434/v1",
        reasoning_effort="low",
        auto_confirm=True,
        stream_mode=False,
    )
    save_config(custom)
    assert load_config() == custom


def test_history_dedup_and_limit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SWOOP_CONFIG_DIR", str(tmp_path))
    assert load_history() == []

    append_history("open notes")
    append_history("open notes")  # consecutive duplicate ignored
    append_history("   ")  # empty ignored
    append_history("check mail")
    append_history("open notes")  # non-consecutive duplicate kept

    assert load_history() == ["open notes", "check mail", "open notes"]

    res = append_history("fourth task", limit=2)
    assert res == ["open notes", "fourth task"]
    assert load_history(limit=2) == ["open notes", "fourth task"]


def test_has_any_credentials_sources(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg_dir = tmp_path / "cfg"
    monkeypatch.setenv("SWOOP_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    for key in (
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GITHUB_COPILOT_TOKEN",
        "GH_TOKEN",
        "LOCALAPPDATA",
    ):
        monkeypatch.delenv(key, raising=False)

    assert has_any_credentials() is False

    # 1. Env var
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    assert has_any_credentials() is True
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert has_any_credentials() is False

    # 2. Local Copilot apps.json
    copilot_dir = tmp_path / "home" / ".config" / "github-copilot"
    copilot_dir.mkdir(parents=True)
    apps_file = copilot_dir / "apps.json"
    apps_file.write_text(json.dumps({"github.com:Iv1": {"oauth_token": "ghu_apps"}}), encoding="utf-8")
    assert has_any_credentials() is True
    apps_file.unlink()
    assert has_any_credentials() is False

    # 3. auth.json
    save_credential(ProviderCredential(provider="gemini", api_key="gem-key"))
    assert has_any_credentials() is True


def test_start_github_device_flow_success_and_error() -> None:
    captured: list[tuple[str, dict[str, str], dict[str, list[str]]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        form = parse_qs(request.content.decode("utf-8"))
        captured.append((str(request.url), dict(request.headers), form))
        return httpx.Response(
            200,
            json={
                "device_code": "dev-123",
                "user_code": "ABCD-1234",
                "verification_uri": "https://github.com/login/device",
                "expires_in": 900,
                "interval": 5,
            },
        )

    async def run() -> DeviceCodeInfo:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await start_github_device_flow(client=client)

    info = asyncio.run(run())
    assert info == DeviceCodeInfo(
        device_code="dev-123",
        user_code="ABCD-1234",
        verification_uri="https://github.com/login/device",
        expires_in=900,
        interval=5,
    )
    assert len(captured) == 1
    url, headers, form = captured[0]
    assert url == "https://github.com/login/device/code"
    assert headers.get("accept") == "application/json"
    assert form["client_id"] == [GITHUB_COPILOT_CLIENT_ID]
    assert form["scope"] == ["read:user"]

    # HTTP error case
    def err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="server error")

    async def run_err() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(err_handler)) as client:
            await start_github_device_flow(client=client)

    with pytest.raises(RuntimeError, match="HTTP 500"):
        asyncio.run(run_err())


def test_poll_github_device_token_pending_slowdown_and_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = [
        {"error": "authorization_pending"},
        {"error": "slow_down"},
        {"access_token": "gho_final_token", "token_type": "bearer"},
    ]
    calls = 0
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        form = parse_qs(request.content.decode("utf-8"))
        assert form["client_id"] == [GITHUB_COPILOT_CLIENT_ID]
        assert form["device_code"] == ["dev-xyz"]
        assert form["grant_type"] == ["urn:ietf:params:oauth:grant-type:device_code"]
        payload = responses[calls]
        calls += 1
        return httpx.Response(200, json=payload)

    info = DeviceCodeInfo(
        device_code="dev-xyz",
        user_code="WXYZ-9999",
        verification_uri="https://github.com/login/device",
        expires_in=600,
        interval=2,
    )

    async def run() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await poll_github_device_token(info, client=client)

    token = asyncio.run(run())
    assert token == "gho_final_token"
    assert calls == 3
    assert sleeps == [2.0, 7.0]


def test_poll_github_device_token_errors_and_cancel() -> None:
    info = DeviceCodeInfo(
        device_code="dev-err",
        user_code="ERR-0001",
        verification_uri="https://github.com/login/device",
        expires_in=600,
        interval=0,
    )

    for err_code, match in (
        ("expired_token", "expired"),
        ("access_denied", "denied"),
    ):
        def handler(_req: httpx.Request, code: str = err_code) -> httpx.Response:
            return httpx.Response(200, json={"error": code})

        async def run(h=handler) -> str:
            async with httpx.AsyncClient(transport=httpx.MockTransport(h)) as client:
                return await poll_github_device_token(info, client=client)

        with pytest.raises(RuntimeError, match=match):
            asyncio.run(run())

    # Cancellation via cancel_event
    cancel_event = asyncio.Event()
    cancel_event.set()

    def never_called(_req: httpx.Request) -> httpx.Response:
        raise AssertionError("Should not poll after cancel_event is set")

    async def run_cancel() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(never_called)) as client:
            return await poll_github_device_token(
                info, client=client, cancel_event=cancel_event
            )

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run_cancel())


def test_oauth_errors_do_not_leak_raw_body_or_device_code() -> None:
    # 1. Incomplete device flow response must not leak device_code
    def incomplete_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"device_code": "SECRET_DEVICE_CODE_123", "user_code": "ABCD-1234"},
        )

    async def run_incomplete() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(incomplete_handler)) as client:
            await start_github_device_flow(client=client)

    with pytest.raises(RuntimeError) as exc_info:
        asyncio.run(run_incomplete())
    assert "SECRET_DEVICE_CODE_123" not in str(exc_info.value)
    assert "verification_uri" in str(exc_info.value)

    # 2. HTTP 500 raw body must not leak sensitive body text
    def raw_body_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal secret_token_xyz trace")

    async def run_raw_err() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(raw_body_handler)) as client:
            await start_github_device_flow(client=client)

    with pytest.raises(RuntimeError) as exc_info2:
        asyncio.run(run_raw_err())
    assert "HTTP 500" in str(exc_info2.value)
    assert "secret_token_xyz" not in str(exc_info2.value)

    # 3. Poll HTTP error must not leak raw body
    info = DeviceCodeInfo(
        device_code="SECRET_DEV_999",
        user_code="ERR-0001",
        verification_uri="https://github.com/login/device",
        expires_in=600,
        interval=0,
    )

    async def run_poll_err() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(raw_body_handler)) as client:
            await poll_github_device_token(info, client=client)

    with pytest.raises(RuntimeError) as exc_info3:
        asyncio.run(run_poll_err())
    assert "HTTP 500" in str(exc_info3.value)
    assert "secret_token_xyz" not in str(exc_info3.value)


def test_poll_github_device_token_honors_cancel_set_during_http_request() -> None:
    cancel_event = asyncio.Event()
    info = DeviceCodeInfo(
        device_code="dev-inflight",
        user_code="INFL-0001",
        verification_uri="https://github.com/login/device",
        expires_in=600,
        interval=0,
    )

    def handler(_req: httpx.Request) -> httpx.Response:
        # Simulate cancel arriving while the final HTTP request is in flight
        cancel_event.set()
        return httpx.Response(200, json={"access_token": "gho_should_not_be_returned"})

    async def run() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await poll_github_device_token(
                info, client=client, cancel_event=cancel_event
            )

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run())


def test_oauth_error_description_never_echoed_verbatim() -> None:
    info = DeviceCodeInfo(
        device_code="SECRET_DEV_CODE",
        user_code="SAFE-0001",
        verification_uri="https://github.com/login/device",
        expires_in=600,
        interval=0,
    )

    # 400 response with error_description containing sensitive text
    def bad_400(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": "incorrect_device_code",
                "error_description": "device_code SECRET_DEV_CODE is invalid",
            },
        )

    async def run_400() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(bad_400)) as client:
            await poll_github_device_token(info, client=client)

    with pytest.raises(RuntimeError) as exc_400:
        asyncio.run(run_400())
    assert "SECRET_DEV_CODE" not in str(exc_400.value)
    assert "Invalid GitHub device code" in str(exc_400.value)

    # 200 response with unknown error and sensitive error_description
    def unknown_200(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "error": "weird_upstream_error",
                "error_description": "leaked SECRET_DEV_CODE details",
            },
        )

    async def run_200() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(unknown_200)) as client:
            await poll_github_device_token(info, client=client)

    with pytest.raises(RuntimeError) as exc_200:
        asyncio.run(run_200())
    assert "SECRET_DEV_CODE" not in str(exc_200.value)
    assert "weird_upstream_error" not in str(exc_200.value)


@pytest.mark.asyncio
async def test_poll_github_device_token_cancels_blocked_post_immediately() -> None:
    cancel_event = asyncio.Event()
    post_started = asyncio.Event()
    info = DeviceCodeInfo(
        device_code="dev-blocked",
        user_code="BLK-0001",
        verification_uri="https://github.com/login/device",
        expires_in=600,
        interval=0,
    )

    class BlockingTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            post_started.set()
            await asyncio.Event().wait()  # blocks forever unless cancelled
            return httpx.Response(200, json={"access_token": "never"})  # pragma: no cover

    async with httpx.AsyncClient(transport=BlockingTransport()) as client:
        task = asyncio.create_task(
            poll_github_device_token(info, client=client, cancel_event=cancel_event)
        )
        await asyncio.wait_for(post_started.wait(), timeout=2.0)
        cancel_event.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2.0)
