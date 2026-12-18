from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import subprocess
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import httpx

from .types import ModelMessage
from .auth import ProviderCredential, load_auth, load_config

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-5.4-mini"

DEFAULT_COPILOT_BASE_URL = "https://api.individual.githubcopilot.com"
DEFAULT_COPILOT_DIRECT_BASE_URL = "https://api.githubcopilot.com"
DEFAULT_COPILOT_MODEL = "gpt-5.6-sol-fast"
COPILOT_TOKEN_URL = "https://api.github.com/copilot_internal/v2/token"

_RESPONSES_MODEL_RE = re.compile(r"^(?:gpt-[56](?:$|[.\-_])|o[134](?:$|[.\-_]))")
_FALLBACK_STATUS_CODES = frozenset({404, 405, 501})


class ModelError(RuntimeError):
    """Raised when a model provider request fails."""


@runtime_checkable
class ModelClient(Protocol):
    model_name: str

    def stream(
        self,
        messages: list[ModelMessage],
        *,
        max_tokens: int = 512,
    ) -> AsyncIterator[str]: ...

    async def aclose(self) -> None: ...


def _prefers_responses_endpoint(model: str) -> bool:
    name = model.strip().lower()
    if "/" in name:
        name = name.rsplit("/", 1)[-1]
    return bool(_RESPONSES_MODEL_RE.match(name))


def _encode_jpeg_data_url(jpeg_bytes: bytes) -> str:
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _build_responses_input(messages: list[ModelMessage]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for msg in messages:
        text_type = "output_text" if msg.role == "assistant" else "input_text"
        content: list[dict[str, Any]] = []
        if msg.text or not msg.images:
            content.append({"type": text_type, "text": msg.text})
        for frame in msg.images:
            content.append(
                {
                    "type": "input_image",
                    "image_url": _encode_jpeg_data_url(frame.jpeg_bytes),
                }
            )
        items.append({"role": msg.role, "content": content})
    return items


def _build_chat_messages(messages: list[ModelMessage]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for msg in messages:
        if not msg.images:
            items.append({"role": msg.role, "content": msg.text})
            continue
        parts: list[dict[str, Any]] = []
        if msg.text:
            parts.append({"type": "text", "text": msg.text})
        for frame in msg.images:
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": _encode_jpeg_data_url(frame.jpeg_bytes)},
                }
            )
        items.append({"role": msg.role, "content": parts})
    return items


def _extract_token_from_json_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    for key in ("oauth_token", "github_token", "token"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    for val in raw.values():
        if isinstance(val, dict):
            tok = val.get("oauth_token")
            if isinstance(tok, str) and tok.strip():
                return tok.strip()
    return None


def discover_github_oauth_token() -> str | None:
    """Discover a GitHub OAuth token across env vars, saved auth, Copilot config files, and gh CLI."""
    for env_key in ("GITHUB_COPILOT_TOKEN", "GH_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val

    saved_copilot = load_auth().get("copilot")
    if saved_copilot is not None and saved_copilot.oauth_token.strip():
        return saved_copilot.oauth_token.strip()

    home = Path.home()
    candidates: list[Path] = [
        home / ".config" / "github-copilot" / "apps.json",
        home / ".config" / "github-copilot" / "hosts.json",
    ]
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        base = Path(local_app_data) / "github-copilot"
        candidates.extend([base / "apps.json", base / "hosts.json"])
    candidates.append(home / ".config" / "freefall" / "copilot_token.json")

    for path in candidates:
        token = _extract_token_from_json_file(path)
        if token:
            return token

    try:
        proc = subprocess.run(
            ["gh", "auth", "token"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        return None
    if proc.returncode == 0:
        token = proc.stdout.strip()
        if token:
            return token
    return None


class OpenAICompatModel:
    """Streaming client for OpenAI-compatible `/responses` and `/chat/completions` APIs."""

    def __init__(
        self,
        model: str = DEFAULT_OPENAI_MODEL,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        endpoint: Literal["auto", "responses", "chat"] = "auto",
        reasoning_effort: str = "none",
        timeout: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self.model_name = model
        raw_base = base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE_URL
        self.base_url = raw_base.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.endpoint: Literal["auto", "responses", "chat"] = endpoint
        self.reasoning_effort = reasoning_effort
        self._resolved_endpoint: Literal["responses", "chat"] | None = (
            None if endpoint == "auto" else endpoint
        )
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout)

    def _select_endpoint(self) -> Literal["responses", "chat"]:
        if self._resolved_endpoint is not None:
            return self._resolved_endpoint
        return "responses" if _prefers_responses_endpoint(self.model) else "chat"

    async def _prepare_request(self, has_images: bool) -> tuple[str, dict[str, str]]:
        del has_images
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return self.base_url, headers

    def _build_payload(
        self,
        endpoint: Literal["responses", "chat"],
        messages: list[ModelMessage],
        max_tokens: int,
    ) -> dict[str, Any]:
        if endpoint == "responses":
            payload: dict[str, Any] = {
                "model": self.model,
                "input": _build_responses_input(messages),
                "stream": True,
                "max_output_tokens": max_tokens,
            }
            if self.reasoning_effort:
                payload["reasoning"] = {"effort": self.reasoning_effort}
            return payload

        return {
            "model": self.model,
            "messages": _build_chat_messages(messages),
            "stream": True,
            "max_tokens": max_tokens,
        }

    async def _stream_endpoint(
        self,
        endpoint: Literal["responses", "chat"],
        base_url: str,
        headers: dict[str, str],
        messages: list[ModelMessage],
        max_tokens: int,
    ) -> AsyncIterator[str]:
        path = "/responses" if endpoint == "responses" else "/chat/completions"
        url = f"{base_url}{path}"
        payload = self._build_payload(endpoint, messages, max_tokens)

        async with self._client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="replace").strip()
                err = ModelError(f"HTTP {resp.status_code} from {path}: {body[:400]}")
                err.status_code = resp.status_code  # type: ignore[attr-defined]
                raise err

            event_type: str | None = None
            last_part_key: tuple[Any, Any] | None = None
            last_ended_nl = True
            pending_part_sep = False
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line:
                    event_type = None
                    continue
                if line.startswith("event:"):
                    event_type = line[6:].strip()
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str:
                    continue
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue

                if endpoint == "responses":
                    ev_type = obj.get("type") or event_type
                    if ev_type == "response.output_text.delta":
                        delta = obj.get("delta")
                        if isinstance(delta, str) and delta:
                            part_key = (obj.get("item_id"), obj.get("content_index"))
                            if (
                                last_part_key is not None
                                and part_key != (None, None)
                                and part_key != last_part_key
                                and not last_ended_nl
                            ):
                                pending_part_sep = True
                            if pending_part_sep and not delta.startswith("\n"):
                                yield "\n"
                            pending_part_sep = False
                            if part_key != (None, None):
                                last_part_key = part_key
                            last_ended_nl = delta.endswith("\n")
                            yield delta
                    elif ev_type in (
                        "response.output_text.done",
                        "response.content_part.done",
                        "response.output_item.done",
                    ):
                        if not last_ended_nl:
                            pending_part_sep = True
                    elif ev_type in ("error", "response.failed"):
                        msg = obj.get("message") or obj.get("error") or obj
                        raise ModelError(f"Responses stream error: {msg}")
                else:
                    choices = obj.get("choices")
                    if isinstance(choices, list) and choices:
                        first = choices[0]
                        if isinstance(first, dict):
                            delta_obj = first.get("delta")
                            if isinstance(delta_obj, dict):
                                content = delta_obj.get("content")
                                if isinstance(content, str) and content:
                                    yield content

    async def _stream_once(
        self,
        messages: list[ModelMessage],
        max_tokens: int,
    ) -> AsyncIterator[str]:
        has_images = any(bool(m.images) for m in messages)
        base_url, headers = await self._prepare_request(has_images)
        primary = self._select_endpoint()

        try:
            async for chunk in self._stream_endpoint(
                primary, base_url, headers, messages, max_tokens
            ):
                yield chunk
            return
        except ModelError as exc:
            status = getattr(exc, "status_code", None)
            if self.endpoint != "auto" or status not in _FALLBACK_STATUS_CODES:
                raise
            fallback: Literal["responses", "chat"] = (
                "chat" if primary == "responses" else "responses"
            )
            self._resolved_endpoint = fallback

        async for chunk in self._stream_endpoint(
            fallback, base_url, headers, messages, max_tokens
        ):
            yield chunk

    async def stream(
        self,
        messages: list[ModelMessage],
        *,
        max_tokens: int = 512,
    ) -> AsyncIterator[str]:
        for _attempt in range(2):
            yielded = False
            async for chunk in self._stream_once(messages, max_tokens):
                yielded = True
                yield chunk
            if yielded:
                return

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class GitHubCopilotModel(OpenAICompatModel):
    """GitHub Copilot model client with OAuth token discovery and exchange."""

    def __init__(
        self,
        model: str = DEFAULT_COPILOT_MODEL,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        oauth_token: str | None = None,
        endpoint: Literal["auto", "responses", "chat"] = "auto",
        reasoning_effort: str = "none",
        timeout: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            model=model,
            base_url=base_url or DEFAULT_COPILOT_BASE_URL,
            api_key="",
            endpoint=endpoint,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
            client=client,
        )
        self._explicit_base_url = base_url.rstrip("/") if base_url else None
        self._oauth_token = oauth_token or api_key
        self._copilot_token: str | None = None
        self._copilot_token_expires_at: float = 0.0
        self._copilot_api_base: str = DEFAULT_COPILOT_BASE_URL
        self._token_lock = asyncio.Lock()

    def _get_oauth_token(self) -> str:
        if self._oauth_token:
            return self._oauth_token
        token = discover_github_oauth_token()
        if not token:
            raise ModelError(
                "GitHub Copilot OAuth token not found. "
                "Set GITHUB_COPILOT_TOKEN or GH_TOKEN, or authenticate with `gh auth login`."
            )
        self._oauth_token = token
        return token

    async def _ensure_copilot_token(self) -> tuple[str, str]:
        now = time.time()
        if self._copilot_token and now < self._copilot_token_expires_at - 60.0:
            return self._copilot_token, self._copilot_api_base

        async with self._token_lock:
            now = time.time()
            if self._copilot_token and now < self._copilot_token_expires_at - 60.0:
                return self._copilot_token, self._copilot_api_base

            oauth_token = self._get_oauth_token()
            resp = await self._client.get(
                COPILOT_TOKEN_URL,
                headers={
                    "Authorization": f"token {oauth_token}",
                    "Accept": "application/json",
                    "Editor-Version": "vscode/1.99.0",
                    "Editor-Plugin-Version": "copilot-chat/0.26.0",
                    "User-Agent": "GitHubCopilotChat/0.26.0",
                },
            )
            if resp.status_code in (401, 403, 404):
                # Newer GitHub OAuth tokens (e.g. `gh auth token` / `copilot-cli`) cannot
                # exchange via /copilot_internal/v2/token (403 Forbidden) and are accepted
                # directly as Bearer tokens on https://api.githubcopilot.com.
                self._copilot_token = oauth_token
                self._copilot_token_expires_at = time.time() + 1800.0
                self._copilot_api_base = DEFAULT_COPILOT_DIRECT_BASE_URL
                return oauth_token, DEFAULT_COPILOT_DIRECT_BASE_URL
            if resp.status_code >= 400:
                body = resp.text.strip()[:400]
                raise ModelError(
                    f"Failed to exchange GitHub Copilot token (HTTP {resp.status_code}): {body}"
                )
            data = resp.json()
            token = data.get("token")
            if not isinstance(token, str) or not token:
                raise ModelError("Copilot token exchange response missing `token`")
            expires_at = float(data.get("expires_at", time.time() + 1800))
            endpoints = data.get("endpoints")
            api_base = DEFAULT_COPILOT_BASE_URL
            if isinstance(endpoints, dict) and isinstance(endpoints.get("api"), str):
                api_base = endpoints["api"].rstrip("/")

            self._copilot_token = token
            self._copilot_token_expires_at = expires_at
            self._copilot_api_base = api_base
            return token, api_base

    async def _prepare_request(self, has_images: bool) -> tuple[str, dict[str, str]]:
        token, api_base = await self._ensure_copilot_token()
        headers: dict[str, str] = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Editor-Version": "vscode/1.99.0",
            "Editor-Plugin-Version": "copilot-chat/0.26.0",
            "Copilot-Integration-Id": "vscode-chat",
            "Openai-Intent": "conversation-panel",
            "X-Initiator": "user",
            "User-Agent": "GitHubCopilotChat/0.26.0",
        }
        if has_images:
            headers["Copilot-Vision-Request"] = "true"
        return self._explicit_base_url or api_base, headers


def _canonical_provider(provider: str) -> str:
    prov = provider.strip().lower()
    if prov in {"copilot", "github-copilot"}:
        return "copilot"
    if prov in {"gemini", "gemini-live"}:
        return "gemini"
    return prov


def _first_configured_provider(auth_map: dict[str, ProviderCredential]) -> str | None:
    for key, cred in auth_map.items():
        if cred.api_key.strip() or cred.oauth_token.strip():
            return key
        if key == "openai-compat" and cred.base_url and cred.base_url.strip():
            return key
    return None


def create_model_client(
    provider: str = "auto",
    model: str | None = None,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    reasoning_effort: str | None = None,
    live: bool = False,
    ws_url: str | None = None,
) -> ModelClient:
    """Create a configured ModelClient for HTTP SSE or live WebSocket providers."""
    prov = provider.strip().lower()
    auth_map = load_auth()
    saved_cfg = load_config()

    selected_prov = prov
    eff_model = model
    eff_base_url = base_url
    eff_api_key = api_key
    eff_reasoning: str | None = reasoning_effort
    cred: ProviderCredential | None = None
    legacy_auto_env = False

    if prov == "auto":
        if api_key or base_url or os.environ.get("OPENAI_API_KEY", "").strip():
            selected_prov = "openai-compat"
            legacy_auto_env = True
        elif saved_cfg.provider and saved_cfg.provider != "auto":
            selected_prov = saved_cfg.provider.strip().lower()
            cred = auth_map.get(_canonical_provider(selected_prov))
            if eff_model is None:
                eff_model = saved_cfg.model or (cred.model if cred else None)
            if eff_reasoning is None and saved_cfg.reasoning_effort:
                eff_reasoning = saved_cfg.reasoning_effort
        else:
            first_prov = _first_configured_provider(auth_map)
            if first_prov is not None:
                selected_prov = first_prov
                cred = auth_map[first_prov]
                if eff_model is None:
                    eff_model = cred.model or saved_cfg.model
                if eff_reasoning is None and saved_cfg.reasoning_effort:
                    eff_reasoning = saved_cfg.reasoning_effort
            else:
                selected_prov = "copilot"
                if eff_model is None and saved_cfg.model:
                    eff_model = saved_cfg.model
                if eff_base_url is None and saved_cfg.base_url:
                    eff_base_url = saved_cfg.base_url
                if eff_reasoning is None and saved_cfg.reasoning_effort:
                    eff_reasoning = saved_cfg.reasoning_effort
    else:
        cred = auth_map.get(_canonical_provider(prov))
        if cred is not None and eff_model is None and cred.model:
            eff_model = cred.model

    # Resolve (base_url, api_key) as a coherent unit:
    # explicit args > saved credential for the selected provider > ambient env vars.
    if not legacy_auto_env:
        if selected_prov in {"openai", "openai-compat"}:
            if cred is not None:
                if eff_api_key is None:
                    eff_api_key = cred.api_key
                if eff_base_url is None:
                    cfg_url = saved_cfg.base_url if prov == "auto" else None
                    eff_base_url = cred.base_url or cfg_url or DEFAULT_OPENAI_BASE_URL
            elif prov == "auto" and eff_base_url is None and saved_cfg.base_url:
                eff_base_url = saved_cfg.base_url
        elif selected_prov in {"gemini", "gemini-live"}:
            if eff_api_key is None and cred is not None and cred.api_key.strip():
                eff_api_key = cred.api_key
        elif selected_prov in {"copilot", "github-copilot"}:
            if eff_base_url is None and cred is not None and cred.base_url:
                eff_base_url = cred.base_url
            elif prov == "auto" and eff_base_url is None and saved_cfg.base_url:
                eff_base_url = saved_cfg.base_url
            if api_key is None:
                eff_api_key = None

    resolved_reasoning = eff_reasoning if eff_reasoning is not None else "none"
    if selected_prov in {"gemini", "gemini-live"}:
        from swoop.live_model import DEFAULT_GEMINI_LIVE_MODEL, GeminiLiveModel

        return GeminiLiveModel(
            model=eff_model or DEFAULT_GEMINI_LIVE_MODEL,
            api_key=eff_api_key,
            ws_url=ws_url,
        )

    http_client: ModelClient
    if selected_prov in {"copilot", "github-copilot"}:
        http_client = GitHubCopilotModel(
            model=eff_model or DEFAULT_COPILOT_MODEL,
            base_url=eff_base_url,
            api_key=eff_api_key,
            reasoning_effort=resolved_reasoning,
        )
    elif selected_prov in {"openai", "openai-compat"}:
        http_client = OpenAICompatModel(
            model=eff_model or DEFAULT_OPENAI_MODEL,
            base_url=eff_base_url,
            api_key=eff_api_key,
            reasoning_effort=resolved_reasoning,
        )
    else:
        raise ValueError(f"Unknown model provider: {provider!r}")

    if not live:
        return http_client

    from swoop.live_model import (
        DEFAULT_GEMINI_LIVE_MODEL,
        FallbackLiveModel,
        GeminiLiveModel,
        OpenAIRealtimeModel,
    )

    if prov == "auto" and (
        os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
    ):
        live_client = GeminiLiveModel(
            model=eff_model or DEFAULT_GEMINI_LIVE_MODEL,
            api_key=api_key,
            ws_url=ws_url,
        )
    else:
        live_client = OpenAIRealtimeModel(
            model=http_client.model_name,
            base_url=eff_base_url or getattr(http_client, "base_url", None),
            ws_url=ws_url,
            api_key=eff_api_key if eff_api_key is not None else getattr(http_client, "api_key", ""),
            reasoning_effort=resolved_reasoning,
        )

    return FallbackLiveModel(live=live_client, fallback=http_client)
