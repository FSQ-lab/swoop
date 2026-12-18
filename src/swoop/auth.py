from __future__ import annotations

import asyncio
import contextlib
import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

GITHUB_COPILOT_CLIENT_ID = "Iv1.b507a08c87ecfe98"
GITHUB_DEVICE_CODE_URL = "https://github.com/login/device/code"
GITHUB_ACCESS_TOKEN_URL = "https://github.com/login/oauth/access_token"

PROVIDER_LABELS: dict[str, str] = {
    "copilot": "GitHub Copilot",
    "openai": "OpenAI",
    "gemini": "Gemini (Live)",
    "openai-compat": "OpenAI-Compatible",
}

PROVIDER_MODELS: dict[str, list[str]] = {
    "copilot": [
        "gpt-5.6-sol-fast",
        "gpt-5.4-mini",
        "gpt-4.1",
        "claude-sonnet-4",
        "claude-sonnet-4.5",
    ],
    "openai": [
        "gpt-5.4-mini",
        "gpt-5.4",
        "gpt-4.1",
        "gpt-4o",
    ],
    "gemini": [
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemini-2.0-flash-live-001",
    ],
    "openai-compat": [
        "gpt-5.4-mini",
        "gpt-4o",
        "qwen2.5-vl-72b-instruct",
        "llama-3.2-90b-vision-instruct",
    ],
}

_CREDENTIAL_ENV_VARS = (
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GITHUB_COPILOT_TOKEN",
    "GH_TOKEN",
)


@dataclass(slots=True)
class ProviderCredential:
    provider: str
    api_key: str = ""
    oauth_token: str = ""
    base_url: str | None = None
    model: str | None = None


@dataclass(slots=True)
class SwoopConfig:
    provider: str = "auto"
    model: str | None = None
    base_url: str | None = None
    reasoning_effort: str = "none"
    auto_confirm: bool = False
    stream_mode: bool = True


@dataclass(slots=True)
class DeviceCodeInfo:
    device_code: str
    user_code: str
    verification_uri: str
    expires_in: int
    interval: int


def get_config_dir(config_dir: Path | None = None) -> Path:
    """Resolve the Swoop configuration directory."""
    if config_dir is not None:
        return Path(config_dir)
    env_dir = os.environ.get("SWOOP_CONFIG_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".config" / "swoop"


def _write_json_file(path: Path, payload: Any, *, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        if mode is not None and os.name == "posix":
            os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_path, path)
        if mode is not None and os.name == "posix":
            os.chmod(path, mode)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _read_json_file(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_auth(config_dir: Path | None = None) -> dict[str, ProviderCredential]:
    """Load saved provider credentials from auth.json."""
    raw = _read_json_file(get_config_dir(config_dir) / "auth.json")
    if not isinstance(raw, dict):
        return {}
    result: dict[str, ProviderCredential] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not isinstance(val, dict):
            continue
        provider = str(val.get("provider") or key).strip().lower()
        if not provider:
            continue
        api_key = val.get("api_key")
        oauth_token = val.get("oauth_token")
        base_url = val.get("base_url")
        model = val.get("model")
        result[provider] = ProviderCredential(
            provider=provider,
            api_key=api_key if isinstance(api_key, str) else "",
            oauth_token=oauth_token if isinstance(oauth_token, str) else "",
            base_url=base_url if isinstance(base_url, str) and base_url.strip() else None,
            model=model if isinstance(model, str) and model.strip() else None,
        )
    return result


def _save_auth_map(auth_map: dict[str, ProviderCredential], config_dir: Path | None = None) -> None:
    payload = {prov: asdict(cred) for prov, cred in auth_map.items()}
    _write_json_file(get_config_dir(config_dir) / "auth.json", payload, mode=0o600)


def save_credential(cred: ProviderCredential, config_dir: Path | None = None) -> None:
    """Persist a provider credential into auth.json (chmod 0600 on POSIX)."""
    auth_map = load_auth(config_dir)
    key = cred.provider.strip().lower()
    normalized = ProviderCredential(
        provider=key,
        api_key=cred.api_key,
        oauth_token=cred.oauth_token,
        base_url=cred.base_url.strip() if isinstance(cred.base_url, str) and cred.base_url.strip() else None,
        model=cred.model.strip() if isinstance(cred.model, str) and cred.model.strip() else None,
    )
    auth_map[key] = normalized
    _save_auth_map(auth_map, config_dir)


def delete_credential(provider: str | None = None, config_dir: Path | None = None) -> list[str]:
    """Delete one or all saved credentials from auth.json. Returns removed provider names."""
    auth_map = load_auth(config_dir)
    if not auth_map:
        return []
    if provider is None:
        removed = list(auth_map.keys())
        auth_map.clear()
    else:
        key = provider.strip().lower()
        if key not in auth_map:
            return []
        del auth_map[key]
        removed = [key]
    _save_auth_map(auth_map, config_dir)
    return removed


def load_config(config_dir: Path | None = None) -> SwoopConfig:
    """Load saved SwoopConfig from config.json."""
    raw = _read_json_file(get_config_dir(config_dir) / "config.json")
    if not isinstance(raw, dict):
        return SwoopConfig()
    provider = raw.get("provider")
    model = raw.get("model")
    base_url = raw.get("base_url")
    reasoning_effort = raw.get("reasoning_effort")
    auto_confirm = raw.get("auto_confirm")
    stream_mode = raw.get("stream_mode")
    return SwoopConfig(
        provider=provider.strip().lower() if isinstance(provider, str) and provider.strip() else "auto",
        model=model.strip() if isinstance(model, str) and model.strip() else None,
        base_url=base_url.strip() if isinstance(base_url, str) and base_url.strip() else None,
        reasoning_effort=(
            reasoning_effort.strip().lower()
            if isinstance(reasoning_effort, str) and reasoning_effort.strip()
            else "none"
        ),
        auto_confirm=bool(auto_confirm) if isinstance(auto_confirm, bool) else False,
        stream_mode=bool(stream_mode) if isinstance(stream_mode, bool) else True,
    )


def save_config(cfg: SwoopConfig, config_dir: Path | None = None) -> None:
    """Persist SwoopConfig to config.json."""
    _write_json_file(get_config_dir(config_dir) / "config.json", asdict(cfg))


def load_history(config_dir: Path | None = None, *, limit: int = 200) -> list[str]:
    """Load persisted prompt history from history.json."""
    if limit <= 0:
        return []
    raw = _read_json_file(get_config_dir(config_dir) / "history.json")
    if not isinstance(raw, list):
        return []
    entries = [item for item in raw if isinstance(item, str) and item.strip()]
    return entries[-limit:]


def append_history(entry: str, config_dir: Path | None = None, *, limit: int = 200) -> list[str]:
    """Append an entry to history.json, deduplicating consecutive identical items and trimming to limit."""
    cleaned = entry.strip()
    entries = load_history(config_dir, limit=max(limit, 0))
    if not cleaned:
        return entries
    if not entries or entries[-1] != cleaned:
        entries.append(cleaned)
    if limit > 0:
        entries = entries[-limit:]
    else:
        entries = []
    _write_json_file(get_config_dir(config_dir) / "history.json", entries)
    return entries


def _json_file_has_token(path: Path) -> bool:
    raw = _read_json_file(path)
    if not isinstance(raw, dict):
        return False
    for key in ("oauth_token", "github_token", "token"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            return True
    for val in raw.values():
        if isinstance(val, dict):
            tok = val.get("oauth_token")
            if isinstance(tok, str) and tok.strip():
                return True
    return False


def has_any_credentials(config_dir: Path | None = None) -> bool:
    """Return True if any provider credentials exist in auth.json, env vars, or local Copilot files."""
    auth_map = load_auth(config_dir)
    for cred in auth_map.values():
        if cred.api_key.strip() or cred.oauth_token.strip():
            return True
        if cred.provider == "openai-compat" and cred.base_url and cred.base_url.strip():
            return True

    for env_key in _CREDENTIAL_ENV_VARS:
        if os.environ.get(env_key, "").strip():
            return True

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

    return any(_json_file_has_token(path) for path in candidates)


_OAUTH_ERROR_MESSAGES: dict[str, str] = {
    "authorization_pending": "Waiting for GitHub authorization",
    "slow_down": "GitHub requested slower polling",
    "expired_token": "GitHub device code expired",
    "access_denied": "GitHub authorization was denied by user",
    "unsupported_grant_type": "Unsupported OAuth grant type",
    "incorrect_client_credentials": "Invalid GitHub OAuth client credentials",
    "incorrect_device_code": "Invalid GitHub device code",
    "device_flow_disabled": "GitHub OAuth device flow is disabled",
}


def _sanitize_oauth_error(resp: httpx.Response) -> str:
    """Map recognized OAuth error codes to safe local strings without echoing raw upstream text."""
    try:
        data = resp.json()
    except Exception:
        return ""
    if not isinstance(data, dict):
        return ""
    err = data.get("error")
    if isinstance(err, str):
        return _OAUTH_ERROR_MESSAGES.get(err.strip(), "")
    return ""


async def _post_or_cancel(
    http: httpx.AsyncClient,
    url: str,
    *,
    data: dict[str, str],
    headers: dict[str, str],
    cancel_event: asyncio.Event | None,
) -> httpx.Response:
    if cancel_event is None:
        return await http.post(url, data=data, headers=headers)
    if cancel_event.is_set():
        raise asyncio.CancelledError("GitHub device flow cancelled")
    post_task = asyncio.create_task(http.post(url, data=data, headers=headers))
    cancel_task = asyncio.create_task(cancel_event.wait())
    try:
        done_tasks, _ = await asyncio.wait(
            {post_task, cancel_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
    finally:
        for child in (post_task, cancel_task):
            if not child.done():
                child.cancel()
        for child in (post_task, cancel_task):
            if child.cancelled() or not child.done():
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await child
    if cancel_task in done_tasks or cancel_event.is_set():
        if post_task in done_tasks and not post_task.cancelled():
            with contextlib.suppress(Exception):
                post_task.result()
        raise asyncio.CancelledError("GitHub device flow cancelled")
    return post_task.result()


async def start_github_device_flow(
    *, client: httpx.AsyncClient | None = None
) -> DeviceCodeInfo:
    """Initiate GitHub OAuth Device Flow for GitHub Copilot."""
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=30.0)
    try:
        resp = await http.post(
            GITHUB_DEVICE_CODE_URL,
            data={
                "client_id": GITHUB_COPILOT_CLIENT_ID,
                "scope": "read:user",
            },
            headers={"Accept": "application/json"},
        )
        if resp.status_code >= 400:
            detail = _sanitize_oauth_error(resp)
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(
                f"GitHub device flow start failed (HTTP {resp.status_code}){suffix}"
            )
        data = resp.json()
        if not isinstance(data, dict):
            raise RuntimeError("Invalid response from GitHub device code endpoint")
        device_code = str(data.get("device_code", "")).strip()
        user_code = str(data.get("user_code", "")).strip()
        verification_uri = str(data.get("verification_uri", "")).strip()
        if not device_code or not user_code or not verification_uri:
            missing = [
                name
                for name, val in (
                    ("device_code", device_code),
                    ("user_code", user_code),
                    ("verification_uri", verification_uri),
                )
                if not val
            ]
            raise RuntimeError(
                f"Incomplete device code response from GitHub (missing: {', '.join(missing)})"
            )
        return DeviceCodeInfo(
            device_code=device_code,
            user_code=user_code,
            verification_uri=verification_uri,
            expires_in=int(data.get("expires_in", 900)),
            interval=int(data.get("interval", 5)),
        )
    finally:
        if owns_client:
            await http.aclose()


async def _sleep_or_cancel(delay: float, cancel_event: asyncio.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise asyncio.CancelledError("GitHub device flow cancelled")
    if delay <= 0:
        await asyncio.sleep(0)
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("GitHub device flow cancelled")
        return
    if cancel_event is None:
        await asyncio.sleep(delay)
        return
    try:
        await asyncio.wait_for(cancel_event.wait(), timeout=delay)
    except asyncio.TimeoutError:
        return
    raise asyncio.CancelledError("GitHub device flow cancelled")


async def poll_github_device_token(
    info: DeviceCodeInfo,
    *,
    client: httpx.AsyncClient | None = None,
    cancel_event: asyncio.Event | None = None,
) -> str:
    """Poll GitHub OAuth access_token endpoint until authorized, cancelled, or expired."""
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=30.0)
    deadline = time.monotonic() + max(1.0, float(info.expires_in))
    interval = max(0.0, float(info.interval))

    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("GitHub device flow cancelled")
            if time.monotonic() >= deadline:
                raise RuntimeError("GitHub device code expired")

            resp = await _post_or_cancel(
                http,
                GITHUB_ACCESS_TOKEN_URL,
                data={
                    "client_id": GITHUB_COPILOT_CLIENT_ID,
                    "device_code": info.device_code,
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                },
                headers={"Accept": "application/json"},
                cancel_event=cancel_event,
            )
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("GitHub device flow cancelled")
            if resp.status_code >= 400:
                detail = _sanitize_oauth_error(resp)
                suffix = f": {detail}" if detail else ""
                raise RuntimeError(
                    f"GitHub device token poll failed (HTTP {resp.status_code}){suffix}"
                )
            data = resp.json()
            if not isinstance(data, dict):
                raise RuntimeError("Invalid JSON response from GitHub token endpoint")

            access_token = data.get("access_token")
            if isinstance(access_token, str) and access_token.strip():
                return access_token.strip()

            error = str(data.get("error", "")).strip()
            if error == "authorization_pending":
                await _sleep_or_cancel(interval, cancel_event)
                continue
            if error == "slow_down":
                server_interval = data.get("interval")
                interval += 5.0
                if isinstance(server_interval, (int, float)) and float(server_interval) > interval:
                    interval = float(server_interval)
                await _sleep_or_cancel(interval, cancel_event)
                continue
            if error == "expired_token":
                raise RuntimeError("GitHub device code expired")
            if error == "access_denied":
                raise RuntimeError("GitHub authorization was denied by user")

            safe_msg = _OAUTH_ERROR_MESSAGES.get(error)
            if safe_msg:
                raise RuntimeError(safe_msg)
            raise RuntimeError("GitHub OAuth device flow failed")
    finally:
        if owns_client:
            await http.aclose()
