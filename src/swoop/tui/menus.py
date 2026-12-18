"""Keyboard-driven inline panels (confirm selector, model picker, login wizard)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Literal

from prompt_toolkit.formatted_text import StyleAndTextTuples

from swoop.auth import (
    PROVIDER_LABELS,
    PROVIDER_MODELS,
    DeviceCodeInfo,
    ProviderCredential,
    load_auth,
    load_config,
    poll_github_device_token,
    save_config,
    save_credential,
    start_github_device_flow,
)
from swoop.model import discover_github_oauth_token
from swoop.types import ConfirmRequest


class ConfirmMenu:
    """Inline 1/2/3 keyboard selector for high-risk action confirmation."""

    OPTIONS: tuple[tuple[str, str, Literal["allow", "auto", "deny"]], ...] = (
        ("1. Yes", "allow once", "allow"),
        ("2. Yes, auto-approve session", "skip further prompts this session", "auto"),
        ("3. No", "deny (Esc)", "deny"),
    )

    def __init__(self, req: ConfirmRequest) -> None:
        self.req = req
        self.selected = 0

    def move(self, delta: int) -> None:
        self.selected = (self.selected + delta) % len(self.OPTIONS)

    def current_choice(self) -> Literal["allow", "auto", "deny"]:
        return self.OPTIONS[self.selected][2]

    def handle_key(self, key: str) -> Literal["allow", "auto", "deny"] | None:
        low = key.lower()
        if low in ("up", "k"):
            self.move(-1)
            return None
        if low in ("down", "j"):
            self.move(1)
            return None
        if low in ("enter", "return"):
            return self.current_choice()
        if low in ("1", "y"):
            return "allow"
        if low in ("2", "a"):
            return "auto"
        if low in ("3", "n", "escape", "esc"):
            return "deny"
        return None

    def render_formatted_text(self) -> StyleAndTextTuples:
        label = self.req.command.raw.strip() or self.req.command.verb
        out: StyleAndTextTuples = [
            ("class:confirm.warn", "● "),
            ("class:confirm.title", label),
            ("class:dim", f" — {self.req.reason}\n"),
            ("class:confirm.bar", "│ "),
            ("", "Allow this action?\n"),
        ]
        for idx, (title, desc, _choice) in enumerate(self.OPTIONS):
            is_sel = idx == self.selected
            out.append(("class:confirm.bar", "│ "))
            if is_sel:
                out.append(("class:menu.selected", f"❯ {title}"))
                out.append(("class:dim", f"  {desc}\n"))
            else:
                out.append(("", f"  {title}"))
                out.append(("class:dim", f"  {desc}\n"))
        return out


class ModelPickerMenu:
    """Inline keyboard model picker listing PROVIDER_MODELS plus custom model entry."""

    def __init__(
        self,
        *,
        current_provider: str = "auto",
        current_model: str | None = None,
    ) -> None:
        self.current_provider = current_provider
        self.current_model = current_model
        providers = list(PROVIDER_MODELS.keys())
        if current_provider in providers:
            providers.remove(current_provider)
            providers.insert(0, current_provider)

        self.entries: list[tuple[str | None, str]] = []
        for prov in providers:
            for model_name in PROVIDER_MODELS[prov]:
                self.entries.append((prov, model_name))
        self.entries.append((None, "__custom__"))

        self.selected = 0
        for idx, (_prov, model_name) in enumerate(self.entries):
            if model_name == current_model:
                self.selected = idx
                break
        self.custom_mode = False

    def move(self, delta: int) -> None:
        if self.custom_mode:
            return
        self.selected = (self.selected + delta) % len(self.entries)

    def activate_selected(self) -> tuple[str | None, str] | Literal["custom"]:
        prov, model_name = self.entries[self.selected]
        if model_name == "__custom__":
            self.custom_mode = True
            return "custom"
        return (prov, model_name)

    def render_formatted_text(self) -> StyleAndTextTuples:
        out: StyleAndTextTuples = [
            ("class:menu.title", "Select Model "),
            ("class:dim", "(↑/↓ choose · Enter select · Esc cancel)\n"),
        ]
        if self.custom_mode:
            out.append(("class:dim", "  Enter custom model name below and press Enter (Esc to cancel):\n"))
            return out

        # Sliding window of at most 10 rows so inline viewport stays compact.
        max_rows = 10
        total = len(self.entries)
        start = max(0, min(self.selected - max_rows // 2, total - max_rows))
        end = min(total, start + max_rows)

        if start > 0:
            out.append(("class:dim", f"  … {start} more above\n"))
        for idx in range(start, end):
            prov, model_name = self.entries[idx]
            is_sel = idx == self.selected
            if model_name == "__custom__":
                label = "Enter custom model name…"
                meta = ""
            else:
                prov_label = PROVIDER_LABELS.get(prov or "", prov or "")
                marker = " (current)" if model_name == self.current_model else ""
                label = f"{model_name}{marker}"
                meta = f"  [{prov_label}]"
            if is_sel:
                out.append(("class:menu.selected", f"  ❯ {label}"))
                if meta:
                    out.append(("class:dim", meta))
                out.append(("", "\n"))
            else:
                out.append(("", f"    {label}"))
                if meta:
                    out.append(("class:dim", meta))
                out.append(("", "\n"))
        if end < total:
            out.append(("class:dim", f"  … {total - end} more below\n"))
        return out


@dataclass(slots=True)
class LoginFieldPrompt:
    key: str
    label: str
    default: str = ""
    password: bool = False
    required: bool = True


class LoginWizard:
    """Inline keyboard wizard for /login (Copilot OAuth / OpenAI / Gemini / OpenAI-Compat)."""

    PROVIDERS: tuple[str, ...] = ("copilot", "openai", "gemini", "openai-compat")

    def __init__(
        self,
        *,
        current_provider: str = "auto",
        on_update: Any | None = None,
        on_complete: Any | None = None,
    ) -> None:
        self.current_provider = current_provider
        self._on_update = on_update
        self._on_complete = on_complete

        self.step: Literal["provider", "copilot_method", "copilot_device", "fields"] = "provider"
        self.selected = (
            self.PROVIDERS.index(current_provider)
            if current_provider in self.PROVIDERS
            else 0
        )
        self.chosen_provider: str | None = None
        self.discovered_copilot_token: str | None = None
        self.copilot_methods: list[tuple[str, str]] = []
        self.fields: list[LoginFieldPrompt] = []
        self.field_index = 0
        self.values: dict[str, str] = {}
        self.error: str = ""
        self.device_status: str = ""
        self.device_uri: str = ""
        self.device_code: str = ""

        self._device_task: asyncio.Task[None] | None = None
        self._cancel_event = asyncio.Event()

    def _notify_update(self) -> None:
        if callable(self._on_update):
            self._on_update()

    def _finish(self, result: dict[str, Any] | None) -> None:
        if callable(self._on_complete):
            self._on_complete(result)

    @property
    def needs_text_input(self) -> bool:
        return self.step == "fields"

    @property
    def current_field(self) -> LoginFieldPrompt | None:
        if self.step == "fields" and 0 <= self.field_index < len(self.fields):
            return self.fields[self.field_index]
        return None

    def cancel(self) -> None:
        self._cancel_event.set()
        if self._device_task is not None and not self._device_task.done():
            self._device_task.cancel()
        self._finish(None)

    def move(self, delta: int) -> None:
        if self.step == "provider":
            self.selected = (self.selected + delta) % len(self.PROVIDERS)
        elif self.step == "copilot_method" and self.copilot_methods:
            self.selected = (self.selected + delta) % len(self.copilot_methods)

    def select_provider(self, provider: str) -> None:
        self.chosen_provider = provider
        self.error = ""
        saved = load_auth()

        if provider == "copilot":
            self.discovered_copilot_token = discover_github_oauth_token()
            self.copilot_methods = []
            if self.discovered_copilot_token:
                self.copilot_methods.append(("import", "Import existing GitHub token from this machine"))
            self.copilot_methods.append(("device", "Start GitHub OAuth Device Flow"))
            self.step = "copilot_method"
            self.selected = 0
            self._notify_update()
            return

        if provider == "openai":
            default_model = (
                saved["openai"].model
                if "openai" in saved and saved["openai"].model
                else PROVIDER_MODELS["openai"][0]
            )
            self.fields = [
                LoginFieldPrompt("api_key", "OpenAI API Key (sk-...)", password=True, required=True),
                LoginFieldPrompt("model", "Default model", default=default_model, required=False),
            ]
        elif provider == "gemini":
            default_model = (
                saved["gemini"].model
                if "gemini" in saved and saved["gemini"].model
                else PROVIDER_MODELS["gemini"][0]
            )
            self.fields = [
                LoginFieldPrompt("api_key", "Gemini API Key (AIza...)", password=True, required=True),
                LoginFieldPrompt("model", "Default model", default=default_model, required=False),
            ]
        else:
            compat = saved.get("openai-compat")
            compat_url = compat.base_url if compat and compat.base_url else ""
            compat_model = (
                compat.model
                if compat and compat.model
                else PROVIDER_MODELS["openai-compat"][0]
            )
            self.fields = [
                LoginFieldPrompt("base_url", "Base URL (e.g. https://api.example.com/v1)", default=compat_url, required=True),
                LoginFieldPrompt("api_key", "API Key (optional for local Ollama/vLLM)", password=True, required=False),
                LoginFieldPrompt("model", "Model name", default=compat_model, required=True),
            ]

        self.values = {}
        self.field_index = 0
        self.step = "fields"
        self._notify_update()

    def activate_selected(self) -> None:
        self.error = ""
        if self.step == "provider":
            self.select_provider(self.PROVIDERS[self.selected])
            return
        if self.step == "copilot_method" and self.copilot_methods:
            method_key, _label = self.copilot_methods[self.selected]
            saved = load_auth()
            copilot_default = (
                saved["copilot"].model
                if "copilot" in saved and saved["copilot"].model
                else PROVIDER_MODELS["copilot"][0]
            )
            if method_key == "import":
                if not self.discovered_copilot_token:
                    self.error = "No existing GitHub token available."
                    self._notify_update()
                    return
                self._save_and_finish(
                    ProviderCredential(
                        provider="copilot",
                        oauth_token=self.discovered_copilot_token,
                        model=copilot_default,
                    )
                )
                return
            if method_key == "device":
                self.step = "copilot_device"
                self.device_status = "Requesting GitHub device code…"
                self.device_uri = ""
                self.device_code = ""
                self._cancel_event.clear()
                self._device_task = asyncio.create_task(
                    self._run_device_flow(copilot_default),
                    name="swoop-github-device-flow",
                )
                self._notify_update()

    def submit_field(self, raw_value: str) -> None:
        field = self.current_field
        if field is None:
            return
        val = raw_value.strip()
        if not val and field.default:
            val = field.default
        if field.required and not val:
            self.error = f"{field.label} is required."
            self._notify_update()
            return
        self.error = ""
        self.values[field.key] = val
        self.field_index += 1
        if self.field_index < len(self.fields):
            self._notify_update()
            return

        prov = self.chosen_provider or "openai"
        if prov == "openai":
            cred = ProviderCredential(
                provider="openai",
                api_key=self.values["api_key"],
                model=self.values.get("model") or PROVIDER_MODELS["openai"][0],
            )
        elif prov == "gemini":
            cred = ProviderCredential(
                provider="gemini",
                api_key=self.values["api_key"],
                model=self.values.get("model") or PROVIDER_MODELS["gemini"][0],
            )
        else:
            cred = ProviderCredential(
                provider="openai-compat",
                base_url=self.values["base_url"],
                api_key=self.values.get("api_key", ""),
                model=self.values["model"],
            )
        self._save_and_finish(cred)

    async def _run_device_flow(self, default_model: str) -> None:
        try:
            info: DeviceCodeInfo = await start_github_device_flow()
            self.device_uri = info.verification_uri
            self.device_code = info.user_code
            self.device_status = "Waiting for GitHub authorization… (Esc to cancel)"
            self._notify_update()

            token = await poll_github_device_token(info, cancel_event=self._cancel_event)
            self._save_and_finish(
                ProviderCredential(
                    provider="copilot",
                    oauth_token=token,
                    model=default_model,
                )
            )
        except asyncio.CancelledError:
            return
        except Exception as exc:
            self.error = f"GitHub Device Flow failed: {exc}"
            self.step = "copilot_method"
            self._notify_update()

    def _save_and_finish(self, cred: ProviderCredential) -> None:
        save_credential(cred)
        cfg = load_config()
        cfg.provider = cred.provider
        cfg.model = cred.model
        cfg.base_url = cred.base_url
        save_config(cfg)
        self._finish(
            {
                "provider": cred.provider,
                "model": cred.model,
                "base_url": cred.base_url,
                "api_key": cred.api_key or None,
                "cred": cred,
            }
        )

    def render_formatted_text(self) -> StyleAndTextTuples:
        out: StyleAndTextTuples = [
            ("class:menu.title", "Configure Provider (/login) "),
            ("class:dim", "(Esc to cancel)\n"),
        ]
        if self.step == "provider":
            for idx, prov in enumerate(self.PROVIDERS):
                label = PROVIDER_LABELS.get(prov, prov)
                if idx == self.selected:
                    out.append(("class:menu.selected", f"  ❯ {idx + 1}. {label}\n"))
                else:
                    out.append(("", f"    {idx + 1}. {label}\n"))
        elif self.step == "copilot_method":
            out.append(("class:dim", "  GitHub Copilot OAuth:\n"))
            for idx, (_key, label) in enumerate(self.copilot_methods):
                if idx == self.selected:
                    out.append(("class:menu.selected", f"  ❯ {idx + 1}. {label}\n"))
                else:
                    out.append(("", f"    {idx + 1}. {label}\n"))
        elif self.step == "copilot_device":
            if self.device_uri:
                out.append(("class:dim", "  Open: "))
                out.append(("class:menu.selected", f"{self.device_uri}\n"))
            if self.device_code:
                out.append(("class:dim", "  Code: "))
                out.append(("class:confirm.warn", f"{self.device_code}\n"))
            out.append(("class:dim", f"  {self.device_status}\n"))
        elif self.step == "fields":
            field = self.current_field
            if field is not None:
                prov_label = PROVIDER_LABELS.get(self.chosen_provider or "", self.chosen_provider or "")
                out.append(("class:dim", f"  [{prov_label}] {field.label}"))
                if field.default:
                    out.append(("class:dim", f" [default: {field.default}]"))
                out.append(("", "\n"))

        if self.error:
            out.append(("class:error", f"  ✗ {self.error}\n"))
        return out
