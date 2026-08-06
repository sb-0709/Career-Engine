"""Pluggable LLM providers.

Three providers behind one interface, chosen by `llm.provider` in config.yaml,
so moving from Gemini's free tier to Claude later is a one-line change rather
than a rewrite. Each is a single HTTP call made with the httpx already in the
dependency list - three vendor SDKs, each with its own auth and pinning
requirements, would be a lot of surface area for what is one POST.

Nothing here decides *what* to ask. The prompts and, more importantly, the
checks applied to the answer live in writer.py.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Protocol

import httpx

from .config import LLMConfig

TIMEOUT = httpx.Timeout(120.0, connect=15.0)


class LLMError(RuntimeError):
    """Anything that stopped a completion coming back."""


class Provider(Protocol):
    name: str
    model: str

    def complete(self, system: str, prompt: str) -> str: ...

    def models(self) -> list[str]:
        """Model ids this key can actually use, asked of the provider."""
        ...


def _from_dotenv(variable: str) -> str:
    """Read one variable out of a local .env, without a dependency.

    .env is gitignored, so it is the natural place for a key on a laptop, and
    requiring the shell export every session is friction with no safety gain.
    """
    path = Path(".env")
    if not path.exists():
        return ""
    for line in path.read_text().splitlines():
        name, _, value = line.partition("=")
        if name.strip() == variable:
            return value.strip().strip("'\"")
    return ""


def _api_key(config: LLMConfig) -> str:
    """The key, from the environment or .env. Never from config.yaml, which is committed."""
    variable = config.api_key_env or DEFAULT_KEY_ENV[config.provider]
    key = os.environ.get(variable, "").strip() or _from_dotenv(variable)
    if not key:
        raise LLMError(
            f"{variable} is not set. Export it in your shell "
            f"(`export {variable}=...`), or put it in a .env file, which is gitignored."
        )
    return key


def _get(url: str, headers: dict) -> dict:
    try:
        response = httpx.get(url, headers=headers, timeout=TIMEOUT)
    except httpx.HTTPError as exc:
        raise LLMError(f"could not reach the provider: {exc}") from exc
    if response.status_code >= 400:
        raise LLMError(f"{response.status_code} from the provider: {response.text[:300]}")
    return response.json()


def _post(url: str, payload: dict, headers: dict) -> dict:
    try:
        response = httpx.post(url, json=payload, headers=headers, timeout=TIMEOUT)
    except httpx.HTTPError as exc:
        raise LLMError(f"could not reach the model: {exc}") from exc
    if response.status_code == 429:
        raise LLMError("rate limited by the provider - wait a minute and retry")
    if response.status_code == 404:
        # Model names churn, and which ones a key can see depends on when the
        # key was created. Guessing a replacement here would only move the
        # error, so point at the command that asks the provider directly.
        raise LLMError(
            "the provider does not have that model (404). Run `ce models` to list the "
            "ones your key can actually use, then set llm.model in config.yaml.\n"
            f"{response.text[:300]}"
        )
    if response.status_code >= 400:
        raise LLMError(f"{response.status_code} from the provider: {response.text[:400]}")
    return response.json()


def _finish_message(reason: str) -> str:
    if reason == "MAX_TOKENS":
        return (
            "the answer was cut off before it finished (finishReason=MAX_TOKENS). "
            "Raise llm.max_tokens in config.yaml - 4096 is usually enough for a "
            "tailoring pass."
        )
    if reason in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST"):
        return f"the provider blocked the response (finishReason={reason})"
    return f"no completion returned (finishReason={reason or 'unknown'})"


class Gemini:
    """Google AI Studio. Free tier, no card, large context."""

    name = "gemini"

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        # A floating alias rather than a pinned version: Google retires dated
        # model ids, and which ones a key can see depends on when it was made.
        self.model = config.model or "gemini-flash-latest"

    def models(self) -> list[str]:
        response = _get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            {"x-goog-api-key": _api_key(self.config)},
        )
        return sorted(
            entry["name"].removeprefix("models/")
            for entry in response.get("models", [])
            if "generateContent" in entry.get("supportedGenerationMethods", [])
        )

    def complete(self, system: str, prompt: str) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        payload = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self.config.temperature,
                "maxOutputTokens": self.config.max_tokens,
                # The 2.5-generation models spend part of the output budget on
                # internal reasoning before writing anything, which silently
                # truncates a long JSON answer. There is no reasoning worth
                # paying for here: the hard analysis was done deterministically
                # and handed over in the prompt.
                "thinkingConfig": {"thinkingBudget": 0},
                "responseMimeType": "application/json",
            },
        }
        data = _post(url, payload, {"x-goog-api-key": _api_key(self.config)})
        candidate = (data.get("candidates") or [{}])[0]
        reason = candidate.get("finishReason", "")
        parts = candidate.get("content", {}).get("parts")
        if not parts:
            raise LLMError(_finish_message(reason))
        text = "".join(part.get("text", "") for part in parts).strip()
        if reason == "MAX_TOKENS":
            # Returning the fragment would fail later as "malformed JSON",
            # which points at the wrong thing entirely.
            raise LLMError(_finish_message(reason))
        return text


class Anthropic:
    name = "anthropic"

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.model = config.model or "claude-sonnet-4-20250514"

    def models(self) -> list[str]:
        data = _get(
            "https://api.anthropic.com/v1/models?limit=100",
            {"x-api-key": _api_key(self.config), "anthropic-version": "2023-06-01"},
        )
        return sorted(entry["id"] for entry in data.get("data", []))

    def complete(self, system: str, prompt: str) -> str:
        data = _post(
            "https://api.anthropic.com/v1/messages",
            {
                "model": self.model,
                "system": system,
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
                "messages": [{"role": "user", "content": prompt}],
            },
            {
                "x-api-key": _api_key(self.config),
                "anthropic-version": "2023-06-01",
            },
        )
        blocks = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
        if not blocks:
            raise LLMError("no completion returned")
        if data.get("stop_reason") == "max_tokens":
            raise LLMError(_finish_message("MAX_TOKENS"))
        return "".join(blocks).strip()


class OpenAI:
    name = "openai"

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.model = config.model or "gpt-4o-mini"

    def models(self) -> list[str]:
        data = _get(
            f"{self.config.base_url or 'https://api.openai.com/v1'}/models",
            {"Authorization": f"Bearer {_api_key(self.config)}"},
        )
        return sorted(entry["id"] for entry in data.get("data", []))

    def complete(self, system: str, prompt: str) -> str:
        data = _post(
            f"{self.config.base_url or 'https://api.openai.com/v1'}/chat/completions",
            {
                "model": self.model,
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            },
            {"Authorization": f"Bearer {_api_key(self.config)}"},
        )
        try:
            choice = data["choices"][0]
        except (KeyError, IndexError) as exc:
            raise LLMError("no completion returned") from exc
        if choice.get("finish_reason") == "length":
            raise LLMError(_finish_message("MAX_TOKENS"))
        return (choice["message"]["content"] or "").strip()


PROVIDERS: dict[str, type] = {
    "gemini": Gemini,
    "anthropic": Anthropic,
    "openai": OpenAI,
}

DEFAULT_KEY_ENV: dict[str, str] = {
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    # OpenAI-compatible, so this also covers Groq, OpenRouter and a local
    # server: set llm.base_url and llm.api_key_env accordingly.
    "openai": "OPENAI_API_KEY",
}


def build(config: LLMConfig) -> Provider:
    try:
        return PROVIDERS[config.provider](config)
    except KeyError as exc:
        raise LLMError(
            f"unknown llm.provider {config.provider!r} - use one of: "
            f"{', '.join(sorted(PROVIDERS))}"
        ) from exc


def complete_json(provider: Provider, system: str, prompt: str) -> dict:
    """A completion parsed as JSON, tolerating a fenced code block around it.

    Models wrap JSON in ```json fences often enough that failing on it would be
    a self-inflicted error rather than a real one.
    """
    text = provider.complete(system, prompt).strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        text = text.rsplit("```", 1)[0]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end == -1:
        # An object that opens and never closes is a truncation, not a model
        # that ignored the instruction - and the two need different fixes.
        raise LLMError(_finish_message("MAX_TOKENS"))
    if start == -1 or end == -1:
        raise LLMError(f"expected JSON, got: {text[:200]}")
    body = text[start : end + 1]
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        # A cut-off answer usually still contains a closing brace from a nested
        # object, so unbalanced braces are the reliable tell.
        if body.count("{") != body.count("}"):
            raise LLMError(_finish_message("MAX_TOKENS")) from exc
        raise LLMError(f"malformed JSON from the model: {exc}") from exc
