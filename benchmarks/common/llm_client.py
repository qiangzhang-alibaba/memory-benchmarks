"""
LLM Client
==========

Pluggable async LLM client supporting multiple providers:
- OpenAI (default)
- Anthropic
- Azure OpenAI

Provides text generation and structured output (JSON/Pydantic).
Includes retry logic and rate limiting.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Any, TypeVar

from aiolimiter import AsyncLimiter

logger = logging.getLogger(__name__)

T = TypeVar("T")


class LLMClient:
    """Async LLM client with retry logic and rate limiting.

    Supports OpenAI, Anthropic, and Azure OpenAI providers. For OpenAI-compatible
    APIs (e.g., vLLM, Parasail), set provider="openai" with a custom base_url.

    Args:
        model: Model identifier (e.g., "gpt-4o", "claude-sonnet-4-20250514").
        provider: One of "openai", "anthropic", "azure".
        api_key: API key. Falls back to provider-specific env vars.
        base_url: Custom base URL (OpenAI-compatible providers).
        max_retries: Maximum retry attempts per call.
        rpm: Requests per minute rate limit.
        timeout: Request timeout in seconds.
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        provider: str = "openai",
        api_key: str | None = None,
        base_url: str | None = None,
        max_retries: int = 5,
        rpm: int = 200,
        timeout: float = 120.0,
        enable_thinking: bool | None = None,
        **kwargs: Any,
    ):
        self.model = model
        self.provider = provider.lower()
        self.max_retries = max_retries
        self.limiter = AsyncLimiter(rpm, 60)
        self.timeout = timeout
        # None = leave model default; True/False = force thinking mode on/off
        # (forwarded via extra_body chat_template_kwargs for DashScope qwen3)
        self.enable_thinking = enable_thinking
        self._client: Any = None
        # Running token-usage totals across every successful call on this client
        # (answerer / judge). Reported via get_usage_summary() at run end.
        self._usage_totals: dict[str, int] = {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

        if self.provider == "anthropic":
            self._init_anthropic(api_key)
        elif self.provider == "azure":
            self._init_azure(api_key, timeout, **kwargs)
        else:
            self._init_openai(api_key, base_url, timeout, **kwargs)

    def _openai_chat_token_limit_kwargs(self, max_tokens: int) -> dict[str, Any]:
        """Chat Completions: gpt-5 / o-series reject ``max_tokens``; use ``max_completion_tokens``."""
        m = self.model.lower()
        if m.startswith(("gpt-5", "o1", "o3", "o4")):
            return {"max_completion_tokens": max_tokens}
        return {"max_tokens": max_tokens}

    def _openai_chat_temperature_kwargs(self, temperature: float) -> dict[str, Any]:
        """gpt-5 / o-series only accept the default temperature (1); omit the param for those models."""
        m = self.model.lower()
        if m.startswith(("gpt-5", "o1", "o3", "o4")):
            return {}
        return {"temperature": temperature}

    def _openai_chat_thinking_kwargs(self) -> dict[str, Any]:
        """OpenAI-compatible: forward enable_thinking via extra_body (DashScope qwen3)."""
        if self.enable_thinking is None:
            return {}
        # DashScope OpenAI-compatible mode accepts extra_body with
        # chat_template_kwargs.enable_thinking to toggle qwen3 thinking mode.
        return {"extra_body": {"chat_template_kwargs": {"enable_thinking": self.enable_thinking}}}

    def _parse_yes_no_judgment(self, raw: str) -> bool:
        """Extract the final yes/no verdict from judge output."""
        text = raw.strip()
        if not text:
            return False

        after_cot = re.split(r"</judge_thinking>|</thinking>", text, flags=re.IGNORECASE)
        verdict_region = after_cot[-1].strip() if after_cot else text
        verdict_lines = [line.strip().lower() for line in verdict_region.splitlines() if line.strip()]

        for line in reversed(verdict_lines):
            if line == "yes":
                return True
            if line == "no":
                return False

        token_matches = re.findall(r"\b(yes|no)\b", verdict_region.lower())
        if token_matches:
            return token_matches[-1] == "yes"

        return text.lower().startswith("yes")
    def _init_openai(self, api_key: str | None, base_url: str | None, timeout: float, **kwargs: Any) -> None:
        import openai
        client_kwargs: dict[str, Any] = {
            "timeout": openai.Timeout(timeout, connect=10.0),
        }
        if api_key:
            client_kwargs["api_key"] = api_key
        if base_url:
            client_kwargs["base_url"] = base_url
        self._client = openai.AsyncOpenAI(**client_kwargs)

    def _init_azure(self, api_key: str | None, timeout: float, **kwargs: Any) -> None:
        import openai
        self._client = openai.AsyncAzureOpenAI(
            azure_endpoint=kwargs.get("azure_endpoint") or os.getenv("AZURE_OPENAI_ENDPOINT", ""),
            api_key=api_key or os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=kwargs.get("api_version", "2024-12-01-preview"),
            timeout=openai.Timeout(timeout, connect=10.0),
        )

    def _init_anthropic(self, api_key: str | None) -> None:
        import anthropic
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key or os.getenv("ANTHROPIC_API_KEY"),
        )

    # -------------------------------------------------------------------------
    # Text generation
    # -------------------------------------------------------------------------

    def _record_usage(self, usage: dict | None) -> dict:
        """Normalize a provider usage payload and accumulate it into the
        per-client running totals. Returns the normalized dict."""
        normalized: dict[str, Any] = {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
        }
        if usage:
            for k in normalized:
                v = usage.get(k)
                normalized[k] = int(v) if v is not None else None
            self._usage_totals["calls"] += 1
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if normalized[k] is not None:
                    self._usage_totals[k] += normalized[k]
        return normalized

    def _capture_openai_usage(self, resp: Any, usage_out: dict | None) -> None:
        raw = getattr(resp, "usage", None)
        usage = None
        if raw is not None:
            usage = raw.model_dump() if hasattr(raw, "model_dump") else dict(raw)
        normalized = self._record_usage(usage)
        if usage_out is not None:
            usage_out.update(normalized)

    def _capture_anthropic_usage(self, resp: Any, usage_out: dict | None) -> None:
        raw = getattr(resp, "usage", None)
        usage = None
        if raw is not None:
            d = raw.model_dump() if hasattr(raw, "model_dump") else dict(raw)
            pt = d.get("input_tokens")
            ct = d.get("output_tokens")
            if pt is not None or ct is not None:
                usage = {
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": (pt or 0) + (ct or 0),
                }
        normalized = self._record_usage(usage)
        if usage_out is not None:
            usage_out.update(normalized)

    def get_usage_summary(self) -> dict[str, Any]:
        """Run-level token usage totals for this client (answerer / judge)."""
        return {"model": self.model, "provider": self.provider, **self._usage_totals}

    async def generate(
        self,
        system: str,
        user: str,
        temperature: float = 0,
        max_tokens: int = 4096,
    ) -> str:
        """Generate a text response.

        Args:
            system: System prompt.
            user: User message.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens in the response.

        Returns:
            Generated text string.
        """
        text, _ = await self.generate_ex(system, user, temperature, max_tokens)
        return text

    async def generate_ex(
        self,
        system: str,
        user: str,
        temperature: float = 0,
        max_tokens: int = 4096,
    ) -> tuple[str, dict]:
        """Like generate(), but also returns the normalized token usage dict
        (keys: prompt_tokens / completion_tokens / total_tokens; values may be
        None when the provider omits usage)."""
        usage_out: dict = {}
        if self.provider == "anthropic":
            text = await self._generate_anthropic(system, user, temperature, max_tokens, usage_out=usage_out)
        else:
            text = await self._generate_openai(system, user, temperature, max_tokens, usage_out=usage_out)
        return text, usage_out

    async def _generate_openai(self, system: str, user: str, temperature: float, max_tokens: int, usage_out: dict | None = None) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})

        for attempt in range(self.max_retries):
            try:
                async with self.limiter:
                    resp = await asyncio.wait_for(
                        self._client.chat.completions.create(
                            model=self.model,
                            messages=messages,
                            **self._openai_chat_temperature_kwargs(temperature),
                            **self._openai_chat_token_limit_kwargs(max_tokens),
                            **self._openai_chat_thinking_kwargs(),
                        ),
                        timeout=self.timeout,
                    )
                content = resp.choices[0].message.content
                if content is None:
                    logger.warning(
                        "Generation returned None (finish_reason=%s)",
                        resp.choices[0].finish_reason,
                    )
                    if attempt < self.max_retries - 1:
                        await asyncio.sleep(2 * (attempt + 1))
                        continue
                    return ""
                self._capture_openai_usage(resp, usage_out)
                return content.strip()
            except asyncio.TimeoutError:
                logger.warning("Generation attempt %d/%d timed out", attempt + 1, self.max_retries)
            except Exception as exc:
                logger.warning("Generation attempt %d/%d failed: %s", attempt + 1, self.max_retries, exc)
            if attempt < self.max_retries - 1:
                await asyncio.sleep(2 * (attempt + 1))
        return ""

    async def _generate_anthropic(self, system: str, user: str, temperature: float, max_tokens: int, usage_out: dict | None = None) -> str:
        for attempt in range(self.max_retries):
            try:
                async with self.limiter:
                    kwargs: dict[str, Any] = {
                        "model": self.model,
                        "messages": [{"role": "user", "content": user}],
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                    }
                    if system:
                        kwargs["system"] = system
                    resp = await asyncio.wait_for(
                        self._client.messages.create(**kwargs),
                        timeout=self.timeout,
                    )
                content = resp.content[0].text if resp.content else ""
                self._capture_anthropic_usage(resp, usage_out)
                return content.strip()
            except asyncio.TimeoutError:
                logger.warning("Anthropic generation attempt %d/%d timed out", attempt + 1, self.max_retries)
            except Exception as exc:
                logger.warning("Anthropic generation attempt %d/%d failed: %s", attempt + 1, self.max_retries, exc)
            if attempt < self.max_retries - 1:
                await asyncio.sleep(2 * (attempt + 1))
        return ""

    # -------------------------------------------------------------------------
    # Structured output
    # -------------------------------------------------------------------------

    async def generate_structured(
        self,
        system: str,
        user: str,
        response_format: type[T] | None = None,
        temperature: float = 0,
        max_tokens: int = 4096,
    ) -> Any:
        """Generate a structured response.

        For OpenAI/Azure, uses response_format={"type": "json_object"}.
        For Anthropic, instructs the model to return JSON and parses it.

        Args:
            system: System prompt.
            user: User message.
            response_format: Pydantic model class for validation (optional).
            temperature: Sampling temperature.
            max_tokens: Maximum tokens.

        Returns:
            Parsed dict or Pydantic model instance.
        """
        result, _ = await self.generate_structured_ex(
            system, user, response_format, temperature, max_tokens,
        )
        return result

    async def generate_structured_ex(
        self,
        system: str,
        user: str,
        response_format: type[T] | None = None,
        temperature: float = 0,
        max_tokens: int = 4096,
    ) -> tuple[Any, dict]:
        """Like generate_structured(), but also returns the normalized token
        usage dict for the successful call."""
        usage_out: dict = {}
        if self.provider == "anthropic":
            result = await self._generate_structured_anthropic(
                system, user, response_format, temperature, max_tokens, usage_out=usage_out,
            )
        else:
            result = await self._generate_structured_openai(
                system, user, response_format, temperature, max_tokens, usage_out=usage_out,
            )
        return result, usage_out

    async def _generate_structured_openai(
        self,
        system: str,
        user: str,
        response_format: type[T] | None,
        temperature: float,
        max_tokens: int,
        usage_out: dict | None = None,
    ) -> Any:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})

        for attempt in range(self.max_retries):
            try:
                async with self.limiter:
                    resp = await asyncio.wait_for(
                        self._client.chat.completions.create(
                            model=self.model,
                            messages=messages,
                            **self._openai_chat_temperature_kwargs(temperature),
                            response_format={"type": "json_object"},
                            **self._openai_chat_token_limit_kwargs(max_tokens),
                            **self._openai_chat_thinking_kwargs(),
                        ),
                        timeout=self.timeout,
                    )
                self._capture_openai_usage(resp, usage_out)
                raw = resp.choices[0].message.content
                if not raw:
                    if attempt < self.max_retries - 1:
                        await asyncio.sleep(2 * (attempt + 1))
                        continue
                    return {}

                parsed = json.loads(raw.strip())

                # Unwrap nested "final" wrapper some models produce
                if "final" in parsed and len(parsed) == 1:
                    inner = parsed["final"]
                    if isinstance(inner, str):
                        parsed = json.loads(inner)
                    elif isinstance(inner, dict):
                        parsed = inner

                if response_format is not None:
                    return response_format(**parsed)
                return parsed

            except (json.JSONDecodeError, ValueError) as exc:
                logger.warning("Structured output parse error attempt %d/%d: %s", attempt + 1, self.max_retries, exc)
            except asyncio.TimeoutError:
                logger.warning("Structured output attempt %d/%d timed out", attempt + 1, self.max_retries)
            except Exception as exc:
                logger.warning("Structured output attempt %d/%d failed: %s", attempt + 1, self.max_retries, exc)
            if attempt < self.max_retries - 1:
                await asyncio.sleep(2 * (attempt + 1))

        return {} if response_format is None else None

    async def _generate_structured_anthropic(
        self,
        system: str,
        user: str,
        response_format: type[T] | None,
        temperature: float,
        max_tokens: int,
        usage_out: dict | None = None,
    ) -> Any:
        # Anthropic doesn't have native JSON mode; instruct in system prompt
        json_system = system
        if "json" not in system.lower():
            json_system = f"{system}\n\nIMPORTANT: You must respond with valid JSON only. No other text."

        for attempt in range(self.max_retries):
            try:
                async with self.limiter:
                    kwargs: dict[str, Any] = {
                        "model": self.model,
                        "messages": [{"role": "user", "content": user}],
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                    }
                    if json_system:
                        kwargs["system"] = json_system
                    resp = await asyncio.wait_for(
                        self._client.messages.create(**kwargs),
                        timeout=self.timeout,
                    )
                self._capture_anthropic_usage(resp, usage_out)
                raw = resp.content[0].text if resp.content else ""
                raw = raw.strip()

                # Extract JSON from code blocks if wrapped
                json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
                if json_match:
                    raw = json_match.group(1)

                parsed = json.loads(raw)
                if response_format is not None:
                    return response_format(**parsed)
                return parsed

            except (json.JSONDecodeError, ValueError) as exc:
                logger.warning("Anthropic structured parse error attempt %d/%d: %s", attempt + 1, self.max_retries, exc)
            except asyncio.TimeoutError:
                logger.warning("Anthropic structured attempt %d/%d timed out", attempt + 1, self.max_retries)
            except Exception as exc:
                logger.warning("Anthropic structured attempt %d/%d failed: %s", attempt + 1, self.max_retries, exc)
            if attempt < self.max_retries - 1:
                await asyncio.sleep(2 * (attempt + 1))

        return {} if response_format is None else None

    # -------------------------------------------------------------------------
    # Yes/No judge shortcut
    # -------------------------------------------------------------------------

    async def judge_yes_no(self, prompt: str) -> tuple[bool, str]:
        """Run a yes/no judge prompt. Returns (correct, raw_response)."""
        raw = await self.generate(system="", user=prompt, temperature=0)
        return self._parse_yes_no_judgment(raw), raw
