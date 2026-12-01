"""Thin wrapper around the OpenAI SDK pointed at OpenRouter.

OpenRouter exposes an OpenAI-compatible API, so the official `openai` client
works unchanged once `base_url` is swapped. This module also keeps a running
tally of tokens and cost so every run reports what it spent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

from .config import Settings


@dataclass
class UsageTracker:
    """Accumulates token usage and USD cost reported by OpenRouter."""

    calls: list[dict[str, Any]] = field(default_factory=list)

    def record(self, step: str, model: str, usage: Any) -> None:
        if usage is None:
            return
        data = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)
        self.calls.append(
            {
                "step": step,
                "model": model,
                "prompt_tokens": data.get("prompt_tokens"),
                "completion_tokens": data.get("completion_tokens"),
                "cost_usd": data.get("cost"),  # OpenRouter-specific field
            }
        )

    @property
    def total_cost(self) -> float:
        return round(sum(c["cost_usd"] or 0 for c in self.calls), 6)


class LLMClient:
    """One client for every model call in the pipeline."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.usage = UsageTracker()
        self._client = OpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            max_retries=3,  # SDK retries 429/5xx with exponential back-off
            timeout=300,
            default_headers={"X-Title": "medical-soap-pipeline"},
        )

    def complete(
        self,
        *,
        step: str,
        model: str,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 8192,
    ) -> str:
        """Run one chat completion and return the text of the reply.

        If `json_schema` is given, the model is constrained to emit JSON that
        matches it (OpenRouter "structured outputs").
        """
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0,  # deterministic: we want fidelity, not creativity
            "max_tokens": max_tokens,
            "extra_body": {"usage": {"include": True}},  # ask OpenRouter for cost
        }
        if json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": step, "strict": True, "schema": json_schema},
            }

        response = self._client.chat.completions.create(**kwargs)
        self.usage.record(step, model, response.usage)

        content = response.choices[0].message.content or ""
        if not content.strip():
            raise RuntimeError(f"{step}: model returned an empty response")
        return content

    def complete_json(self, **kwargs: Any) -> Any:
        """Same as `complete` but parses the reply as JSON."""
        text = self.complete(**kwargs).strip()
        # Some models wrap JSON in ``` fences even in JSON mode; strip them.
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]
        return json.loads(text)
