"""Thin wrapper around the Anthropic API that records tokens and wall-clock time per call."""
from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    seconds: float


class LLM:
    def __init__(self, client=None):
        if client is None:
            from anthropic import Anthropic
            client = Anthropic(max_retries=5)      # the SDK backs off on rate limits / transient errors
        self.client = client

    def complete(self, model: str, system: str, user: str, max_tokens: int = 700,
                 temperature: float | None = 0.0) -> Completion:
        kwargs = dict(model=model, max_tokens=max_tokens, system=system,
                      messages=[{"role": "user", "content": user}])
        if temperature is not None:
            kwargs["temperature"] = temperature
        t0 = time.perf_counter()
        try:
            resp = self.client.messages.create(**kwargs)
        except Exception as e:                      # some models reject sampling parameters
            if temperature is not None and "temperature" in str(e).lower():
                kwargs.pop("temperature")
                resp = self.client.messages.create(**kwargs)
            else:
                raise
        text = "".join(getattr(b, "text", "") for b in resp.content)
        return Completion(text, resp.usage.input_tokens, resp.usage.output_tokens, time.perf_counter() - t0)
