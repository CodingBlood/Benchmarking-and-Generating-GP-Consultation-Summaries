"""Pick the LLM that acts as the FineSurE judge, by name:

    tulip                                  TULIP chat (Gemma 4 31B), free, needs eduVPN + TUDELFT_TULIP_API_KEY
    <provider>/<model>                     any OpenRouter model the team's rq3 client knows, e.g.
                                           deepseek/deepseek-v4.1-flash-1017, anthropic/claude-haiku-5.5
                                           (needs OPENROUTER_API_KEY; costs money; pinned provider, cached)

Both return the same small Answer object, so finesure.py does not care which one it talks to.
"""

from __future__ import annotations
from dataclasses import dataclass


@dataclass
class Answer:
    text: str
    usage: dict  # input_tokens, output_tokens, cost_usd
    cached: bool
    request_hash: str


class Judge:
    name: str

    def ask(self, prompt: str, repeat: int = 0) -> Answer:
        raise NotImplementedError


class TulipJudge(Judge):
    def __init__(self):
        from . import tulip
        self._tulip = tulip
        self.name = f"tulip/{tulip.MODEL}"

    def ask(self, prompt: str, repeat: int = 0) -> Answer:
        c = self._tulip.chat(prompt, repeat=repeat)
        return Answer(c.text, {**c.usage, "cost_usd": 0.0}, c.cached, c.request_hash)


class OpenRouterJudge(Judge):
    def __init__(self, model: str, reasoning_effort: str | None = None):
        from rq3 import client
        from rq3.pipeline import model_settings
        self._client, self._settings = client, model_settings
        self.model, self.effort = model, reasoning_effort
        self.name = model

    def ask(self, prompt: str, repeat: int = 0) -> Answer:
        c = self._client.chat(self.model, [{"role": "user", "content": prompt}],
                              reasoning_effort=self.effort, max_tokens=8192, repeat=repeat,
                              **self._settings(self.model, repeat))
        u = c.usage
        return Answer(c.text, {"input_tokens": u.get("input_tokens") or 0, "output_tokens": u.get("output_tokens") or 0,
                               "cost_usd": (u.get("cost_usd") or 0.0) if not c.cached else 0.0},
                      c.cached, c.request_hash)


def make_judge(spec: str = "tulip", reasoning_effort: str | None = None) -> Judge:
    if spec == "tulip":
        return TulipJudge()
    if "/" in spec:
        return OpenRouterJudge(spec, reasoning_effort)
    raise ValueError(f'unknown judge {spec!r}: use "tulip" or an OpenRouter model id like "anthropic/claude-haiku-5.5"')
