"""Minimal OpenRouter chat client.

- Pins each model to its own provider, no fallbacks, and refuses parameters the
  provider does not support.
- Reasoning effort defaults to "medium".
- Caches every response on disk, so re-running never pays twice. `repeat`
  is part of the cache key: repeat=0,1,2 give three independent samples.
- Returns token usage and actual cost for every call.

CLI:
    python -m rq3.client --model anthropic/claude-haiku-5.5 "Say hi"
    python -m rq3.client --spent
"""

from __future__ import annotations
import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

API_URL = "https://openrouter.ai/api/v1/chat/completions"
ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache" / "openrouter"

# The only provider allowed to serve each model: exact model ID first, then ID prefix.
# Values are OpenRouter provider slugs or endpoint tags.
PROVIDERS = {
    # DeepSeek's own endpoint is excluded by the account's no-training setting and
    # lacks structured outputs + seed; Google Vertex has both (unquantized, ~$0.30/$1.20).
    "deepseek/deepseek-v4.1-flash-1017": "google-vertex",
    "anthropic/": "anthropic",
    "openai/": "openai",
}

RETRY_STATUS = {408, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 5


class OpenRouterError(RuntimeError):
    pass


@dataclass
class Completion:
    text: str
    reasoning: str | None
    finish_reason: str | None
    model: str  # model that actually answered
    provider: str  # provider that actually answered
    usage: dict  # input/output/reasoning/cached tokens, cost_usd
    latency_s: float
    cached: bool  # True if served from the disk cache (cost already paid)
    request_hash: str


def api_key() -> str:
    env = ROOT / ".env"
    if "OPENROUTER_API_KEY" not in os.environ and env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == "OPENROUTER_API_KEY":
                os.environ["OPENROUTER_API_KEY"] = value.strip().strip("'\"")
    try:
        return os.environ["OPENROUTER_API_KEY"]
    except KeyError:
        raise OpenRouterError("OPENROUTER_API_KEY not set (expected in .env)") from None


def provider_for(model: str) -> str:
    if model in PROVIDERS:
        return PROVIDERS[model]
    for prefix, provider in PROVIDERS.items():
        if prefix.endswith("/") and model.startswith(prefix):
            return provider
    raise OpenRouterError(f"no pinned provider for {model!r}; add it to PROVIDERS")


def build_body(
    model: str,
    messages: list[dict],
    *,
    reasoning_effort: str | None = "medium",
    response_format: dict | None = None,
    seed: int | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    provider: str | None = None,
) -> dict:
    body = {
        "model": model,
        "messages": messages,
        # None = reasoning off; otherwise "low" | "medium" | "high" ...
        "reasoning": {"effort": reasoning_effort} if reasoning_effort else {"enabled": False},
        "provider": {
            "order": [provider or provider_for(model)],
            "allow_fallbacks": False,
            "require_parameters": True,
        },
        "usage": {"include": True},
    }
    optional = {
        "response_format": response_format,
        "seed": seed,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    body.update({k: v for k, v in optional.items() if v is not None})
    return body


def request_hash(body: dict, repeat: int) -> str:
    canonical = json.dumps({"body": body, "repeat": repeat}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def post(body: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json"},
        method="POST",
    )
    last_err: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if "error" in data or not data.get("choices"):
                raise OpenRouterError(f"bad response: {json.dumps(data)[:500]}")
            return data
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            if e.code not in RETRY_STATUS:
                raise OpenRouterError(f"HTTP {e.code}: {detail}") from None
            last_err = OpenRouterError(f"HTTP {e.code}: {detail}")
        except (urllib.error.URLError, TimeoutError, OpenRouterError) as e:
            last_err = e
        time.sleep(2 ** (attempt + 1))
    raise OpenRouterError(f"gave up after {MAX_ATTEMPTS} attempts: {last_err}")


def to_completion(raw: dict, latency_s: float, cached: bool, request_hash: str) -> Completion:
    choice = raw["choices"][0]
    message = choice.get("message") or {}
    u = raw.get("usage") or {}
    usage = {
        "input_tokens": u.get("prompt_tokens"),
        "output_tokens": u.get("completion_tokens"),
        "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "cost_usd": u.get("cost"),
    }
    return Completion(
        text=message.get("content") or "",
        reasoning=message.get("reasoning"),
        finish_reason=choice.get("finish_reason"),
        model=raw.get("model", ""),
        provider=raw.get("provider", ""),
        usage=usage,
        latency_s=latency_s,
        cached=cached,
        request_hash=request_hash,
    )


def chat(
    model: str,
    messages: list[dict],
    *,
    reasoning_effort: str | None = "medium",
    response_format: dict | None = None,
    seed: int | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    provider: str | None = None,
    repeat: int = 0,
    use_cache: bool = True,
    timeout: float = 300,
) -> Completion:
    """One chat completion. Same arguments + same `repeat` -> served from cache.

    `provider` overrides the pinned provider from PROVIDERS.
    """
    body = build_body(
        model,
        messages,
        reasoning_effort=reasoning_effort,
        response_format=response_format,
        seed=seed,
        temperature=temperature,
        max_tokens=max_tokens,
        provider=provider,
    )
    h = request_hash(body, repeat)
    path = CACHE_DIR / f"{h}.json"
    if use_cache and path.exists():
        entry = json.loads(path.read_text(encoding="utf-8"))
        return to_completion(entry["response"], entry["latency_s"], True, h)

    start = time.perf_counter()
    raw = post(body, timeout)
    latency = round(time.perf_counter() - start, 2)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    entry = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repeat": repeat,
        "latency_s": latency,
        "request": body,
        "response": raw,
    }
    path.write_text(json.dumps(entry, ensure_ascii=False, indent=1), encoding="utf-8")
    return to_completion(raw, latency, False, h)


def spent() -> dict[str, float]:
    """Total cost (USD) per model of everything in the cache, i.e. everything paid for."""
    totals: dict[str, float] = {}
    for path in CACHE_DIR.glob("*.json"):
        entry = json.loads(path.read_text(encoding="utf-8"))
        model = entry["request"]["model"]
        cost = (entry["response"].get("usage") or {}).get("cost") or 0.0
        totals[model] = totals.get(model, 0.0) + cost
    return totals


def main() -> None:
    p = argparse.ArgumentParser(description="Send one prompt via OpenRouter, or show spend.")
    p.add_argument("prompt", nargs="?")
    p.add_argument("--model", default="deepseek/deepseek-v4.1-flash-1017")
    p.add_argument("--effort", default="medium", help='reasoning effort; "none" = off')
    p.add_argument("--provider", help="override the pinned provider, e.g. deepinfra/fp8")
    p.add_argument("--seed", type=int)
    p.add_argument("--temperature", type=float)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--spent", action="store_true", help="print total cost from the cache")
    args = p.parse_args()

    if args.spent:
        totals = spent()
        for model, cost in sorted(totals.items()):
            print(f"{model:45} ${cost:.4f}")
        print(f"{'TOTAL':45} ${sum(totals.values()):.4f}")
        return
    if not args.prompt:
        p.error("prompt is required unless --spent is given")

    c = chat(
        args.model,
        [{"role": "user", "content": args.prompt}],
        reasoning_effort=None if args.effort == "none" else args.effort,
        seed=args.seed,
        temperature=args.temperature,
        provider=args.provider,
        use_cache=not args.no_cache,
    )
    print(c.text)
    print(f"\n[{c.model} via {c.provider} | {c.usage} | {c.latency_s}s | cached={c.cached}]")


if __name__ == "__main__":
    main()
