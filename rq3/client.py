"""Minimal OpenRouter + TULIP chat client.

- OpenRouter: pins each model to its own provider, no fallbacks, and refuses
  parameters the provider does not support. Reasoning effort defaults to "medium".
- TULIP: TU Delft's free Gemma 4 31B endpoint (model "tulip" or "tulip/chat";
  requires TUDELFT_TULIP_API_KEY in .env and TU Delft network / eduVPN).
  Gemma 4 only has a binary thinking switch (off when reasoning_effort is None,
  on for any effort level).
- Caches every response on disk, so re-running never pays twice. `repeat`
  is part of the cache key: repeat=0,1,2 give three independent samples.
- Returns token usage and actual cost for every call.

CLI:
    python -m rq3.client --model anthropic/claude-haiku-5.5 "Say hi"
    python -m rq3.client --model tulip "Say hi"
    python -m rq3.client --spent
"""

from __future__ import annotations
import argparse
import hashlib
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

API_URL = "https://openrouter.ai/api/v1/chat/completions"
TULIP_URL = "https://api.tulip.tudelft.nl/chat/v1/chat/completions"
TULIP_HEADERS = {"X-Course": "DSAIT4090", "X-Assignment": "project-soap"}
TULIP_MIN_INTERVAL = float(os.environ.get("TULIP_MIN_INTERVAL", 0.25))
ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache" / "openrouter"
TULIP_CACHE_DIR = ROOT / ".cache" / "tulip" / "rq3"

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
_tulip_last_start = 0.0


class OpenRouterError(RuntimeError):
    pass


class TulipError(RuntimeError):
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
    dropped_params: list[str] = field(default_factory=list)  # sent without these because the server rejected them


def _ssl_context() -> ssl.SSLContext:
    """Use certifi or macOS system CA bundle if Python's default CA path is missing."""
    paths = ssl.get_default_verify_paths()
    if paths.cafile and Path(paths.cafile).exists():
        return ssl.create_default_context()
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    if Path("/etc/ssl/cert.pem").exists():
        return ssl.create_default_context(cafile="/etc/ssl/cert.pem")
    return ssl.create_default_context()


def _env_key(name: str, err_cls: type[RuntimeError]) -> str:
    env = ROOT / ".env"
    if name not in os.environ and env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == name:
                os.environ[name] = value.strip().strip("'\"")
    if not os.environ.get(name):
        raise err_cls(f"{name} not set (expected in .env)")
    return os.environ[name]


def api_key() -> str:
    return _env_key("OPENROUTER_API_KEY", OpenRouterError)


def tulip_api_key() -> str:
    return _env_key("TUDELFT_TULIP_API_KEY", TulipError)


def is_tulip(model: str) -> bool:
    return model == "tulip" or model.startswith("tulip/")


def provider_for(model: str) -> str:
    if is_tulip(model):
        return "tulip"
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


def build_tulip_body(
    model: str,
    messages: list[dict],
    *,
    reasoning_effort: str | None = None,
    response_format: dict | None = None,
    seed: int | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> dict:
    route = "chat" if model == "tulip" else model.split("/", 1)[1]
    # Gemma 4 on TULIP only supports a binary thinking toggle (not low/medium/high tiers).
    enable_thinking = bool(reasoning_effort and reasoning_effort != "none")
    body: dict = {
        "model": route,
        "messages": messages,
        "max_tokens": max_tokens or 8192,
        "temperature": 0.0 if temperature is None else temperature,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    optional = {
        "response_format": response_format,
        "seed": seed,
    }
    body.update({k: v for k, v in optional.items() if v is not None})
    return body


def request_hash(body: dict, repeat: int, url: str | None = None) -> str:
    payload: dict = {"body": body, "repeat": repeat}
    if url is not None:
        payload["url"] = url
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def post(body: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json"},
        method="POST",
    )
    ctx = _ssl_context()
    last_err: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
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


def _pace_tulip() -> None:
    global _tulip_last_start
    wait = _tulip_last_start + TULIP_MIN_INTERVAL - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _tulip_last_start = time.monotonic()


def post_tulip(body: dict, timeout: float) -> dict:
    headers = {"Authorization": f"Bearer {tulip_api_key()}", "Content-Type": "application/json", **TULIP_HEADERS}
    payload = dict(body)
    dropped: list[str] = []
    ctx = _ssl_context()
    last_err: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        _pace_tulip()
        req = urllib.request.Request(
            TULIP_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if "error" in data or not data.get("choices"):
                raise TulipError(f"bad response: {json.dumps(data)[:500]}")
            if dropped:
                data["dropped_params"] = dropped  # cached with the response, reported in Completion
            return data
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            if e.code in (401, 403):
                raise TulipError(f"TULIP rejected the key (HTTP {e.code}: {detail}). Check TUDELFT_TULIP_API_KEY and eduVPN.") from None
            # If TULIP's server rejects response_format (e.g. strict json_schema), retry once without it
            # and record that, so the note isn't mistaken for schema-constrained output.
            if e.code == 400 and "response_format" in payload:
                payload = {k: v for k, v in payload.items() if k != "response_format"}
                dropped.append("response_format")
                print(f"WARNING: TULIP rejected response_format, retrying without it ({detail[:150]})", file=sys.stderr)
                continue
            if e.code not in RETRY_STATUS:
                raise TulipError(f"HTTP {e.code}: {detail}") from None
            last_err = TulipError(f"HTTP {e.code}: {detail}")
        except (urllib.error.URLError, TimeoutError, TulipError) as e:
            last_err = e
        time.sleep(2 ** attempt)
    raise TulipError(f"TULIP gave up after {MAX_ATTEMPTS} attempts ({last_err}). On eduVPN / TU Delft network?")


def to_completion(raw: dict, latency_s: float, cached: bool, req_hash: str, *, provider_override: str | None = None) -> Completion:
    choice = raw["choices"][0]
    message = choice.get("message") or {}
    u = raw.get("usage") or {}
    usage = {
        "input_tokens": u.get("prompt_tokens"),
        "output_tokens": u.get("completion_tokens"),
        "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "cost_usd": u.get("cost") if provider_override != "tulip" else 0.0,
    }
    return Completion(
        text=message.get("content") or "",
        reasoning=message.get("reasoning") or message.get("reasoning_content"),
        finish_reason=choice.get("finish_reason"),
        model=raw.get("model", ""),
        provider=provider_override or raw.get("provider", ""),
        usage=usage,
        latency_s=latency_s,
        cached=cached,
        request_hash=req_hash,
        dropped_params=raw.get("dropped_params", []),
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
    """One chat completion via OpenRouter or TULIP. Same arguments + same `repeat` -> served from cache.

    `provider` overrides the pinned provider from PROVIDERS (OpenRouter only).
    """
    if is_tulip(model):
        body = build_tulip_body(
            model,
            messages,
            reasoning_effort=reasoning_effort,
            response_format=response_format,
            seed=seed,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        h = request_hash(body, repeat, url=TULIP_URL)
        path = TULIP_CACHE_DIR / f"{h}.json"
        if use_cache and path.exists():
            entry = json.loads(path.read_text(encoding="utf-8"))
            return to_completion(entry["response"], entry["latency_s"], True, h, provider_override="tulip")

        start = time.perf_counter()
        raw = post_tulip(body, timeout)
        latency = round(time.perf_counter() - start, 2)

        TULIP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        entry = {
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "repeat": repeat,
            "latency_s": latency,
            "request": body,
            "response": raw,
        }
        path.write_text(json.dumps(entry, ensure_ascii=False, indent=1), encoding="utf-8")
        return to_completion(raw, latency, False, h, provider_override="tulip")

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
    p = argparse.ArgumentParser(description="Send one prompt via OpenRouter or TULIP, or show spend.")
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
