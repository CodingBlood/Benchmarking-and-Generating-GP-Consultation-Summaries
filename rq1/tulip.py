"""Minimal TULIP chat client (TU Delft LLM service, OpenAI-compatible) for the RQ1 judge.

- Model: TULIP's `chat` route (Gemma 4 31B, instruction-tuned), thinking off, temperature 0.
- Key: TUDELFT_TULIP_API_KEY from the repo's .env (gitignored) or the environment.
  Needs the TU Delft network or eduVPN.
- Caches every answer on disk (.cache/tulip/<hash>.json): re-running never re-sends a prompt.
  `repeat` is part of the cache key, so repeat=0,1,2 are separate samples (for stability tests).
- Polite: at most one request start every MIN_INTERVAL s, retries 429/5xx/time-outs with back-off.
- No extra packages: only the standard library.

CLI check:
    python -m rq1.tulip "Say hi in one word."
"""

from __future__ import annotations
import hashlib
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache" / "tulip"
URL = "https://api.tulip.tudelft.nl/chat/v1/chat/completions"
MODEL = "chat"
KEY_NAME = "TUDELFT_TULIP_API_KEY"
MIN_INTERVAL = float(os.environ.get("TULIP_MIN_INTERVAL", 0.25))
MAX_ATTEMPTS = 5
TIMEOUT_S = 300
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
HEADERS = {"X-Course": "DSAIT4090", "X-Assignment": "project-soap"}

_last_start = 0.0


class TulipError(RuntimeError):
    pass


@dataclass
class Completion:
    text: str
    finish_reason: str | None
    usage: dict
    latency_s: float
    cached: bool
    request_hash: str


def api_key() -> str:
    env = ROOT / ".env"
    if KEY_NAME not in os.environ and env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            k, sep, v = line.partition("=")
            if sep and k.strip() == KEY_NAME:
                os.environ[KEY_NAME] = v.strip().strip("'\"")
    if not os.environ.get(KEY_NAME):
        raise TulipError(f"{KEY_NAME} not set: add `{KEY_NAME}=<your key>` to {env}")
    return os.environ[KEY_NAME]


def _pace() -> None:
    global _last_start
    wait = _last_start + MIN_INTERVAL - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_start = time.monotonic()


def _read_stream(resp) -> dict:
    """Read a streamed (SSE) answer and return it in the normal, non-streamed shape.
    Streaming keeps the connection busy, so TULIP does not drop answers that take over ~60 s."""
    parts, finish, usage, model = [], None, {}, MODEL
    for raw in resp:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        chunk = line[5:].strip()
        if chunk == "[DONE]":
            break
        d = json.loads(chunk)
        model = d.get("model", model)
        if d.get("usage"):
            usage = d["usage"]
        for c in d.get("choices") or []:
            parts.append((c.get("delta") or {}).get("content") or "")
            finish = c.get("finish_reason") or finish
    return {"choices": [{"message": {"content": "".join(parts)}, "finish_reason": finish}],
            "usage": usage, "model": model}


def chat(prompt: str, max_tokens: int = 8192, temperature: float = 0.0, repeat: int = 0,
         use_cache: bool = True) -> Completion:
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if repeat:
        body["seed"] = repeat
    h = hashlib.sha256(json.dumps({"url": URL, "body": body, "repeat": repeat}, sort_keys=True).encode()).hexdigest()
    path = CACHE_DIR / f"{h}.json"
    if use_cache and path.exists():
        rec = json.loads(path.read_text(encoding="utf-8"))
        return Completion(rec["text"], rec["finish_reason"], rec["usage"], rec["latency_s"], True, h)

    # stream fields are sent but not part of the cache key (h is computed from body above)
    data = json.dumps({**body, "stream": True, "stream_options": {"include_usage": True}}).encode("utf-8")
    headers = {"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json", **HEADERS}
    last = None
    for attempt in range(MAX_ATTEMPTS):
        _pace()
        t0 = time.monotonic()
        try:
            req = urllib.request.Request(URL, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
                out = _read_stream(resp)
            break
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}"
            if e.code in (401, 403):
                raise TulipError(f"TULIP rejected the key ({last}). Check {KEY_NAME} in .env and eduVPN.") from None
            if e.code not in RETRY_STATUS:
                raise TulipError(last) from None
            retry_after = e.headers.get("retry-after")
            delay = float(retry_after) if retry_after and retry_after.isdigit() else 2 ** attempt + random.random()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = f"{type(e).__name__}: {e}"
            delay = 2 ** attempt + random.random()
        time.sleep(delay)
    else:
        raise TulipError(f"TULIP failed after {MAX_ATTEMPTS} attempts ({last}). On eduVPN / TU Delft network?")

    choice = (out.get("choices") or [{}])[0]
    text = ((choice.get("message") or {}).get("content") or "").strip()
    u = out.get("usage") or {}
    usage = {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0)}
    rec = {"text": text, "finish_reason": choice.get("finish_reason"), "usage": usage,
           "latency_s": round(time.monotonic() - t0, 2), "model": out.get("model", MODEL), "request": body}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return Completion(text, rec["finish_reason"], usage, rec["latency_s"], False, h)


if __name__ == "__main__":
    c = chat(" ".join(sys.argv[1:]) or "Say hi in one word.", max_tokens=32, use_cache=False)
    print(c.text, "|", c.usage, f"| {c.latency_s}s")
