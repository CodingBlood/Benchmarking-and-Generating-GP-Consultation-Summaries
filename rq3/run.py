"""Run a pipeline variant over models x cases x repeats and save notes.

    python -m rq3.run --variant v0 --models deepseek/deepseek-v4.1-flash-1017 \
        anthropic/claude-haiku-5.5 --cases dev --lang nl --run-id smoke-v0

Writes outputs/runs/<run_id>/<model>/<lang>/<variant>/<case>__r<k>.json
plus run__<variant>__<lang>.json with the run's metadata, so one run folder can hold several variants.
"""

from __future__ import annotations
import argparse
import json
import subprocess
from datetime import datetime, timezone
from .client import CACHE_DIR
from .pipeline import DEV, ROOT, SECTIONS, TEST, VARIANTS, generation_settings, prompt_hash

OUT = ROOT / "outputs" / "runs"


def git_commit() -> str:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except OSError:
        return "unknown"


def cases(names: list[str]) -> list[str]:
    out = []
    for n in names:
        out.extend({"dev": DEV, "test": TEST, "all": DEV + TEST}.get(n, [n]))
    return out


def sum_usage(completions) -> dict:
    keys = ["input_tokens", "output_tokens", "reasoning_tokens", "cost_usd"]
    return {k: sum((c.usage.get(k) or 0) for c in completions) for k in keys}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--cases", nargs="+", default=["dev"], help='case names, or "dev" / "test" / "all"')
    p.add_argument("--lang", default="nl", choices=["nl", "en"])
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--run-id", default=datetime.now().strftime("%Y%m%d-%H%M%S"))
    args = p.parse_args()

    run_dir = OUT / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "run_id": args.run_id,
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "variant": args.variant,
        "prompt_version": f"{args.variant}@{prompt_hash(args.variant)}",
        "models": args.models,
        "cases": cases(args.cases),
        "lang": args.lang,
        "repeats": args.repeats,
    }
    (run_dir / f"run__{args.variant}__{args.lang}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    fn = VARIANTS[args.variant]
    total = 0.0
    print(f"{'model':36} {'case':14} r  S  O  A  P unstr  in/out/reason tok  cost$    cached")
    for model in args.models:
        for case in meta["cases"]:
            for r in range(args.repeats):
                note, comps = fn(model, case, args.lang, repeat=r)
                last = comps[-1]
                usage = sum_usage(comps)
                record = {
                    "case": case,
                    "language": args.lang,
                    "model": last.model,
                    "provider": last.provider,
                    "variant": args.variant,
                    "prompt_version": meta["prompt_version"],
                    "repeat": r,
                    "settings": generation_settings(model, r),
                    "dropped_params": sorted({d for c in comps for d in c.dropped_params}),  # e.g. a rejected JSON schema
                    "note": note,
                    "usage": usage,
                    "finish_reason": last.finish_reason,
                    "latency_s": sum(c.latency_s for c in comps),
                    "request_hashes": [c.request_hash for c in comps],  # raw output: .cache/openrouter/<hash>.json
                }
                path = run_dir / model.replace("/", "__") / args.lang / args.variant / f"{case}__r{r}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

                total += usage["cost_usd"] if not all(c.cached for c in comps) else 0
                counts = " ".join(f"{len(note[s]):2}" for s in SECTIONS)
                tok = f"{usage['input_tokens']}/{usage['output_tokens']}/{usage['reasoning_tokens']}"
                print(f"{model:36} {case:14} {r} {counts} {'YES' if note['Unstructured'] else 'no ':5} "
                      f"{tok:18} {usage['cost_usd']:.5f}  {all(c.cached for c in comps)}")
    print(f"\nnew spend this run: ${total:.4f}   outputs: {run_dir.relative_to(ROOT)}   raw: {CACHE_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
