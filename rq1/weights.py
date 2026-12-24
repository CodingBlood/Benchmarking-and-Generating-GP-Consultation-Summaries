"""Label each key fact's importance (5, 4, 3, 2, 1 or 0.1) from the transcript. Run once:
    python -m rq1.weights --cases all
Labels the Dutch key facts; the English ones reuse the same weights (same order).
"""
import argparse
import json
from rq3.pipeline import ROOT, load_transcript
from .finesure import PROMPTS, SECTIONS, flatten_keyfacts, parse_json_list
from .judge import make_judge
from .run import cases, load_keyfacts

OUT = ROOT / "weights"
ALLOWED = (0.1, 1, 2, 3, 4, 5)


def label_case(judge, case, lang):
    facts, secs = flatten_keyfacts(load_keyfacts(case, lang))
    numbered = []
    for i in range(len(facts)):
        numbered.append(f"[{i + 1}] {facts[i]}")
    prompt = ((PROMPTS / "weights" / "keyfact_weights.txt").read_text(encoding="utf-8")
              .replace("{transcript}", load_transcript(case, lang))
              .replace("{n_keyfacts}", str(len(facts)))
              .replace("{keyfacts}", "\n".join(numbered)))
    items = parse_json_list(judge.ask(prompt, repeat=0).text)
    if items is None or len(items) != len(facts):
        raise ValueError(f"{case}: bad answer from judge")
    out = {}
    for s in SECTIONS:
        out[s] = []
    for i in range(len(facts)):
        w = float(items[i].get("weight", 1))
        out[secs[i]].append(w if w in ALLOWED else 1)
    return out


def check_same_order(case):
    """English reuses the Dutch weights, so both must have the same number of facts per section."""
    nl = load_keyfacts(case, "nl")
    en = load_keyfacts(case, "en")
    for s in SECTIONS:
        if len(nl.get(s, [])) != len(en.get(s, [])):
            print(f"! {case}: {s} has {len(nl.get(s, []))} NL facts but {len(en.get(s, []))} EN facts")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", nargs="+", default=["all"])
    p.add_argument("--lang", default="nl", choices=["nl", "en"])
    p.add_argument("--judge", default="tulip")
    a = p.parse_args()
    judge = make_judge(a.judge)
    out_dir = OUT / a.lang
    out_dir.mkdir(parents=True, exist_ok=True)
    for case in cases(a.cases):
        try:
            w = label_case(judge, case, a.lang)
        except FileNotFoundError:
            print(f"skip {case}: no {a.lang} key facts")
            continue
        (out_dir / f"{case}.json").write_text(json.dumps(w, indent=1), encoding="utf-8")
        print(case, w)


if __name__ == "__main__":
    main()