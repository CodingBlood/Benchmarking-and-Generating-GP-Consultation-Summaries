import argparse
import json
from rq3.pipeline import ROOT, load_transcript
from .finesure import PROMPTS, flatten_keyfacts, parse_json_list
from .judge import make_judge
from .run import cases, load_keyfacts

OUT = ROOT / "problems"


def label_case(judge, case, lang):
    facts, _ = flatten_keyfacts(load_keyfacts(case, lang))
    prompt = ((PROMPTS / "problems" / "problems.txt").read_text(encoding="utf-8")
              .replace("{transcript}", load_transcript(case, lang))
              .replace("{keyfacts}", "\n".join(facts)))
    items = parse_json_list(judge.ask(prompt, repeat=0).text)
    if not items:
        raise ValueError(f"{case}: bad answer from judge")
    problems, main = [], None
    for it in items:
        name = str(it.get("problem", "")).strip().lower()
        if name and name not in problems:
            problems.append(name)
            if str(it.get("main")).lower() == "true" and main is None:
                main = name
    if main is None:
        main = problems[0]
    return {"problems": problems, "main": main}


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
            out = label_case(judge, case, a.lang)
        except FileNotFoundError:
            print(f"skip {case}: no key facts")
            continue
        (out_dir / f"{case}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(case, out)


if __name__ == "__main__":
    main()