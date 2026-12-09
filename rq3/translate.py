"""Translate the Dutch data (transcripts, reference notes, key facts) to English.

    # prototype (writes to outputs/translations/<model>/)
    python -m rq3.translate --model anthropic/claude-haiku-5.5 --cases "Sore Throat" Burnout
    # final
    python -m rq3.translate --model anthropic/claude-opus-5.5 --cases dev --out data/en

Writes the same layout as data/nl/: <out>/<dev|test>/ with Transcripts/, SOAP-examples/,
KeyFacts/ plus review/<case>.md (Dutch and English side by side, with automatic checks)
for the human check, and review/meta.json (model, prompt version, cost, problems).
"""

from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from .client import chat
from .pipeline import DEV, ROOT, TEST, data_dir, load_prompt, prompt_hash, split_of

SECTION_NL = {"Subjectief": "Subjective", "Objectief": "Objective", "Evaluatie": "Assessment", "Plan": "Plan"}
SECTIONS = list(SECTION_NL.values())
MAX_ATTEMPTS = 3


def schema(name: str, properties: dict) -> dict:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": list(properties),
                "properties": properties,
            },
        },
    }


def obj(value_schema: dict) -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": SECTIONS,
        "properties": {s: value_schema for s in SECTIONS},
    }


STR_LIST = {"type": "array", "items": {"type": "string"}}
TRANSCRIPT_SCHEMA = schema("transcript", {"turns": STR_LIST})
NOTE_SCHEMA = schema("note_and_key_facts", {"note": obj({"type": "string"}), "key_facts": obj(STR_LIST)})


# --- reading the Dutch data ---------------------------------------------------

def split_turns(text: str) -> list[str]:
    return [t.strip() for t in re.split(r"\n\s*\n", text.strip()) if t.strip()]


def parse_reference(text: str) -> dict[str, str]:
    parts = re.split(r"^(Subjectief|Objectief|Evaluatie|Plan):\s*$", text, flags=re.M)
    note = {SECTION_NL[parts[i]]: parts[i + 1].strip() for i in range(1, len(parts), 2)}
    assert list(note) == SECTIONS, f"unexpected reference layout: {list(note)}"
    return note


# --- checks -------------------------------------------------------------------

NUM = re.compile(r"\d+(?:[.,]\d+)?")
WORD = re.compile(r"[^\W\d_]{4,}")


def number_diff(nl: str, en: str) -> str | None:
    """Numbers (digits) must survive translation; decimal comma -> point."""
    a = sorted(n.replace(",", ".") for n in NUM.findall(nl))
    b = sorted(n.replace(",", ".") for n in NUM.findall(en))
    if a == b:
        return None
    missing = [n for n in set(a) if a.count(n) > b.count(n)]
    extra = [n for n in set(b) if b.count(n) > a.count(n)]
    return f"numbers differ: missing {missing}, extra {extra}"


def untranslated(nl: str, en: str, threshold: float = 0.5) -> str | None:
    """Flags English output that is still (largely) Dutch: the share of its longer
    words that also occur in the Dutch source. Real translations share only names,
    drugs and medical terms."""
    en_words = [w.lower() for w in WORD.findall(en)]
    if len(en_words) < 4:
        return None
    nl_words = {w.lower() for w in WORD.findall(nl)}
    share = sum(w in nl_words for w in en_words) / len(en_words)
    return f"untranslated: {share:.0%} of words copied from the Dutch" if share >= threshold else None


def check_transcript(nl_turns: list[str], data: dict) -> list[str]:
    turns = data["turns"]
    if len(turns) != len(nl_turns):
        return [f"turn count {len(turns)} != {len(nl_turns)}"]
    if u := untranslated("\n".join(nl_turns), "\n".join(turns)):
        return [f"transcript {u}"]
    return [f"turn {i + 1}: {d}" for i, (a, b) in enumerate(zip(nl_turns, turns)) if (d := number_diff(a, b))]


def check_note(nl_note: dict, nl_facts: dict, data: dict) -> list[str]:
    problems = []
    for s in SECTIONS:
        if u := untranslated(nl_note[s], data["note"][s]):
            problems.append(f"note {s} {u}")
    all_nl = "\n".join(f for s in SECTIONS for f in nl_facts[s])
    if u := untranslated(all_nl, "\n".join(f for s in SECTIONS for f in data["key_facts"][s])):
        problems.append(f"key facts {u}")
    for s in SECTIONS:
        if len(data["key_facts"][s]) != len(nl_facts[s]):
            problems.append(f"key facts {s}: {len(data['key_facts'][s])} != {len(nl_facts[s])}")
        elif diffs := [f"key fact {s} #{i + 1}: {d}" for i, (a, b) in enumerate(zip(nl_facts[s], data["key_facts"][s])) if (d := number_diff(a, b))]:
            problems.extend(diffs)
        if d := number_diff(nl_note[s], data["note"][s]):
            problems.append(f"note {s}: {d}")
    return problems


def needs_retry(problems: list[str]) -> bool:
    """Wrong structure or untranslated text -> retry. Number differences are only
    flagged for the human check (they can be legitimate, e.g. "4dd" -> "4x daily")."""
    return any("numbers differ" not in p for p in problems)


def translate(model: str, user_prompt: str, schema: dict, check) -> tuple[dict, list[str], list]:
    """Call until the structure is right (max MAX_ATTEMPTS). Returns data, remaining problems, completions."""
    messages = [
        {"role": "system", "content": load_prompt("translate", "system.txt")},
        {"role": "user", "content": user_prompt},
    ]
    completions, data, problems = [], None, []
    for attempt in range(MAX_ATTEMPTS):
        c = chat(model, messages, response_format=schema, repeat=attempt)
        completions.append(c)
        try:
            data = json.loads(c.text)
        except json.JSONDecodeError as e:
            problems = [f"invalid JSON ({e}); finish_reason={c.finish_reason}"]
            continue
        problems = check(data)
        if not needs_retry(problems):
            break
    if data is None:
        raise RuntimeError(f"no valid JSON after {MAX_ATTEMPTS} attempts: {problems}")
    return data, problems, completions


# --- one case -----------------------------------------------------------------

def translate_case(case: str, model: str) -> dict:
    nl_dir = data_dir(case, "nl")
    nl_transcript = (nl_dir / "Transcripts" / f"{case}.txt").read_text(encoding="utf-8-sig")
    nl_turns = split_turns(nl_transcript)
    nl_note = parse_reference((nl_dir / "SOAP-examples" / f"{case}.txt").read_text(encoding="utf-8-sig"))
    nl_facts = json.loads((nl_dir / "KeyFacts" / f"{case}.json").read_text(encoding="utf-8-sig"))

    prompt = (
        load_prompt("translate", "transcript.txt")
        .replace("{n_turns}", str(len(nl_turns)))
        .replace("{payload}", json.dumps({"turns": nl_turns}, ensure_ascii=False, indent=1))
    )
    tr, tr_problems, tr_calls = translate(model, prompt, TRANSCRIPT_SCHEMA, lambda d: check_transcript(nl_turns, d))

    counts = ", ".join(f"{s} {len(nl_facts[s])}" for s in SECTIONS)
    prompt = (
        load_prompt("translate", "note.txt")
        .replace("{counts}", counts)
        .replace("{payload}", json.dumps({"note": nl_note, "key_facts": nl_facts}, ensure_ascii=False, indent=1))
    )
    nk, nk_problems, nk_calls = translate(model, prompt, NOTE_SCHEMA, lambda d: check_note(nl_note, nl_facts, d))

    calls = tr_calls + nk_calls
    return {
        "case": case,
        "nl": {"turns": nl_turns, "note": nl_note, "key_facts": nl_facts},
        "en": {"turns": tr["turns"], "note": nk["note"], "key_facts": nk["key_facts"]},
        "problems": tr_problems + nk_problems,
        "attempts": {"transcript": len(tr_calls), "note_and_key_facts": len(nk_calls)},
        "cost_usd": sum((c.usage.get("cost_usd") or 0) for c in calls if not c.cached),
        "providers": sorted({c.provider for c in calls}),
        "request_hashes": [c.request_hash for c in calls],
    }


# --- writing --------------------------------------------------------------------

def cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", "<br>")


def write_case(result: dict, out: Path) -> None:
    case, en, nl = result["case"], result["en"], result["nl"]
    for sub in ("Transcripts", "SOAP-examples", "KeyFacts", "review"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    (out / "Transcripts" / f"{case}.txt").write_text("\n\n".join(en["turns"]) + "\n", encoding="utf-8")
    note_text = "\n\n\n".join(f"{s}:\n{en['note'][s]}" for s in SECTIONS) + "\n"
    (out / "SOAP-examples" / f"{case}.txt").write_text(note_text, encoding="utf-8")
    (out / "KeyFacts" / f"{case}.json").write_text(json.dumps(en["key_facts"], ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"# {case}: Dutch → English review", ""]
    lines += ["## Automatic checks", ""]
    lines += [f"- ⚠ {p}" for p in result["problems"]] or ["- no problems found (turn counts, key-fact counts, numbers)"]
    lines += ["", "## Key facts", "", "| Section | # | Dutch | English |", "|---|---|---|---|"]
    for s in SECTIONS:
        for i, (a, b) in enumerate(zip(nl["key_facts"][s], en["key_facts"][s] + [""] * len(nl["key_facts"][s]))):
            lines.append(f"| {s} | {i + 1} | {cell(a)} | {cell(b)} |")
    lines += ["", "## Reference note", "", "| Section | Dutch | English |", "|---|---|---|"]
    lines += [f"| {s} | {cell(nl['note'][s])} | {cell(en['note'][s])} |" for s in SECTIONS]
    lines += ["", "## Transcript", "", "| # | Dutch | English |", "|---|---|---|"]
    n = max(len(nl["turns"]), len(en["turns"]))
    pad = lambda xs: xs + [""] * (n - len(xs))  # noqa: E731
    lines += [f"| {i + 1} | {cell(a)} | {cell(b)} |" for i, (a, b) in enumerate(zip(pad(nl["turns"]), pad(en["turns"])))]
    (out / "review" / f"{case}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--cases", nargs="+", default=["dev"], help='case names, or "dev" / "test" / "all"')
    p.add_argument("--out", help="output folder (default: outputs/translations/<model>)")
    args = p.parse_args()

    cases = [c for n in args.cases for c in {"dev": DEV, "test": TEST, "all": DEV + TEST}.get(n, [n])]
    out_root = Path(args.out) if args.out else ROOT / "outputs" / "translations" / args.model.replace("/", "__")

    for case in cases:
        out = out_root / split_of(case)  # same dev/ test/ layout as data/nl/
        meta_path = out / "review" / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"cases": {}}
        meta.update({"model": args.model, "prompt_version": f"translate@{prompt_hash('translate')}"})
        result = translate_case(case, args.model)
        write_case(result, out)
        meta["cases"][case] = {k: result[k] for k in ("problems", "attempts", "cost_usd", "providers", "request_hashes")}
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        status = f"{len(result['problems'])} problem(s)" if result["problems"] else "ok"
        print(f"{case:14} {status:14} attempts={result['attempts']} cost=${result['cost_usd']:.4f}")
        for prob in result["problems"]:
            print(f"    ⚠ {prob}")
    print(f"\noutput: {out_root}")


if __name__ == "__main__":
    main()
