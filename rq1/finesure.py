"""Vanilla FineSurE (Song et al., ACL 2024) on SOAP notes, judged by an LLM (TULIP by default).

Two LLM tasks, exactly as in the paper / official code (prompts in rq1/prompts/vanilla/):
  1. fact checking      each note sentence vs the transcript -> "no error" or one of 8 error types
  2. key-fact alignment each key fact vs the note           -> Yes/No + the note line numbers that state it
Scores (percentages, as in FineSurE):
  faithfulness = sentences with "no error"            / all sentences
  completeness = key facts aligned ("Yes")            / all key facts
  conciseness  = sentences aligned to >= 1 key fact   / all sentences
On top of the vanilla whole-note scores we report a per-SOAP-section breakdown computed from the
SAME two LLM calls (no extra cost): a sentence or key fact counts for the section it belongs to.
The judge LLM is pluggable (rq1/judge.py): TULIP or any OpenRouter model.
"""

from __future__ import annotations
import ast
import json
import re
from pathlib import Path
from .judge import Judge, make_judge

PROMPTS = Path(__file__).resolve().parent / "prompts"
SECTIONS = ["Subjective", "Objective", "Assessment", "Plan"]


# --- prompts -----------------------------------------------------------------

def load_prompt(variant: str, name: str) -> str:
    return (PROMPTS / variant / f"{name}.txt").read_text(encoding="utf-8")


def fact_checking_prompt(transcript: str, sentences: list[str], variant: str = "vanilla") -> str:
    return (load_prompt(variant, "fact_checking")
            .replace("{transcript}", transcript)
            .replace("{n_sentences}", str(len(sentences)))
            .replace("{sentences}", "\n".join(sentences)))


def keyfact_prompt(sentences: list[str], keyfacts: list[str], variant: str = "vanilla") -> str:
    summary = "\n".join(f"[{i + 1}] {s}" for i, s in enumerate(sentences))
    return (load_prompt(variant, "keyfact_alignment")
            .replace("{summary}", summary)
            .replace("{n_keyfacts}", str(len(keyfacts)))
            .replace("{keyfacts}", "\n".join(keyfacts)))


# --- parsing -----------------------------------------------------------------

def parse_json_list(text: str) -> list[dict] | None:
    """The first [...] in the answer as a list of dicts (tolerates ``` fences and trailing commas)."""
    text = text.replace("```json", "").replace("```", "")
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return None
    chunk = text[start:end + 1]
    for loader in (json.loads, ast.literal_eval, lambda s: json.loads(re.sub(r",\s*([\]}])", r"\1", s))):
        try:
            out = loader(chunk)
            if isinstance(out, list) and all(isinstance(x, dict) for x in out):
                return out
        except Exception:
            continue
    return None


def parse_fact_checking(text: str, n: int) -> dict:
    items = parse_json_list(text)
    if items is None:
        return {"ok": False, "labels": [], "types": [], "reasons": [], "error": "no JSON list"}
    types = [str(it.get("category", "")).strip().lower().strip("[]") for it in items]
    labels = [0 if t == "no error" else 1 for t in types]
    reasons = [str(it.get("reason", "")) for it in items]
    ok = len(labels) == n
    return {"ok": ok, "labels": labels[:n], "types": types[:n], "reasons": reasons[:n],
            "error": None if ok else f"{len(labels)} judgements for {n} sentences"}


def parse_keyfact_alignment(text: str, n_keyfacts: int, n_sentences: int) -> dict:
    items = parse_json_list(text)
    if items is None:
        return {"ok": False, "labels": [], "lines": [], "error": "no JSON list"}
    labels, lines_per_fact = [], []
    for it in items:
        labels.append(1 if str(it.get("response", "")).strip().lower().startswith("yes") else 0)
        nums = it.get("line number", it.get("line numbers", [])) or []
        if not isinstance(nums, list):
            nums = [nums]
        clean = []
        for x in nums:
            for d in re.findall(r"\d+", str(x)):
                if 1 <= int(d) <= n_sentences:
                    clean.append(int(d))
        lines_per_fact.append(sorted(set(clean)) if labels[-1] else [])
    ok = len(labels) == n_keyfacts
    return {"ok": ok, "labels": labels[:n_keyfacts], "lines": lines_per_fact[:n_keyfacts],
            "error": None if ok else f"{len(labels)} answers for {n_keyfacts} key facts"}


# --- scores ------------------------------------------------------------------

def _ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def scores(fc_labels: list[int], kf_labels: list[int], kf_lines: list[list[int]], n_sentences: int) -> dict:
    matched_lines = {l for ls in kf_lines for l in ls}
    return {
        "faithfulness": _ratio(fc_labels.count(0), len(fc_labels)),
        "completeness": _ratio(sum(kf_labels), len(kf_labels)),
        "conciseness": _ratio(len(matched_lines), n_sentences),
    }


def section_scores(sent_sections: list[str], fc_labels: list[int], kf_sections: list[str],
                   kf_labels: list[int], kf_lines: list[list[int]]) -> dict:
    matched_lines = {l for ls in kf_lines for l in ls}
    out = {}
    for s in SECTIONS:
        idx = [i for i, sec in enumerate(sent_sections) if sec == s and i < len(fc_labels)]
        kidx = [j for j, sec in enumerate(kf_sections) if sec == s and j < len(kf_labels)]
        out[s] = {
            "faithfulness": _ratio(sum(1 for i in idx if fc_labels[i] == 0), len(idx)),
            "completeness": _ratio(sum(kf_labels[j] for j in kidx), len(kidx)),
            "conciseness": _ratio(sum(1 for i in idx if (i + 1) in matched_lines), len(idx)),
            "n_sentences": len(idx),
            "n_keyfacts": len(kidx),
        }
    return out


# --- one note ----------------------------------------------------------------

def flatten_note(note: dict) -> tuple[list[str], list[str]]:
    """note {section: [sentences]} -> (sentences, section of each sentence). Unparsed output -> 'Unstructured'."""
    sents, secs = [], []
    for s in SECTIONS:
        for x in note.get(s, []):
            sents.append(x)
            secs.append(s)
    if not sents and note.get("Unstructured"):
        from rq3.pipeline import split_statements
        for x in split_statements(note["Unstructured"]):
            sents.append(x)
            secs.append("Unstructured")
    return sents, secs


def flatten_keyfacts(keyfacts: dict) -> tuple[list[str], list[str]]:
    facts, secs = [], []
    for s in SECTIONS:
        for f in keyfacts.get(s, []):
            facts.append(f)
            secs.append(s)
    return facts, secs


def _ask(judge: Judge, prompt: str, parse, repeat: int):
    """One judge call; if the answer can't be parsed, ask once more (a separate cached sample)."""
    c = judge.ask(prompt, repeat=repeat)
    parsed = parse(c.text)
    calls = [c]
    if not parsed["ok"]:
        c2 = judge.ask(prompt, repeat=repeat + 1000)
        p2 = parse(c2.text)
        calls.append(c2)
        if p2["ok"] or len(p2.get("labels", [])) > len(parsed.get("labels", [])):
            parsed = p2
    return parsed, calls


def evaluate(transcript: str, note: dict, keyfacts: dict, variant: str = "vanilla", repeat: int = 0,
             judge: Judge | None = None) -> dict:
    judge = judge or make_judge("tulip")
    sents, sent_secs = flatten_note(note)
    facts, fact_secs = flatten_keyfacts(keyfacts)
    if not sents:
        raise ValueError("note has no sentences")

    fc, fc_calls = _ask(judge, fact_checking_prompt(transcript, sents, variant),
                        lambda t: parse_fact_checking(t, len(sents)), repeat)
    kf, kf_calls = _ask(judge, keyfact_prompt(sents, facts, variant),
                        lambda t: parse_keyfact_alignment(t, len(facts), len(sents)), repeat)

    calls = fc_calls + kf_calls
    return {
        "variant": variant,
        "repeat": repeat,
        "judge": judge.name,
        "scores": scores(fc["labels"], kf["labels"], kf["lines"], len(sents)),
        "sections": section_scores(sent_secs, fc["labels"], fact_secs, kf["labels"], kf["lines"]),
        "parse_ok": {"fact_checking": fc["ok"], "keyfact_alignment": kf["ok"]},
        "parse_errors": {"fact_checking": fc.get("error"), "keyfact_alignment": kf.get("error")},
        "sentences": [{"section": s, "text": t, "error": (fc["labels"][i] if i < len(fc["labels"]) else None),
                       "type": (fc["types"][i] if i < len(fc["types"]) else None),
                       "reason": (fc["reasons"][i] if i < len(fc["reasons"]) else None)}
                      for i, (s, t) in enumerate(zip(sent_secs, sents))],
        "keyfacts": [{"section": s, "fact": f, "aligned": (kf["labels"][j] if j < len(kf["labels"]) else None),
                      "lines": (kf["lines"][j] if j < len(kf["lines"]) else [])}
                     for j, (s, f) in enumerate(zip(fact_secs, facts))],
        "usage": {"input_tokens": sum(c.usage.get("input_tokens", 0) for c in calls),
                  "output_tokens": sum(c.usage.get("output_tokens", 0) for c in calls),
                  "cost_usd": round(sum(c.usage.get("cost_usd", 0.0) for c in calls), 6),
                  "n_calls": len(calls), "cached": all(c.cached for c in calls)},
        "request_hashes": [c.request_hash for c in calls],
    }
