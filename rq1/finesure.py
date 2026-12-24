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
CRITICAL = ["fabricated finding", "negation error", "wrong value / dose",
            "wrong timing", "wrong person", "unsupported diagnosis / plan"]

# --- prompts -----------------------------------------------------------------

def load_prompt(variant: str, name: str) -> str:
    return (PROMPTS / variant / f"{name}.txt").read_text(encoding="utf-8")


def fact_checking_prompt(transcript: str, sentences: list[str], variant: str = "vanilla", sections=None, problems=None) -> str:
    tagged = []
    for i in range(len(sentences)):
        sec = sections[i][0] if sections else "?"  # "Subjective" -> "S"
        tagged.append(f"[{sec}] {sentences[i]}")
    return (load_prompt(variant, "fact_checking")
            .replace("{transcript}", transcript)
            .replace("{n_sentences}", str(len(sentences)))
            .replace("{sentences}", "\n".join(sentences))
            .replace("{sentences_with_sections}", "\n".join(tagged))
            .replace("{problems}", ", ".join(problems) if problems else "general"))



def keyfact_prompt(sentences: list[str], keyfacts: list[str], variant: str = "vanilla") -> str:
    numbered = []
    for i, sentence in enumerate(sentences):
        numbered.append(f"[{i + 1}] {sentence}")
    summary = "\n".join(numbered)
    return (load_prompt(variant, "keyfact_alignment")
            .replace("{summary}", summary)
            .replace("{n_keyfacts}", str(len(keyfacts)))
            .replace("{keyfacts}", "\n".join(keyfacts)))


# --- parsing -----------------------------------------------------------------

def load_without_trailing_commas(chunk: str):
    """json.loads after removing trailing commas like `[{...},]` (a common LLM mistake)."""
    return json.loads(re.sub(r",\s*([\]}])", r"\1", chunk))


def is_list_of_dicts(out) -> bool:
    if not isinstance(out, list):
        return False
    for x in out:
        if not isinstance(x, dict):
            return False
    return True


def parse_json_list(text: str) -> list[dict] | None:
    """The first [...] in the answer as a list of dicts (tolerates ``` fences and trailing commas)."""
    text = text.replace("```json", "").replace("```", "")
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return None
    chunk = text[start:end + 1]
    for loader in (json.loads, ast.literal_eval, load_without_trailing_commas):
        try:
            out = loader(chunk)
            if is_list_of_dicts(out):
                return out
        except Exception:
            continue
    return None


def parse_fact_checking(text: str, n: int) -> dict:
    items = parse_json_list(text)
    if items is None:
        return {"ok": False, "labels": [], "types": [], "reasons": [], "correct": [], "problem": [], "severity":[], "error": "no JSON list"}
    types, labels, reasons, correct, severity, problem = [], [], [], [], [], []
    for it in items:
        raw = it.get("correct_section", [])
        if not isinstance(raw, list):
            raw = [raw]
        allowed = []
        for x in raw:
            letter = str(x).strip().upper()[:1]
            if letter in "SOAP" and letter:
                allowed.append(letter)
        correct.append(allowed)
        raw_cat = it.get("category", [])
        if not isinstance(raw_cat, list):
            raw_cat = [raw_cat]
        cats =[]
        for cat in raw_cat:
            cats.append(str(cat).strip().lower().strip("[]"))
        types.append(cats)
        labels.append(0 if cats == ["no error"] else 1)
        reasons.append(str(it.get("reason", "")))
        sev = str(it.get("severity", "none")).strip().lower()
        severity.append(sev if sev in ("major", "minor") else "none")
        problem.append(str(it.get("problem", "general")).strip().lower())
    ok = len(labels) == n
    return {"ok": ok, "labels": labels[:n], "types": types[:n], "reasons": reasons[:n],
            "correct": correct[:n],
            "severity": severity[:n],
            "problem": problem[:n],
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

def ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def scores(fc_labels: list[int], kf_labels: list[int], kf_lines: list[list[int]], n_sentences: int) -> dict:
    matched_lines = set()
    for lines in kf_lines:
        matched_lines.update(lines)
    return {
        "faithfulness": ratio(fc_labels.count(0), len(fc_labels)),
        "completeness": ratio(sum(kf_labels), len(kf_labels)),
        "conciseness": ratio(len(matched_lines), n_sentences),
    }

def placement(sent_sections, correct):
    n_checked, n_ok = 0, 0
    for i in range(min(len(sent_sections), len(correct))):
        if not correct[i] or sent_sections[i] == "Unstructured":
            continue                      # no answer, or no section to check
        n_checked += 1
        if sent_sections[i][0] in correct[i]:
            n_ok += 1
    return ratio(n_ok, n_checked)

def critical_error(labels, severity):
    for i in range(min(len(labels), len(severity))):
        if labels[i] == 1 and severity[i] == "major":
            return 1
    return 0

def focus_check(problem_tags, problems, main):
    if not problems or len(problems) < 2:
        return {"focus": None, "focus_problem": None}
    counts = {p: 0 for p in problems}
    for t in problem_tags:
        if t in counts:
            counts[t] += 1
    total = sum(counts.values())
    if total == 0:
        return {"focus": None, "focus_problem": None}
    main_lines = counts[main]
    most_other = max(counts[p] for p in problems if p != main)
    return {"focus": main_lines / total,
            "focus_problem": 1 if most_other > 2 * main_lines else 0}

def weighted_scores(kf_labels, kf_lines, weights, n_sentences):
    total, found = 0, 0
    for j in range(min(len(weights), len(kf_labels))):
        total += weights[j]
        if kf_labels[j] == 1:
            found += weights[j]
    return {"weighted_completeness": ratio(found, total)}


def section_scores(sent_sections: list[str], fc_labels: list[int], kf_sections: list[str],
                   kf_labels: list[int], kf_lines: list[list[int]], weights_flat=None) -> dict:
    matched_lines = set()
    for lines in kf_lines:
        matched_lines.update(lines)
    out = {}
    for s in SECTIONS:
        # sentences of this section: how many exist, have no error, are linked to a key fact
        idx = []
        n_no_error = 0
        n_linked = 0
        for i, sec in enumerate(sent_sections):
            if sec == s and i < len(fc_labels):
                idx.append(i)
                if fc_labels[i] == 0:
                    n_no_error += 1
                if (i + 1) in matched_lines:
                    n_linked += 1
        # key facts of this section: how many exist, how many were found in the note
        kidx = []
        n_found = 0
        w_total, w_found = 0, 0
        for j, sec in enumerate(kf_sections):
            if sec == s and j < len(kf_labels):
                kidx.append(j)
                n_found += kf_labels[j]
                if weights_flat:
                    w_total += weights_flat[j]
                    if kf_labels[j] == 1:
                        w_found += weights_flat[j]


        out[s] = {
            "faithfulness": ratio(n_no_error, len(idx)),
            "completeness": ratio(n_found, len(kidx)),
            "weighted_completeness": ratio(w_found, w_total) if weights_flat else None,
            "conciseness": ratio(n_linked, len(idx)),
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


def ask(judge: Judge, prompt: str, parse, parse_args: tuple, repeat: int):
    """One judge call; if the answer can't be parsed, ask once more (a separate cached sample).
    parse(answer_text, *parse_args) turns the answer into labels."""
    c = judge.ask(prompt, repeat=repeat)
    parsed = parse(c.text, *parse_args)
    calls = [c]
    if not parsed["ok"]:
        c2 = judge.ask(prompt, repeat=repeat + 1000)
        p2 = parse(c2.text, *parse_args)
        calls.append(c2)
        if p2["ok"] or len(p2.get("labels", [])) > len(parsed.get("labels", [])):
            parsed = p2
    return parsed, calls

CAP = 0.5  # highest overall score for a note with a critical error or a focus problem
def overall_score(sections, critical, focus_problem):
    """Per section: mean of faithfulness, weighted completeness and conciseness.
    The 4 sections count equally. Capped at CAP if there is a critical error
    or a focus problem (None = not applicable, ignored)."""
    section_means = []
    for s in SECTIONS:
        sc = sections.get(s, {})
        parts = [sc.get(d) for d in ("faithfulness", "weighted_completeness", "conciseness")]
        parts = [p for p in parts if p is not None]
        if parts:
            section_means.append(sum(parts) / len(parts))
    if not section_means:
        return None
    score = sum(section_means) / len(section_means)
    if critical == 1 or focus_problem == 1:
        score = min(score, CAP)
    return score

def evaluate(transcript: str, note: dict, keyfacts: dict, variant: str = "vanilla", repeat: int = 0,
             judge: Judge | None = None, weights: dict | None = None, problems: dict | None = None) -> dict:
    judge = judge or make_judge("tulip")
    sents, sent_secs = flatten_note(note)
    facts, fact_secs = flatten_keyfacts(keyfacts)
    if not sents:
        raise ValueError("note has no sentences")

    fc, fc_calls = ask(judge, fact_checking_prompt(transcript, sents, variant, sent_secs,
                                                   problems["problems"] if problems else None),
                       parse_fact_checking, (len(sents),), repeat)
    kf, kf_calls = ask(judge, keyfact_prompt(sents, facts, variant),
                       parse_keyfact_alignment, (len(facts), len(sents)), repeat)

    calls = fc_calls + kf_calls

    # per sentence: the judge's verdict (None if the judge gave fewer answers than sentences)
    sentence_rows = []
    for i in range(len(sents)):
        has = i < len(fc["labels"])
        sentence_rows.append({"section": sent_secs[i], "text": sents[i],
                              "error": fc["labels"][i] if has else None,
                              "type": fc["types"][i] if has else None,
                              "reason": fc["reasons"][i] if has else None,
                              "correct_section": fc["correct"][i] if has else None,
                              "problem": fc["problem"][i] if has else None})

    # per key fact: found in the note or not, and in which note lines
    keyfact_rows = []
    for j in range(len(facts)):
        has = j < len(kf["labels"])
        keyfact_rows.append({"section": fact_secs[j], "fact": facts[j],
                             "aligned": kf["labels"][j] if has else None,
                             "lines": kf["lines"][j] if has else []})

    # token use and cost over all judge calls (2, or more if an answer had to be re-asked)
    input_tokens, output_tokens, cost, all_cached, hashes = 0, 0, 0.0, True, []
    for c in calls:
        input_tokens += c.usage.get("input_tokens", 0)
        output_tokens += c.usage.get("output_tokens", 0)
        cost += c.usage.get("cost_usd", 0.0)
        all_cached = all_cached and c.cached
        hashes.append(c.request_hash)

    result_scores = scores(fc["labels"], kf["labels"], kf["lines"], len(sents))
    result_scores["placement"] = placement(sent_secs, fc["correct"])

    result_scores["critical_error"] = critical_error(fc["labels"], fc["severity"])
    if problems:
        result_scores.update(focus_check(fc["problem"], problems["problems"], problems["main"]))
    flat = None
    if weights:
        flat = []
        for s in SECTIONS:
            flat.extend(weights.get(s, []))
        result_scores.update(weighted_scores(kf["labels"], kf["lines"], flat, len(sents)))
    sections = section_scores(sent_secs, fc["labels"], fact_secs, kf["labels"], kf["lines"], flat)
    result_scores["overall"] = overall_score(sections, result_scores["critical_error"],
                                             result_scores.get("focus_problem"))
    return {
        "variant": variant,
        "repeat": repeat,
        "judge": judge.name,
        "scores": result_scores,
        "sections": sections,
        "parse_ok": {"fact_checking": fc["ok"], "keyfact_alignment": kf["ok"]},
        "parse_errors": {"fact_checking": fc.get("error"), "keyfact_alignment": kf.get("error")},
        "sentences": sentence_rows,
        "keyfacts": keyfact_rows,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens, "cost_usd": round(cost, 6),
                  "n_calls": len(calls), "cached": all_cached},
        "request_hashes": hashes,
    }
