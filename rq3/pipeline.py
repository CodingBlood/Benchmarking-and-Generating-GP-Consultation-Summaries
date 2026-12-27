"""SOAP-note pipeline variants: transcript -> note."""

from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path
from .client import Completion, chat, is_tulip

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = Path(__file__).resolve().parent / "prompts"
DATA = {"nl": ROOT / "data" / "nl", "en": ROOT / "data" / "en"}  # each split into dev/ and test/ (nl also has all/)

SECTIONS = ["Subjective", "Objective", "Assessment", "Plan"]
DEV = ["Sore Throat", "Burnout", "Fatique"]
TEST = ["Back Pain", "Constipation", "Dizziness", "Earache", "Eye Infection", "Migraine", "Skin Lesion"]


# --- data and prompts -------------------------------------------------------

def split_of(case: str) -> str:
    if case in DEV:
        return "dev"
    if case in TEST:
        return "test"
    raise ValueError(f"unknown case: {case!r}")


def data_dir(case: str, lang: str = "nl") -> Path:
    """data/<lang>/<dev|test>/ - the folder holding Transcripts/, SOAP-examples/, KeyFacts/ for this case."""
    return DATA[lang] / split_of(case)


def load_transcript(case: str, lang: str = "nl") -> str:
    return (data_dir(case, lang) / "Transcripts" / f"{case}.txt").read_text(encoding="utf-8-sig").strip()


def load_reference_note(case: str, lang: str = "nl") -> dict:
    """The reference SOAP note as {section: [statements]}."""
    text = (data_dir(case, lang) / "SOAP-examples" / f"{case}.txt").read_text(encoding="utf-8-sig")
    note = parse_free_text(text)
    return {s: note[s] for s in SECTIONS}


def load_prompt(variant: str, name: str) -> str:
    return (PROMPTS / variant / name).read_text(encoding="utf-8")


PROMPT_FOLDERS = {
    "v2": ["v1", "v2"],
    "v4": ["v1", "v2", "v4"],
}  # variants that reuse another variant's prompt files


def prompt_hash(variant: str) -> str:
    """Hash of all prompt files a variant uses: changes whenever any prompt text changes."""
    h = hashlib.sha256()
    for path in [p for d in PROMPT_FOLDERS.get(variant, [variant]) for p in sorted((PROMPTS / d).rglob("*.txt"))]:
        h.update(path.relative_to(PROMPTS).as_posix().encode())
        # read_text turns CRLF into LF, so the hash is the same on Windows and macOS/Linux
        h.update(path.read_text(encoding="utf-8").encode("utf-8"))
    return h.hexdigest()[:8]


def model_settings(model: str, repeat: int) -> dict:
    """Call settings per model. Temperature stays at each model's default (Haiku
    can't set it); models that accept a seed get seed=repeat, so every repeat is
    a different but reproducible sample."""
    if model == "tulip" or model.startswith(("deepseek/", "openai/", "tulip/")):
        return {"seed": repeat}
    return {}


def generation_settings(model: str, repeat: int) -> dict:
    """Everything passed to `chat` when generating a note; run.py saves the same dict.
    Kept apart from `model_settings`, which the RQ1 judge also uses. TULIP defaults to
    temperature 0 and thinking off: at temperature 0 all repeats would be (almost)
    identical, so notes are sampled at 1.0."""
    if is_tulip(model):
        return {"reasoning_effort": None, "temperature": 1.0, **model_settings(model, repeat)}
    return {"reasoning_effort": "medium", **model_settings(model, repeat)}


# --- parsing free text and JSON into sections -------------------------------

ALIASES = {
    "Subjective": {"subjective", "subjectief", "s"},
    "Objective": {"objective", "objectief", "o"},
    "Assessment": {"assessment", "evaluatie", "beoordeling", "analyse", "conclusie", "a", "e"},
    "Plan": {"plan", "beleid", "p"},
}
ALIAS_TO_SECTION = {a: s for s, aliases in ALIASES.items() for a in aliases}
# Header line, after removing markdown: optional "S - " prefix, a name, optional
# "(...)", then a colon or end of line, then optional content on the same line.
HEADER = re.compile(r"^(?:[SOAPE]\s*[-–—:.)]\s*)?(\w+)\s*(?:\([^)]*\))?\s*(?::|$)\s*(.*)$")
BULLET = re.compile(r"^\s*(?:[-–—•*]|\d+[.)])\s+")
# Split after . ! ? only before an uppercase letter (not a digit: "ca. 3 dagen").
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ])")
RULE = re.compile(r"^[-–—=_*\s]+$")  # horizontal rules like ---
LABEL = re.compile(r"^[^.!?:]{1,40}:$")  # sub-heading lines like "Vitale functies:"


def schema_for(keys: list[str], name: str = "soap_note") -> dict:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": keys,
                "properties": {
                    s: {"type": "array", "items": {"type": "string"}}
                    for s in keys
                },
            },
        },
    }


SOAP_SCHEMA = schema_for(SECTIONS)


def split_statements(text: str) -> list[str]:
    """Lines/bullets, then sentences. Shared splitter for all free-text variants.
    Drops horizontal rules and label-only lines (their items follow on the next lines)."""
    out = []
    for line in text.splitlines():
        if RULE.match(line):
            continue
        line = BULLET.sub("", line).strip()
        if line and not LABEL.match(line):
            out.extend(s.strip() for s in SENTENCE_END.split(line) if s.strip())
    return out


def parse_free_text(text: str) -> dict:
    """Free-text model output -> note dict. Falls back to `Unstructured` when no
    SOAP headers are found. Text before the first header (e.g. "Here is the note")
    is dropped; the raw output stays in the client cache."""
    parts: dict[str, list[str]] = {s: [] for s in SECTIONS}
    current = None
    for raw_line in text.splitlines():
        clean = re.sub(r"[*#_]", "", raw_line).strip()
        m = HEADER.match(clean)
        section = ALIAS_TO_SECTION.get(m.group(1).lower()) if m else None
        if section:
            current = section
            rest = m.group(2).strip()
            if rest:
                parts[current].append(rest)
        elif current:
            parts[current].append(raw_line.replace("**", ""))
    if current is None:
        return {**{s: [] for s in SECTIONS}, "Unstructured": text.strip()}
    note = {s: split_statements("\n".join(lines)) for s, lines in parts.items()}
    note["Unstructured"] = ""
    return note


def parse_json_keys(text: str, keys: list[str]) -> dict[str, list[str]] | None:
    """Parse strict JSON object containing `keys` into {key: [statements]}, or None."""
    clean = text.strip()
    if clean.startswith("```"):
        clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", clean, flags=re.DOTALL)
    try:
        data = json.loads(clean)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", clean, re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

    if not isinstance(data, dict) or not all(k in data for k in keys):
        return None

    out: dict[str, list[str]] = {}
    for k in keys:
        val = data[k]
        if isinstance(val, list):
            out[k] = [item for x in val for item in split_statements(str(x)) if str(x).strip()]
        elif isinstance(val, str):
            out[k] = split_statements(val)
        else:
            return None
    return out


def parse_json_note(text: str) -> dict | None:
    """Parse strict JSON SOAP output into the standard note dict, or None on failure."""
    parsed = parse_json_keys(text, SECTIONS)
    if parsed is None:
        return None
    return {**parsed, "Unstructured": ""}


# --- variants ---------------------------------------------------------------
# Every variant is a function (model, case, lang, repeat) -> (note, completions).

def v0(model: str, case: str, lang: str, repeat: int = 0) -> tuple[dict, list[Completion]]:
    """Zero-shot baseline: short instruction, four section names, free text."""
    prompt = load_prompt("v0", "user.txt").replace("{transcript}", load_transcript(case, lang))
    c = chat(model, [{"role": "user", "content": prompt}], repeat=repeat, **generation_settings(model, repeat))
    return parse_free_text(c.text), [c]


def system_user_messages(variant: str, transcript: str) -> list[dict]:
    return [
        {"role": "system", "content": load_prompt(variant, "system.txt")},
        {"role": "user", "content": load_prompt(variant, "user.txt").replace("{transcript}", transcript)},
    ]


def v1_text(model: str, case: str, lang: str, repeat: int = 0) -> tuple[dict, list[Completion]]:
    """v1's clinical prompt with free-text output: v0 -> v1_text shows the effect of the
    prompt, v1_text -> v1 the effect of the JSON schema. Keep its prompt in sync with v1."""
    c = chat(model, system_user_messages("v1_text", load_transcript(case, lang)), repeat=repeat, **generation_settings(model, repeat))
    return parse_free_text(c.text), [c]


def json_note(model: str, messages: list[dict], repeat: int) -> tuple[dict, list[Completion]]:
    """Generate a note with the strict JSON schema; up to 3 attempts if it can't be parsed."""
    completions: list[Completion] = []
    for attempt in range(3):
        r = repeat + attempt * 1000
        c = chat(model, messages, response_format=SOAP_SCHEMA, repeat=r, **generation_settings(model, r))
        completions.append(c)
        note = parse_json_note(c.text)
        if note is not None:
            return note, completions
    return parse_free_text(completions[-1].text), completions


def json_attempts(model: str, messages: list[dict], keys: list[str], schema_name: str, repeat: int) -> tuple[dict[str, list[str]] | None, list[Completion]]:
    """Generate a strict-JSON object with `keys`; up to 3 attempts, None if none can be parsed."""
    schema = schema_for(keys, name=schema_name)
    completions: list[Completion] = []
    for attempt in range(3):
        r = repeat + attempt * 1000
        c = chat(model, messages, response_format=schema, repeat=r, **generation_settings(model, r))
        completions.append(c)
        parsed = parse_json_keys(c.text, keys)
        if parsed is not None:
            return parsed, completions
    return None, completions


def json_keys(model: str, messages: list[dict], keys: list[str], schema_name: str, repeat: int) -> tuple[dict[str, list[str]], list[Completion]]:
    """Generate a strict-JSON subset of SOAP sections; falls back to free-text parsing."""
    parsed, completions = json_attempts(model, messages, keys, schema_name, repeat)
    if parsed is not None:
        return parsed, completions
    fb = parse_free_text(completions[-1].text)
    if fb["Unstructured"] and len(keys) == 1:
        return {keys[0]: split_statements(fb["Unstructured"])}, completions
    return {k: fb[k] for k in keys}, completions


def v1(model: str, case: str, lang: str, repeat: int = 0) -> tuple[dict, list[Completion]]:
    """Structured clinical prompt + strict JSON schema (CREOLA-inspired)."""
    return json_note(model, system_user_messages("v1", load_transcript(case, lang)), repeat)


def example_notes(case: str, lang: str) -> str:
    """The dev reference notes in v1's output format, without `case` itself (a dev case
    must not see its own answer): 2 examples for a dev case, 3 for a test case."""
    notes = [load_reference_note(c, lang) for c in DEV if c != case]
    return "\n\n".join(f"Example {i}:\n{json.dumps(n, ensure_ascii=False, indent=1)}" for i, n in enumerate(notes, 1))


def v2(model: str, case: str, lang: str, repeat: int = 0) -> tuple[dict, list[Completion]]:
    """v1 + few-shot: reference notes (without transcripts) in the language of the input."""
    messages = system_user_messages("v1", load_transcript(case, lang))
    messages[0]["content"] += load_prompt("v2", "examples.txt").replace("{examples}", example_notes(case, lang))
    return json_note(model, messages, repeat)


def v3(model: str, case: str, lang: str, repeat: int = 0) -> tuple[dict, list[Completion]]:
    """Sequential section-by-section chain (S+O -> A -> P) inspired by Brake & Schaaf (2024)."""
    transcript = load_transcript(case, lang)
    sys_msg = {"role": "system", "content": load_prompt("v3", "system.txt")}
    completions: list[Completion] = []

    so_prompt = load_prompt("v3", "step_so.txt").replace("{transcript}", transcript)
    so, c1 = json_keys(model, [sys_msg, {"role": "user", "content": so_prompt}], ["Subjective", "Objective"], "soap_so", repeat)
    completions.extend(c1)

    so_json = json.dumps(so, ensure_ascii=False, indent=1)
    a_prompt = load_prompt("v3", "step_a.txt").replace("{so_json}", so_json).replace("{transcript}", transcript)
    a, c2 = json_keys(model, [sys_msg, {"role": "user", "content": a_prompt}], ["Assessment"], "soap_a", repeat)
    completions.extend(c2)

    soa_json = json.dumps({**so, **a}, ensure_ascii=False, indent=1)
    p_prompt = load_prompt("v3", "step_p.txt").replace("{soa_json}", soa_json).replace("{transcript}", transcript)
    p, c3 = json_keys(model, [sys_msg, {"role": "user", "content": p_prompt}], ["Plan"], "soap_p", repeat)
    completions.extend(c3)

    return {**so, **a, **p, "Unstructured": ""}, completions


def v4(model: str, case: str, lang: str, repeat: int = 0) -> tuple[dict, list[Completion]]:
    """Self-refine / clinical verification loop (Draft via v2 -> Audit -> Revise) inspired by Madaan et al. (2023)."""
    transcript = load_transcript(case, lang)
    draft, draft_comps = v2(model, case, lang, repeat=repeat)
    completions: list[Completion] = list(draft_comps)

    draft_json = json.dumps({s: draft[s] for s in SECTIONS}, ensure_ascii=False, indent=1)
    sys_msg = {"role": "system", "content": load_prompt("v4", "system.txt")}

    critique_prompt = (
        load_prompt("v4", "critique.txt")
        .replace("{draft_json}", draft_json)
        .replace("{transcript}", transcript)
    )
    critique_comp = chat(
        model,
        [sys_msg, {"role": "user", "content": critique_prompt}],
        repeat=repeat,
        **generation_settings(model, repeat),
    )
    completions.append(critique_comp)
    critique = critique_comp.text.strip()
    if critique.upper().strip(" .`*") == "NO_ISSUES":
        return draft, completions

    revise_prompt = (
        load_prompt("v4", "revise.txt")
        .replace("{draft_json}", draft_json)
        .replace("{critique}", critique)
        .replace("{transcript}", transcript)
    )
    final_note, revise_comps = json_note(model, [sys_msg, {"role": "user", "content": revise_prompt}], repeat)
    completions.extend(revise_comps)
    return final_note, completions


LANGUAGE = {"nl": "Dutch", "en": "English"}

# Reference statements the transcript contradicts (the Fatique patient does report morning
# stiffness). Left out of v5's examples, where note and transcript are shown together.
NOT_IN_EXAMPLES = {"No morning stiffness.", "Geen ochtendstijfheid."}


def example_consultations(case: str, lang: str, sections: list[str]) -> str:
    """The dev consultations as transcript -> note pairs, with only `sections` of each note
    and without `case` itself: 2 examples for a dev case, 3 for a test case."""
    out = []
    for i, c in enumerate([c for c in DEV if c != case], 1):
        ref = load_reference_note(c, lang)
        note = {s: [x for x in ref[s] if x not in NOT_IN_EXAMPLES] for s in sections}
        out.append(f"Example {i} transcript:\n{load_transcript(c, lang)}\n\n"
                   f"Example {i} note:\n{json.dumps(note, ensure_ascii=False, indent=1)}")
    return "\n\n".join(out)


def apply_corrections(note: dict[str, list[str]], fixes: dict[str, list[str]]) -> dict[str, list[str]]:
    """Apply v5's check: "Replace" ("O2: text") in place, "Remove" ("S3") and at most
    3 "Add" ("P: text"). Removals that would leave a section empty are ignored."""
    def labelled(items: list[str]) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for x in items:
            m = re.match(r"([SOAP]\d*)\s*:\s*(.+)", x)
            if m:
                out.append((m.group(1), m.group(2)))
            elif out:  # rest of a multi-sentence statement, cut off by split_statements
                out[-1] = (out[-1][0], f"{out[-1][1]} {x}")
        return out

    replace = dict(labelled(fixes["Replace"]))
    remove = set(re.findall(r"\b[SOAP]\d+\b", " ".join(fixes["Remove"])))
    add = labelled(fixes["Add"])[:3]
    out = {}
    for s in SECTIONS:
        items = {f"{s[0]}{i}": x for i, x in enumerate(note[s], 1)}
        kept = {k: x for k, x in items.items() if k not in remove} or items
        out[s] = [replace.get(k, x) for k, x in kept.items()]
        out[s] += [x for k, x in add if k[0] == s[0] and x not in out[s]]
    return out


def v5(model: str, case: str, lang: str, repeat: int = 0) -> tuple[dict, list[Completion]]:
    """v3's chain (S+O -> A -> P) with word budgets and full example consultations, then one
    check that returns only corrections, so correct statements are never rewritten."""
    transcript = load_transcript(case, lang)

    def prompt(name: str, **values: str) -> str:
        text = load_prompt("v5", name)
        for key, value in {"language": LANGUAGE[lang], **values, "transcript": transcript}.items():
            text = text.replace("{" + key + "}", value)
        return text

    system = prompt("system.txt")
    note: dict[str, list[str]] = {}
    completions: list[Completion] = []

    for step, keys in [("so", ["Subjective", "Objective"]), ("a", ["Assessment"]), ("p", ["Plan"])]:
        examples = prompt("examples.txt", examples=example_consultations(case, lang, keys))
        user = prompt(f"step_{step}.txt", note_json=json.dumps(note, ensure_ascii=False, indent=1))
        messages = [{"role": "system", "content": system + examples}, {"role": "user", "content": user}]
        part, comps = json_keys(model, messages, keys, f"soap_{step}", repeat)
        note.update(part)
        completions.extend(comps)

    note_lines = "\n".join(f"{s[0]}{i}: {x}" for s in SECTIONS for i, x in enumerate(note[s], 1))
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt("check.txt", note_lines=note_lines)}]
    fixes, comps = json_attempts(model, messages, ["Replace", "Remove", "Add"], "soap_check", repeat)
    completions.extend(comps)
    if fixes is not None:  # an unreadable check leaves the note as it was
        note = apply_corrections(note, fixes)
    return {**note, "Unstructured": ""}, completions


VARIANTS = {"v0": v0, "v1_text": v1_text, "v1": v1, "v2": v2, "v3": v3, "v4": v4, "v5": v5}
