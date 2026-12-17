"""SOAP-note pipeline variants: transcript -> note."""

from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path
from .client import Completion, chat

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


def load_prompt(variant: str, name: str) -> str:
    return (PROMPTS / variant / name).read_text(encoding="utf-8")


def prompt_hash(variant: str) -> str:
    """Hash of all prompt files of a variant: changes whenever any prompt text changes."""
    h = hashlib.sha256()
    for path in sorted((PROMPTS / variant).rglob("*.txt")):
        h.update(path.relative_to(PROMPTS).as_posix().encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:8]


def model_settings(model: str, repeat: int) -> dict:
    """Call settings per model. Temperature stays at each model's default (Haiku
    can't set it); models that accept a seed get seed=repeat, so every repeat is
    a different but reproducible sample."""
    if model == "tulip" or model.startswith(("deepseek/", "openai/", "tulip/")):
        return {"seed": repeat}
    return {}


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

SOAP_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "soap_note",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": SECTIONS,
            "properties": {
                s: {"type": "array", "items": {"type": "string"}}
                for s in SECTIONS
            },
        },
    },
}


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


def parse_json_note(text: str) -> dict | None:
    """Parse strict JSON SOAP output into the standard note dict, or None on failure."""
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

    if not isinstance(data, dict) or not all(s in data for s in SECTIONS):
        return None

    note: dict[str, list[str] | str] = {}
    for s in SECTIONS:
        val = data[s]
        if isinstance(val, list):
            note[s] = [item for x in val for item in split_statements(str(x)) if str(x).strip()]
        elif isinstance(val, str):
            note[s] = split_statements(val)
        else:
            return None
    note["Unstructured"] = ""
    return note


# --- variants ---------------------------------------------------------------

def v0(model: str, transcript: str, repeat: int = 0) -> tuple[dict, list[Completion]]:
    """Zero-shot baseline: short instruction, four section names, free text."""
    prompt = load_prompt("v0", "user.txt").replace("{transcript}", transcript)
    c = chat(model, [{"role": "user", "content": prompt}], repeat=repeat, **model_settings(model, repeat))
    return parse_free_text(c.text), [c]


def v1(model: str, transcript: str, repeat: int = 0) -> tuple[dict, list[Completion]]:
    """Structured clinical prompt + strict JSON schema (CREOLA-inspired)."""
    messages = [
        {"role": "system", "content": load_prompt("v1", "system.txt")},
        {"role": "user", "content": load_prompt("v1", "user.txt").replace("{transcript}", transcript)},
    ]
    completions: list[Completion] = []
    for attempt in range(3):
        r = repeat + attempt * 1000
        c = chat(model, messages, response_format=SOAP_SCHEMA, repeat=r, **model_settings(model, r))
        completions.append(c)
        note = parse_json_note(c.text)
        if note is not None:
            return note, completions
    return parse_free_text(completions[-1].text), completions


VARIANTS = {"v0": v0, "v1": v1}
