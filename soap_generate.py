import argparse
import json
import re
from pathlib import Path

from openai import OpenAI

SECTIONS = ["subjective", "objective", "assessment", "plan"]

SYSTEM_PROMPT = """You are an assistant for Dutch general practitioners (huisartsen).
You receive the transcript of a GP consultation and write a SOAP note for the patient record.

Rules:
- Write in the same language as the transcript.
- Use ONLY information that is stated in the transcript. Never invent or infer findings, doses, or diagnoses.
- Be concise: short factual phrases, no filler, no repetition between sections.
- Subjective:  The patient's reported symptoms, concerns, and medical history.
- Objective:  Observable findings, including physical-exam results and other measurable data. Leave empty if none.
- Assessment:  The clinicia's diagnostic reasoning based on the subjective and objective information.
- Plan:  Follow-up steps, such as treatment, tests, referrals, and patient instruction.
- If a section has no content in the transcript, return an empty string for it.

Return ONLY a JSON object with exactly these keys: "subjective", "objective", "assessment", "plan"."""


EXAMPLE_TRANSCRIPT = """Doctor: Well, what can I do for you today?
Patient: I've had such a sore throat for three days now, and this morning I also had a bit of a fever.
Doctor: I'll also measure your temperature. Thirty-eight point three. Have you taken any paracetamol?
Patient: Yes. This morning I took two paracetamol.
Doctor: I think you have a throat infection, most likely a virus. It just has to run its course.
Patient: And what should I do about the pain?
Doctor:Yes. Good question. You should keep taking paracetamol regularly, and if that's not enough,
you can also take ibuprofen. Paracetamol up to four times a day, 1000 mg each time, and ibuprofen
three times a day, 400 mg each time.
."""

EXAMPLE_NOTE = {
    "subjective": "Sore throat for 3 days. Fever this morning. Took 2 paracetamol in the morning.",
    "objective": "Temperature: 38.3 °C.",
    "assessment": "Throat infection, most likely viral.",
    "plan": "Explanation that it is most likely viral and needs to run its course. Pain relief advice: paracetamol 4x1000 mg/day and ibuprofen 3x400 mg/day.",
}

# message -> model
def build_messages(transcript: str) -> list[dict]:
    return [
        {"role" : "system", "content": SYSTEM_PROMPT},
        {"role" : "user", "content": f"Transcript:\n{EXAMPLE_TRANSCRIPT}"},
        {"role" : "assistant", "content": json.dumps(EXAMPLE_NOTE, ensure_ascii=False)},
        {"role" : "user", "content": f"Transcript:\n{transcript}"}
    ]


# model reply -> dict
def parse_note(text: str) -> dict:
    match = re.search(r"\{.*}", text, re.DOTALL) # searches the text
    note = json.loads(match.group(0) if match else text) # make a dict out of it
    missing = [k for k in SECTIONS if k not in note] # add missing sections
    if missing:
        raise ValueError(f"missing keys: {missing}")
    return {k: str(note[k]).strip() for k in SECTIONS}


# transcipt -> build message
def generate(client: OpenAI, model: str, transcript: str, retries: int = 2) -> dict:
    last_err = None
    for _ in range(retries + 1): # retry
        resp = client.chat.completions.create(
            model=model,
            messages=build_messages(transcript),
            temperature=0,
            response_format={"type": "json_object"},
        )
        try:
            return parse_note(resp.choices[0].message.content) # parse the reply
        except (ValueError, json.JSONDecodeError) as e:
            last_err = e
        raise RuntimeError(f"could not get valued JSON: {last_err}") 

def main():
    p = argparse.ArgumentParser() # read command line
    p.add_argument("--model", required=True)
    p.add_argument("--in", dest="inp",
    default="data/transcript")
    p.add_argument("--out", default="outputs")
    p.add_argument("--base-url", default=None)
    args = p.parse_args()

    # create API
    client = OpenAI(base_url=args.base_url) if args.base_url else OpenAI()
    out_dir = Path(args.out) / args.model.replace("/", "_").replace(":", "_")
    out_dir.mkdir(parents=True, exist_ok=True)

    # loop over all txt files in the input folder
    for path in sorted(Path(args.inp).glob("*.txt")):
        note = generate(client, args.model, path.read_text(encoding="utf-8"))
        (out_dir / f"{path.stem}.json").write_text(
            json.dumps(note, ensure_ascii=False, indent=2), encoding="utf-8"
        ) # save the note
        print(f"done: {path.name}")



if __name__ == "__main__":
    main()
     
