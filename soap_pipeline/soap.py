"""Part B: transcript -> structured SOAP note, plus Markdown rendering."""

from __future__ import annotations

from .llm import LLMClient
from .prompts import SOAP_SYSTEM, SOAP_USER
from .schema import SoapDocument, SoapItem, SoapNote, coerce_root, strict_json_schema


def generate_soap(llm: LLMClient, transcript: str, attempts: int = 2) -> SoapDocument:
    """Ask the model for SOAP note(s) constrained to the `SoapDocument` schema.

    Structured output is usually honoured, but not always: if the reply is not
    valid JSON or does not match the schema, retry once before failing.
    """
    for attempt in range(1, attempts + 1):
        try:
            data = llm.complete_json(
                step=f"generate_soap" if attempt == 1 else f"generate_soap_retry{attempt - 1}",
                model=llm.settings.soap_model,
                messages=[
                    {"role": "system", "content": SOAP_SYSTEM},
                    {"role": "user", "content": SOAP_USER.format(transcript=transcript)},
                ],
                json_schema=strict_json_schema(SoapDocument),
            )
            return SoapDocument.model_validate(coerce_root(data, SoapDocument))
        except (ValueError, RuntimeError) as exc:  # JSONDecodeError/ValidationError are ValueErrors
            if attempt == attempts:
                raise
            print(f"  SOAP output invalid ({type(exc).__name__}); retrying")
    raise AssertionError("unreachable")


# --------------------------------------------------------------------------- #
# Markdown rendering
# --------------------------------------------------------------------------- #

def _section(title: str, items: list[SoapItem]) -> list[str]:
    """Render one section. A label the model repeats on every item (e.g.
    "Virtual exam (...):") is shown once under the heading instead."""
    lines = [f"### {title}"]
    statements = [item.statement for item in items]
    prefix = statements[0].split(":", 1)[0] + ":" if statements and ":" in statements[0] else ""
    if prefix and len(statements) > 1 and sum(s.startswith(prefix) for s in statements) > 1:
        lines.append(f"_{prefix.rstrip(':')}_")
        statements = [s[len(prefix):].strip() if s.startswith(prefix) else s for s in statements]
    lines += [f"- {s}" for s in statements] or ["- _None documented._"]
    return lines + [""]


def _patient_line(note: SoapNote) -> str:
    p = note.patient
    parts = [x for x in (p.identifier, f"{p.age} yo" if p.age else "", p.sex) if x]
    return ", ".join(parts) or "Not stated"


def render_markdown(doc: SoapDocument, validation_summary: str = "") -> str:
    out = ["# SOAP Note", ""]
    for i, note in enumerate(doc.notes, start=1):
        if len(doc.notes) > 1:
            out += [f"## Encounter {i}", ""]
        out += [f"**Patient:** {_patient_line(note)}  ",
                f"**Encounter:** {note.encounter_summary}", ""]
        out += _section("S: Subjective", note.subjective)
        out += _section("O: Objective", note.objective)
        out += _section("A: Assessment", note.assessment)
        out += _section("P: Plan", note.plan)
    if validation_summary:
        out += ["---", "", "## Quality checks", "", validation_summary, ""]
    return "\n".join(out)
