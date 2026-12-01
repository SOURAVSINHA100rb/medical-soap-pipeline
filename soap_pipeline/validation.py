"""Bonus: quality checks on the generated SOAP note.

1. Subjective/Objective leak check (the assignment's bonus requirement), in
   two layers:
   a. Rule-based: fast, transparent regex for patient-report language
      ("reports", "states", "complains", "x/10", ...).
   b. LLM review: a narrow classifier that judges each Objective item in
      context. The rules can't tell "patient states he fell" (subjective)
      apart from "tenderness on palpation" (objective) in every phrasing;
      the LLM can.
   An item the LLM classifies as subjective is MOVED to Subjective. If the
   LLM review is switched off, rule hits are moved instead. Every decision is
   logged so a clinician can audit it.

2. Grounding check: every item's `evidence` quote must actually occur in the
   transcript (fuzzy, word 3-gram overlap). Unsupported items are flagged as
   possible hallucinations rather than silently trusted.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .llm import LLMClient
from .prompts import VALIDATION_SYSTEM, VALIDATION_USER
from .schema import SoapDocument, SoapItem, ValidationVerdicts, coerce_root

# Language that signals the patient (not the clinician) is the source.
SUBJECTIVE_CUES = re.compile(
    r"\b(reports?|reported|states?|stated|says|said|complain\w*|c/o|feels?|felt|"
    r"denies|denied|describes?|described|endorses?|endorsed|admits?|"
    r"per (?:the )?patient|patient (?:notes|believes|thinks|recalls)|"
    r"rates?|rated)\b"
    r"|\b\d{1,2}\s*(?:/|out of)\s*10\b",  # self-rated pain scores
    re.IGNORECASE,
)

GROUNDING_THRESHOLD = 0.6  # share of evidence 3-grams that must appear in transcript


@dataclass
class ValidationReport:
    moved_to_subjective: list[dict] = field(default_factory=list)
    rule_flags_kept: list[dict] = field(default_factory=list)
    ungrounded_items: list[dict] = field(default_factory=list)
    llm_review_used: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__

    def summary_markdown(self) -> str:
        lines = [f"- ⚠️ {w}" for w in self.warnings] + [
            f"- **Subjective → Objective leak check** "
            f"({'rules + LLM review' if self.llm_review_used else 'rules only'}): "
            f"{len(self.moved_to_subjective)} item(s) moved from Objective to Subjective."
        ]
        lines += [f"  - Moved: \"{m['statement']}\" ({m['reason']})" for m in self.moved_to_subjective]
        if self.rule_flags_kept:
            lines.append(f"  - {len(self.rule_flags_kept)} rule hit(s) reviewed and kept as Objective.")
        lines.append(
            f"- **Grounding check:** {len(self.ungrounded_items)} item(s) whose evidence "
            f"could not be found in the transcript."
        )
        lines += [f"  - [{u['section']}] \"{u['statement']}\"" for u in self.ungrounded_items]
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Subjective / Objective check
# --------------------------------------------------------------------------- #

def rule_hits(item: SoapItem) -> list[str]:
    """Return the subjective cue words found in an item's statement."""
    return sorted({m.group(0).lower() for m in SUBJECTIVE_CUES.finditer(item.statement)})


def llm_review(llm: LLMClient, items: list[SoapItem]) -> dict[int, tuple[str, str]]:
    """Classify each Objective item; returns {index: (category, reason)}.

    The reply format is described in the prompt rather than enforced with
    `response_format=json_schema`: with this small schema, Qwen omni echoed
    the schema itself back in 2 of 4 test calls, while the prompt-described
    format parsed 6 of 6. The reply is still validated by Pydantic.
    """
    listing = "\n".join(
        json.dumps({"index": i, "statement": it.statement, "evidence": it.evidence})
        for i, it in enumerate(items)
    )
    data = llm.complete_json(
        step="validate_objective",
        model=llm.settings.validation_model,
        messages=[
            {"role": "system", "content": VALIDATION_SYSTEM},
            {"role": "user", "content": VALIDATION_USER.format(items=listing)},
        ],
    )
    verdicts = ValidationVerdicts.model_validate(coerce_root(data, ValidationVerdicts)).verdicts
    return {v.index: (v.category.strip().lower(), v.reason) for v in verdicts}


def enforce_subjective_objective(
    doc: SoapDocument, llm: LLMClient | None, report: ValidationReport
) -> SoapDocument:
    """Move Subjective information out of every note's Objective section."""
    doc = doc.model_copy(deep=True)
    for note_idx, note in enumerate(doc.notes):
        if not note.objective:
            continue
        use_llm = llm is not None
        verdicts: dict[int, tuple[str, str]] = {}
        if use_llm:
            try:
                verdicts = llm_review(llm, note.objective)
            except Exception as exc:  # malformed reply: degrade, don't crash
                use_llm = False
                report.warnings.append(
                    f"note {note_idx}: LLM review failed ({type(exc).__name__}); used rules only")
        report.llm_review_used = report.llm_review_used or use_llm

        keep: list[SoapItem] = []
        for i, item in enumerate(note.objective):
            hits = rule_hits(item)
            category, reason = verdicts.get(i, ("", ""))
            if use_llm:
                is_subjective = category == "subjective"
            else:
                is_subjective = bool(hits)
                reason = f"rule match: {', '.join(hits)}"

            record = {"note": note_idx, "statement": item.statement,
                      "rule_hits": hits, "reason": reason}
            if is_subjective:
                note.subjective.append(item)
                report.moved_to_subjective.append(record)
            else:
                keep.append(item)
                if hits:
                    report.rule_flags_kept.append(record)
        note.objective = keep
    return doc


# --------------------------------------------------------------------------- #
# Grounding check
# --------------------------------------------------------------------------- #

FILLERS = {"um", "uh", "uhm", "umm", "er", "erm", "ah", "hmm", "mm"}


def _words(text: str) -> list[str]:
    """Lowercase alphanumeric words, ignoring filler sounds, so a quote like
    "I'm healthy" still matches the verbatim "I'm, uh, healthy"."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in FILLERS]


def _trigrams(words: list[str]) -> set[tuple[str, ...]]:
    if len(words) < 3:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + 3]) for i in range(len(words) - 2)}


def _fragment_score(words: list[str], transcript_trigrams: set, transcript_words: set) -> float:
    if len(words) < 3:  # very short quote: compare words instead
        return sum(w in transcript_words for w in words) / len(words)
    grams = _trigrams(words)
    return len(grams & transcript_trigrams) / len(grams)


def grounding_score(evidence: str, transcript_trigrams: set, transcript_words: set) -> float:
    """Share of the evidence found in the transcript, weighted by length.

    Models often stitch non-adjacent quotes together ("I am, yes. ... No
    allergies.") and some add bracketed notes ("No [not hot]"). Bracketed
    text is dropped and each sentence or ellipsis-separated fragment is
    scored separately, so the joins don't count as mismatches.
    """
    evidence = re.sub(r"\[[^\]]*\]", " ", evidence)
    fragments = [_words(f) for f in re.split(r"\.{3}|…|[.?!;]\s", evidence)]
    fragments = [f for f in fragments if f]
    if not fragments:
        return 0.0
    total = sum(len(f) for f in fragments)
    return sum(_fragment_score(f, transcript_trigrams, transcript_words) * len(f)
               for f in fragments) / total


def check_grounding(doc: SoapDocument, transcript: str, report: ValidationReport) -> None:
    words = _words(transcript)
    tri, vocab = _trigrams(words), set(words)
    for note_idx, note in enumerate(doc.notes):
        for section in ("subjective", "objective", "assessment", "plan"):
            for item in getattr(note, section):
                score = grounding_score(item.evidence, tri, vocab)
                if score < GROUNDING_THRESHOLD:
                    report.ungrounded_items.append({
                        "note": note_idx, "section": section, "statement": item.statement,
                        "evidence": item.evidence, "score": round(score, 2)})


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def validate(doc: SoapDocument, transcript: str, llm: LLMClient | None) -> tuple[SoapDocument, ValidationReport]:
    """Run all checks. Returns the corrected document and an audit report."""
    report = ValidationReport()
    corrected = enforce_subjective_objective(doc, llm, report)
    check_grounding(corrected, transcript, report)
    return corrected, report
