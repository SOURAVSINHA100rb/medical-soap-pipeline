"""End-to-end orchestration: audio -> transcript -> SOAP note -> checks -> files."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from .audio import split_audio
from .config import Settings
from .llm import LLMClient
from .schema import SoapDocument
from .soap import generate_soap, render_markdown
from .transcribe import join_segments, segments_to_dicts, transcribe
from .validation import ValidationReport, validate


@dataclass
class PipelineResult:
    transcript: str
    soap_raw: SoapDocument
    soap: SoapDocument
    report: ValidationReport
    markdown: str
    output_dir: Path


def _write(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    print(f"  wrote {path.relative_to(path.parent.parent)}")


def run_transcription(audio_path: Path, llm: LLMClient) -> tuple[str, list[dict]]:
    """Part A. Returns the full transcript and per-chunk segment metadata."""
    out = llm.settings.output_dir
    chunks = split_audio(audio_path, out / "chunks", llm.settings.chunk_seconds)
    print(f"Split audio into {len(chunks)} chunks at natural pauses.")
    segments = transcribe(llm, chunks)
    return join_segments(segments), segments_to_dicts(segments)


def run_soap(transcript: str, llm: LLMClient, use_llm_validation: bool = True):
    """Part B. Returns (raw SOAP, corrected SOAP, validation report)."""
    raw = generate_soap(llm, transcript)
    corrected, report = validate(raw, transcript, llm if use_llm_validation else None)
    return raw, corrected, report


def run(audio_path: Path, settings: Settings | None = None,
        use_llm_validation: bool = True, reuse_transcript: bool = False) -> PipelineResult:
    settings = settings or Settings.from_env()
    out = settings.output_dir
    out.mkdir(parents=True, exist_ok=True)
    llm = LLMClient(settings)
    t0 = time.time()

    transcript_path = out / "transcript_raw.txt"
    if reuse_transcript and transcript_path.exists():
        print("Part A: reusing existing transcript_raw.txt")
        transcript = transcript_path.read_text(encoding="utf-8")
    else:
        print(f"Part A: transcribing with {settings.transcription_model}")
        transcript, segments = run_transcription(audio_path, llm)
        _write(transcript_path, transcript + "\n")
        _write(out / "transcript_segments.json", json.dumps(segments, indent=2))

    print(f"Part B: generating SOAP note with {settings.soap_model}")
    raw, soap, report = run_soap(transcript, llm, use_llm_validation)
    markdown = render_markdown(soap, report.summary_markdown())

    _write(out / "soap_note_raw.json", raw.model_dump_json(indent=2))
    _write(out / "soap_note.json", soap.model_dump_json(indent=2))
    _write(out / "soap_note.md", markdown)
    _write(out / "validation_report.json", json.dumps(report.to_dict(), indent=2))
    _write(out / "run_metadata.json", json.dumps({
        "audio": audio_path.name,
        "models": {"transcription": settings.transcription_model,
                   "soap": settings.soap_model,
                   "validation": settings.validation_model},
        "elapsed_seconds": round(time.time() - t0, 1),
        "total_cost_usd": llm.usage.total_cost,
        "calls": llm.usage.calls,
    }, indent=2))
    print(f"Done in {time.time() - t0:.0f}s, cost ${llm.usage.total_cost:.4f}")
    return PipelineResult(transcript, raw, soap, report, markdown, out)
