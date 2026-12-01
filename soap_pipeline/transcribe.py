"""Part A: speech-to-text.

Each audio chunk is sent to an audio-capable LLM on OpenRouter. Chunks are
processed in order so that the tail of the previous transcript can be passed
as context, which keeps sentences that straddle a cut point coherent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .audio import AudioChunk
from .llm import LLMClient
from .prompts import TRANSCRIPTION_CONTEXT, TRANSCRIPTION_SYSTEM, TRANSCRIPTION_USER

CONTEXT_WORDS = 40  # how much of the previous chunk to show the model


@dataclass
class TranscriptSegment:
    index: int
    start: float
    end: float
    text: str


def _fmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def transcribe_chunk(llm: LLMClient, chunk: AudioChunk, previous_text: str = "") -> str:
    """Transcribe one audio chunk and return its text."""
    context = ""
    if previous_text:
        tail = " ".join(previous_text.split()[-CONTEXT_WORDS:])
        context = TRANSCRIPTION_CONTEXT.format(tail=tail)

    messages = [
        {"role": "system", "content": TRANSCRIPTION_SYSTEM},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": TRANSCRIPTION_USER.format(
                    start=_fmt(chunk.start), end=_fmt(chunk.end), context=context)},
                {"type": "input_audio",
                 "input_audio": {"data": chunk.as_base64(), "format": "mp3"}},
            ],
        },
    ]
    text = llm.complete(
        step=f"transcribe_chunk_{chunk.index:02d}",
        model=llm.settings.transcription_model,
        messages=messages,
    )
    return " ".join(text.split())  # normalise whitespace


def transcribe(llm: LLMClient, chunks: list[AudioChunk], verbose: bool = True) -> list[TranscriptSegment]:
    """Transcribe all chunks in order, passing context forward."""
    segments: list[TranscriptSegment] = []
    previous = ""
    for chunk in chunks:
        if verbose:
            print(f"  chunk {chunk.index + 1}/{len(chunks)} "
                  f"[{_fmt(chunk.start)}-{_fmt(chunk.end)}] ...", flush=True)
        text = transcribe_chunk(llm, chunk, previous)
        segments.append(TranscriptSegment(chunk.index, chunk.start, chunk.end, text))
        previous = text
    return segments


def join_segments(segments: list[TranscriptSegment]) -> str:
    return "\n\n".join(s.text for s in segments)


def segments_to_dicts(segments: list[TranscriptSegment]) -> list[dict]:
    return [asdict(s) for s in segments]
