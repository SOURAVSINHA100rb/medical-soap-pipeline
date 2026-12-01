"""Audio loading and silence-aware chunking with the system `ffmpeg`.

Why chunk at all? A 13+ minute dictation in a single LLM request is more
likely to be summarised or have passages skipped. Shorter chunks (~2.5 min)
keep the model in "verbatim" mode. We cut at natural pauses so that no word
is split across two chunks.
"""

from __future__ import annotations

import base64
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AudioChunk:
    index: int
    start: float  # seconds
    end: float  # seconds
    path: Path

    @property
    def duration(self) -> float:
        return self.end - self.start

    def as_base64(self) -> str:
        return base64.b64encode(self.path.read_bytes()).decode("ascii")


def _require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"`{tool}` is required but was not found on PATH")


def get_duration(audio_path: Path) -> float:
    """Length of the audio file in seconds."""
    _require_ffmpeg()
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(audio_path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def detect_silences(audio_path: Path, noise_db: int = -35, min_silence: float = 0.6) -> list[float]:
    """Return the midpoint (seconds) of every pause in the recording."""
    _require_ffmpeg()
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(audio_path),
         "-af", f"silencedetect=noise={noise_db}dB:d={min_silence}", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", proc.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", proc.stderr)]
    return [(s + e) / 2 for s, e in zip(starts, ends)]


def plan_cut_points(duration: float, silences: list[float], target: float, window: float = 30.0) -> list[float]:
    """Choose cut points close to every `target` seconds, snapped to a pause.

    If no pause exists within +/- `window` seconds of the ideal cut, fall back
    to a hard cut at the ideal position.
    """
    cuts: list[float] = []
    last = 0.0
    while duration - last > target + window:
        ideal = last + target
        nearby = [s for s in silences if abs(s - ideal) <= window and s > last + 5]
        cut = min(nearby, key=lambda s: abs(s - ideal)) if nearby else ideal
        cuts.append(round(cut, 2))
        last = cut
    return cuts


def split_audio(audio_path: Path, work_dir: Path, target_seconds: float = 150.0) -> list[AudioChunk]:
    """Split `audio_path` into mono 16 kHz MP3 chunks cut at natural pauses."""
    work_dir.mkdir(parents=True, exist_ok=True)
    duration = get_duration(audio_path)
    cuts = plan_cut_points(duration, detect_silences(audio_path), target_seconds)
    bounds = list(zip([0.0, *cuts], [*cuts, duration]))

    chunks: list[AudioChunk] = []
    for i, (start, end) in enumerate(bounds):
        out = work_dir / f"chunk_{i:02d}.mp3"
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-ss", f"{start:.2f}", "-to", f"{end:.2f}", "-i", str(audio_path),
             "-ac", "1", "-ar", "16000", "-b:a", "48k", str(out)],
            check=True,
        )
        chunks.append(AudioChunk(index=i, start=start, end=end, path=out))
    return chunks
