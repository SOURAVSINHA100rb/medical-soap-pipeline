"""Runtime configuration.

All settings come from environment variables (optionally loaded from a local
`.env` file) so that no secret or model choice is hard-coded in the source.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Qwen omni: accepts audio, supports structured output, and measured cheapest
# per run on the sample (~4x cheaper transcription than gemini-2.5-flash-lite).
# See README "Tool choices" for the comparison.
DEFAULT_MODEL = "qwen/qwen3.8-omni-flash"


def load_dotenv(path: Path = PROJECT_ROOT / ".env") -> None:
    """Minimal `.env` reader (KEY=VALUE per line) so we need no extra package.

    Values already present in the real environment take precedence.
    """
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    """Everything the pipeline needs to run, resolved once at start-up."""

    api_key: str
    base_url: str = "https://openrouter.ai/api/v1"
    transcription_model: str = DEFAULT_MODEL
    soap_model: str = DEFAULT_MODEL
    validation_model: str = DEFAULT_MODEL
    chunk_seconds: float = 150.0  # target length of each audio chunk
    output_dir: Path = PROJECT_ROOT / "outputs"

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        return cls(
            api_key=api_key,
            transcription_model=os.environ.get("TRANSCRIPTION_MODEL", DEFAULT_MODEL),
            soap_model=os.environ.get("SOAP_MODEL", DEFAULT_MODEL),
            validation_model=os.environ.get("VALIDATION_MODEL", DEFAULT_MODEL),
            chunk_seconds=float(os.environ.get("CHUNK_SECONDS", 150)),
        )
