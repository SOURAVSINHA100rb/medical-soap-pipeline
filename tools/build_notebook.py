"""Generates soap_pipeline.ipynb (stdlib only, no nbformat needed).

The notebook is a guided walk-through that calls the same functions as the
CLI, so there is a single source of truth for the logic.
"""
import json
from pathlib import Path

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# Medical Dictation → Verbatim Transcript → SOAP Note

Pipeline:

```
sample_dictation.mp3
   │  ffmpeg: split into ~2.5 min chunks at natural pauses
   ▼
Part A  audio-capable LLM (OpenRouter) ── verbatim transcript ──► outputs/transcript_raw.txt
   ▼
Part B  LLM with strict JSON schema ───── SOAP note (+ evidence quotes)
   ▼
Bonus   rules + LLM review ─────────────── move Subjective items out of Objective,
        grounding check                     flag statements not found in the transcript
   ▼
outputs/soap_note.json, outputs/soap_note.md, outputs/validation_report.json
```

All logic lives in the `soap_pipeline/` package; this notebook calls it step by step.
""")

md("""
## 0. Setup

### 0.1 Install dependencies
Only two packages are needed: `openai` (OpenRouter client) and `pydantic` (schema validation).
No models are downloaded; all inference runs through the OpenRouter API.

`%pip` (not `!pip`) installs into the Python running this notebook. Make sure the kernel is
the project's virtual environment (`.venv`): on Ubuntu the system Python blocks pip installs.
""")
code("""
%pip install -q openai pydantic
""")

md("""
### 0.2 Check system requirements
`ffmpeg` is a system program (not a Python package) used to split the audio at pauses.
""")
code("""
import platform, shutil, subprocess

missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
if missing:
    hint = {
        "Linux": "sudo apt install ffmpeg",
        "Darwin": "brew install ffmpeg",
        "Windows": "winget install ffmpeg   (then restart Jupyter)",
    }.get(platform.system(), "see https://ffmpeg.org/download.html")
    raise SystemExit(f"Missing {', '.join(missing)}. Install it with:  {hint}")

version = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.split("\\n")[0]
print("✓", version)
""")

md("""
### 0.3 API key
The key is read from `.env` (git-ignored). If it isn't set, you're asked for it with a
hidden prompt; it's kept only in this session's memory, never written into the notebook.
""")
code("""
import os, shutil
from getpass import getpass
from pathlib import Path

if not Path(".env").exists() and Path(".env.example").exists():
    shutil.copy(".env.example", ".env")  # template for next time

from soap_pipeline.config import load_dotenv
load_dotenv()

if not os.environ.get("OPENROUTER_API_KEY"):
    os.environ["OPENROUTER_API_KEY"] = getpass("OpenRouter API key (hidden): ").strip()

print("✓ OPENROUTER_API_KEY is set" if os.environ.get("OPENROUTER_API_KEY")
      else "✗ No key: add OPENROUTER_API_KEY to .env")
""")

md("### 0.4 Load settings")
code("""
import json
from pathlib import Path
from IPython.display import Markdown, display

from soap_pipeline.config import Settings
from soap_pipeline.llm import LLMClient

AUDIO = Path("data/sample_dictation.mp3")
settings = Settings.from_env()
llm = LLMClient(settings)
OUT = settings.output_dir
OUT.mkdir(exist_ok=True)

print("Transcription model:", settings.transcription_model)
print("SOAP model:         ", settings.soap_model)
print("Validation model:   ", settings.validation_model)
""")

md("""
## Part A: Audio transcription

### A1. Load and split the audio
A 13+ minute recording sent in one request is more likely to come back summarised or with gaps.
We cut it into ~150 s chunks, snapping each cut to the nearest pause (ffmpeg `silencedetect`)
so no word is split.
""")
code("""
from soap_pipeline.audio import get_duration, split_audio

print(f"Duration: {get_duration(AUDIO) / 60:.1f} min")
chunks = split_audio(AUDIO, OUT / "chunks", settings.chunk_seconds)
for c in chunks:
    print(f"chunk {c.index}: {c.start:7.1f}s → {c.end:7.1f}s  ({c.duration:.0f}s)")
""")

md("""
### A2. Transcribe each chunk
Each chunk goes to the model with a strict *verbatim medical transcriptionist* prompt
(see `soap_pipeline/prompts.py`). The last ~40 words of the previous chunk are passed
as context so sentences crossing a cut stay coherent. Temperature is 0.
""")
code("""
from soap_pipeline.prompts import TRANSCRIPTION_SYSTEM
print(TRANSCRIPTION_SYSTEM)
""")
code("""
from soap_pipeline.transcribe import join_segments, segments_to_dicts, transcribe

segments = transcribe(llm, chunks)
transcript = join_segments(segments)

(OUT / "transcript_raw.txt").write_text(transcript + "\\n", encoding="utf-8")
(OUT / "transcript_segments.json").write_text(json.dumps(segments_to_dicts(segments), indent=2))
print(f"{len(transcript.split())} words → outputs/transcript_raw.txt\\n")
print(transcript[:1500], "...")
""")

md("""
## Part B: Transcript → SOAP note

The model is constrained to a JSON Schema generated from Pydantic models
(`soap_pipeline/schema.py`). Every item carries a verbatim **evidence** quote from the
transcript so it can be traced and checked. The prompt gives explicit section rules, the
classic ambiguous cases (self-rated pain, reported medication response) and the assignment's
worked example.
""")
code("""
from soap_pipeline.prompts import SOAP_SYSTEM
print(SOAP_SYSTEM)
""")
code("""
from soap_pipeline.soap import generate_soap

soap_raw = generate_soap(llm, transcript)
(OUT / "soap_note_raw.json").write_text(soap_raw.model_dump_json(indent=2))
print(f"{len(soap_raw.notes)} encounter(s)")
print(soap_raw.model_dump_json(indent=2)[:3000])
""")

md("""
## Bonus: Subjective/Objective check and grounding

1. **Rules:** regex for patient-report language (*reports, states, complains, denies, x/10*...).
2. **LLM review:** a narrow classifier judges each Objective item; anything it calls
   subjective is **moved** to Subjective. Rule hits it disagrees with are kept but logged.
3. **Grounding:** each item's evidence quote must appear in the transcript (word 3-gram overlap);
   unsupported items are flagged as possible hallucinations.
""")
code("""
from soap_pipeline.validation import validate

soap, report = validate(soap_raw, transcript, llm)
display(Markdown(report.summary_markdown()))
""")

md("## Final SOAP note")
code("""
from soap_pipeline.soap import render_markdown

markdown = render_markdown(soap, report.summary_markdown())
(OUT / "soap_note.json").write_text(soap.model_dump_json(indent=2))
(OUT / "soap_note.md").write_text(markdown, encoding="utf-8")
(OUT / "validation_report.json").write_text(json.dumps(report.to_dict(), indent=2))
display(Markdown(markdown))
""")

md("## Cost")
code("""
for c in llm.usage.calls:
    print(f"{c['step']:<24} {c['prompt_tokens']:>7} in {c['completion_tokens']:>6} out  ${c['cost_usd'] or 0:.5f}")
print(f"\\nTotal: ${llm.usage.total_cost:.4f}")

(OUT / "run_metadata.json").write_text(json.dumps({
    "audio": AUDIO.name,
    "models": {"transcription": settings.transcription_model,
               "soap": settings.soap_model,
               "validation": settings.validation_model},
    "total_cost_usd": llm.usage.total_cost,
    "calls": llm.usage.calls,
}, indent=2))
""")

nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
path = Path(__file__).resolve().parent.parent / "soap_pipeline.ipynb"
path.write_text(json.dumps(nb, indent=1))
print("wrote", path)
