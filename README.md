# Medical Dictation → Transcript → SOAP Note

Takes a physician's audio dictation, transcribes it verbatim, and turns it into a
structured, validated **SOAP** note (Subjective, Objective, Assessment, Plan).

## Architecture

```mermaid
flowchart LR
    IN(["🎙️ Doctor-patient<br/>audio recording"])
    S1["① Split<br/>cut audio into ~2.5 min<br/>pieces at natural pauses"]
    S2["② Transcribe<br/>AI writes down every<br/>word, word for word"]
    S3["③ Write SOAP note<br/>AI sorts facts into<br/>S · O · A · P"]
    S4["④ Check<br/>catch patient claims in O<br/>and unsupported facts"]
    OUT(["📄 Transcript +<br/>validated SOAP note"])
    AI[("☁️ OpenRouter<br/>Qwen omni model")]

    IN --> S1 --> S2 --> S3 --> S4 --> OUT
    S2 -.-> AI
    S3 -.-> AI
    S4 -.-> AI

    classDef io fill:#e8f1ff,stroke:#3b82f6,color:#0b2545
    classDef step fill:#ffffff,stroke:#64748b,color:#0f172a
    classDef cloud fill:#fff7e6,stroke:#f59e0b,color:#4a2c00
    class IN,OUT io
    class S1,S2,S3,S4 step
    class AI cloud
```

| Step | What happens | Code | Output |
|---|---|---|---|
| ① Split | `ffmpeg` cuts the recording into ~150 s chunks at natural pauses, so no word is cut in half | `audio.py` | `outputs/chunks/` |
| ② Transcribe | Each chunk is transcribed verbatim with a medical-transcriptionist prompt; the end of the previous chunk is passed as context | `transcribe.py` | `transcript_raw.txt` |
| ③ Write SOAP note | The transcript is sorted into S/O/A/P as strict JSON, with a supporting quote for every line | `soap.py`, `prompts.py` | `soap_note_raw.json` |
| ④ Check | Patient-reported items in Objective are moved to Subjective (rules + LLM review); lines whose quote isn't in the transcript are flagged | `validation.py` | `soap_note.json`, `soap_note.md`, `validation_report.json` |

Steps ②–④ use one model (`qwen/qwen3.8-omni-flash` via OpenRouter); a full run on the
13¾-minute sample costs about **$0.005**. See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed
diagrams: components, sequence, chunking, validation logic, data model and production
scaling.

## Quick start

Requirements: Python 3.10+, `ffmpeg` on your PATH, and an [OpenRouter](https://openrouter.ai) API key.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # then put your key in OPENROUTER_API_KEY=
```

Run the notebook (the deliverable walkthrough):

```bash
jupyter notebook soap_pipeline.ipynb      # Run All
```

The notebook's first section is self-contained setup: it installs `openai` and `pydantic`
into the notebook's kernel with `%pip`, checks that
`ffmpeg` is installed (with the install command for your OS if not), and asks for the API
key in a hidden prompt if `.env` doesn't have one. So the only manual prerequisites are
Jupyter itself and `ffmpeg`.

> **Use the virtual environment as the notebook kernel.** On Ubuntu/Debian the system
> Python refuses `pip install` ("externally-managed-environment", PEP 668). In VS Code,
> pick the kernel at the top right → *Python Environments* → `.venv`.

Or run the whole pipeline from the command line:

```bash
python run_pipeline.py                          # uses data/sample_dictation.mp3
python run_pipeline.py --reuse-transcript       # re-run Part B only
python run_pipeline.py --rules-only             # S/O check without the LLM review
```

## Outputs (`outputs/`)

| File | Contents |
|---|---|
| `transcript_raw.txt` | **Raw verbatim transcript** (Part A) |
| `transcript_segments.json` | Per-chunk text with start/end times |
| `soap_note.md` | **Final SOAP note**, human-readable |
| `soap_note.json` | Final SOAP note as JSON (each item has an `evidence` quote) |
| `soap_note_raw.json` | SOAP note before the validation step, for comparison |
| `validation_report.json` | What the S/O check moved and which items lacked evidence |
| `run_metadata.json` | Models used, tokens, cost (USD), run time |

## Project layout

```
soap_pipeline/
  config.py      settings from env / .env (no secrets in code)
  llm.py         OpenAI SDK client pointed at OpenRouter; retries; cost tracking
  audio.py       ffmpeg duration, silence detection, chunking
  transcribe.py  Part A: chunk-by-chunk verbatim transcription with context carry-over
  prompts.py     every prompt in one reviewable file
  schema.py      Pydantic SOAP model → strict JSON Schema for the LLM
  soap.py        Part B: SOAP generation + Markdown rendering
  validation.py  Bonus: Subjective/Objective check + grounding check
  pipeline.py    end-to-end orchestration and file output
run_pipeline.py  CLI
soap_pipeline.ipynb  notebook walkthrough (built by tools/build_notebook.py)
```

## Tool choices and rationale

**OpenRouter + `openai` SDK.** One OpenAI-compatible API gives access to many models, so
switching transcription or SOAP models is a one-line `.env` change. The official SDK
handles retries and timeouts. Nothing heavy is installed: no PyTorch, no LangChain.

**Model: `qwen/qwen3.8-omni-flash` for all three steps.** It accepts audio, supports
structured output, and was the cheapest option measured on the sample. A full run on the
13¾-minute file costs **about half a cent ($0.005)**. Free models were rejected because
free endpoints may log prompts, which is unacceptable for patient data.

Measured on the same audio and transcript (all with the final prompts):

| Model | Transcription / chunk | SOAP + check | Full run | Notes |
|---|---|---|---|---|
| **qwen3.8-omni-flash** ✅ | **$0.00042** | $0.0024 | **~$0.005** | Captured every line; concise, well-sectioned note |
| gemini-2.5-flash-lite | $0.00165 | $0.0020 | ~$0.011 | Dropped the opening question in one run; wordy Subjective |
| gemini-2.5-flash (SOAP only) | n/a | $0.0084 | n/a | Good note, about 4× the SOAP cost |

Qwen audio input is billed at text-token rates and uses about 3.5× fewer tokens per second
of audio than Gemini, which is where the saving comes from. Every model is a one-line
`.env` override (`TRANSCRIPTION_MODEL`, `SOAP_MODEL`, `VALIDATION_MODEL`).

Qwen does not always honour the JSON schema exactly. It sometimes returns the inner list
without its wrapping object, or the object wrapped in a list. `schema.coerce_root()`
repairs those known slips before Pydantic validation. SOAP generation retries once if the
shape is still invalid, and the LLM review falls back to the rule check rather than
crashing. For the small review schema, Qwen echoed the schema itself back in 2 of 4 test
calls under strict schema mode, so that step describes the JSON format in the prompt
instead (6 of 6 parsed) and still validates the reply with Pydantic.

**No LangChain/LangGraph.** The pipeline is a straight line with one call per step. A framework
would add dependencies and hide the prompts, which are the core of the work. LangGraph
becomes worthwhile with loops (e.g. regenerate on a failed check, human-review routing), see
*Scaling* below.

**Privacy trade-off (important).** The brief lists local models as a preference and allows an
API approach, which is what this project uses: no model weights, GPU or heavy runtime are
needed, and any model can be swapped in from `.env`. For production with real PHI I would
either run Whisper (`faster-whisper large-v3`) on a private GPU server, or use a cloud
provider under a signed BAA with zero data retention. Only `transcribe_chunk` (and the
`base_url` in `llm.py` for a self-hosted, OpenAI-compatible LLM server) would change.

## How the key requirements are met

**Verbatim, medically accurate transcription**
- The prompt casts the model as a medical transcriptionist and explicitly forbids
  summarising, paraphrasing, reordering or skipping. It asks for correct drug and anatomy
  spelling and standard clinical number formats.
- About 2.5-minute chunks cut at pauses keep the model in verbatim mode. The tail of the
  previous chunk is given as context so sentences crossing a cut stay intact.
- `temperature=0` for repeatability.

**Prompt engineering for SOAP separation** (`prompts.py`)
- An explicit decision rule per section, plus the ambiguous cases that commonly go wrong:
  self-rated pain scores, reported medication response and patient-reported history are
  *Subjective*, and "I suspect" is *Assessment*.
- The assignment's worked example is included as a one-shot demonstration.
- Strict JSON-schema output, so the shape is guaranteed and validated by Pydantic.
- A required **evidence** quote per item makes every statement traceable and checkable.
- Handles **conversations**, not just dictations. The sample audio is a recorded
  clinician-patient visit with a *virtual exam*: the patient palpates and moves the arm on
  the clinician's instruction. The first version of the prompt filed those exam results
  under Subjective because the patient voiced them, which left Objective almost empty. The
  prompt now states that findings from clinician-directed exam steps are Objective even when
  the patient reports them, and the validator follows the same rule.
- Multiple patients or encounters in one dictation become separate notes.

**Bonus: Subjective/Objective check** (`validation.py`)
1. Rule layer: regex for patient-report language (*reports, states, complains, denies,
   rates, x/10, out of 10* …).
2. LLM layer: a narrow classifier reviews every Objective item in context. Items judged
   subjective are **moved** to Subjective. Rule hits the reviewer disagrees with are kept and
   logged.
3. Grounding: each item's evidence must appear in the transcript (word 3-gram overlap ≥ 60%, scoring each "..."-joined fragment separately, ignoring bracketed notes and filler words),
   otherwise the item is flagged as a possible hallucination.

All decisions are written to `validation_report.json` and summarised at the bottom of
`soap_note.md`.

## Scaling this pipeline

- **Throughput:** chunks can be transcribed in parallel (dropping the context carry-over or
  using overlapping windows), and encounters processed through a job queue (e.g. Celery or
  SQS) with workers.
- **Cost:** OpenRouter `:batch` variants of the model cost about 50% less for non-urgent
  notes. Cache transcripts by audio hash.
- **Quality loop:** when validation fails, regenerate with the failure as feedback, and send
  low-confidence notes to human review. This is where an orchestrator like LangGraph pays off.
- **Accuracy measurement:** compute WER against reference transcripts (`jiwer`) and track
  medical-term accuracy separately, using a drug and anatomy lexicon.
- **Compliance:** self-hosted ASR or a BAA-covered provider, PHI-free logs, encryption at
  rest, and an audit trail. `run_metadata.json` is the start of that.
