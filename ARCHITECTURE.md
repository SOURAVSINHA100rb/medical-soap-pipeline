# Architecture

This document explains how the pipeline turns a clinical audio recording into a
validated SOAP note: the components, how data flows between them, the design
decisions behind them, and how the system would scale.

## At a glance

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

**How to explain it in 30 seconds**, following the numbers:

1. **Split:** the 14-minute recording is cut into six pieces at pauses, so no word is
   cut in half and the AI stays focused on short audio.
2. **Transcribe:** each piece goes to the AI with strict instructions to write down
   *exactly* what was said, medical terms included. The pieces are joined into one
   transcript.
3. **Write SOAP note:** the AI sorts the transcript into Subjective, Objective,
   Assessment and Plan, and must attach a quote from the transcript to every line.
4. **Check:** two safety nets. Anything the patient *said* that landed in Objective
   is moved to Subjective, and any line whose quote isn't in the transcript is
   flagged.

One cloud AI model (Qwen, via OpenRouter) does steps ②–④. A full run costs about
**half a cent**, and the model can be swapped with one setting.

| Step | Code | Output file |
|---|---|---|
| ① Split | `audio.py` | `outputs/chunks/` |
| ② Transcribe | `transcribe.py` | `transcript_raw.txt` |
| ③ Write SOAP note | `soap.py` + `prompts.py` | `soap_note_raw.json` |
| ④ Check | `validation.py` | `soap_note.json`, `soap_note.md`, `validation_report.json` |

The sections below go into each step in detail.

---

- [1. Overview](#1-overview)
- [2. Components](#2-components)
- [3. End-to-end flow](#3-end-to-end-flow)
- [4. Part A: transcription](#4-part-a-transcription)
- [5. Part B: SOAP generation](#5-part-b-soap-generation)
- [6. Bonus: validation](#6-bonus-validation)
- [7. Data model](#7-data-model)
- [8. Outputs](#8-outputs)
- [9. Configuration and secrets](#9-configuration-and-secrets)
- [10. Cost and model choice](#10-cost-and-model-choice)
- [11. Error handling](#11-error-handling)
- [12. Scaling to production](#12-scaling-to-production)

---

## 1. Overview

The system is a linear, three-stage pipeline. Every model call goes through one
OpenAI-compatible client pointed at OpenRouter, so any stage can switch to a
different model with a one-line config change.

```mermaid
flowchart LR
    A[/"sample_dictation.mp3<br/>13m45s, 16 kHz mono"/] --> B["Audio chunking<br/>ffmpeg"]
    B --> C["Part A<br/>Transcription<br/>audio LLM"]
    C --> T[/"transcript_raw.txt"/]
    T --> D["Part B<br/>SOAP generation<br/>LLM + JSON schema"]
    D --> E["Bonus<br/>Validation<br/>rules + LLM + grounding"]
    E --> F[/"soap_note.md<br/>soap_note.json<br/>validation_report.json"/]

    G[("OpenRouter API<br/>qwen3.8-omni-flash")]
    C <-.-> G
    D <-.-> G
    E <-.-> G
```

**Design principles**

| Principle | How it shows up |
|---|---|
| Simple and explainable | Plain Python, no orchestration framework; every prompt is in one file |
| Traceable output | Every SOAP item carries a verbatim evidence quote from the transcript |
| Trust but verify | The model's output is schema-constrained, then checked by rules and a second model call |
| Swappable models | Models are env settings; one client serves all stages |
| Cost-aware | Cheapest capable model; cost is measured and recorded on every run |
| No secrets in code | Key read from a git-ignored `.env` |

---

## 2. Components

```mermaid
flowchart TB
    subgraph Entry["Entry points"]
        NB["soap_pipeline.ipynb<br/>step-by-step walkthrough"]
        CLI["run_pipeline.py<br/>command line"]
    end

    subgraph Pkg["soap_pipeline/ package"]
        PIPE["pipeline.py<br/>orchestration + file output"]
        AUD["audio.py<br/>duration, silence detection, chunking"]
        TR["transcribe.py<br/>Part A"]
        SOAP["soap.py<br/>Part B + Markdown rendering"]
        VAL["validation.py<br/>S/O check + grounding"]
        PR["prompts.py<br/>all prompts"]
        SC["schema.py<br/>Pydantic models → JSON Schema"]
        LLM["llm.py<br/>OpenRouter client, retries, cost tracking"]
        CFG["config.py<br/>settings from env/.env"]
    end

    subgraph Ext["External"]
        FF["ffmpeg / ffprobe<br/>system binaries"]
        OR[("OpenRouter API")]
        ENV[/".env<br/>OPENROUTER_API_KEY"/]
    end

    NB --> AUD & TR & SOAP & VAL & LLM & CFG
    CLI --> PIPE
    PIPE --> AUD & TR & SOAP & VAL & LLM & CFG
    AUD --> FF
    TR --> PR & LLM
    SOAP --> PR & SC & LLM
    VAL --> PR & SC & LLM
    LLM --> CFG
    LLM --> OR
    CFG --> ENV
```

| Module | Responsibility | Key functions |
|---|---|---|
| `config.py` | Load `.env`, resolve models, key, chunk size, output dir | `Settings.from_env()`, `load_dotenv()` |
| `llm.py` | One client for all model calls; JSON-schema mode; retries; token and cost tally | `LLMClient.complete()`, `complete_json()`, `UsageTracker` |
| `audio.py` | Measure duration, find pauses, plan cut points, export chunks | `split_audio()`, `detect_silences()`, `plan_cut_points()` |
| `transcribe.py` | Part A: transcribe chunks in order with context carry-over | `transcribe()`, `transcribe_chunk()` |
| `prompts.py` | Transcription, SOAP and validation prompts | constants |
| `schema.py` | Typed SOAP model and a flat, strict JSON Schema for the LLM | `SoapDocument`, `strict_json_schema()` |
| `soap.py` | Part B: generate SOAP; render Markdown | `generate_soap()`, `render_markdown()` |
| `validation.py` | Bonus: move Subjective items out of Objective; grounding check | `validate()` |
| `pipeline.py` | Run all stages and write every output file | `run()` |

The notebook and the CLI call the **same functions**, so there is one source of
truth for the logic. The notebook is generated by `tools/build_notebook.py`.

---

## 3. End-to-end flow

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant P as pipeline / notebook
    participant A as audio.py
    participant F as ffmpeg
    participant T as transcribe.py
    participant S as soap.py
    participant V as validation.py
    participant L as llm.py
    participant O as OpenRouter

    U->>P: run(sample_dictation.mp3)
    P->>A: split_audio(target=150s)
    A->>F: ffprobe duration
    A->>F: silencedetect
    A->>A: plan cut points at pauses
    A->>F: export chunk_00..05.mp3
    A-->>P: 6 AudioChunks

    loop each chunk, in order
        P->>T: transcribe_chunk(chunk, previous tail)
        T->>L: complete(system prompt + audio base64)
        L->>O: chat.completions (input_audio)
        O-->>L: text + usage/cost
        L-->>T: verbatim text
    end
    T-->>P: transcript (saved to transcript_raw.txt)

    P->>S: generate_soap(transcript)
    S->>L: complete_json(SOAP prompt, strict JSON schema)
    L->>O: chat.completions (response_format=json_schema)
    O-->>L: SoapDocument JSON
    S-->>P: SoapDocument (Pydantic-validated)

    P->>V: validate(soap, transcript)
    V->>V: rule check (regex)
    V->>L: complete_json(review Objective items)
    L->>O: chat.completions (format described in prompt)
    O-->>V: verdicts
    V->>V: move subjective items, grounding check
    V-->>P: corrected SOAP + report

    P->>P: render Markdown, write outputs and run_metadata.json
    P-->>U: soap_note.md / .json, cost
```

---

## 4. Part A: transcription

### 4.1 Why chunk the audio

A 13-minute recording in a single LLM request is more likely to come back
summarised or with skipped passages. Chunks of about 2.5 minutes keep the model
in verbatim mode. Cuts are snapped to natural pauses so that no word is split.

```mermaid
flowchart TD
    S([Start]) --> D["ffprobe: total duration"]
    D --> SD["ffmpeg silencedetect<br/>noise -35 dB, min 0.6 s<br/>→ pause midpoints"]
    SD --> L{"Remaining audio ><br/>target + 30 s?"}
    L -- No --> E["Last chunk = rest of audio"]
    L -- Yes --> I["ideal = last cut + 150 s"]
    I --> N{"Pause within<br/>±30 s of ideal?"}
    N -- Yes --> P["Cut at nearest pause"]
    N -- No --> H["Hard cut at ideal"]
    P --> L
    H --> L
    E --> X["Export each chunk<br/>mono, 16 kHz, 48 kbps MP3"]
    X --> R([Chunks])
```

On the sample file this gives **6 chunks**: five of about 150 s and a final
77 s chunk, all cut at pauses.

### 4.2 Transcribing with context carry-over

Chunks are transcribed **in order**. The last ~40 words of the previous chunk
are given to the model as context, so a sentence that straddles a cut stays
coherent and is not repeated.

```mermaid
flowchart LR
    C0["chunk 0"] --> T0["text 0"]
    T0 -- "last 40 words" --> C1["chunk 1 + context"]
    C1 --> T1["text 1"]
    T1 -- "last 40 words" --> C2["chunk 2 + context"]
    C2 --> T2["..."]
    T0 & T1 & T2 --> J["join → transcript_raw.txt"]
```

### 4.3 Transcription prompt rules

| Rule | Why |
|---|---|
| Verbatim: never summarise, paraphrase, reorder or skip | LLM-based ASR tends to "clean up"; the output is compared against a reference transcript |
| Correct medical spelling (drugs, anatomy, procedures) | Evaluation criterion: medical terminology accuracy |
| Clinical number formats (`120/80`, `5 mg`) | Standard documentation style |
| Keep disfluencies (um, uh, repeats) | A true verbatim record |
| Dictated punctuation ("period") applied as punctuation | Physicians often dictate formatting |
| `[inaudible]` for unclear words | Never guess silently |
| Output only the transcript | No commentary to strip afterwards |

`temperature = 0` for every call.

---

## 5. Part B: SOAP generation

```mermaid
flowchart LR
    T[/"transcript"/] --> PR["SOAP_SYSTEM prompt<br/>+ transcript"]
    SC["schema.py<br/>Pydantic → strict JSON Schema"] --> RF["response_format:<br/>json_schema, strict"]
    PR --> M["LLM"]
    RF --> M
    M --> J["JSON"]
    J --> PV{"Pydantic<br/>validation"}
    PV -- valid --> D[/"SoapDocument"/]
    PV -- invalid --> X["error raised<br/>(never silently accepted)"]
```

### 5.1 Prompt engineering

The SOAP prompt is the core of the work. It contains:

1. **A decision rule per section.** Subjective is what the patient reports.
   Objective is what the clinician observes or measures. Assessment is the
   clinician's diagnosis and reasoning. Plan is treatments, orders and follow-up.
2. **The commonly misfiled cases, spelled out:**
   - self-rated pain scores and the patient's account of medication response are
     **Subjective**, even though they are numbers or facts
   - results of **clinician-directed exam maneuvers** are **Objective** even when
     the patient voices the result, including virtual exams
   - "I suspect / may have" is **Assessment**, with that level of certainty kept
3. **Anti-hallucination rules:** use only the transcript, never add reasoning,
   keep the clinician's certainty ("may have" becomes "Suspected", not a
   confirmed diagnosis).
4. **A one-shot example:** the knee-pain example from the assignment brief.
5. **Evidence quotes:** every item must cite a verbatim quote, which makes
   grounding checkable.
6. **Conversation support:** the input may be a dictation or an unlabelled
   clinician-patient conversation; the model infers speakers from context.
7. **Multiple encounters:** one note per patient if several are dictated.

### 5.2 How the prompt evolved (measured on the sample)

| Version | Problem observed | Fix |
|---|---|---|
| v1 | The sample is a **virtual exam**: the patient palpates on instruction. All exam findings were filed under Subjective, leaving 2 Objective items | Rule: clinician-directed exam findings are Objective even if the patient voices them → 8–10 Objective items |
| v2 | "may have lateral epicondylitis" became a definite diagnosis; "normal exam findings" was invented | Rule: keep the clinician's certainty and stated reasons; add none → "Suspected lateral epicondylitis" |

---

## 6. Bonus: validation

Validation runs after generation and never trusts the generator to check itself.

```mermaid
flowchart TD
    IN[/"SoapDocument from Part B"/] --> LOOP["for each Objective item"]
    LOOP --> R["Rule layer (regex):<br/>reports, states, complains, denies,<br/>feels, rates, x/10, out of 10 ..."]
    LOOP --> LR["LLM review layer:<br/>narrow classifier, objective or subjective?"]
    R --> DEC{"LLM review on?"}
    LR --> DEC
    DEC -- "yes" --> Q1{"LLM says<br/>subjective?"}
    DEC -- "no (--rules-only)" --> Q2{"Rule hit?"}
    Q1 -- yes --> MOVE["Move item to Subjective<br/>log reason"]
    Q1 -- "no, but rule hit" --> KEEP["Keep in Objective<br/>log 'rule hit reviewed'"]
    Q1 -- "no" --> OK["Keep"]
    Q2 -- yes --> MOVE
    Q2 -- no --> OK
    MOVE & KEEP & OK --> G["Grounding check on ALL items:<br/>evidence quote, brackets and fillers dropped,<br/>each fragment scored by word 3-gram overlap,<br/>≥ 60% found in transcript?"]
    G -- no --> FLAG["Flag as possible hallucination"]
    G -- yes --> PASS["Grounded"]
    FLAG & PASS --> OUT[/"corrected SoapDocument<br/>+ validation_report.json"/]
```

**Why two layers?**

| Layer | Strength | Weakness |
|---|---|---|
| Rules | Fast, free, transparent, deterministic | Can't tell "patient states he fell" (subjective) from an exam finding the patient voiced (objective) |
| LLM review | Understands context | Costs a call; can be wrong, so its decisions are logged for audit |

The LLM review decides; rule hits it overrides are still logged. With
`--rules-only`, rules decide alone.

**Tested offline:** with two patient-reported items placed in Objective on
purpose and a fabricated "BP 140/90", the validator moved both items to
Subjective and flagged the blood pressure as ungrounded.

---

## 7. Data model

```mermaid
classDiagram
    class SoapDocument {
        notes: list~SoapNote~
    }
    class SoapNote {
        patient: PatientInfo
        encounter_summary: str
        subjective: list~SoapItem~
        objective: list~SoapItem~
        assessment: list~SoapItem~
        plan: list~SoapItem~
    }
    class PatientInfo {
        identifier: str
        age: str
        sex: str
    }
    class SoapItem {
        statement: str
        evidence: str
    }
    class ValidationVerdicts {
        verdicts: list~ObjectiveVerdict~
    }
    class ObjectiveVerdict {
        index: int
        category: str
        reason: str
    }
    SoapDocument "1" *-- "1..*" SoapNote
    SoapNote "1" *-- "1" PatientInfo
    SoapNote "1" *-- "0..*" SoapItem
    ValidationVerdicts "1" *-- "0..*" ObjectiveVerdict
```

- All models use `extra="forbid"` (`additionalProperties: false`), as required
  for strict structured output.
- `strict_json_schema()` inlines `$ref`/`$defs` and strips titles, because not
  every provider behind OpenRouter resolves references.
- Unknown values are empty strings or lists rather than optional fields, which
  keeps the schema strict-mode compatible.

---

## 8. Outputs

```mermaid
flowchart LR
    subgraph A["Part A"]
        T1["transcript_raw.txt"]
        T2["transcript_segments.json<br/>per-chunk text + times"]
    end
    subgraph B["Part B + Bonus"]
        S0["soap_note_raw.json<br/>before validation"]
        S1["soap_note.json<br/>final, with evidence"]
        S2["soap_note.md<br/>human-readable"]
        V1["validation_report.json<br/>moves, rule hits, ungrounded"]
    end
    M1["run_metadata.json<br/>models, tokens, cost"]
```

Keeping `soap_note_raw.json` next to `soap_note.json` makes the validator's
effect visible: you can diff them.

---

## 9. Configuration and secrets

```mermaid
flowchart LR
    E1[/".env (git-ignored, chmod 600)"/] --> LD["load_dotenv()<br/>real env vars win"]
    E2["shell environment"] --> LD
    LD --> ST["Settings (frozen dataclass)"]
    ST --> K["api_key"]
    ST --> M["transcription_model<br/>soap_model<br/>validation_model"]
    ST --> C["chunk_seconds, output_dir"]
```

| Variable | Default |
|---|---|
| `OPENROUTER_API_KEY` | required |
| `TRANSCRIPTION_MODEL` | `qwen/qwen3.8-omni-flash` |
| `SOAP_MODEL` | `qwen/qwen3.8-omni-flash` |
| `VALIDATION_MODEL` | `qwen/qwen3.8-omni-flash` |
| `CHUNK_SECONDS` | `150` |

The key is never hard-coded, printed or written to any output file.

---

## 10. Cost and model choice

`qwen/qwen3.8-omni-flash` is used for all three stages. It accepts audio, supports
structured output, and measured cheapest on the sample. Free models were rejected
because free endpoints may log prompts, which is unacceptable for patient data.

Measured cost of one full run on the 13m45s sample: **about $0.005**.

```mermaid
pie showData
    title Cost per run (USD x 10,000)
    "Transcription (6 chunks)" : 27
    "SOAP generation" : 20
    "Validation review" : 4
```

**How the model was chosen (measured, same audio and transcript):**

```mermaid
flowchart LR
    G1["gemini-2.5-flash-lite<br/>~$0.011 / run"] -->|"prompt fixes closed<br/>quality gaps"| G2["vs gemini-2.5-flash<br/>SOAP 4× cost, not needed"]
    G1 -->|"4× cheaper audio,<br/>better note"| Q["qwen3.8-omni-flash ✅<br/>~$0.005 / run"]
```

| Model | Transcription / chunk | SOAP + check | Full run |
|---|---|---|---|
| **qwen3.8-omni-flash** ✅ | **$0.00042** | $0.0024 | **~$0.005** |
| gemini-2.5-flash-lite | $0.00165 | $0.0020 | ~$0.011 |
| gemini-2.5-flash | n/a | $0.0084 (SOAP only) | n/a |

Qwen uses about 3.5× fewer tokens per second of audio, which is where the
saving comes from. Its trade-off is looser schema adherence; see Error handling.

---

## 11. Error handling

| Failure | Handling |
|---|---|
| Rate limit or 5xx from OpenRouter | SDK retries 3 times with exponential back-off; 300 s timeout |
| Empty model response | `RuntimeError` naming the step |
| JSON wrapped in code fences | Fences stripped before parsing |
| JSON in a known wrong shape (list without wrapper, wrapper inside a list, renamed key) | `coerce_root()` repairs it, then Pydantic validates |
| SOAP JSON still doesn't match the schema | One automatic retry, then Pydantic raises; never silently accepted |
| LLM review reply unusable | Falls back to the rule layer and logs a warning in the report and note |
| Missing key | Clear error explaining how to set up `.env` |
| `ffmpeg` missing | Clear error before any work starts |
| Re-running only Part B | `--reuse-transcript` skips re-transcription and its cost |

---

## 12. Scaling to production

The current design processes one file sequentially. A production version would
look like this:

```mermaid
flowchart LR
    U["Clinician app<br/>upload audio"] --> API["API gateway<br/>auth, PHI audit log"]
    API --> S3[("Encrypted object storage")]
    API --> Q[["Job queue<br/>SQS / Celery"]]
    Q --> W1["Transcription workers<br/>chunks in parallel"]
    W1 --> ASR["Private ASR<br/>Whisper on GPU<br/>or BAA-covered API"]
    W1 --> Q2[["SOAP queue"]]
    Q2 --> W2["SOAP + validation workers"]
    W2 --> LLMP["LLM provider<br/>zero data retention"]
    W2 --> CH{"Checks pass?"}
    CH -- yes --> DB[("Notes DB")]
    CH -- "no / low confidence" --> RG["Regenerate with feedback<br/>(LangGraph loop)"]
    RG --> W2
    RG -- "still failing" --> HR["Human review queue"]
    HR --> DB
    DB --> EHR["EHR integration<br/>FHIR"]
    W1 & W2 --> MON["Metrics: WER, cost,<br/>latency, moved items"]
```

| Concern | Approach |
|---|---|
| Throughput | Parallel chunk transcription (overlapping windows instead of sequential context); horizontal workers behind queues |
| Cost | OpenRouter `:batch` model variants (~50% cheaper) for non-urgent notes; cache by audio hash; route by difficulty |
| Quality loop | Failed validation triggers regeneration with the failure as feedback; persistent failures go to a human. This loop is where LangGraph earns its place |
| Accuracy tracking | WER against reference transcripts (`jiwer`); separate medical-term accuracy using a drug and anatomy lexicon |
| Privacy and compliance | Self-hosted ASR or a provider under a BAA with zero retention; PHI-free logs; encryption at rest and in transit; audit trail |
| Model portability | Already one config line per stage; a self-hosted OpenAI-compatible server (vLLM) only changes `base_url` |
