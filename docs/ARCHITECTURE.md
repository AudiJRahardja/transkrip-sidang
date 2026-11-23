# Architecture & Pipeline

This document explains how audio becomes a checked, summarized court record.

## 1. Big picture

```mermaid
flowchart LR
    subgraph Client["Browser (clerk's laptop)"]
        MIC[Microphone / court mixer] --> AW[Audio worklet<br/>16 kHz PCM]
        UI[Live transcript page<br/>edit · roles · summary · export]
    end

    subgraph Server["Local server (FastAPI)"]
        WS[WebSocket /ws/sessions/:id/live]
        PIPE[Live pipeline]
        API[REST API]
        DB[(SQLite)]
    end

    subgraph Models["Models (loaded once)"]
        VAD[Voice activity detection]
        ASR[Speech-to-text<br/>Whisper via faster-whisper]
        SPK[Speaker embeddings<br/>+ online clustering]
        SUM[Summarizer<br/>rules + extractive / local LLM]
    end

    AW -- binary audio frames --> WS --> PIPE
    PIPE --> VAD & ASR & SPK
    PIPE -- partial / final events --> WS -- JSON --> UI
    PIPE --> DB
    UI -- edits, roles --> API --> DB
    API --> SUM
    API -- .docx / .srt / .txt / .json --> UI
```

Everything runs on one machine. No audio leaves the court network unless someone configures a remote LLM.

## 2. The live pipeline, step by step

```mermaid
flowchart TD
    A[Audio chunk 0.5 s] --> B{VAD: speech?}
    B -- yes --> C[Append to ASR buffer]
    B -- silence ≥ 0.8 s after speech --> F[End of utterance]
    C --> D[Every 1 s: re-transcribe buffer]
    D --> E[LocalAgreement-2:<br/>commit words that 2 passes agree on]
    E -- committed + tentative words --> P[Send 'partial' event]
    F --> G[Commit remaining words]
    G --> H[Speaker embedding of utterance audio<br/>→ nearest speaker or new speaker]
    H --> I[Role suggestion from text cues]
    I --> J[Legal normalization<br/>numbers, Pasal, Rupiah, glossary]
    J --> K[Save utterance to SQLite]
    K --> L[Send 'final' event]
```

### 2.1 Audio input — `sidang/audio/`

- **Sources:** browser WebSocket (PCM16), local microphone (`sounddevice`, optional), or a file decoded by
  `ffmpeg` (any format → 16 kHz mono float32). A file can be played "as if live" for testing.
- **Chunking:** 0.5 s chunks. Whisper works on 16 kHz mono, so everything is converted once at the edge.

### 2.2 Voice activity detection — `sidang/audio/vad.py`

- `EnergyVAD`: no download, adaptive noise floor. Used in tests and on weak machines.
- `SileroVAD`: neural VAD, used when `torch` is installed.
- `UtteranceSegmenter` turns speech/silence per chunk into **utterance boundaries**: an utterance ends after
  `min_silence_ms` (default 800 ms) of silence. A boundary is a natural moment to finalize text and decide
  who spoke.

### 2.3 Streaming speech-to-text — `sidang/asr/`

Whisper is built for full sentences, not tiny chunks. We use the **LocalAgreement-2** policy:

1. Keep a growing audio buffer for the current utterance.
2. Every `step_s` (1 s) transcribe the *whole* buffer with word timestamps.
3. Compare with the previous pass. The longest common prefix of words is **committed** (it will not change).
   The rest is shown in grey as **tentative**.
4. When the buffer gets longer than `buffer_trim_s` (15 s), cut it at the last committed word so each pass
   stays fast.
5. At the end of the utterance, commit what is left.

Model settings that matter for court use:

| Setting | Value | Reason |
|---|---|---|
| `language` | `id` | Skip language detection; avoids switching to English/Malay. |
| `initial_prompt` / `hotwords` | Legal glossary (Majelis Hakim, Penuntut Umum, KUHAP, Pasal …) | Biases spelling of legal terms. |
| `condition_on_previous_text` | `False` | Prevents repeated-text loops. |
| `word_timestamps` | `True` | Needed for LocalAgreement and for linking text to audio. |
| `compute_type` | `float16` GPU / `int8` CPU | Speed. |

Engines implement one small interface (`ASREngine.transcribe(audio) -> list[Word]`), so the model can be
swapped (large-v3-turbo, Indonesian fine-tune, or the scripted fake engine used in tests).

### 2.4 Speakers and roles — `sidang/diarization/`

**Live (during the hearing):**
1. For each finished utterance compute a speaker embedding (a vector describing the voice).
2. Compare with known speakers by cosine similarity. Above `threshold` → same speaker (update its average);
   otherwise → new speaker.
3. Embedders: `SpectralEmbedder` (no download, for tests), `PyannoteEmbedder`
   (`pyannote/wespeaker-voxceleb-resnet34-LM`) for real use.

**Offline (after the hearing, optional):** run `pyannote/speaker-diarization-community-1` on the full
recording and relabel each utterance by maximum time overlap. More accurate, not real-time.

**Roles:** `RoleSuggester` scores each speaker using phrases typical for each role, for example:

| Role | Typical cues |
|---|---|
| Hakim Ketua | "sidang … dibuka", "terbuka untuk umum", "saudara terdakwa", "sidang ditunda" |
| Penuntut Umum | "kami penuntut umum", "surat dakwaan", "tuntutan" |
| Penasihat Hukum | "kami selaku penasihat hukum", "eksepsi", "pledoi", "keberatan, Yang Mulia" |
| Saksi | "demi Allah saya bersumpah", "saya melihat", "saya kenal dengan terdakwa" |
| Terdakwa | "saya menyesal", "saya mengakui" |

The suggestion is shown to the clerk; the clerk's choice always wins.

### 2.5 Legal text clean-up — `sidang/text/`

Runs on each final utterance; the raw model text is kept too (`raw_text`) for auditing.

| Rule | Example |
|---|---|
| Legal references → digits | "pasal tiga ratus empat puluh ayat satu" → "Pasal 340 ayat (1)" |
| Laws | "undang-undang nomor dua puluh tahun dua ribu dua puluh lima" → "Undang-Undang Nomor 20 Tahun 2025" |
| Money | "lima ratus juta rupiah" → "Rp500.000.000" |
| Glossary spelling | "penasehat hukum" → "Penasihat Hukum", "kuhap" → "KUHAP" |
| Fillers (optional) | "eee", "emm" removed when `remove_fillers = true` |

### 2.6 Summarization — `sidang/summarize/`

Two layers, so the summary is always checkable:

1. **Structured extraction (rules, offline):** agenda of the hearing (dakwaan, eksepsi, pemeriksaan saksi,
   tuntutan, pledoi, replik, duplik, putusan), speakers per role, every legal reference mentioned,
   decisions (e.g. "sidang ditunda"), next hearing date, and key statements per role.
2. **Narrative summary:**
   - `ExtractiveSummarizer`: TextRank over sentences, picks the most central ones (no model needed).
   - `LLMSummarizer`: any server with a `/v1/chat/completions` endpoint (Ollama, vLLM, LM Studio). The transcript is sent with
     line IDs; the model must answer in JSON and cite line IDs. Points citing non-existent lines are dropped.
     On any error it falls back to extractive.

Every summary point carries `sources: [utterance ids]` → the UI links it to the transcript.

### 2.7 Storage — `sidang/storage/db.py`

```mermaid
erDiagram
    SESSION ||--o{ UTTERANCE : has
    SESSION ||--o{ SPEAKER : has
    SESSION ||--o{ SUMMARY : has
    SESSION {
        int id
        text case_number
        text title
        text court
        text started_at
        text ended_at
        text status
        text metadata_json
    }
    UTTERANCE {
        int id
        int session_id
        real start
        real end
        text speaker
        text text
        text raw_text
        real confidence
        int edited
    }
    SPEAKER {
        int session_id
        text label
        text role
        text display_name
        text suggested_role
    }
    SUMMARY {
        int id
        int session_id
        text kind
        text created_at
        text content_json
    }
```

SQLite keeps setup to zero; the schema is plain SQL so moving to PostgreSQL is easy.

### 2.8 API — `sidang/api/server.py`

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/sessions` | Start a session (case number, court, title) |
| `GET` | `/api/sessions` / `/api/sessions/{id}` | List / detail |
| `GET` | `/api/sessions/{id}/utterances` | Transcript |
| `PATCH` | `/api/utterances/{id}` | Clerk edits text or speaker |
| `PUT` | `/api/sessions/{id}/speakers/{label}` | Set role / display name |
| `POST` | `/api/sessions/{id}/summary` | Build summary (`engine=structured|extractive|llm`) |
| `POST` | `/api/sessions/{id}/upload` | Transcribe a recorded file (offline mode) |
| `GET` | `/api/sessions/{id}/export?format=docx|txt|srt|json` | Download |
| `WS` | `/ws/sessions/{id}/live` | Send binary PCM16 16 kHz frames, receive events |

WebSocket events (server → browser):

```json
{"type": "partial", "committed": "Saudara saksi, apakah", "tentative": "saudara kenal", "start": 12.4}
{"type": "final", "utterance": {"id": 31, "start": 12.4, "end": 17.9, "speaker": "S1",
  "role": "Hakim Ketua", "text": "Saudara saksi, apakah Saudara kenal dengan terdakwa?"}}
{"type": "speaker", "label": "S3", "suggested_role": "Saksi", "confidence": 0.7}
```

## 3. Latency budget (GPU, large-v3-turbo)

| Step | Time |
|---|---|
| Browser → server frame | ~0.05 s |
| Wait for next ASR step | ≤ 1.0 s |
| ASR pass on ≤ 15 s buffer | 0.2–0.6 s |
| Agreement needs 2 passes | +1.0 s |
| **Committed text behind speech** | **~2–3 s** |
| End-of-utterance silence + speaker + normalization | 0.8 s + < 0.1 s |

On CPU, use `small` with `int8` and `step_s = 2`, or run in offline (upload) mode.

## 4. Repository layout

```
sidang/
  config.py            settings from config/default.toml + SIDANG_* env vars
  models.py            Word, Utterance, Session data classes
  audio/               sources (file, mic, bytes) + VAD + utterance segmenter
  asr/                 engine interface, faster-whisper engine, fake engine, LocalAgreement streaming
  diarization/         embedders, online clustering, pyannote offline pass, role suggestions
  text/                Indonesian number parser, legal normalization, glossary
  summarize/           structured extraction, extractive TextRank, LLM client
  pipeline.py          glues everything for one live session
  storage/             SQLite repository
  api/                 FastAPI app + WebSocket
  web/                 static browser UI
  export/              docx / txt / srt / json
  eval/                WER, CER, DER, ROUGE-L, legal-entity recall, MK risalah parser
scripts/               demo and evaluation command-line tools
tests/                 unit + end-to-end tests (run without downloading any model)
```

## 5. Design decisions

- **Every heavy model is optional.** Tests and the demo run with the fake ASR engine, energy VAD and spectral
  embedder, so anyone can clone and run `pytest` without a GPU or Hugging Face token.
- **Raw and cleaned text are both stored.** Normalization can be wrong; the raw model output stays available.
- **Summaries cite sources.** A legal summary that cannot be traced to the transcript is not shown.
- **Human decides.** Roles, edits and the final document are always the clerk's call.
