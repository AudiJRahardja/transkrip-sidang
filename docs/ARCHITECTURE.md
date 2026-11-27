# Architecture & Pipeline

This document explains how audio becomes a checked, summarized court record.

## 1. Big picture

Every model in this system is **designed, trained and evaluated by our group from random weights**
(lecturer's requirement: no external APIs and no ready-made models). Model code lives in `sidang/models/`,
training scripts in `train/`, model configs in `config/models/`.

```mermaid
flowchart LR
    subgraph Browser
        MIC[Mic / court mixer] --> AW[AudioWorklet → 16 kHz PCM]
        UI[Live transcript · roles · summary · export]
    end
    subgraph Server["FastAPI server (local machine)"]
        WS[WebSocket] --> PIPE[Live pipeline]
        PIPE --> DB[(SQLite)]
        API[REST API] --> DB
    end
    subgraph Own["Models trained by the group (sidang/models/)"]
        VAD[VAD: energy baseline / own tiny GRU]
        AM[Acoustic model: Conformer-CTC from scratch]
        DEC[CTC prefix beam search + own legal n-gram LM + hotwords]
        PUN[Punctuation & capitalization model]
        SPK[Speaker embedding model + clustering]
        ROLE[Role classifier]
        SUM[Extractive summary model + rules]
    end
    AW --> WS
    PIPE --> VAD --> AM --> DEC --> PUN
    PIPE --> SPK --> ROLE
    API --> SUM
    PIPE -- partial/final events --> UI
```

Everything runs on one machine. No audio or text leaves it.

### 1.1 Training pipelines (offline, on a local GPU or Kaggle/Colab)

```
DATA PREP     download → resample 16 kHz mono → normalize text (lowercase, numbers→words, strip punctuation)
              → filter (1–20 s, valid chars) → manifests (jsonl: path, duration, text, speaker)
ASR           manifests → features + SpecAugment + speed perturb → Conformer-CTC → checkpoint → greedy/beam WER
LM            legal + general Indonesian text → normalize same as ASR text → word n-gram (Kneser-Ney)
PUNCT         raw text with punctuation → strip → token labels (none , . ?) + capitalized? → BiLSTM tagger
SPEAKER       speaker-labelled segments → log-mel → TDNN + AAM-softmax → embeddings → EER on held-out pairs
ROLE          MK risalah turns (role headers = labels) + moot-court turns → TF-IDF + logistic regression
SUMMARY       IndoSum articles + summaries → greedy ROUGE oracle labels → sentence scorer (BiGRU) → ROUGE
```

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

### 2.1 Audio input: `sidang/audio/`

- **Sources:** browser WebSocket (PCM16), local microphone (`sounddevice`, optional), or a file decoded by
  `ffmpeg` (any format → 16 kHz mono float32). A file can be played "as if live" for testing.
- **Chunking:** 0.5 s chunks. Our models are trained on 16 kHz mono, so everything is converted once at the edge.

### 2.2 Voice activity detection: `sidang/audio/vad.py`

- `EnergyVAD`: no download, adaptive noise floor. Used in tests and on weak machines.
- Own tiny GRU VAD (2 layers, hidden 64, 40-dim log-mel → speech probability per 10 ms) is planned for
  Phase 15; it is only switched on if it beats the energy baseline (frame F1, end-of-turn timing).
- `UtteranceSegmenter` turns speech/silence per chunk into **utterance boundaries**: an utterance ends after
  `min_silence_ms` (default 800 ms) of silence. A boundary is a natural moment to finalize text and decide
  who spoke.

### 2.3 Streaming speech-to-text: `sidang/asr/`, `sidang/models/`

**Acoustic model (our own Conformer-CTC, Phase 11).**

| Item | Choice |
|---|---|
| Input | 80-dim log-mel (25 ms window, 10 ms hop), per-utterance mean/variance normalization |
| Augmentation (training) | SpecAugment (2 freq masks F=27, 2–10 time masks), speed perturbation 0.9/1.0/1.1, noise mixing |
| Front-end | 2× Conv2d stride 2 → 4× time subsampling (40 ms per output frame) |
| Encoder | Conformer blocks written by us: d_model 144, 12 blocks, 4 heads, FFN 576, conv kernel 15 (~8–10 M params) |
| Output units | Characters `a–z`, space, apostrophe, hyphen + CTC blank |
| Loss / optimizer | CTC; AdamW with warmup + cosine decay, grad clip 5, mixed precision |
| Word timestamps | From CTC spikes: first/last frame of each word's characters × 40 ms |

**Decoder (Phase 12).** Our own CTC prefix beam search (`sidang/asr/decoder.py`, beam 16) with a word 3-gram
language model (modified Kneser-Ney, our own implementation in `sidang/lm/ngram.py`, trained on MK hearing
transcripts, Wikipedia and our speech training text) and a bonus for legal hotwords (`sidang/text/glossary.py`)
and for case-specific names (`asr.hotwords`, later typed in by the clerk). The LM is applied when a word is
complete; a word the LM does not know gets a fixed penalty, and a half-spelled word that cannot become a known
word is penalized at once. The LM is stored as sorted arrays and opened memory-mapped, so several processes
share one copy. Greedy decoding stays available (`asr.decoder = "greedy"`).

**Real-time policy: LocalAgreement-2.** The model is not causal at first, so it runs on a growing buffer:

1. Keep a growing audio buffer for the current utterance.
2. Every `step_s` (1 s) transcribe the *whole* buffer with word timestamps.
3. Compare with the previous pass. The longest common prefix of words is **committed** (it will not change).
   The rest is shown in grey as **tentative**.
4. When the buffer gets longer than `buffer_trim_s` (15 s), cut it at the last committed word so each pass
   stays fast.
5. At the end of the utterance, commit what is left.

In Phase 13 the same model is trained with chunk attention masks so it can also run causally (lower latency).

Engines implement one small interface (`ASREngine.transcribe(audio, offset, prompt) -> list[Word]`). The
`prompt` is the recently committed text; our decoder may use it as language-model context. Available
engines: `CTCEngine` (our model) and the scripted fake engine used in tests and the demo.

### 2.4 Speakers and roles: `sidang/diarization/`

**Live (during the hearing):**
1. For each finished utterance compute a speaker embedding (a vector describing the voice).
2. Compare with known speakers by cosine similarity. Above `threshold` → same speaker (update its average);
   otherwise → new speaker.
3. Embedders: `SpectralEmbedder` (no training, baseline) and, from Phase 15, our own x-vector/TDNN
   speaker-embedding model (statistics pooling → 192-dim, AAM-softmax, trained on speaker-labelled MK
   segments and TITML-IDN).

**Offline (after the hearing, optional, Phase 15):** our own agglomerative clustering of all utterance
embeddings with a tuned threshold, then `relabel_by_overlap` gives each utterance its cluster label.
More accurate than the live pass, not real-time.

**Roles:** `RoleSuggester` scores each speaker using phrases typical for each role, for example:

| Role | Typical cues |
|---|---|
| Hakim Ketua | "sidang … dibuka", "terbuka untuk umum", "saudara terdakwa", "sidang ditunda" |
| Penuntut Umum | "kami penuntut umum", "surat dakwaan", "tuntutan" |
| Penasihat Hukum | "kami selaku penasihat hukum", "eksepsi", "pledoi", "keberatan, Yang Mulia" |
| Saksi | "demi Allah saya bersumpah", "saya melihat", "saya kenal dengan terdakwa" |
| Terdakwa | "saya menyesal", "saya mengakui" |

From Phase 16 these rules are combined with our own classifier (TF-IDF + logistic regression) trained
on MK Risalah turns, whose speaker headers give the role labels.

The suggestion is shown to the clerk; the clerk's choice always wins.

### 2.5 Legal text clean-up: `sidang/text/`

Runs on each final utterance; the raw model text is kept too (`raw_text`) for auditing.

| Rule | Example |
|---|---|
| Legal references → digits | "pasal tiga ratus empat puluh ayat satu" → "Pasal 340 ayat (1)" |
| Laws | "undang-undang nomor dua puluh tahun dua ribu dua puluh lima" → "Undang-Undang Nomor 20 Tahun 2025" |
| Money | "lima ratus juta rupiah" → "Rp500.000.000" |
| Glossary spelling | "penasehat hukum" → "Penasihat Hukum", "kuhap" → "KUHAP" |
| Fillers (optional) | "eee", "emm" removed when `remove_fillers = true` |

### 2.6 Summarization: `sidang/summarize/`

Two layers, so the summary is always checkable:

1. **Structured extraction (rules, offline):** agenda of the hearing (dakwaan, eksepsi, pemeriksaan saksi,
   tuntutan, pledoi, replik, duplik, putusan), speakers per role, every legal reference mentioned,
   decisions (e.g. "sidang ditunda"), next hearing date, and key statements per role.
2. **Overview (extractive only):**
   - TextRank over sentences (baseline, no training).
   - From Phase 16: our own sentence scorer (BiGRU over word embeddings + position + speaker role) trained on
     IndoSum with greedy-ROUGE oracle labels, fine-tuned on hand-summarized hearings.
   The overview only copies real transcript sentences, so it cannot invent facts.

Every summary point carries `sources: [utterance ids]` → the UI links it to the transcript.

### 2.7 Storage: `sidang/storage/db.py`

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

### 2.8 API: `sidang/api/server.py`

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/sessions` | Start a session (case number, court, title) |
| `GET` | `/api/sessions` / `/api/sessions/{id}` | List / detail |
| `GET` | `/api/sessions/{id}/utterances` | Transcript |
| `PATCH` | `/api/utterances/{id}` | Clerk edits text or speaker |
| `PUT` | `/api/sessions/{id}/speakers/{label}` | Set role / display name |
| `POST` | `/api/sessions/{id}/summary` | Build summary (`engine=structured|extractive`) |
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

## 3. Latency budget (target, GPU)

| Step | Time |
|---|---|
| Browser → server frame | ~0.05 s |
| Wait for next ASR step | ≤ 1.0 s |
| Acoustic model + decoder on ≤ 15 s buffer | ~0.05–0.3 s (small Conformer; beam search adds time) |
| Agreement needs 2 passes | +1.0 s |
| **Committed text behind speech** | **~2–3 s** |
| End-of-utterance silence + speaker + normalization | 0.8 s + < 0.1 s |

Measured values (RTF, latency) go in [RESULTS.md](RESULTS.md). On CPU use `step_s = 2` or offline (upload) mode.

## 4. Repository layout

```
sidang/
  config.py            settings from config/default.toml + SIDANG_* env vars
  models.py            Word, Utterance, Session data classes
  audio/               sources (file, mic, bytes) + VAD + utterance segmenter
  asr/                 engine interface, CTC engine, decoders, fake engine, LocalAgreement streaming
  models/              our neural networks (Conformer-CTC, ...), trained from random weights
  data/                dataset preparation, training-text normalizer, manifests, forced alignment
  features/            log-mel, SpecAugment, tokenizer, data loader
  diarization/         embedders, online clustering, offline relabelling, role suggestions
  text/                Indonesian number parser, legal normalization, glossary
  summarize/           structured extraction, extractive overview
  pipeline.py          glues everything for one live session
  storage/             SQLite repository
  api/                 FastAPI app + WebSocket
  web/                 static browser UI
  export/              docx / txt / srt / json
  eval/                WER, CER, DER, ROUGE-L, legal-entity recall, MK risalah parser
train/                 training scripts (run locally or from a thin Kaggle/Colab notebook)
config/models/         model and training configs (*.toml)
scripts/               demo and evaluation command-line tools
tests/                 unit + end-to-end tests (no downloads, no GPU, tiny random-weight models)
```

## 5. Design decisions

- **Own models only.** No pretrained weights, no `from_pretrained`, no `torch.hub`, no remote inference.
  PyTorch is used as a general library (layers, autograd, CTC loss); the architectures and training are ours.
- **Tests never download anything.** Tests and the demo run with the fake ASR engine, energy VAD, spectral
  embedder and tiny random-weight models, so anyone can clone and run `pytest` without a GPU.
- **Raw and cleaned text are both stored.** Normalization can be wrong; the raw model output stays available.
- **Summaries cite sources.** A legal summary that cannot be traced to the transcript is not shown.
- **Human decides.** Roles, edits and the final document are always the clerk's call.
