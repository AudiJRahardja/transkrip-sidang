# Transkrip Sidang

**Real-time transcription, speaker labelling and summarization for Indonesian court hearings.**

Many hearing records in Indonesia are still typed by hand while people speak. This project listens to the
hearing, writes a live transcript with speaker roles (Hakim, Penuntut Umum, Penasihat Hukum, Saksi …),
cleans up legal wording ("pasal tiga ratus empat puluh" → "Pasal 340"), and produces a summary where every
point links back to the transcript line it came from. The output is a **draft** for the Panitera Pengganti
to check, not a replacement for the official Berita Acara Sidang.

> Kelompok kami membuat tools speech recognition untuk mentranskripsi percakapan sidang hukum secara real
> time, lengkap dengan label pembicara dan ringkasan (summarization) dari seluruh percakapan.

## Documents

- [Project plan](docs/PLAN.md): problem, users, features, data, metrics, phases, risks, legal notes
- [Architecture & pipeline](docs/ARCHITECTURE.md): diagrams, each stage explained, API, latency budget
- [Evaluation guide](docs/EVALUATION.md): build the test set from MK hearings, score WER / DER / legal accuracy

## Pipeline at a glance

```
Mic ─► Voice detection ─► Streaming speech-to-text ─► Speaker + role ─► Legal clean-up ─► Live transcript
                                                                                               │
                                     Export (.docx BAS draft) ◄── Summary ◄── Clerk edits ◄────┘
```

| Stage | Default | Code |
|---|---|---|
| Voice detection | Energy VAD (Silero optional) | `sidang/audio/` |
| Speech-to-text | Whisper large-v3-turbo via faster-whisper + LocalAgreement-2 streaming | `sidang/asr/` |
| Speakers | Online voice clustering, pyannote community-1 after the hearing | `sidang/diarization/` |
| Roles | Suggestions from courtroom phrases, confirmed by the clerk | `sidang/diarization/roles.py` |
| Legal clean-up | Pasal / ayat / UU / Rupiah / dates / glossary | `sidang/text/` |
| Summary | Rules + TextRank, optional local language model with cited sources | `sidang/summarize/` |
| App | FastAPI + WebSocket + SQLite + browser page | `sidang/api/`, `sidang/web/` |
| Export & evaluation | .docx / .txt / .srt / .json; WER, CER, DER, legal recall, ROUGE-L | `sidang/export/`, `sidang/eval/` |

## Quick start (demo, no model needed)

```bash
git clone <this repo> && cd transkrip-sidang
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m sidang --demo          # open http://127.0.0.1:8000 and click "Jalankan demo"
pytest -q                        # all tests run without a GPU or downloads
```

The demo plays a short **fictional** hearing through the whole system: live text, speaker labels, role
suggestions, summary with source links and .docx export.

## Running with the real speech model

```bash
sudo apt install ffmpeg           # or: brew install ffmpeg / winget install ffmpeg
pip install -r requirements-ml.txt
cp .env.example .env              # fill in HF_TOKEN if you use pyannote
```

| Machine | Settings |
|---|---|
| NVIDIA GPU (≥ 6 GB) | default: `large-v3-turbo`, `float16` |
| CPU only | `SIDANG_ASR__MODEL=small SIDANG_ASR__DEVICE=cpu SIDANG_ASR__STEP_S=2` |

```bash
python -m sidang                                     # live web app at http://127.0.0.1:8000
python scripts/live_file.py hearing.mp3 --realtime   # play a recording as if live, in the terminal
python scripts/transcribe.py hearing.mp3 --pyannote  # offline: transcript + summary + .docx in exports/
```

Real speaker embeddings: set `SIDANG_DIARIZATION__EMBEDDER=pyannote` (accept the model terms on
Hugging Face for `pyannote/wespeaker-voxceleb-resnet34-LM` and `pyannote/speaker-diarization-community-1`
first) and lower `SIDANG_DIARIZATION__THRESHOLD` to about 0.5. Microphone access in the browser needs
`localhost` or HTTPS.

### Optional: language model summary (local)

```bash
ollama pull qwen2.5:7b-instruct      # any instruction model with decent Indonesian
python -m sidang                     # choose "Model bahasa (lokal)" in the summary panel
```

Any server with the standard `/v1/chat/completions` API works (Ollama, vLLM, LM Studio) (`SIDANG_SUMMARIZE__LLM_BASE_URL`). Points that don't cite a real
transcript line are dropped; if the server is down, the extractive summary is used.

## Project layout

```
sidang/            the package (audio, asr, diarization, text, summarize, pipeline, storage, api, web, export, eval)
scripts/           live_file.py, transcribe.py, evaluate.py
tests/             unit + end-to-end tests (fake engine, synthetic voices)
config/            default.toml (override with config/local.toml or SIDANG_* env vars)
docs/              plan, architecture, evaluation guide
```

Not in Git (see `.gitignore`): `.env`, tokens, court audio, transcripts, exports, databases and model files.

## Status

| Phase | What | Status |
|---|---|---|
| 0 | Plan, architecture, repo skeleton | ✅ |
| 1 | Audio input & voice detection | ✅ |
| 2 | Streaming speech-to-text | ✅ |
| 3 | Speakers & roles | ✅ |
| 4 | Legal text clean-up | ✅ |
| 5 | Summarization | ✅ |
| 6 | API, storage, live web page | ✅ |
| 7 | Export & evaluation | ✅ |

Next: run the evaluation on MK hearings and a moot-court recording (see [EVALUATION.md](docs/EVALUATION.md)).

## Legal and ethical use

- Recording a hearing requires the presiding judge's permission (PERMA 5/2020 jo. PERMA 6/2020, Pasal 4 ayat 6).
- Voices, names and case details are personal data (UU 27/2022 PDP). Keep everything on the local machine.
- Do not use for hearings closed to the public.
- Every export is a draft. The Panitera Pengganti remains responsible for the Berita Acara Sidang.

## License

MIT
