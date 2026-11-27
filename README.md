# Transkrip Sidang

**Real-time transcription, speaker labelling and summarization for Indonesian court hearings.**

Many hearing records in Indonesia are still typed by hand while people speak. This project listens to the
hearing, writes a live transcript with speaker roles (Hakim, Penuntut Umum, Penasihat Hukum, Saksi …),
cleans up legal wording ("pasal tiga ratus empat puluh" → "Pasal 340"), and produces a summary where every
point links back to the transcript line it came from. The output is a **draft** for the Panitera Pengganti
to check, not a replacement for the official Berita Acara Sidang.

**Every model is our own.** Following the course requirement, the system uses no external API and no
ready-made model (no Whisper, pyannote, Silero, wav2vec2, IndoBERT or LLM). The speech recognizer, language
model and the other models are written and trained by our group from random weights on public Indonesian data.

> Kelompok kami membuat tools speech recognition untuk mentranskripsi percakapan sidang hukum secara real
> time, lengkap dengan label pembicara dan ringkasan (summarization) dari seluruh percakapan.

## Documents

- [Project plan](docs/PLAN.md): problem, users, features, data, metrics, phases, risks, legal notes
- [Architecture & pipeline](docs/ARCHITECTURE.md): diagrams, each stage explained, API, latency budget
- [Evaluation guide](docs/EVALUATION.md): build the test set from MK hearings, score WER / DER / legal accuracy
- [Data card](docs/DATA.md): datasets, licences, preparation, splits
- [Results](docs/RESULTS.md): every training run and evaluation, one row per experiment

## Pipeline at a glance

```
Mic ─► Voice detection ─► Streaming speech-to-text ─► Speaker + role ─► Legal clean-up ─► Live transcript
                                                                                               │
                                     Export (.docx BAS draft) ◄── Summary ◄── Clerk edits ◄────┘
```

| Stage | Method (all trained by us) | Code |
|---|---|---|
| Voice detection | Energy VAD (own GRU VAD planned) | `sidang/audio/` |
| Speech-to-text | Own Conformer-CTC acoustic model + LocalAgreement-2 streaming | `sidang/models/`, `sidang/asr/` |
| Decoder | Own CTC prefix beam search + own legal 3-gram LM (Kneser-Ney) + hotwords; greedy as fallback | `sidang/asr/`, `sidang/lm/` |
| Speakers | Online voice clustering (spectral baseline; own speaker-embedding model in Phase 15) | `sidang/diarization/` |
| Roles | Suggestions from courtroom phrases (+ own classifier in Phase 16), confirmed by the clerk | `sidang/diarization/roles.py` |
| Legal clean-up | Pasal / ayat / UU / Rupiah / dates / glossary | `sidang/text/` |
| Summary | Rules + extractive overview (TextRank; own sentence scorer in Phase 16), every point cites its lines | `sidang/summarize/` |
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

## Training and running our own speech model

```bash
pip install -r requirements-ml.txt                 # torch, torchaudio, sounddevice (no pretrained weights)
```

```bash
python -m sidang.data.download --dataset commonvoice fleurs librivox       # raw audio + text (~3.8 GB)
python -m sidang.data.prepare  --dataset fleurs librivox commonvoice       # 16 kHz WAV + manifests
python train/asr.py --config config/models/asr_small.toml                 # train (resumes automatically)
python train/asr.py --config config/models/asr_small.toml --eval-only     --checkpoint checkpoints/asr/best.pt --manifests data/manifests/test_commonvoice.jsonl
```

Our own language model for the decoder (text only, no pretrained model):

```bash
python scripts/build_lm_corpus.py asr        # transcripts of the speech training data
python scripts/build_lm_corpus.py wiki       # Indonesian Wikipedia dump in ~/sidang-data/text/
python scripts/build_lm_corpus.py risalah    # MK hearing transcripts (list in ~/sidang-data/text/risalah_list.jsonl)
python train/lm.py --config config/models/lm_legal.toml                    # -> checkpoints/lm/legal_3gram
python scripts/tune_decoder.py --lm checkpoints/lm/legal_3gram             # greedy vs beam vs beam + LM
```

Details: [docs/DATA.md](docs/DATA.md) (data) and [docs/RESULTS.md](docs/RESULTS.md) (every run). On a free
Kaggle/Colab GPU use `notebooks/train_asr_kaggle.ipynb`, which only calls these scripts. Once a checkpoint exists:

```bash
python -m sidang                                                   # live web app at http://127.0.0.1:8000
python scripts/live_file.py hearing.wav --checkpoint checkpoints/asr/best.pt --realtime
python scripts/transcribe.py hearing.wav --checkpoint checkpoints/asr/best.pt   # transcript + summary + .docx
```

Microphone access in the browser needs `localhost` or HTTPS.

## Project layout

```
sidang/            the package (audio, asr, models, data, features, diarization, text, summarize, pipeline,
                   storage, api, web, export, eval)
train/             training scripts for our own models
scripts/           live_file.py, transcribe.py, evaluate.py
tests/             unit + end-to-end tests (fake engine, synthetic voices)
config/            default.toml (override with config/local.toml or SIDANG_* env vars)
docs/              plan, architecture, evaluation guide, data card, results
```

Not in Git (see `.gitignore`): `.env`, tokens, audio, datasets, transcripts, exports, databases, checkpoints and training runs.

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
| 8 | Requirement change: remove every pretrained model and API | ✅ |
| 9 | Data pipeline | ✅ |
| 10 | Features, tokenizer, data loader | ✅ |
| 11 | Own Conformer-CTC acoustic model + training | 🔄 code done, round-1 training running |
| 12 | Own decoder + legal language model | |
| 13 | Domain data round 2 + streaming | |
| 14 | Punctuation & capitalization model | |
| 15 | Own speaker model (+ optional VAD) | |
| 16 | Role and summary models | |
| 17 | Full evaluation, report, demo | |

## Legal and ethical use

- Recording a hearing requires the presiding judge's permission (PERMA 5/2020 jo. PERMA 6/2020, Pasal 4 ayat 6).
- Voices, names and case details are personal data (UU 27/2022 PDP). Keep everything on the local machine.
- Do not use for hearings closed to the public.
- Every export is a draft. The Panitera Pengganti remains responsible for the Berita Acara Sidang.

## License

MIT
