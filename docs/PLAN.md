# Project Plan — Transkrip Sidang

Real-time speech recognition, speaker labelling and summarization for Indonesian court hearings.

> **Kelompok kami** berencana membuat tools speech recognition untuk mentranskripsi secara real time
> percakapan sidang hukum, karena banyak transkripsi percakapan sidang masih dilakukan manual
> (diketik langsung). Project ini juga menambahkan fitur ringkasan (summarization) dari seluruh percakapan.

---

## 1. The problem

In an Indonesian criminal hearing the clerk (**Panitera Pengganti**) must write the
**Berita Acara Sidang (BAS)**, the official record of everything that happens in the hearing. Under the
new criminal procedure code (UU No. 20 Tahun 2025, *KUHAP baru*, Pasal 256 ayat 1) the clerk writes
the BAS and it must contain every event in the hearing that relates to the examination.

Today this is mostly done by hand:

| Pain point | What happens now |
|---|---|
| Typing speed | The clerk types or hand-writes while people speak, so long statements get shortened or lost. |
| Delay | The BAS is often finished hours or days later, from memory and handwritten notes. |
| Recordings unused | Many courts already record hearings (SEMA 4/2012 says the audio-visual recording is a *complement* to the BAS), but nobody has time to listen back. |
| Hard to review | A judge or lawyer who wants "what did witness 2 say about the money?" has to read pages of text. |

The Constitutional Court (Mahkamah Konstitusi) shows what a good result looks like: it publishes a
verbatim *Risalah Sidang* for every hearing, with the speaker's role and name, timestamps, and a link to
the original audio. Producing that by hand is expensive, so most first-instance courts don't.

## 2. What we are building

**A drafting assistant for the clerk, not a replacement.** The tool listens to the hearing, writes a
live transcript with speaker labels, and at any time can produce a structured summary. The clerk edits
and approves; the signed BAS stays the clerk's and the judge's responsibility. Court officials
themselves stress that a recording only supports the BAS and cannot replace it, so every output is
marked as a draft.

### 2.1 Users

| User | What they need |
|---|---|
| **Panitera Pengganti** (primary) | Live transcript they can correct, speaker roles, a BAS-shaped draft at the end. |
| **Hakim** (judge) | Quick summary of testimony; search "who said X". |
| **Penuntut Umum / Penasihat Hukum** | Copy of the transcript for their notes (if the court allows). |
| Researchers / law students | Moot-court (*peradilan semu*) transcripts for practice and study. |

### 2.2 Features

**MVP (must have)**

1. **Live transcription** in Bahasa Indonesia: words appear within ~2–3 seconds of being spoken.
2. **Speaker separation**: "Pembicara 1, 2, 3 …" detected automatically.
3. **Role labels**: the clerk assigns roles (Hakim Ketua, Hakim Anggota, Penuntut Umum, Penasihat Hukum,
   Terdakwa, Saksi, Ahli, Panitera). The system *suggests* roles from what people say
   (e.g. "sidang dinyatakan dibuka dan terbuka untuk umum" → Hakim Ketua).
4. **Legal text clean-up**: "pasal tiga ratus empat puluh ayat satu" → "Pasal 340 ayat (1)",
   "lima ratus juta rupiah" → "Rp500.000.000", correct spelling of legal terms (KUHAP, Penasihat Hukum …).
5. **Editing**: the clerk can fix any line and rename speakers while the hearing runs.
6. **Summary**: a structured summary (agenda, parties present, legal articles mentioned, key statements per
   role, decisions, next hearing date). **Every summary point links back to the transcript lines it came
   from**, so it can be checked.
7. **Export**: BAS-style draft (.docx), plain text, subtitles (.srt), JSON.
8. **Runs on-premise**: audio never has to leave the court's computer.

**Stretch goals**

- Rolling summary every N minutes during a long hearing.
- Upload a recording after the fact (offline mode, higher accuracy).
- Search across sessions ("all hearings where Pasal 2 UU Tipikor was mentioned").
- Speaker enrolment: record each participant saying one sentence at the start, so later speakers are
  matched by voice.
- Fine-tuning the speech model on court audio.

### 2.3 Out of scope

- Replacing the BAS or signing anything.
- Hearings closed to the public (cases on morality/sexual offences or with child defendants) unless the
  court explicitly asks for it.
- Live broadcasting or publishing hearings.
- Legal advice or judging "who is right".

## 3. How it works (short version)

```
Microphone ─► Voice detection ─► Streaming speech-to-text ─► Who is speaking? ─► Legal text clean-up
                                                                                         │
            Export (.docx BAS draft) ◄── Summary ◄── Clerk edits ◄── Live transcript ◄───┘
```

Full detail, diagrams and model choices: [ARCHITECTURE.md](ARCHITECTURE.md).

| Stage | Main choice | Why | Fallback |
|---|---|---|---|
| Speech-to-text | Whisper **large-v3-turbo** via *faster-whisper* | Strong multilingual accuracy, fast on GPU, word timestamps | Indonesian fine-tuned Whisper (e.g. `cahya/whisper-medium-id`), smaller model on CPU |
| Real-time policy | **LocalAgreement-2** (from *Whisper-Streaming*, Macháček et al. 2023) | Only "commits" words that two consecutive passes agree on, so text doesn't flicker | Fixed 5-second chunks |
| Voice detection | Silero VAD | Small, accurate, stops the model hallucinating on silence | Energy-based VAD (built in, no download) |
| Speaker separation | Online clustering of voice embeddings during the hearing; **pyannote `speaker-diarization-community-1`** after the hearing for a clean pass | Live labels now, better labels at the end | Manual labelling |
| Summary | Structured rule-based extraction + extractive summary (no internet needed); optional local LLM through a /v1/chat/completions server (e.g. Ollama) | Works offline and is checkable; LLM gives more natural text | Extractive only |

## 4. Data and evaluation

### 4.1 Data sources

| Source | Use | Notes |
|---|---|---|
| **MK Risalah Sidang + audio** (mkri.id) | Main test set: real Indonesian legal speech with a verbatim reference and speaker roles | Public. Risalah format: `1. KETUA: SUHARTOYO [00:44]` followed by the speech. Parser in `sidang/eval/risalah.py`. |
| Common Voice (id), FLEURS (id_id) | General Indonesian accuracy baseline | Read speech, cleaner than a courtroom. |
| **Moot court recordings** (*peradilan semu*) at campus | Realistic first-instance trial flow (dakwaan, saksi, tuntutan) | Record **with written consent** of every participant. |
| Self-made legal sentences | Unit tests for number/legal-term normalization | Hand-written. |

### 4.2 Metrics

| What | Metric | Target (MVP) |
|---|---|---|
| Transcript accuracy | **WER**, **CER** vs. reference | WER ≤ 20% on MK audio (clean room mic) |
| Legal accuracy | **Legal-entity recall**: share of `Pasal …`, `UU Nomor …`, money amounts, case numbers that appear correctly | ≥ 90% |
| Speaker labels | **DER** (diarization error rate) | ≤ 25% live, ≤ 15% after offline pass |
| Speed | Latency from speech to committed text; real-time factor (RTF) | Committed text ≤ 3 s behind; RTF < 0.5 on GPU |
| Summary | ROUGE-L vs. a human-written summary + **human rating** (1–5) by law students on correctness, coverage, usefulness | Avg. ≥ 3.5 / 5, **0 invented facts** |

The 0-invented-facts rule is checked by following each summary point's source link back to the transcript.

## 5. Phases (one Git commit per phase)

| Phase | Deliverable | Done when |
|---|---|---|
| **0. Plan & skeleton** | This plan, architecture, repo layout, config, `.gitignore` | Docs reviewed by the whole group |
| **1. Audio input & voice detection** | Read mic / file / browser audio as 16 kHz mono; detect speech vs. silence | Unit tests pass on synthetic audio |
| **2. Streaming speech-to-text** | Engine wrapper + LocalAgreement streaming; legal word hints for the model | Simulated live run on a file prints stable text |
| **3. Speakers & roles** | Online speaker clustering, offline pyannote pass, role suggestions | Synthetic two-speaker test separates speakers |
| **4. Legal text clean-up** | Numbers → digits for Pasal/ayat/UU/Rupiah, glossary spelling fixes | Normalization tests pass |
| **5. Summarization** | Structured summary with source links, extractive summary, optional LLM | Summary of demo hearing has every point traceable |
| **6. App: API, storage, live web page** | FastAPI server, WebSocket live stream, SQLite, browser UI | Speak into the browser and see the transcript live |
| **7. Export & evaluation** | BAS draft .docx/.srt/.txt/.json, WER/CER/DER/ROUGE tools, MK risalah parser, CI | Evaluation report on at least 3 MK hearings |

### Suggested timeline (adjust to the semester calendar)

| Week | Work |
|---|---|
| 1 | Phase 0–1. Everyone installs the environment; collect 3–5 MK hearings (audio + risalah). |
| 2–3 | Phase 2. Compare `large-v3-turbo` vs. Indonesian fine-tuned model on MK audio (first WER table). |
| 4 | Phase 3. Diarization; record a moot-court session with consent. |
| 5 | Phase 4. Normalization rules driven by real errors seen in weeks 2–3. |
| 6–7 | Phase 5. Summary; law-student rating rubric. |
| 8–9 | Phase 6. Live web app; test in a mock hearing. |
| 10 | Phase 7. Full evaluation, report, demo video. |

### Suggested team split (for 4–5 people)

| Role | Owns |
|---|---|
| Audio & ASR | Phases 1–2, model comparison, latency |
| Speakers | Phase 3, DER evaluation |
| Language & summary | Phases 4–5, legal glossary, human rating |
| App | Phase 6, web UI, export |
| Evaluation & report | Data collection, Phase 7, slides, consent forms |

## 6. Risks and how we handle them

| Risk | Impact | Mitigation |
|---|---|---|
| Courtroom audio is noisy, far from the mic, people talk over each other | High WER | Use the court's own mic/mixer output if possible; VAD; offline re-transcription pass; report WER per condition |
| Model hallucinates text during silence or noise | Fake words in a legal record | VAD gating, `condition_on_previous_text=False`, highlight low-confidence words for the clerk |
| Legal terms and names mis-recognised | Wrong Pasal = serious error | Glossary prompt/hotwords, normalization rules, legal-entity recall metric, clerk review |
| Summary invents facts | Misleading record | Structured extraction first; LLM must cite line IDs; uncited points are dropped; "DRAF" watermark |
| No GPU available | Too slow for real time | `small`/`medium` model on CPU with int8; offline mode for full accuracy |
| Speaker labels wrong when voices are similar | Confused BAS | Clerk can fix labels; enrolment stretch goal; offline pyannote pass |
| Regional languages/dialects mixed in (Jawa, Sunda …) | Lower accuracy | Note in the report; out of MVP scope |

## 7. Legal and ethical notes

- **Permission to record.** PERMA No. 5 Tahun 2020 (as amended by PERMA 6/2020), Pasal 4 ayat (6): taking
  photos, audio or audio-visual recordings requires permission from the judge / presiding judge before the
  hearing starts. Our tests use public MK recordings and moot courts with consent only.
- **Personal data.** Voices, names and case details are personal data under UU No. 27 Tahun 2022 (PDP).
  Default deployment is fully local; recordings, databases and exports are **excluded from Git**
  (see `.gitignore`).
- **Closed hearings.** Not used for hearings closed to the public.
- **Human in the loop.** Every export is labelled as a draft that the Panitera Pengganti must check.

## 8. References

- UU No. 20 Tahun 2025 tentang Kitab Undang-Undang Hukum Acara Pidana (Pasal 256 — Berita Acara Sidang).
- PERMA No. 5 Tahun 2020 jo. PERMA No. 6 Tahun 2020 tentang Protokol Persidangan dan Keamanan dalam Lingkungan Pengadilan.
- SEMA No. 4 Tahun 2012 tentang Perekaman Proses Persidangan.
- Macháček, Dabre, Bojar (2023). *Turning Whisper into Real-Time Transcription System.* IJCNLP-AACL demo.
- Radford et al. (2023). *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper).
- pyannote.audio 4.0 / `speaker-diarization-community-1`.
- Mahkamah Konstitusi RI — Risalah Sidang archive, https://www.mkri.id/perkara/persidangan/risalah
