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
- Streaming (causal) version of our acoustic model for lower latency.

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

**Requirement from the lecturer:** no external APIs and no ready-made ("finished") models for the core work.
Whisper, pyannote, Silero, wav2vec2/XLS-R, IndoBERT and any LLM are **not used**, neither online nor
downloaded. Every model below is **designed, trained and evaluated by our group from random weights**, on
public Indonesian data. Full detail, diagrams and model choices: [ARCHITECTURE.md](ARCHITECTURE.md).

| Stage | Our own model / method | Baseline it must beat |
|---|---|---|
| Voice detection | Energy VAD (rule); optional tiny GRU VAD trained by us (Phase 15) | Energy VAD |
| Speech-to-text (acoustic model) | **Conformer-CTC written by us**, ~8–10 M parameters, characters as output units, trained from scratch (Phase 11) | — (first baseline = greedy decoding) |
| Decoder | **CTC prefix beam search written by us** + our own Kneser-Ney word n-gram LM on legal + general Indonesian text + legal hotword bonus (Phase 12) | Greedy decoding |
| Real-time policy | **LocalAgreement-2** (Macháček et al. 2023): commit only words that two consecutive passes agree on | Fixed chunks |
| Punctuation & capitals | BiLSTM tagger trained by us (Phase 14) | Rule-based sentence capitalization |
| Speakers | Own x-vector/TDNN speaker-embedding model (AAM-softmax) + online clustering live, own agglomerative clustering after the hearing (Phase 15) | `SpectralEmbedder` |
| Roles | Rules + own TF-IDF / logistic-regression classifier trained on MK Risalah turns (Phase 16) | Rule-based `RoleSuggester` |
| Summary | Structured rules + own extractive sentence scorer (BiGRU) trained on IndoSum (Phase 16). Extractive only, every point cites its source lines | TextRank |

### 3.1 Questions to confirm with the lecturer

The plan assumes the answers in *italics*. Write the lecturer's answers here when we have them.

| # | Question | Assumed | Answer |
|---|---|---|---|
| 1 | May we use PyTorch/torchaudio building blocks (e.g. `nn.Linear`, `nn.MultiheadAttention`, `torchaudio.transforms.MelSpectrogram`, `nn.CTCLoss`), or must layers be written from scratch? | *Building blocks allowed; the model architecture (Conformer block, subsampling, decoder) is our own code* | |
| 2 | May we use public datasets such as Common Voice, FLEURS, LibriVox-Indonesia and TITML-IDN? | *Yes (raw audio + text only), cited in the report* | |
| 3 | Is fine-tuning a pretrained checkpoint allowed at all? | *No* | |
| 4 | Is a tool like KenLM (n-gram LM builder trained on our own text) allowed, or must the LM be our own code? | *Our own Python n-gram; KenLM only as an optional speed-up* | |

## 4. Data and evaluation

### 4.1 Data sources

Details, licences and statistics: [DATA.md](DATA.md).

| Source | Use | Notes |
|---|---|---|
| Common Voice 17 Indonesian | ASR train / dev / test | CC0, read speech, many speakers |
| FLEURS `id_id` | ASR train + out-of-domain test | CC-BY 4.0, read Wikipedia sentences |
| LibriVox-Indonesia | ASR train | Public-domain audiobooks |
| TITML-IDN | ASR train, speaker model | Research use only, on request |
| **MK Risalah Sidang + audio** (mkri.id) | Legal-domain ASR training (after forced alignment), **legal test set**, speaker and role models, LM text | Public. 3–5 hearings are kept strictly for testing |
| Court decisions (Direktori Putusan MA), Wikipedia id | Language model, punctuation model | Text only |
| IndoSum | Summary model | News summarization dataset |
| **Moot court recordings** (*peradilan semu*) | Criminal-trial test set, role classifier | Record **with written consent** of every participant |

### 4.2 Metrics

| What | Metric | Target |
|---|---|---|
| Transcript accuracy | **WER**, **CER**; ablation greedy vs. beam vs. beam+LM vs. +hotwords | Set after the first baseline (Phase 11); beam+LM must clearly beat greedy on MK test |
| Legal accuracy | **Legal-entity recall**: share of `Pasal …`, `UU Nomor …`, money amounts, case numbers that appear correctly | Report; improve with LM + hotwords |
| Punctuation | F1 per mark | Report |
| Speaker labels | **EER** (embedding), **DER** (pipeline) | Better than spectral baseline |
| Roles | macro-F1 | Better than rule baseline |
| Speed | Latency to committed text; real-time factor (RTF) | Committed text ≤ 3 s behind; RTF < 0.5 on GPU |
| Summary | ROUGE vs. TextRank + **human rating** (1–5) | **0 unsupported points** |

A model trained from scratch on ~50 h of speech will be far less accurate than large pretrained models. The
value of the project is the full pipeline, the legal-domain adaptation (LM, normalization, hotwords) and a
careful evaluation of what each component contributes. All results go in [RESULTS.md](RESULTS.md).

## 5. Phases (one Git commit per phase)

| Phase | Deliverable | Status |
|---|---|---|
| **0. Plan & skeleton** | Plan, architecture, repo layout, config, `.gitignore` | ✅ |
| **1. Audio input & voice detection** | Mic / file / browser audio as 16 kHz mono; energy VAD | ✅ |
| **2. Streaming speech-to-text** | Engine interface + LocalAgreement streaming | ✅ |
| **3. Speakers & roles** | Online speaker clustering, role suggestions | ✅ |
| **4. Legal text clean-up** | Numbers → digits for Pasal/ayat/UU/Rupiah, glossary | ✅ |
| **5. Summarization** | Structured summary with source links, TextRank overview | ✅ |
| **6. App** | FastAPI, WebSocket, SQLite, browser UI | ✅ |
| **7. Export & evaluation** | .docx/.srt/.txt/.json, WER/CER/DER/ROUGE, MK risalah parser, CI | ✅ |
| **8. Requirement change** | Remove every pretrained model and API; docs updated to the own-model plan | ✅ |
| **9. Data pipeline** | Prep scripts per dataset, training-text normalizer, manifests, alignment module, `DATA.md` | ✅ |
| **10. Features & loader** | Log-mel, SpecAugment, speed perturb, noise mixing, char tokenizer, bucketed loader | ✅ |
| **11. Acoustic model** | Own Conformer-CTC, training script, greedy decoder, CTC timestamps, `CTCEngine` | 🔄 training |
| **12. Decoder + legal LM** | Own Kneser-Ney n-gram, CTC prefix beam search + LM + hotwords, α/β tuning | |
| **13. Domain data + streaming** | Forced alignment of MK hearings → round-2 training; chunk-masked streaming; live app | |
| **14. Punctuation** | BiLSTM punctuation & capitalization tagger | |
| **15. Speakers (+ VAD)** | Own speaker-embedding model, offline agglomerative clustering, optional GRU VAD | |
| **16. Roles & summary** | Role classifier on Risalah turns; extractive summary model on IndoSum | |
| **17. Evaluation & demo** | `RESULTS.md` complete, error analysis, final README, demo | |

### Suggested timeline (compress to fit the semester deadline)

| Week | Phases |
|---|---|
| 1 | 8, 9 (start downloads early, they are slow) |
| 2 | 10, 11 (first training run starts by end of week) |
| 3 | 11 (round-1 model), 12 |
| 4 | 13 (alignment + round 2 training) |
| 5 | 13 (streaming in app), 14 |
| 6 | 15 |
| 7 | 16 |
| 8 | 17, buffer |

### Suggested team split (for 4–5 people)

| Role | Owns |
|---|---|
| Data | Phase 9, alignment, data card, consent forms for moot court |
| Acoustic model | Phases 10, 11, 13 (training runs, GPU quota planning) |
| Decoder & language | Phases 12, 14 (n-gram LM, beam search, punctuation) |
| Speakers & roles | Phases 15, 16 (role part) |
| App, summary & evaluation | Phase 16 (summary part), 17, web demo, report |

## 6. Risks and how we handle them

| Risk | Mitigation |
|---|---|
| Too little data for from-scratch ASR | Strong augmentation, small model, LM trained on large legal text, domain data from MK alignment, report honestly |
| Training sessions cut off (Kaggle/Colab) | Resume from checkpoint; save often |
| MK audio and Risalah do not match exactly (Risalah is lightly edited) | Alignment score filter; CER threshold per segment |
| Test leakage | Fix MK test hearings in Phase 9; exclude their text from LM and punctuation data |
| Courtroom noise, overlapping speech | Noise augmentation; VAD; clerk edits; report WER per condition |
| Wrong legal numbers / articles | LM + hotwords + normalization rules; legal-entity recall metric |
| Summary unsupported points | Extractive only (sentences copied from the transcript) + source ids |
| Regional languages/dialects mixed in (Jawa, Sunda …) | Note in the report; out of scope |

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
- Gulati et al. (2020). *Conformer: Convolution-augmented Transformer for Speech Recognition.* Interspeech.
- Graves et al. (2006). *Connectionist Temporal Classification.* ICML.
- Park et al. (2019). *SpecAugment.* Interspeech.
- Chen & Goodman (1999). *An empirical study of smoothing techniques for language modeling* (modified Kneser-Ney).
- Snyder et al. (2018). *X-vectors: Robust DNN embeddings for speaker recognition.* ICASSP.
- Macháček, Dabre, Bojar (2023). *Turning Whisper into Real-Time Transcription System.* IJCNLP-AACL demo
  (source of the LocalAgreement-2 policy; we use the policy only, not the model).
- Ardila et al. (2020). *Common Voice.* LREC. Conneau et al. (2022). *FLEURS.* Kurniawan & Louvan (2018). *IndoSum.*
- Mahkamah Konstitusi RI — Risalah Sidang archive, https://www.mkri.id/perkara/persidangan/risalah
