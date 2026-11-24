# Data card

All data lives in `data/` and is **never committed** (see `.gitignore`). Only raw audio + text are used:
no model, checkpoint or embedding is downloaded from anywhere.

## 1. Datasets

| Dataset | Use | Licence / terms | Source | Speakers |
|---|---|---|---|---|
| **Common Voice 17.0, Indonesian** (Ardila et al., 2020) | train / dev / test | CC0. Terms: do not try to identify speakers | Official: Mozilla Data Collective. Our download script uses the public CC0 mirror `fsicoli/common_voice_17_0` on Hugging Face (audio + TSV only) | crowd, many |
| Common Voice 17.0 "other" (not yet validated clips) | train only | CC0 | same | crowd |
| **FLEURS `id_id`** (Conneau et al., 2022) | train / dev / test | CC-BY 4.0 | `google/fleurs` on Hugging Face (TSV + audio tar) | ~3 per sentence, ids not published |
| **LibriVox-Indonesia** (Indonesian part) | train / test | Public domain (LibriVox) | `indonesian-nlp/librivox-indonesia` on Hugging Face | few audiobook readers |
| **YODAS `id000`** (Li et al., 2023), round 2 | train only | CC BY 3.0 (only Creative-Commons YouTube videos) | `espnet/yodas` on Hugging Face (16 kHz WAV segments + uploaded captions) | many YouTube channels (video id used as speaker) |
| TITML-IDN (Lestari et al., 2006) | planned: train, speaker model | research use only, on request | NII Japan | 20 |
| MK hearings (audio + Risalah Sidang) | planned: legal-domain train (after alignment) + **test**, speakers, roles, LM | public records, cite mkri.id | mkri.id | many |
| Moot court recordings | planned: criminal-trial test set | **signed consent** of every participant | own recordings | group + volunteers |
| Court decisions, Wikipedia id | planned: LM and punctuation text | public | putusan3.mahkamahagung.go.id, dumps.wikimedia.org | - |

Notes:
- **LibriVox-Indonesia is in pre-1972 spelling** ("djam poekoel doea"). The prep script detects such books
  (many words with *oe/dj/tj*) and converts them to modern EYD spelling (`tj→c, dj→j, j→y, oe→u, ch→kh`).
  Most of it is one 19th-century novel read by few readers; some foreign names remain. Its test split is
  reported but is not our main metric.
- **No sentence of any dev/test set is trained on.** Common Voice records each sentence many times, and
  most "other" (not yet validated) clips read a dev or test sentence (27,190 of 29,508). The official test
  split is kept as is. The dev split is reduced to 600 randomly chosen sentences (fixed seed) for model
  selection; the clips of the remaining dev sentences, and the "other" clips whose sentence is in neither
  the reduced dev nor the test set, become training data. "Other" clips with more down- than up-votes are
  dropped. A final check removes any training sentence that appears in any dev/test manifest.
- **YODAS captions are uploaded by the video owners, not checked by YODAS.** Some were clearly made with a
  captioning tool (e.g. a "hai" at the start of segments that nobody says), and segment edges follow caption
  timing, not speech. `sidang/data/yodas.py` therefore transcribes every segment with **our own round-1
  model** and keeps it only if the caption and our transcript differ by at most 35 % of characters (CER).
  Our model is weaker than the captions on spontaneous speech, so this mostly removes wrong or misaligned
  captions and segments with music. Leading "hai" words that our model does not hear are removed. No outside
  model is used for filtering or labelling. Only shards 0–39 of 143 (~400 h raw) are used so far.
  Note that the captioning tools some uploaders used may themselves be speech recognizers; we do not know
  which captions those are. Round 2 is therefore reported next to round 1 (which uses no YouTube data).
- Common Voice terms forbid identifying speakers, so its speaker ids are used only to count speakers and must
  not be used for the speaker-recognition model (Phase 15).

## 2. Preparation

```bash
pip install -r requirements-ml.txt
python -m sidang.data.download --dataset commonvoice fleurs librivox          # ~3.8 GB into data/raw/
python -m sidang.data.prepare  --dataset fleurs librivox commonvoice --workers 8
python -m sidang.data.yodas --shards 0-39   # round 2: ~40 GB download, scored with checkpoints/asr/best.pt
```

What `prepare` does (code in `sidang/data/`):

1. extracts the archives once (`data/raw/<name>/extracted/`, safe extraction filter);
2. decodes every clip and writes **16 kHz mono 16-bit WAV** to `data/audio/<dataset>/<split>/` (MP3 is never
   decoded during training);
3. normalizes the text exactly like the model must write it (`sidang/data/textnorm.py`): accents removed,
   lower case, **numbers as Indonesian words** (`Rp2.500.000` → "dua juta lima ratus ribu rupiah",
   `ke-2` → "kedua", `3,5%` → "tiga koma lima persen"), punctuation removed, only `a–z`, space, apostrophe
   and hyphen (between letters) kept; sentences with other scripts are dropped;
4. filters: 1–20 s, 2–22 characters per second (catches wrong or missing transcripts);
5. writes manifests `data/manifests/<split>_<dataset>.jsonl` (path relative to `data/`, duration, text,
   speaker, dataset) and `data/manifests/stats.json`;
6. **leakage check**: every training sentence that also appears in any dev/test manifest is removed.

A generic folder dataset (our own recordings) works too: `data/raw/<name>/<split>/*.wav` with a `.txt`
transcript next to each file, then `python -m sidang.data.prepare --dataset folder:<name>`.

## 3. Statistics (after filtering and leakage removal)

| Manifest | Utterances | Hours | Speakers (ids) | Rejected by filters |
|---|---|---|---|---|
| `train_commonvoice` | 4,969 | 7.68 | 4 | invalid_text 1 |
| `train_commonvoice-dev` | 2,738 | 3.14 | 31 | too_slow 2 |
| `train_commonvoice-other` | 11,776 | 12.35 | 289 | too_fast 6, too_slow 15 |
| `train_fleurs` | 2,428 | 8.11 | - | invalid_text 1, too_long 150 |
| `train_librivox` | 5,569 | 6.25 | 9 | too_fast 53, too_long 1 |
| `train_yodas` (round 2) | 98,166 | 173.4 | 2,963 videos | scored 227,084 segments (362 h) from shards 0–39; kept CER ≤ 0.35; 12 dropped for dev/test text |
| `dev_commonvoice` | 601 | 0.71 | 31 | - |
| `dev_fleurs` | 341 | 1.10 | - | too_long 9 |
| `test_commonvoice` | 3,629 | 4.14 | 332 | too_slow 12 |
| `test_fleurs` | 640 | 2.07 | - | invalid_text 2, too_long 45 |
| `test_librivox` | 594 | 0.67 | 9 | too_fast 9 |

Totals: **train 37.5 h** (round 1), **211 h with YODAS** (round 2), **dev 1.8 h**, **test 6.9 h**. FLEURS publishes no speaker ids. Common Voice dev was reduced to 600 sentences (see section 1); its other clips are `train_commonvoice-dev`.

## 4. MK hearings: alignment plan (Phase 13)

Risalah turns are minutes long. `sidang/data/align.py` gives each turn a time window (its timestamp to the
next one, ± 2 s), our round-1 model computes CTC posteriors, our own Viterbi forced alignment
(`ctc_forced_align`) places every character, and `cut_segments` cuts 5–20 s segments at pauses. Segments with a
low alignment score or high CER against the round-1 transcript are dropped.

**Test hearings are fixed before any training on MK data** and listed here; their audio and text must never
enter the acoustic-model, LM or punctuation training data:

| # | Hearing (perkara, date) | Type | Duration | Role in project |
|---|---|---|---|---|
| 1 | *to be chosen* | | | test |
| 2 | | | | test |
| 3 | | | | test |
