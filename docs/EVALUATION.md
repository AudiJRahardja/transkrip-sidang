# Evaluation guide

How we measure whether the tool is good enough. All data goes in `data/` (git-ignored).

## 1. Build the test set from Mahkamah Konstitusi hearings

MK publishes a verbatim **Risalah Sidang** for each hearing, and the PDF states that it is the written form
of the hearing's audio recording. That gives real Indonesian legal speech with a reference transcript,
speaker roles and timestamps.

1. Pick 3–5 hearings of different types (pemeriksaan pendahuluan, mendengar keterangan ahli, …) from
   https://www.mkri.id/perkara/persidangan/risalah.
2. Download the risalah PDF and the matching recording (MK's site / official channel).
3. Convert:

   ```bash
   mkdir -p data/mk
   pdftotext -layout risalah_189.pdf data/mk/sidang_189.txt
   ffmpeg -i video_189.mp4 -ac 1 -ar 16000 data/mk/sidang_189.wav
   ```

4. Check the first timestamp in the risalah (e.g. `[00:44]`) against the audio. If the audio starts
   earlier or later, note the offset in seconds (used as `--offset`).

Use the files only for study, keep them out of Git, and cite the source in the report.

## 2. Run the system

```bash
python scripts/transcribe.py data/mk/sidang_189.wav --out exports/            # live-style pipeline
python scripts/transcribe.py data/mk/sidang_189.wav --pyannote --out exports/ # + accurate speaker pass
```

Try model variants and keep each output in its own folder:

| Run | Command flags |
|---|---|
| A: large-v3-turbo (default) | `--model large-v3-turbo` |
| B: Indonesian fine-tune | convert `cahya/whisper-medium-id` to CTranslate2 first, then `--model path/to/model` |
| C: CPU budget | `--model small --device cpu` |

Converting a Hugging Face Whisper model for faster-whisper:

```bash
pip install ctranslate2 transformers
ct2-transformers-converter --model cahya/whisper-medium-id --output_dir models/whisper-medium-id-ct2 --quantization float16
```

## 3. Score it

```bash
python scripts/evaluate.py --ref data/mk/sidang_189.txt --hyp exports/sidang_189.json --offset 0
python scripts/evaluate.py --ref data/mk/ --hyp exports/ --csv reports/run_A.csv   # all hearings
```

| Column | Meaning | MVP target |
|---|---|---|
| `wer` | word error rate after our clean-up (reference also cleaned) | ≤ 0.20 |
| `wer_raw_model` | word error rate of the raw model output | for comparison |
| `cer` | character error rate | — |
| `legal_recall` | share of Pasal / UU / Rp / dates / case numbers recognized exactly | ≥ 0.90 |
| `der` (+ miss, false alarm, confusion) | speaker labelling error | ≤ 0.25 live, ≤ 0.15 with `--pyannote` |
| `rouge_l_f1` | summary overlap with a human summary (`--summary-ref`) | — (use human rating) |

Notes:
- A risalah is lightly edited (fillers removed, sentences cleaned), so WER against it is a slightly
  pessimistic estimate. Mention this in the report.
- MK hearings are constitutional review, so parties are *Pemohon*, *DPR*, *Presiden*, not *Penuntut Umum*.
  Their roles map to "Lainnya"; DER still works because it compares speakers, not role names.
- Real-time factor (RTF) is printed by `transcribe.py`. RTF < 1 means faster than real time.

## 4. Human rating of summaries

Ask at least 3 law students to rate each summary from 1–5 on:

| Criterion | Question |
|---|---|
| Correctness | Is every point true according to the transcript? (check the [n] source links) |
| Coverage | Are the important events there (agenda, key testimony, decisions, next hearing)? |
| Usefulness | Would this help a clerk write the BAS faster? |

Also count **invented facts** (a point that the source lines do not support). Target: zero.

## 5. Moot-court test

Record a *peradilan semu* session at campus (signed consent from every participant), with a real criminal
trial flow: dakwaan, saksi, keberatan, penundaan. Write the reference transcript by hand for 10 minutes of
it, then run steps 2–4. This is the closest we can get to a first-instance court without a court's permission.
