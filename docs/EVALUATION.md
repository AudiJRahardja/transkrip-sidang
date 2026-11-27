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
python scripts/transcribe.py data/mk/sidang_189.wav --checkpoint checkpoints/asr/best.pt --out exports/A/
python scripts/transcribe.py data/mk/sidang_189.wav --decoder beam --out exports/B/
```

Run every decoder variant and keep each output in its own folder (ablation table in `docs/RESULTS.md`):

| Run | What changes |
|---|---|
| A: greedy | `--decoder greedy` |
| B: beam | `--decoder beam` with `SIDANG_ASR__LM_PATH=""` |
| C: beam + LM | `--decoder beam` with our legal n-gram LM (`SIDANG_ASR__LM_PATH=...`) |
| D: beam + LM + hotwords | as C with `SIDANG_ASR__USE_HOTWORDS=true` |

The fixed MK test set (five hearings in `config/mk_test_hearings.json`) is scored as whole hearings with
`scripts/prepare_mk_test.py` and `scripts/tune_decoder.py ... --test mk_test` (see `docs/DATA.md` section 4).

**Test leakage:** the MK test hearings are fixed in `docs/DATA.md`. Their audio and text must never be used
for training the acoustic model, the language model or the punctuation model.

## 3. Score it

```bash
python scripts/evaluate.py --ref data/mk/sidang_189.txt --hyp exports/sidang_189.json --offset 0
python scripts/evaluate.py --ref data/mk/ --hyp exports/ --csv reports/run_A.csv   # all hearings
```

| Column | Meaning | MVP target |
|---|---|---|
| `wer` | word error rate after our clean-up (reference also cleaned) | set after the first baseline |
| `wer_raw_model` | word error rate of the raw model output | for comparison |
| `cer` | character error rate | - |
| `legal_recall` | share of Pasal / UU / Rp / dates / case numbers recognized exactly | report; improve with LM |
| `der` (+ miss, false alarm, confusion) | speaker labelling error | better than the spectral baseline |
| `rouge_l_f1` | summary overlap with a human summary (`--summary-ref`) | none (use human rating) |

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
