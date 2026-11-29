# Data

Nothing here is in the repo. Audio and text go in `data/` and `~/sidang-data/`.

## Speech data

| Dataset | Hours | What it is | License |
|---|---|---|---|
| Common Voice 17 (Indonesian) | 23.2 | people reading sentences | CC0 |
| FLEURS id_id | 8.1 | read Wikipedia sentences | CC BY 4.0 |
| LibriVox Indonesia | 6.2 | audiobooks | public domain |
| YODAS id000 (YouTube) | 173.4 | normal talking from Creative Commons videos | CC BY 3.0 |
| MK hearings | 111.5 train, 4.8 dev | real Constitutional Court hearings | public records |

Some things we had to deal with:

- **Same text everywhere.** Common Voice reads the same sentences again and again, and lots of them are also
  in the test set. We removed every training sentence that appears in any dev or test set, otherwise the test
  scores would be fake.
- **Old spelling.** LibriVox Indonesia uses pre-1972 spelling ("djam poekoel doea"), so we convert it to
  modern spelling.
- **Bad YouTube captions.** Many YODAS captions are wrong or out of sync. We ran our own first model on every
  clip and only kept the ones where the caption mostly matched (98k of 227k clips).
- **Numbers.** All training text is written the way it's spoken: "Rp2.500.000" becomes "dua juta lima ratus
  ribu rupiah". The legal cleanup turns it back into digits later.

Prepare the first three datasets:

```bash
python -m sidang.data.download --dataset commonvoice fleurs librivox
python -m sidang.data.prepare --dataset fleurs librivox commonvoice
python -m sidang.data.youtube --shards 0-39
```

## Court recordings (MK)

The MK website has the audio and an official transcript (risalah) for every hearing. The transcripts are long
turns with rough timestamps that drift, so we can't just cut at the written times. What
`scripts/make_court_data.py` does:

1. download the recording and the transcript PDF
2. our current model transcribes the whole hearing, with a time for every word
3. cut that into 4 to 18 second pieces at pauses
4. find the matching words in the official transcript near that time
5. keep the piece only if our text and the official text are at most 30% different

The label is the official text, not our model's guess. 319 hearings went in, about 273 hours of audio. 31
hearings had no recording on the server. We kept 59k pieces (116 hours). Every 30th hearing goes to the
dev set.

```bash
python scripts/make_court_data.py
python scripts/make_court_data.py --split-only    # just rebuild the train/dev lists
```

## Court test set

Five hearings we never train on, picked to cover different kinds of hearings (preliminary hearing, verdict
reading, short panel hearing, petition revision, and a long election dispute with witnesses). 6.2 hours,
about 41k words. They're listed in `config/court_test_hearings.json`. Every other transcript from the same
cases is also kept out of all training data.

We score each hearing as a whole (whole recording vs whole transcript), because the timestamps drift too much
to compare turn by turn. The transcripts are edited a bit (false starts removed etc.), so even a perfect
model wouldn't get 0%.

```bash
python scripts/make_court_test.py
```

## Language model text

| Text | Words |
|---|---|
| Indonesian Wikipedia | 160M |
| MK hearing transcripts (about 1,200) | 6.8M, counted 3x |
| our speech training transcripts | 1.4M, counted 2x |

Any sentence sharing 6 words in a row with a dev or test sentence is dropped.

```bash
python scripts/make_lm_text.py asr
python scripts/make_lm_text.py wiki
python scripts/make_lm_text.py risalah
python train/lm.py --config config/models/language_model.toml
```
