# Transkrip Sidang

Live transcription for Indonesian court hearings, with speaker labels and a summary at the end.

> Kelompok kami membuat tools speech recognition untuk mentranskripsi percakapan sidang secara real time,
> lengkap dengan label pembicara dan ringkasan dari seluruh percakapan.

In a lot of Indonesian courts the clerk (panitera pengganti) still types the hearing record by hand while
people talk. Our tool listens to the hearing, writes the transcript live, guesses who is speaking and what
their role is (hakim, jaksa, penasihat hukum, saksi...), and makes a summary where every point links back to
the line it came from. It's meant as a draft for the clerk, not a replacement for the official record.

**The catch:** our lecturer doesn't allow pretrained models or outside APIs. So no Whisper, no LLMs, nothing
downloaded. The speech model, the language model and everything else is written and trained by us from
scratch, on public Indonesian data.

## How it works

1. Audio comes in from the mic, the browser or a file (16 kHz mono).
2. A simple energy detector finds where someone is talking.
3. Our speech model (a small Conformer, 6.4M parameters) turns the audio into letters.
4. A beam search decoder with our own 3-gram language model turns those letters into words.
5. Speaker and role guesses, then a cleanup step for legal text ("pasal tiga ratus empat puluh" becomes
   "Pasal 340").
6. Everything shows up live in a web page. The clerk can fix lines, then export a docx draft.

More detail in [docs/how_it_works.md](docs/how_it_works.md).

## Results so far

Word error rate (lower is better):

| | Common Voice | FLEURS | Court hearings (MK) |
|---|---|---|---|
| speech model only | 22.0% | 24.3% | 54.1% |
| + language model and hotwords | 14.7% | 14.3% | 48.9% |

Read speech is OK now. Real court audio is still hard (far away mics, people talking over each other), so
right now we're training the model on about 110 hours of real court recordings. Full numbers in
[docs/results.md](docs/results.md), data sources in [docs/data.md](docs/data.md).

## Running it

```bash
pip install -r requirements.txt
python -m sidang --demo      # open http://127.0.0.1:8000 and click "Jalankan demo"
pytest -q                    # tests, no GPU needed
```

The demo plays a short made-up hearing, so you don't need a trained model for it.

With a trained model:

```bash
pip install -r requirements-ml.txt
python -m sidang                                       # live app
python scripts/live_demo.py hearing.wav --realtime     # watch a recording get transcribed live
python scripts/transcribe.py hearing.wav               # transcript, summary and docx
```

Training from scratch:

```bash
python -m sidang.data.download --dataset commonvoice fleurs librivox
python -m sidang.data.prepare --dataset fleurs librivox commonvoice
python train/asr.py --config config/models/small.toml
```

For the language model and the court data see [docs/data.md](docs/data.md). For training on Kaggle see
[docs/kaggle.md](docs/kaggle.md).

## Folders

```
sidang/     the app (audio, asr, models, lm, speakers, text, summary, api, web, export, eval)
train/      training scripts
scripts/    helper scripts (data prep, testing, demo)
config/     settings and model configs
tests/      tests
docs/       notes
```

Audio, datasets, model files and databases are not in the repo.

## Still to do

- finish training on the court recordings and test it
- lower the delay in live mode
- punctuation and capital letters
- our own speaker recognition model
- better role guessing and summary models

## Notes

- Recording a hearing needs permission from the judge (PERMA 5/2020).
- Voices and names are personal data (UU PDP), so everything runs locally.
- Output is always a draft. The clerk is still responsible for the official record.

MIT license.
