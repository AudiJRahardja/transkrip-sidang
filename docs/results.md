# Results

All models are trained by us from scratch. WER is the share of wrong words, CER the share of wrong letters.

## Speech model

| Model | Training data | Dev WER | Notes |
|---|---|---|---|
| small, round 1 | 37.5 h | 26.0% | 100 epochs, about 3.6 h on our RTX 2060 |
| small, round 2 | 211 h (+ YouTube) | 23.1% | continued from round 1, 20 epochs. The app uses this one |
| medium (26M) | 211 h | 32.8% | Kaggle. First try didn't learn at all, see below |
| medium, round 2 | 211 h | 27.5% | Kaggle, continued. Still worse than small |
| small, round 3 | 322 h (+ court audio) | | training right now |

Test sets (no language model):

| Model | Common Voice | FLEURS | LibriVox |
|---|---|---|---|
| small round 1 | 24.5% | 27.7% | 14.1% |
| small round 2 | 22.0% | 24.3% | 18.6% |
| medium round 2 | 27.2% | 28.0% | 29.4% |

Things we noticed:

- More data helped more than more epochs.
- LibriVox got worse in round 2 because its test readers are also in its training set, and that set became a
  much smaller part of the data. Common Voice and FLEURS test speakers are new to the model, so those are the
  numbers we care about.
- The 16-layer medium model didn't learn at all at first. Adding a second CTC loss in the middle of the
  network fixed it. Even after about 20 Kaggle GPU hours it was still worse than the small one, so with our
  amount of data a bigger model isn't worth it.

## Decoder

Round 2 model, WER / CER:

| | Common Voice | FLEURS | LibriVox | MK hearings |
|---|---|---|---|---|
| greedy | 22.0 / 6.3 | 24.3 / 6.0 | 18.5 / 4.5 | 54.1 / 28.7 |
| beam | 21.9 / 6.2 | 24.0 / 6.0 | 18.4 / 4.5 | 53.3 / 28.2 |
| beam + LM | 14.8 / 5.2 | 14.2 / 4.7 | 16.7 / 4.2 | 49.4 / 31.6 |
| beam + LM + hotwords | 14.7 / 5.2 | 14.3 / 4.7 | 16.9 / 4.3 | 48.9 / 31.4 |

- The language model removes about a third of the errors on read speech.
- On MK hearings it helps less. Legal references (Pasal, UU numbers, case numbers) come out right in 40 of 161
  cases instead of 22.
- CER on MK goes up a bit because on unclear parts the language model makes the decoder write fewer words.
- LM weight and word bonus were picked on the dev sets only (0.9 and 5.0), never on the test sets.

```bash
python scripts/compare_decoders.py --lm checkpoints/lm/legal_3gram --alphas 0.5 0.7 0.9 1.1 --betas 2 3 4 5 \
    --test data/manifests/test_commonvoice.jsonl data/manifests/test_fleurs.jsonl data/manifests/test_librivox.jsonl mk_test
```

## Speed

On the RTX 2060 with beam search and the language model, 30 s of audio takes 1.3 s (real-time factor 0.044).
We haven't measured the live delay yet.

## Round 3 (in progress)

Same small model, continued from round 2, on round 2's data plus 111.5 h of court audio. 12 epochs. Dev WER
(now including court audio, so not directly comparable to round 2): 25.1% after epoch 1, 23.7% after 2,
22.0% after 3.

```bash
python train/asr.py --config config/models/small_round3.toml
```
