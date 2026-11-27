# Results

One row per experiment. Every model here is trained by us from random weights (no pretrained checkpoints).
WER/CER are computed with `sidang/eval/metrics.py` on text normalized by `sidang/data/textnorm.py`
(lower case, numbers as words, no punctuation; hyphens count as spaces).

## 1. Acoustic model (Phase 11)

### Training runs

| Run | Data (train) | Model | Steps / epochs | GPU time | Dev WER (greedy) | Dev CER | Notes |
|---|---|---|---|---|---|---|---|
| `asr_small_r1` | 37.5 h: CV17 train + dev rest + other, FLEURS train, LibriVox-id (DATA.md) | Conformer-CTC 144×12, 6.39 M params | 45,081 steps / 100 epochs, 320 s audio per update | ≈ 3.6 h | **26.0 %** (epoch 97) | 6.8 % | round 1, greedy; RTX 2060 6 GB, ~1,150 s audio/s |
| `asr_small_r2` | 211 h: round-1 data + 173.4 h YODAS id000 (YouTube, CC BY 3.0, filtered by our round-1 model) | same as r1, continued from r1 weights | 50,793 steps / 20 epochs, 320 s audio per update | ≈ 4 h | **23.1 %** (epoch 20) | 6.1 % | round 2, greedy; peak LR 8e-4 |
| `asr_medium` | same 211 h as r2 | Conformer-CTC 256×16, 26.2 M params, intermediate CTC after block 8 | 76,190 steps / 30 epochs, 320 s audio per update | ≈ 4.7 h training, 9.6 h run (Kaggle T4) | 32.8 % (epoch 29) | 9.2 % | second Kaggle run, from random weights; peak LR 1e-3 |
| `asr_medium_r2` | same 211 h as r2 | same as `asr_medium`, continued from its weights | 71,427 steps / 28.2 of 30 epochs, 320 s audio per update | ≈ 4.5 h training, 11 h run (Kaggle T4) | 27.5 % (epoch 27) | 7.5 % | stopped by the 11 h limit; peak LR 5e-4 |

Bigger model (`asr_medium`, 26 M parameters, 16 blocks, Kaggle T4). The first Kaggle run (30 epochs, about
6 GPU hours) never learned: dev CER stayed near 100 % and the loss became NaN from epoch 18. Short tests on
our own GPU showed the cause is depth: on clean data alone the 16-block model was stuck at 69 % dev CER after
1,500 updates, the same model with an extra CTC loss after block 8 (intermediate CTC, weight 0.3) reached
44 %, and an 8-block model 35 %. The config now uses intermediate CTC and stops early if dev CER is still
above 90 % after epoch 3, or if the loss is NaN for 200 updates in a row.

With that fix the second Kaggle run learned without problems: dev CER 44 % after epoch 1, 20 % after
epoch 6, 11 % after epoch 20 and 9.1 % at the end, still falling slowly. It is still behind the small
model, which has had 120 epochs in total (100 in round 1 and 20 in round 2) against 30 for the big one.
The next run (`config/models/asr_medium_r2.toml`) continues from these weights for 30 more epochs
with a lower peak LR (5e-4).

That run stopped at the 11 hour limit after 28.2 of its 30 epochs, when the learning rate was already
close to zero. Dev WER went from 32.8 % to 27.5 % and was nearly flat at the end. On every test set it is
still worse than the small round-2 model, so the app keeps using round 2. With about 211 hours of
training audio the bigger model does not pay off within the free Kaggle budget.

### Test sets (greedy decoding, best checkpoint)

| Run | CV17 test WER / CER | FLEURS test WER / CER | LibriVox test WER / CER | MK test WER / CER |
|---|---|---|---|---|
| `asr_small_r1` | 24.5 % / 7.1 % | 27.7 % / 7.2 % | 14.1 % / 3.7 % | not collected yet |
| `asr_small_r2` | **22.0 % / 6.3 %** | **24.3 % / 6.0 %** | 18.6 % / 4.5 % | not collected yet |
| `asr_medium` | 33.2 % / 10.2 % | 33.6 % / 9.0 % | 36.3 % / 9.5 % | not collected yet |
| `asr_medium_r2` | 27.2 % / 8.2 % | 28.0 % / 7.4 % | 29.4 % / 7.6 % | not collected yet |

Dev WER fell steadily: 66.7 % (epoch 11), 52.0 % (19), 31.1 % (56), 28.2 % (70), 26.0 % (97). It was still
improving slowly at the end, so more data helps more than more epochs. Typical errors are word-boundary
splits ("dimengerti" → "dima ngerti"), loan words ("laptop" → "letop") and similar-sounding consonants.
LibriVox is easier because its readers also appear in its training split; CV and FLEURS test speakers and
sentences are unseen. No language model is used yet (Phase 12).

Round 2 adds spontaneous YouTube speech. It lowers word errors on both unseen-speaker test sets
(CV 24.5 → 22.0 %, FLEURS 27.7 → 24.3 %). LibriVox gets worse (14.1 → 18.6 %): that test set shares its
readers and its 19th-century novel with its training split, which is now only 3 % of the training data
instead of 17 %. Round 2 is the model the app uses (`checkpoints/asr/best.pt`); round 1 is kept in
`checkpoints/asr/r1/`. Its main benefit is expected on spontaneous speech like hearings, which these
read-speech test sets do not measure (MK test set, Phase 13).

Reproduce:

```bash
python train/asr.py --config config/models/asr_small.toml --eval-only --checkpoint checkpoints/asr/r2/best.pt \
    --manifests data/manifests/test_commonvoice.jsonl data/manifests/test_fleurs.jsonl data/manifests/test_librivox.jsonl
```

## 2. Decoder ablation (Phase 12)

| Decoder | CV test WER | FLEURS test WER | MK test WER | MK legal-entity recall |
|---|---|---|---|---|
| greedy | | | | |
| beam | | | | |
| beam + LM | | | | |
| beam + LM + hotwords | | | | |

## 3. Speed

| Machine | Model | RTF | Committed-text latency |
|---|---|---|---|
| | | | |
