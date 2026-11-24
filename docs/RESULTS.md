# Results

One row per experiment. Every model here is trained by us from random weights (no pretrained checkpoints).
WER/CER are computed with `sidang/eval/metrics.py` on text normalized by `sidang/data/textnorm.py`
(lower case, numbers as words, no punctuation; hyphens count as spaces).

## 1. Acoustic model (Phase 11)

### Training runs

| Run | Data (train) | Model | Steps / epochs | GPU time | Dev WER (greedy) | Dev CER | Notes |
|---|---|---|---|---|---|---|---|
| `asr_small_r1` | 37.5 h: CV17 train + dev rest + other, FLEURS train, LibriVox-id (DATA.md) | Conformer-CTC 144×12, 6.39 M params | 45,081 steps / 100 epochs, 320 s audio per update | ≈ 3.6 h | **26.0 %** (epoch 97) | 6.8 % | round 1, greedy; RTX 2060 6 GB, ~1,150 s audio/s |

### Test sets (greedy decoding, best checkpoint)

| Run | CV17 test WER / CER | FLEURS test WER / CER | LibriVox test WER / CER | MK test WER / CER |
|---|---|---|---|---|
| `asr_small_r1` | **24.5 % / 7.1 %** | **27.7 % / 7.2 %** | 14.1 % / 3.7 % | not collected yet |

Dev WER fell steadily: 66.7 % (epoch 11), 52.0 % (19), 31.1 % (56), 28.2 % (70), 26.0 % (97). It was still
improving slowly at the end, so more data helps more than more epochs. Typical errors are word-boundary
splits ("dimengerti" → "dima ngerti"), loan words ("laptop" → "letop") and similar-sounding consonants.
LibriVox is easier because its readers also appear in its training split; CV and FLEURS test speakers and
sentences are unseen. No language model is used yet (Phase 12).

Reproduce:

```bash
python train/asr.py --config config/models/asr_small.toml --eval-only --checkpoint checkpoints/asr/best.pt \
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
