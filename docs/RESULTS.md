# Results

One row per experiment. Every model here is trained by us from random weights (no pretrained checkpoints).
WER/CER are computed with `sidang/eval/metrics.py` on text normalized by `sidang/data/textnorm.py`
(lower case, numbers as words, no punctuation; hyphens count as spaces).

## 1. Acoustic model (Phase 11)

### Training runs

| Run | Data (train) | Model | Steps / epochs | GPU time | Dev WER (greedy) | Dev CER | Notes |
|---|---|---|---|---|---|---|---|
| `asr_small_r1` | 37.5 h: CV17 train + dev rest + other, FLEURS train, LibriVox-id (DATA.md) | Conformer-CTC 144×12, 6.39 M params | 45,100 steps / 100 epochs planned, 320 s audio per update | | | | round 1, greedy; RTX 2060 6 GB |

### Test sets (greedy decoding, best checkpoint)

| Run | CV17 test WER / CER | FLEURS test WER / CER | LibriVox test WER / CER | MK test WER / CER |
|---|---|---|---|---|
| `asr_small_r1` | | | | not collected yet |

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
