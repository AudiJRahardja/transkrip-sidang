# Training on Kaggle

Kaggle gives about 30 free GPU hours a week, and a notebook can run up to 12 hours even with your PC off. We
used it for the bigger model.

1. Pack the audio and code on your PC:

   ```bash
   python scripts/pack_kaggle.py --kaggle-user YOUR_KAGGLE_USERNAME
   ```

   This makes `~/sidang-data/kaggle/sidang-audio` (about 12 GB of FLAC zips) and `sidang-code`.

2. Put your Kaggle API token in `~/.kaggle/access_token` (never in the repo) and upload both folders as
   **private** datasets:

   ```bash
   pip install kaggle
   kaggle datasets create -p ~/sidang-data/kaggle/sidang-code
   kaggle datasets create -p ~/sidang-data/kaggle/sidang-audio
   ```

3. On Kaggle import `notebooks/kaggle_training.ipynb`, add both datasets as input, pick a T4 GPU, turn
   internet on and click Save & Run All.

The notebook trains for at most 11 hours and saves. To keep going, add the last run's output as input and run
it again. It continues from there. `CONFIG = ...` in the first cell picks the model config.

When it's done, download `best.pt` and test it on your PC:

```bash
python train/asr.py --config config/models/medium_round2.toml --eval-only --checkpoint checkpoints/asr/medium_r2/best.pt \
    --manifests data/manifests/test_commonvoice.jsonl data/manifests/test_fleurs.jsonl
```
