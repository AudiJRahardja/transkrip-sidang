# Training on Kaggle

Kaggle gives about 30 free GPU hours per week. A notebook run can last up to 12 hours and keeps
running after you close the browser or turn off your PC. We use it to train the bigger model
(`config/models/asr_medium.toml`, 26 M parameters, 30 epochs on 211 hours of speech).
All weights still start from random numbers. Kaggle limits change now and then, so check them on the site.

## 1. Pack the data on your PC (once)

```bash
python scripts/pack_for_kaggle.py --kaggle-user YOUR_KAGGLE_USERNAME
```

This writes two folders to `~/sidang-data/kaggle/`:

| Folder | What is in it | Size |
|---|---|---|
| `sidang-audio` | all training, dev and test clips as FLAC (lossless) in 16 zip files, plus the clip lists (`*.jsonl`) | about 12 GB |
| `sidang-code` | `transkrip-sidang.zip`, the code from the last commit | small |

Run it again after a new commit to refresh the code zip. Audio parts that already exist are kept.

## 2. Upload both as private datasets (once)

1. On kaggle.com: Settings, API, Generate New Token. Copy the token and save it as the only line of
   `C:\Users\<you>\.kaggle\access_token`. Never put it in the repo. This needs the kaggle tool 1.8 or newer.
2. Install the tool and upload (in PowerShell write the paths as `"$env:USERPROFILE\sidang-data\kaggle\..."`):

```bash
pip install kaggle
kaggle datasets create -p ~/sidang-data/kaggle/sidang-code
kaggle datasets create -p ~/sidang-data/kaggle/sidang-audio
```

New datasets are private unless you choose otherwise. Keep them private: we may use the data,
but we should not publish it again. The big upload can take a while on a slow connection.

To update the code later: `kaggle datasets version -p ~/sidang-data/kaggle/sidang-code -m "new code"`.

## 3. Run the notebook

1. Kaggle, Create, New Notebook, File, Import Notebook: `notebooks/train_asr_kaggle.ipynb`.
2. Right panel: Add Input, Your Datasets: `sidang-code` and `sidang-audio`.
3. Settings: Accelerator GPU T4 x2 (or P100). Internet on (needs a verified phone number).
4. Save Version, Save & Run All (Commit). Now you can close the browser.

The run trains for at most 11 hours, saves `checkpoints/asr/medium/last.pt` and stops.

## 4. Next runs

The line `CONFIG = ...` in the first code cell picks the config. It is now `asr_medium_r2`, which starts
from the weights of the finished `asr_medium` run (`init_from` in the config).

1. Open the notebook again, Add Input, Your Work, Notebooks: the output of the last run of this notebook.
   Keep only one previous output attached.
2. Save & Run All again. If that output has an unfinished `last.pt` of the same config, it continues from
   there. Otherwise it starts a new run from the `init_from` weights. The run stops after epoch 1 if dev
   CER is above 20 %, which would mean the weights did not load.

When all 30 epochs are done, the last cell tests the model and writes `test_results.json`.

## 5. Bring the model home

From the finished run's Output tab download `checkpoints/asr/medium_r2/best.pt` and
`runs/asr_medium_r2/log.jsonl` into the same folders of the repo on your PC, then compare:

```bash
python train/asr.py --config config/models/asr_medium_r2.toml --eval-only --checkpoint checkpoints/asr/medium_r2/best.pt \
    --manifests data/manifests/test_commonvoice.jsonl data/manifests/test_fleurs.jsonl data/manifests/test_librivox.jsonl
```

If it beats round 2, copy it to `checkpoints/asr/best.pt` and the app uses it.
