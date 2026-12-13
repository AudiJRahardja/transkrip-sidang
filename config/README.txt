Copy the "checkpoints" folder into your clone of transkrip-sidang (so you get transkrip-sidang/checkpoints/...).

What's inside:
- checkpoints/asr/r2/best.pt   round 2 model, the one the app uses
- checkpoints/asr/r3/last.pt   round 3, stopped at epoch 3 of 12 (use this to resume round 3)
- checkpoints/asr/r3/best.pt   best round 3 so far
- checkpoints/lm/legal_3gram   language model for the decoder

Use the app with round 2:
  copy checkpoints/asr/r2/best.pt to checkpoints/asr/best.pt
  python -m sidang

Resume round 3 (needs the same audio data in data/):
  python train/asr.py --config config/models/small_round3.toml

Start a new round from a model:
  copy config/models/small_round3.toml to small_round4.toml, then change
  init_from to the .pt you want to start from, and name / checkpoint_dir to round 4
  python train/asr.py --config config/models/small_round4.toml

risalah_list.jsonl: list of MK hearing PDFs, needed by scripts/make_court_data.py.
Put it in ~/sidang-data/text/
