"""Download the public speech datasets (raw audio + text only; no model is downloaded).

    python -m sidang.data.download --dataset commonvoice fleurs librivox

Files go to data/raw/<dataset>/. Downloads resume if interrupted. Licences: see docs/DATA.md.

Common Voice is officially distributed through the Mozilla Data Collective. The URLs below use a public
mirror of Common Voice 17.0 (CC0) on Hugging Face; replace them if the course requires the official copy.
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

HF = "https://huggingface.co/datasets"
CV = f"{HF}/fsicoli/common_voice_17_0/resolve/main"
FL = f"{HF}/google/fleurs/resolve/main/data/id_id"
LV = f"{HF}/indonesian-nlp/librivox-indonesia/resolve/main/data"

FILES = {
    "commonvoice": [(f"{s}.tsv", f"{CV}/transcript/id/{s}.tsv") for s in ("train", "dev", "test", "other")]
    + [(f"id_{s}_0.tar", f"{CV}/audio/id/{s}/id_{s}_0.tar") for s in ("train", "dev", "test", "other")],
    "fleurs": [(f"{s}.tsv", f"{FL}/{s}.tsv") for s in ("train", "dev", "test")]
    + [(f"{s}.tar.gz", f"{FL}/audio/{s}.tar.gz") for s in ("train", "dev", "test")],
    "librivox": [(f"metadata_{s}.csv.gz", f"{LV}/metadata_{s}.csv.gz") for s in ("train", "test")]
    + [(f"audio_{s}.tgz", f"{LV}/audio_{s}.tgz") for s in ("train", "test")],
}


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  have {dest.name}")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  get  {dest.name}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "dataset-download"})
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh, length=1 << 20)
    tmp.replace(dest)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", default=list(FILES), choices=list(FILES))
    ap.add_argument("--data-root", default="data")
    args = ap.parse_args(argv)
    for name in args.dataset:
        out = Path(args.data_root) / "raw" / name
        out.mkdir(parents=True, exist_ok=True)
        print(f"[{name}] -> {out}")
        for fname, url in FILES[name]:
            fetch(url, out / fname)


if __name__ == "__main__":
    main()
