from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sidang.data.manifest import read_manifest

TRAIN = ["commonvoice", "commonvoice-dev", "commonvoice-other", "fleurs", "librivox", "yodas"]
DEV = ["commonvoice", "fleurs"]
TEST = ["commonvoice", "fleurs", "librivox"]


def manifest_names() -> list[str]:
    return ([f"train_{n}" for n in TRAIN] + [f"dev_{n}" for n in DEV] + [f"test_{n}" for n in TEST])


def write_part(job: tuple[str, str, list[str]]) -> tuple[str, int, int]:
    import soundfile as sf

    data, zip_path, paths = job
    tmp = Path(zip_path + ".part")
    n, size = 0, 0
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for rel in paths:
            wave, sr = sf.read(str(Path(data) / rel), dtype="int16")
            buf = io.BytesIO()
            sf.write(buf, wave, sr, format="FLAC", subtype="PCM_16")
            raw = buf.getvalue()
            zf.writestr(str(Path(rel).with_suffix(".flac").as_posix()), raw)
            n += 1
            size += len(raw)
    tmp.replace(zip_path)
    return zip_path, n, size


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Pack our training and test audio as FLAC zip files for a Kaggle dataset.")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(Path.home() / "sidang-data" / "kaggle"))
    ap.add_argument("--parts", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--kaggle-user", default="YOUR_KAGGLE_USERNAME")
    args = ap.parse_args(argv)

    data = Path(args.data)
    out = Path(args.out)
    audio_out = out / "sidang-audio"
    audio_out.mkdir(parents=True, exist_ok=True)

    entries = {name: read_manifest(data / "manifests" / f"{name}.jsonl") for name in manifest_names()}
    all_paths = sorted({e.path for es in entries.values() for e in es})
    per_part = -(-len(all_paths) // args.parts)
    part_of: dict[str, str] = {}
    jobs = []
    for i in range(args.parts):
        chunk = all_paths[i * per_part:(i + 1) * per_part]
        if not chunk:
            continue
        name = f"audio_part{i:02d}"
        for p in chunk:
            part_of[p] = name
        zip_path = audio_out / f"{name}.zip"
        if not zip_path.exists():
            jobs.append((str(data), str(zip_path), chunk))

    for name, es in entries.items():
        with open(audio_out / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            for e in es:
                row = dict(e.__dict__)
                row["path"] = f"{part_of[e.path]}/{Path(e.path).with_suffix('.flac').as_posix()}"
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"{len(all_paths)} files in {args.parts} parts, {len(jobs)} parts to write", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for zip_path, n, size in pool.map(write_part, jobs):
            print(f"{Path(zip_path).name}: {n} files, {size / 1e9:.2f} GB", flush=True)

    meta = {"title": "sidang-audio", "id": f"{args.kaggle_user}/sidang-audio",
            "licenses": [{"name": "other"}]}
    (audio_out / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    code_out = out / "sidang-code"
    code_out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "archive", "--format=zip", "-o", str(code_out / "transkrip-sidang.zip"), "HEAD"],
                   cwd=ROOT, check=True)
    meta = {"title": "sidang-code", "id": f"{args.kaggle_user}/sidang-code", "licenses": [{"name": "other"}]}
    (code_out / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    total = sum(p.stat().st_size for p in audio_out.glob("*.zip"))
    print(f"done: {audio_out} ({total / 1e9:.1f} GB) and {code_out}", flush=True)


if __name__ == "__main__":
    main()
