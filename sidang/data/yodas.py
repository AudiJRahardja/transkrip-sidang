"""YODAS (YouTube, Creative Commons videos) Indonesian subset `id000`: download, convert and filter.

    python -m sidang.data.yodas --shards 0-29 --workers 6
    python -m sidang.data.yodas --shards 0-29 --score-only     # re-score with a newer model

YODAS (Li et al., 2023; espnet/yodas on Hugging Face, CC BY 3.0) cuts videos into segments at the
uploaded caption boundaries. The captions were uploaded by the video owners, but many were made by some
captioning tool and contain errors, and segment edges do not always match the speech. So every segment is
scored with **our own** acoustic model (character error rate between our greedy transcript and the caption)
and only segments where both agree well enough are kept. No outside model is involved: the filter is our
round-1 model, trained only on the data in docs/DATA.md.

Layout:
    data/raw/yodas/id000/{text,duration}/<shard>.txt     caption text and duration per segment
    data/raw/yodas/id000/audio/<shard>.tar.gz            16 kHz WAV segments (deleted after conversion)
    data/audio/yodas/<shard>/<segment id>.wav            16 kHz mono 16-bit WAV
    data/manifests/yodas_scores_<shard>.jsonl            every segment with its caption and score
    data/manifests/train_yodas.jsonl                     kept segments
"""

from __future__ import annotations

import argparse
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

from .manifest import Entry, filter_entries, read_manifest, remove_text_overlap, write_manifest
from .textnorm import normalize_training_text

BASE = "https://huggingface.co/datasets/espnet/yodas/resolve/main/data/id000"
SUBSET = "id000"


def parse_shards(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as fh:
        shutil.copyfileobj(r, fh, length=1 << 20)
    tmp.replace(dest)


def read_pairs(path: Path) -> dict[str, str]:
    """'<segment id> <text>' per line; text may be empty."""
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            seg, _, text = line.partition(" ")
            out[seg] = text
    return out


def video_of(seg_id: str) -> str:
    """'YouzJQCRTt8-00003-00001779-00002424' -> 'YouzJQCRTt8' (video ids may contain '-')."""
    return seg_id.rsplit("-", 3)[0]


def extract_shard(tar_path: Path, out_dir: Path) -> None:
    """WAVs are already 16 kHz mono; copy them out (flat), safe extraction only."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".wav"):
                continue
            name = Path(m.name).name
            if "/" in name or "\\" in name or name.startswith("."):
                continue
            target = out_dir / name
            if target.exists():
                continue
            src = tf.extractfile(m)
            if src is None:
                continue
            with open(target, "wb") as fh:
                shutil.copyfileobj(src, fh)


def strip_filler_hai(text: str, hyp: str) -> str:
    """Many uploaded captions start a segment with "hai" (a captioning-tool artifact) that is not spoken.
    Drop leading "hai" words when our model hears none there."""
    if not hyp.startswith("ha"):
        while text.startswith("hai "):
            text = text[4:]
    return text


def char_error_rate(ref: str, hyp: str) -> float:
    from ..eval.metrics import cer
    return cer(ref, hyp) if ref else 1.0


def score_entries(entries: list[Entry], data_root: Path, checkpoint: str, batch_seconds: float = 400.0) -> list[dict]:
    """Greedy-decode every entry with our model and compare with its caption."""
    import soundfile as sf
    import torch

    from ..asr.ctc_decode import greedy_text
    from ..asr.ctc_engine import load_checkpoint, pick_device

    device = pick_device("auto")
    model, tok, _ = load_checkpoint(checkpoint, device)
    order = sorted(range(len(entries)), key=lambda i: entries[i].duration)
    results: list[dict | None] = [None] * len(entries)
    batch: list[int] = []

    def run(idx: list[int]) -> None:
        waves = [sf.read(str(data_root / entries[i].path), dtype="float32")[0] for i in idx]
        lens = torch.tensor([len(w) for w in waves])
        x = torch.zeros(len(waves), int(lens.max()))
        for j, w in enumerate(waves):
            x[j, : len(w)] = torch.from_numpy(w)
        with torch.inference_mode(), torch.autocast(device_type=device, enabled=device == "cuda"):
            lp, olen = model(x.to(device), lens.to(device))
        lp = lp.float().cpu().numpy()
        for j, i in enumerate(idx):
            hyp = greedy_text(lp[j, : int(olen[j])], tok.vocab, tok.blank_id)
            e = entries[i]
            text = strip_filler_hai(e.text, hyp)
            results[i] = {"id": e.id, "path": e.path, "duration": e.duration, "text": text, "hyp": hyp,
                          "cer": round(char_error_rate(text, hyp), 4), "speaker": e.speaker}

    total = 0.0
    for i in order:
        if batch and (total + entries[i].duration) * 1.0 > batch_seconds:
            run(batch)
            batch, total = [], 0.0
        batch.append(i)
        total += entries[i].duration
    if batch:
        run(batch)
    return [r for r in results if r is not None]


def shard_entries(raw: Path, shard: str, audio_root: Path) -> tuple[list[Entry], int]:
    texts = read_pairs(raw / "text" / f"{shard}.txt")
    durs = {k: float(v) for k, v in read_pairs(raw / "duration" / f"{shard}.txt").items() if v}
    entries, dropped = [], 0
    for seg, text in texts.items():
        norm = normalize_training_text(text) if text.strip() else None
        wav = audio_root / shard / f"{seg}.wav"
        if norm is None or seg not in durs or not wav.exists():
            dropped += 1
            continue
        entries.append(Entry(id=f"yodas_{seg}", path=f"audio/yodas/{shard}/{seg}.wav", duration=durs[seg],
                             text=norm, speaker=video_of(seg), dataset="yodas"))
    kept = filter_entries(entries)
    return kept, dropped + len(entries) - len(kept)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", default="0-29", help="e.g. 0-29 or 0,3,5 (143 shards of ~10 h exist)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--checkpoint", default="checkpoints/asr/best.pt", help="our model used as the filter")
    ap.add_argument("--max-cer", type=float, default=0.35, help="keep segments with CER <= this")
    ap.add_argument("--score-only", action="store_true", help="skip download, re-score converted shards")
    ap.add_argument("--keep-archives", action="store_true")
    args = ap.parse_args(argv)

    data = Path(args.data)
    raw = data / "raw" / "yodas" / SUBSET
    audio_root = data / "audio" / "yodas"
    man = data / "manifests"
    for n in parse_shards(args.shards):
        shard = f"{n:08d}"
        scores_path = man / f"yodas_scores_{shard}.jsonl"
        if scores_path.exists() and not args.score_only:
            print(f"{shard}: already scored", flush=True)
            continue
        if not args.score_only:
            for d in ("text", "duration"):
                _fetch(f"{BASE}/{d}/{shard}.txt", raw / d / f"{shard}.txt")
            tar = raw / "audio" / f"{shard}.tar.gz"
            if not (audio_root / shard).exists():
                # unpack into a temporary folder first, so an interrupted run never leaves a half shard
                _fetch(f"{BASE}/audio/{shard}.tar.gz", tar)
                tmp_dir = audio_root / f"{shard}.partial"
                extract_shard(tar, tmp_dir)
                tmp_dir.rename(audio_root / shard)
            if not args.keep_archives and tar.exists():
                tar.unlink()
        entries, dropped = shard_entries(raw, shard, audio_root)
        scored = score_entries(entries, data, args.checkpoint)
        man.mkdir(parents=True, exist_ok=True)
        with open(scores_path, "w", encoding="utf-8", newline="\n") as fh:
            for r in scored:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        good = [r for r in scored if r["cer"] <= args.max_cer]
        print(f"{shard}: {len(scored)} segments ({dropped} dropped), keep {len(good)} = "
              f"{sum(r['duration'] for r in good) / 3600:.2f} h", flush=True)

    # combine all scored shards into the training manifest
    held_out = set()
    for p in man.glob("*.jsonl"):
        if p.name.startswith(("dev_", "test_")):
            held_out.update(e.text for e in read_manifest(p))
    kept = []
    for p in sorted(man.glob("yodas_scores_*.jsonl")):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r["cer"] <= args.max_cer:
                kept.append(Entry(id=r["id"], path=r["path"], duration=r["duration"], text=r["text"],
                                  speaker=r["speaker"], dataset="yodas"))
    kept, overlap = remove_text_overlap(kept, held_out)
    write_manifest(man / "train_yodas.jsonl", kept)
    hours = sum(e.duration for e in kept) / 3600
    print(f"train_yodas: {len(kept)} segments, {hours:.1f} h, {len({e.speaker for e in kept})} videos "
          f"(removed {overlap} with dev/test text)", flush=True)


if __name__ == "__main__":
    main()
