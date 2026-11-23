"""Build training manifests from the raw datasets.

    python -m sidang.data.prepare --dataset commonvoice
    python -m sidang.data.prepare --dataset fleurs librivox --workers 8
    python -m sidang.data.prepare --dataset all

Expected raw layout (download with `python -m sidang.data.download`, see docs/DATA.md):

    data/raw/commonvoice/  {train,dev,test,other}.tsv + id_{split}_0.tar
    data/raw/fleurs/       {train,dev,test}.tsv + {train,dev,test}.tar.gz
    data/raw/librivox/     metadata_{train,test}.csv.gz + audio_{train,test}.tgz
    data/raw/<name>/       generic "folder" dataset: <split>/*.wav with a .txt transcript next to each file

Output:

    data/audio/<dataset>/<split>/<id>.wav        16 kHz mono 16-bit
    data/manifests/<split>_<dataset>.jsonl       see sidang/data/manifest.py
    data/manifests/stats.json                    counts, hours, speakers, rejected examples

After every run, training manifests are cleaned of sentences that also appear in any dev/test manifest.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from .audio_io import convert_many
from .manifest import (Entry, filter_entries, read_manifest, remove_text_overlap, summarize, write_manifest)
from .textnorm import normalize_training_text

csv.field_size_limit(10**7)


# ---------------------------------------------------------------------------------------------- helpers
def extract(archive: Path, dest: Path) -> Path:
    """Extract a tar archive once (a marker file remembers that it is done)."""
    marker = dest / f".extracted_{archive.name}"
    if marker.exists():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    print(f"  extracting {archive.name} ...", flush=True)
    with tarfile.open(archive) as tar:
        tar.extractall(dest, filter="data")
    marker.write_text("ok")
    return dest


def index_files(root: Path, suffixes=(".mp3", ".wav", ".flac", ".ogg")) -> dict[str, Path]:
    """file name -> path, for every audio file below root."""
    return {p.name: p for p in root.rglob("*") if p.suffix.lower() in suffixes}


def _safe_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


def build(dataset: str, split: str, items: list[dict], data_root: Path, workers: int,
          stats: dict) -> list[Entry]:
    """items: dicts with id, src, raw_text, speaker (+ optional old_spelling). Converts audio and
    normalizes text; returns the entries that pass the filters."""
    jobs, pending = [], []
    st = stats.setdefault(f"{split}_{dataset}", {})
    for it in items:
        text = normalize_training_text(it["raw_text"], old_spelling=it.get("old_spelling", False))
        if text is None:
            st["invalid_text"] = st.get("invalid_text", 0) + 1
            continue
        rel = f"audio/{dataset}/{split}/{_safe_id(it['id'])}.wav"
        jobs.append((str(it["src"]), str(data_root / rel)))
        pending.append(Entry(it["id"], rel, 0.0, text, it.get("speaker"), dataset))
    print(f"  {dataset}/{split}: converting {len(jobs)} files", flush=True)
    durations = convert_many(jobs, workers)
    entries = []
    for (_, dst), e in zip(jobs, pending):
        if dst in durations:
            e.duration = round(durations[dst], 3)
            entries.append(e)
        else:
            st["audio_failed"] = st.get("audio_failed", 0) + 1
    return filter_entries(entries, stats=st)


# ---------------------------------------------------------------------------------------------- datasets
CV_DEV_SENTENCES = 600


def prep_commonvoice(raw: Path, data_root: Path, workers: int, stats: dict,
                     dev_sentences: int = CV_DEV_SENTENCES) -> dict[str, list[Entry]]:
    """Common Voice 17 (id).

    Common Voice records the same sentence many times, and most not-yet-validated ("other") clips read a
    dev or test sentence. To keep every evaluation sentence unseen in training and still use as much audio
    as possible:
    * test: unchanged (official test split; none of its sentences is ever trained on);
    * dev: only `dev_sentences` randomly chosen (fixed seed) official dev sentences are kept for model
      selection; the clips of the other dev sentences become training data (train_commonvoice-dev);
    * other: used for training, except clips with more down- than up-votes and clips whose sentence is
      in the (reduced) dev set or the test set.
    """
    import random

    out: dict[str, list[Entry]] = {}
    rows: dict[str, list[dict]] = {}
    for split in ("train", "dev", "test", "other"):
        tsv = raw / f"{split}.tsv"
        archive = raw / f"id_{split}_0.tar"
        if not tsv.exists() or not archive.exists():
            print(f"  commonvoice: {split} missing, skipped")
            continue
        extract(archive, raw / "extracted")
        with open(tsv, encoding="utf-8", newline="") as fh:
            rows[split] = list(csv.DictReader(fh, delimiter="	", quoting=csv.QUOTE_NONE))
    files = index_files(raw / "extracted")

    norm = lambda r: normalize_training_text(r["sentence"])        # noqa: E731
    test_sents = {norm(r) for r in rows.get("test", [])} - {None}
    dev_all = sorted({norm(r) for r in rows.get("dev", [])} - {None} - test_sents)
    dev_keep = set(random.Random(0).sample(dev_all, min(dev_sentences, len(dev_all))))
    held_out = test_sents | dev_keep

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)    # (split, name) -> items
    for split, items_raw in rows.items():
        for r in items_raw:
            src = files.get(r["path"])
            if src is None:
                continue
            item = {"id": "cv_" + Path(r["path"]).stem.replace("common_voice_id_", ""), "src": src,
                    "raw_text": r["sentence"], "speaker": "cv:" + r["client_id"][:16]}
            if split == "other":
                up, down = int(r.get("up_votes") or 0), int(r.get("down_votes") or 0)
                if down > up or norm(r) in held_out:
                    continue
                groups[("train", "commonvoice-other")].append(item)
            elif split == "dev":
                key = ("dev", "commonvoice") if norm(r) in dev_keep else ("train", "commonvoice-dev")
                groups[key].append(item)
            else:
                groups[(split, "commonvoice")].append(item)
    for (split, name), items in groups.items():
        out[f"{split}_{name}"] = build(name, split, items, data_root, workers, stats)
    return out


def prep_fleurs(raw: Path, data_root: Path, workers: int, stats: dict) -> dict[str, list[Entry]]:
    """FLEURS id_id. TSV columns: id, file name, raw text, normalized text, chars, samples, gender.
    No speaker ids are published, so speaker stays empty."""
    out = {}
    for split in ("train", "dev", "test"):
        tsv, archive = raw / f"{split}.tsv", raw / f"{split}.tar.gz"
        if not tsv.exists() or not archive.exists():
            print(f"  fleurs: {split} missing, skipped")
            continue
        extract(archive, raw / "extracted")
        files = index_files(raw / "extracted" / split)
        items = []
        with open(tsv, encoding="utf-8", newline="") as fh:
            for r in csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
                if len(r) < 3 or r[1] not in files:
                    continue
                items.append({"id": "fl_" + Path(r[1]).stem, "src": files[r[1]], "raw_text": r[2], "speaker": None})
        out[f"{split}_fleurs"] = build("fleurs", split, items, data_root, workers, stats)
    return out


def _old_spelling_books(rows: list[dict]) -> set[str]:
    """Books written in pre-1972 spelling: many words with oe / dj / tj."""
    hits, words = Counter(), Counter()
    for r in rows:
        book = r["path"].split("/")[2]
        toks = r["sentence"].lower().split()
        words[book] += len(toks)
        hits[book] += sum(1 for t in toks if re.search(r"oe|dj|tj", t))
    return {b for b in words if hits[b] / max(1, words[b]) > 0.05}


def prep_librivox(raw: Path, data_root: Path, workers: int, stats: dict) -> dict[str, list[Entry]]:
    """LibriVox-Indonesia, Indonesian part only (the corpus also has Javanese, Sundanese, ...)."""
    out = {}
    for split in ("train", "test"):
        meta, archive = raw / f"metadata_{split}.csv.gz", raw / f"audio_{split}.tgz"
        if not meta.exists() or not archive.exists():
            print(f"  librivox: {split} missing, skipped")
            continue
        extract(archive, raw / "extracted")
        with gzip.open(meta, "rt", encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh) if r["language"] == "ind"]
        old = _old_spelling_books(rows)
        base = next((raw / "extracted").glob("*/" + split), raw / "extracted" / split)
        items = []
        for r in rows:
            rel = Path(r["path"]).relative_to(split)
            src = base / rel
            if not src.exists():
                continue
            items.append({"id": "lv_" + src.stem, "src": src, "raw_text": r["sentence"],
                          "speaker": "lv:" + r["reader"], "old_spelling": r["path"].split("/")[2] in old})
        out[f"{split}_librivox"] = build("librivox", split, items, data_root, workers, stats)
    return out


def prep_folder(raw: Path, data_root: Path, workers: int, stats: dict, name: str | None = None
                ) -> dict[str, list[Entry]]:
    """Generic dataset: raw/<split>/**/<file>.wav (or .mp3/.flac) with <file>.txt next to it.
    Optional raw/<split>/speakers.tsv: file stem <TAB> speaker id."""
    name = name or raw.name
    out = {}
    for split_dir in sorted(p for p in raw.iterdir() if p.is_dir() and p.name in ("train", "dev", "test")):
        speakers = {}
        spk_file = split_dir / "speakers.tsv"
        if spk_file.exists():
            for line in spk_file.read_text(encoding="utf-8").splitlines():
                if "\t" in line:
                    k, v = line.split("\t", 1)
                    speakers[k.strip()] = v.strip()
        items = []
        for audio in sorted(index_files(split_dir).values()):
            txt = audio.with_suffix(".txt")
            if txt.exists():
                items.append({"id": f"{name}_{audio.stem}", "src": audio,
                              "raw_text": txt.read_text(encoding="utf-8"),
                              "speaker": speakers.get(audio.stem)})
        out[f"{split_dir.name}_{name}"] = build(name, split_dir.name, items, data_root, workers, stats)
    return out


DATASETS = {"commonvoice": prep_commonvoice, "fleurs": prep_fleurs, "librivox": prep_librivox}


# ---------------------------------------------------------------------------------------------- leakage + stats
def dedupe_manifests(manifest_dir: Path) -> dict[str, int]:
    """Remove from every train_* manifest the sentences found in any dev_* / test_* manifest."""
    held_out: set[str] = set()
    for p in manifest_dir.glob("*.jsonl"):
        if p.name.startswith(("dev_", "test_")):
            held_out |= {e.text for e in read_manifest(p)}
    removed = {}
    for p in sorted(manifest_dir.glob("train_*.jsonl")):
        kept, n = remove_text_overlap(read_manifest(p), held_out)
        if n:
            write_manifest(p, kept)
        removed[p.stem] = n
    return removed


def write_stats(manifest_dir: Path, rejected: dict) -> dict:
    path = manifest_dir / "stats.json"
    stats = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for p in sorted(manifest_dir.glob("*.jsonl")):
        entries = read_manifest(p)
        stats[p.stem] = {**summarize(entries), "rejected": rejected.get(p.stem, stats.get(p.stem, {}).get("rejected", {}))}
    path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", nargs="+", required=True,
                    help=f"{', '.join(DATASETS)}, 'all', or folder:<name> for a generic folder dataset")
    ap.add_argument("--data-root", default="data", help="folder that holds raw/, audio/ and manifests/")
    ap.add_argument("--raw", help="raw folder (default: <data-root>/raw/<dataset>)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    data_root = Path(args.data_root).resolve()
    names = list(DATASETS) if args.dataset == ["all"] else args.dataset
    rejected: dict = {}
    for name in names:
        kind, _, folder_name = name.partition(":")
        raw = Path(args.raw) if args.raw else data_root / "raw" / (folder_name or kind)
        print(f"[{name}] from {raw}", flush=True)
        if kind == "folder":
            result = prep_folder(raw, data_root, args.workers, rejected, folder_name or None)
        elif kind in DATASETS:
            result = DATASETS[kind](raw, data_root, args.workers, rejected)
        else:
            ap.error(f"unknown dataset {name}")
        for key, entries in result.items():
            n = write_manifest(data_root / "manifests" / f"{key}.jsonl", entries)
            print(f"  wrote manifests/{key}.jsonl ({n} utterances, {summarize(entries)['hours']} h)", flush=True)

    removed = dedupe_manifests(data_root / "manifests")
    if any(removed.values()):
        print("  removed from training (sentence also in dev/test):", {k: v for k, v in removed.items() if v})
    stats = write_stats(data_root / "manifests", rejected)
    totals = defaultdict(float)
    for key, s in stats.items():
        totals[key.split("_")[0]] += s["hours"]
    print("hours per split:", {k: round(v, 1) for k, v in totals.items()})


if __name__ == "__main__":
    main()
