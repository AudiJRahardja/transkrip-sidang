from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sidang.lm.corpus import LeakFilter, header_cases, pdf_text, risalah_sentences, wiki_sentences  # noqa: E402

HELD_OUT = ["dev_commonvoice", "dev_fleurs", "test_commonvoice", "test_fleurs", "test_librivox"]
TRAIN = ["train_commonvoice", "train_commonvoice-dev", "train_commonvoice-other", "train_fleurs",
         "train_librivox", "train_yodas"]
TEST_HEARINGS = ROOT / "config" / "court_test_hearings.json"


def held_out_texts(manifests: Path) -> list[str]:
    out = []
    for name in HELD_OUT:
        p = manifests / f"{name}.jsonl"
        if p.exists():
            out += [json.loads(line)["text"] for line in open(p, encoding="utf-8")]
    return out


def write_lines(path: Path, lines, leak: LeakFilter, every: int = 200_000) -> tuple[int, int, int]:
    kept = dropped = words = 0
    tmp = path.with_suffix(".partial")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for s in lines:
            if not leak.ok(s):
                dropped += 1
                continue
            fh.write(s + "\n")
            kept += 1
            words += len(s.split())
            if kept % every == 0:
                print(f"  {path.name}: {kept:,} sentences, {words:,} words", flush=True)
    tmp.replace(path)
    return kept, dropped, words


def fetch(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    quoted = urllib.parse.quote(url, safe=":/")
    req = urllib.request.Request(quoted, headers={"User-Agent": "transkrip-sidang research (text corpus)"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
    except Exception as exc:
        print("  failed", dest.name, exc, flush=True)
        return False
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return True


def risalah(args, leak: LeakFilter) -> None:
    rows = [json.loads(line) for line in open(args.list, encoding="utf-8")]
    test = json.loads(TEST_HEARINGS.read_text(encoding="utf-8"))
    blocked_cases = set(test["cases"])
    blocked_ids = {h["id"] for h in test["hearings"]}
    pdf_dir = args.text_dir / "risalah_pdf"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    used, skipped = [], 0

    def lines():
        nonlocal skipped
        for i, row in enumerate(rows):
            url = row["pdf"]
            file_id = url.rsplit("/", 1)[-1].split("_", 1)[0]
            if file_id in blocked_ids:
                skipped += 1
                continue
            dest = pdf_dir / f"{file_id}.pdf"
            fresh = not dest.exists()
            if not fetch(url, dest):
                continue
            if fresh:
                time.sleep(args.delay)
            try:
                text = pdf_text(dest)
            except Exception as exc:
                print("  unreadable", dest.name, exc, flush=True)
                continue
            if header_cases(text) & blocked_cases:
                skipped += 1
                continue
            used.append(url)
            if i % 50 == 0:
                print(f"  risalah {i}/{len(rows)}", flush=True)
            yield from risalah_sentences(text)

    stats = write_lines(args.text_dir / "risalah.txt", lines(), leak, every=20_000)
    (args.text_dir / "risalah_used.json").write_text(json.dumps(used, indent=0), encoding="utf-8")
    print(f"risalah: {stats[0]:,} sentences, {stats[2]:,} words, {stats[1]:,} dropped as overlap, "
          f"{skipped} test-hearing files skipped, {len(used)} files used")


def asr_text(args, leak: LeakFilter) -> None:
    def lines():
        for name in TRAIN:
            p = args.manifests / f"{name}.jsonl"
            if p.exists():
                for line in open(p, encoding="utf-8"):
                    yield json.loads(line)["text"]

    stats = write_lines(args.text_dir / "asr_train.txt", lines(), leak)
    print(f"asr train text: {stats[0]:,} sentences, {stats[2]:,} words, {stats[1]:,} dropped as overlap")


def wiki(args, leak: LeakFilter) -> None:
    stats = write_lines(args.text_dir / "wiki.txt", wiki_sentences(args.wiki), leak)
    print(f"wikipedia: {stats[0]:,} sentences, {stats[2]:,} words, {stats[1]:,} dropped as overlap")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the text for the language model: Wikipedia, MK hearing "
                                             "transcripts and our speech training text. Dev and test sentences "
                                             "and the MK test hearings are left out.")
    ap.add_argument("part", choices=["wiki", "risalah", "asr"])
    ap.add_argument("--text-dir", type=Path, default=Path.home() / "sidang-data" / "text")
    ap.add_argument("--manifests", type=Path, default=ROOT / "data" / "manifests")
    ap.add_argument("--wiki", type=Path, default=Path.home() / "sidang-data" / "text" /
                    "idwiki-latest-pages-articles.xml.bz2")
    ap.add_argument("--list", type=Path, default=Path.home() / "sidang-data" / "text" / "risalah_list.jsonl")
    ap.add_argument("--delay", type=float, default=1.0)
    args = ap.parse_args(argv)
    args.text_dir.mkdir(parents=True, exist_ok=True)
    leak = LeakFilter(held_out_texts(args.manifests))
    {"wiki": wiki, "risalah": risalah, "asr": asr_text}[args.part](args, leak)


if __name__ == "__main__":
    main()
