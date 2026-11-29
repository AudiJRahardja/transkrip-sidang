from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sidang.lm.ngram import build_vocab, encode_corpus, train_kneser_ney  # noqa: E402


def read_lines(path: Path, limit: int | None = None):
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if limit is not None and i >= limit:
                break
            line = line.strip()
            if line:
                yield line


def expand(path: str) -> Path:
    return Path(path.replace("~", str(Path.home()), 1)) if path.startswith("~") else ROOT / path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train our own word n-gram language model (modified Kneser-Ney).")
    ap.add_argument("--config", default="config/models/language_model.toml")
    args = ap.parse_args(argv)
    cfg = tomllib.loads((ROOT / args.config).read_text(encoding="utf-8"))
    sources = cfg["sources"]
    t0 = time.time()

    def corpus():
        for src in sources:
            for _ in range(int(src.get("repeat", 1))):
                yield from read_lines(expand(src["path"]), src.get("max_lines"))

    from sidang.text.glossary import HOTWORDS, TERMS
    from sidang.data.textnorm import normalize_training_text

    keep = set((normalize_training_text(HOTWORDS + " " + " ".join(TERMS)) or "").split())
    vocab = build_vocab(corpus(), cfg.get("min_count", 3), cfg.get("max_vocab", 300_000), keep)
    print(f"vocabulary {len(vocab):,} words ({time.time() - t0:.0f} s)", flush=True)
    ids = encode_corpus(corpus(), vocab)
    unk = vocab.index("<unk>")
    print(f"{len(ids):,} tokens, {np.mean(ids == unk) * 100:.2f} % unknown ({time.time() - t0:.0f} s)", flush=True)
    lm = train_kneser_ney(ids, vocab, cfg.get("order", 3), tuple(cfg.get("prune", [])),
                          cfg.get("unk_log10"), log=lambda m: print(m, flush=True))
    del ids
    out = expand(cfg["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    lm.save(out)
    print(f"saved {out} with {lm.num_ngrams()} n-grams ({time.time() - t0:.0f} s)", flush=True)

    report = {"ngrams": lm.num_ngrams(), "vocab": len(vocab), "perplexity": {}}
    for name in cfg.get("perplexity_on", []):
        p = ROOT / "data" / "manifests" / f"{name}.jsonl"
        if p.exists():
            texts = [json.loads(line)["text"] for line in open(p, encoding="utf-8")]
            report["perplexity"][name] = lm.perplexity(texts)
            print(f"perplexity on {name}: {report['perplexity'][name]:.1f}", flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
