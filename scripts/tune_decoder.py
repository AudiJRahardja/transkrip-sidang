from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sidang.asr.ctc_decode import greedy_text  # noqa: E402
from sidang.asr.decoder import BeamDecoder, Hotwords  # noqa: E402
from sidang.eval.metrics import levenshtein, normalize_for_wer  # noqa: E402

CACHE = ROOT / "runs" / "decoder_cache"


def log_probs_for(checkpoint: Path, manifest: Path) -> tuple[list[np.ndarray], list[str], list[str]]:
    out = CACHE / f"{checkpoint.parent.name}_{checkpoint.stem}_{manifest.stem}.npz"
    if manifest.stem == "mk_test" and not out.exists():
        raise SystemExit(f"{out} not found: run scripts/prepare_mk_test.py first")
    if out.exists():
        data = np.load(out, allow_pickle=True)
        if "groups" in data.files:
            return list(data["lp"]), (list(data["refs"]), list(data["groups"])), list(data["vocab"])
        return list(data["lp"]), list(data["refs"]), list(data["vocab"])
    import torch

    from sidang.asr.ctc_engine import load_checkpoint
    from sidang.data.audio_io import read_audio
    from sidang.data.manifest import data_root_of, read_manifest

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, _ = load_checkpoint(checkpoint, device)
    root = data_root_of(manifest)
    lps, refs = [], []
    for e in read_manifest(manifest):
        audio = read_audio(root / e.path)
        x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))[None].to(device)
        with torch.inference_mode():
            lp, olen = model(x, torch.tensor([x.shape[1]], device=device))
        lps.append(lp[0, : int(olen[0])].float().cpu().numpy().astype(np.float16))
        refs.append(e.text)
    CACHE.mkdir(parents=True, exist_ok=True)
    arr = np.empty(len(lps), dtype=object)
    arr[:] = lps
    np.savez(out, lp=arr, refs=np.array(refs, dtype=object), vocab=np.array(tok.vocab, dtype=object))
    return lps, refs, list(tok.vocab)


_STATE: dict = {}


def _init(vocab, lm_path, opts, hot_text):
    lm = None
    if lm_path:
        from sidang.lm.ngram import NGramLM

        lm = NGramLM.load(lm_path)
    _STATE["vocab"] = vocab
    _STATE["lm"] = lm
    _STATE["hot"] = hot_text


def _decode_chunk(args):
    lps, opts = args
    vocab, lm = _STATE["vocab"], _STATE["lm"]
    if opts["mode"] == "greedy":
        return [greedy_text(lp.astype(np.float32), vocab, 0) for lp in lps]
    hot = Hotwords.from_text(_STATE["hot"], opts.get("hot_bonus", 2.0)) if opts.get("hot_bonus") else None
    dec = BeamDecoder(vocab, 0, beam_size=opts["beam"], lm=lm if opts["mode"] == "lm" else None,
                      lm_weight=opts.get("alpha", 0.0), word_bonus=opts.get("beta", 0.0), hotwords=hot,
                      oov_penalty=opts.get("oov", 0.0))
    return [dec.text(lp.astype(np.float32)) for lp in lps]


def score(refs, hyps: list[str]) -> dict:
    if isinstance(refs, tuple):
        texts, groups = refs
        joined: dict = {}
        for g, h in zip(groups, hyps):
            joined.setdefault(int(g), []).append(h)
        refs = [" ".join(t for t, gg in zip(texts, groups) if int(gg) == g and t) for g in sorted(joined)]
        hyps = [" ".join(joined[g]) for g in sorted(joined)]
    w = [0, 0]
    c = [0, 0]
    for r, h in zip(refs, hyps):
        rw, hw = normalize_for_wer(r), normalize_for_wer(h)
        w[0] += levenshtein(rw, hw)
        w[1] += len(rw)
        c[0] += levenshtein(" ".join(rw), " ".join(hw))
        c[1] += len(" ".join(rw))
    return {"wer": w[0] / max(w[1], 1), "cer": c[0] / max(c[1], 1)}


def run(pool, lps, opts, workers):
    n = max(1, len(lps) // (workers * 4))
    chunks = [(lps[i:i + n], opts) for i in range(0, len(lps), n)]
    out = []
    for part in pool.map(_decode_chunk, chunks):
        out.extend(part)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compare decoders and tune the language model weight on dev sets.")
    ap.add_argument("--checkpoint", default="checkpoints/asr/best.pt")
    ap.add_argument("--dev", nargs="+", default=["data/manifests/dev_commonvoice.jsonl",
                                                  "data/manifests/dev_fleurs.jsonl"])
    ap.add_argument("--test", nargs="*", default=["data/manifests/test_commonvoice.jsonl",
                                                   "data/manifests/test_fleurs.jsonl",
                                                   "data/manifests/test_librivox.jsonl"])
    ap.add_argument("--lm", default="")
    ap.add_argument("--beam", type=int, default=16)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.9, 1.2])
    ap.add_argument("--betas", type=float, nargs="+", default=[0.0, 1.0, 2.0, 3.0])
    ap.add_argument("--oov", type=float, default=10.0)
    ap.add_argument("--hot-bonus", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--out", default="runs/decoder_results.json")
    args = ap.parse_args(argv)

    from sidang.text.glossary import HOTWORDS, TERMS

    hot_text = HOTWORDS + " " + " ".join(TERMS)
    ckpt = ROOT / args.checkpoint
    dev_lp, dev_ref, vocab = [], [], None
    for m in args.dev:
        lp, ref, vocab = log_probs_for(ckpt, ROOT / m)
        dev_lp += lp
        dev_ref += ref
    tests = {}
    for m in args.test:
        lp, ref, _ = log_probs_for(ckpt, ROOT / m)
        tests[Path(m).stem] = (lp, ref)
    print(f"dev utterances {len(dev_lp)}, test sets {list(tests)}", flush=True)

    results = {"checkpoint": args.checkpoint, "lm": args.lm, "beam": args.beam, "dev": {}, "test": {}}
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(vocab, args.lm, None, hot_text)) as pool:
        best = None
        if args.lm:
            for a, b in itertools.product(args.alphas, args.betas):
                t0 = time.time()
                opts = {"mode": "lm", "beam": args.beam, "alpha": a, "beta": b, "oov": args.oov}
                res = score(dev_ref, run(pool, dev_lp, opts, args.workers))
                results["dev"][f"alpha={a} beta={b}"] = res
                print(f"dev alpha {a:.2f} beta {b:.2f}: WER {res['wer']:.4f} CER {res['cer']:.4f} "
                      f"({time.time() - t0:.0f} s)", flush=True)
                if best is None or res["wer"] < best[0]:
                    best = (res["wer"], a, b)
            results["best"] = {"alpha": best[1], "beta": best[2], "dev_wer": best[0]}
            print(f"best on dev: alpha {best[1]} beta {best[2]} WER {best[0]:.4f}", flush=True)
        variants = {"greedy": {"mode": "greedy"}, "beam": {"mode": "beam", "beam": args.beam}}
        if best:
            lm_opts = {"mode": "lm", "beam": args.beam, "alpha": best[1], "beta": best[2], "oov": args.oov}
            variants["beam + LM"] = lm_opts
            variants["beam + LM + hotwords"] = {**lm_opts, "hot_bonus": args.hot_bonus}
        for name, (lp, ref) in [("dev", (dev_lp, dev_ref))] + list(tests.items()):
            for v, opts in variants.items():
                res = score(ref, run(pool, lp, opts, args.workers))
                results["test"].setdefault(name, {})[v] = res
                print(f"{name:18s} {v:22s} WER {res['wer']:.4f} CER {res['cer']:.4f}", flush=True)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
