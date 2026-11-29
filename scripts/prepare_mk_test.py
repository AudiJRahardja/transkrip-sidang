from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sidang.asr.ctc_decode import greedy_text  # noqa: E402
from sidang.data.textnorm import normalize_training_text  # noqa: E402
from sidang.eval.risalah import parse_risalah  # noqa: E402
from sidang.lm.corpus import pdf_text  # noqa: E402

SR = 16000
STAGE = re.compile(r"\b(SIDANG (DIBUKA|DITUTUP|DISKORS|DILANJUTKAN)[^a-z]*?(WIB|\d{2}[.:]\d{2})|KETUK PALU \d+ ?X)", re.I)
TRAILER = re.compile(r"\bJakarta, \d{1,2} \w+ \d{4}.*$", re.S)
NOTE = re.compile(r"\((?![A-Za-z0-9]{1,3}\))[^()]{0,120}\)")
KEEP = re.compile(r"\(([A-Za-z0-9]{1,3})\)")


def clean_turn(text: str) -> str:
    text = STAGE.sub(" ", text)
    text = TRAILER.sub(" ", text)
    text = NOTE.sub(" ", text)
    text = KEEP.sub(r" \1 ", text)
    return normalize_training_text(text) or ""


def split_points(audio: np.ndarray, max_s: float = 25.0, look_s: float = 5.0) -> list[tuple[int, int]]:
    hop = SR // 100
    out, start = [], 0
    while len(audio) - start > max_s * SR:
        lo, hi = start + int((max_s - look_s) * SR), start + int(max_s * SR)
        frames = audio[lo:hi][: (hi - lo) // hop * hop].reshape(-1, hop)
        cut = lo + int(np.argmin((frames ** 2).mean(axis=1))) * hop
        out.append((start, cut))
        start = cut
    out.append((start, len(audio)))
    return out


def log_probs(model, audio: np.ndarray, device: str) -> np.ndarray:
    import torch

    parts = []
    for a, b in split_points(audio):
        if b - a < 1600:
            continue
        x = torch.from_numpy(np.ascontiguousarray(audio[a:b]))[None].to(device)
        with torch.inference_mode():
            lp, olen = model(x, torch.tensor([x.shape[1]], device=device))
        parts.append(lp[0, : int(olen[0])].float().cpu().numpy())
    return np.concatenate(parts) if parts else np.zeros((0, 1), dtype=np.float32)


class LazyAudio:
    def __init__(self, path):
        import soundfile as sf

        self.file = sf.SoundFile(str(path))
        self.sr = self.file.samplerate
        self.duration = self.file.frames / self.sr

    def window(self, a: float, b: float) -> np.ndarray:
        from sidang.data.audio_io import resample

        a, b = max(a, 0.0), min(b, self.duration)
        self.file.seek(int(a * self.sr))
        x = self.file.read(int((b - a) * self.sr), dtype="float32", always_2d=True).mean(axis=1)
        return resample(x, self.sr, SR) if self.sr != SR else x


def best_offset(model, audio, turns, vocab, device, search_s: float = 90.0) -> float:
    from sidang.eval.metrics import cer

    probe = [t for t in turns if t.end and 3 <= t.end - t.start <= 60 and clean_turn(t.text)][:6]
    best = (9.0, 0.0)
    for off in np.arange(-search_s, search_s + 0.1, 3.0):
        refs, hyps = [], []
        for t in probe:
            a, b = t.start + off, t.end + off
            if a < 0 or b > audio.duration:
                continue
            refs.append(clean_turn(t.text))
            hyps.append(greedy_text(log_probs(model, audio.window(a, b), device), vocab))
        if refs:
            score = cer(" ".join(refs), " ".join(hyps))
            if score < best[0]:
                best = (score, float(off))
    return best[1]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Turn the MK test hearings into per-turn test items: audio window "
                                             "from the transcript timestamps, reference text from the transcript.")
    ap.add_argument("--checkpoint", default="checkpoints/asr/best.pt")
    ap.add_argument("--dir", type=Path, default=Path.home() / "sidang-data" / "mk" / "test")
    ap.add_argument("--only", nargs="*", help="hearing ids to process (default: all)")
    args = ap.parse_args(argv)
    import torch

    from sidang.asr.ctc_engine import load_checkpoint
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = ROOT / args.checkpoint
    model, tok, _ = load_checkpoint(ckpt, device)
    test = json.loads((ROOT / "config" / "mk_test_hearings.json").read_text(encoding="utf-8"))
    cache = ROOT / "runs" / "decoder_cache"
    cache.mkdir(parents=True, exist_ok=True)
    prefix = f"{ckpt.parent.name}_{ckpt.stem}_mk"
    for h in test["hearings"]:
        part = cache / f"{prefix}_{h['id']}.npz"
        if (args.only and h["id"] not in args.only) or part.exists():
            continue
        audio = LazyAudio(args.dir / f"{h['id']}.mp3")
        turns = parse_risalah(pdf_text(args.dir / f"{h['id']}.pdf"))
        dur = audio.duration
        if turns and turns[-1].end is None:
            turns[-1].end = min(dur, turns[-1].start + len(turns[-1].text.split()) / 2.0 + 5)
        off = best_offset(model, audio, turns, tok.vocab, device)
        texts = [clean_turn(t.text) for t in turns]
        ref = " ".join(t for t in texts if t)
        begin = max(0.0, turns[0].start + off - 2.0)
        end = min(dur, (turns[-1].end or turns[-1].start) + off + 5.0)
        lps = []
        pos = begin
        while pos < end - 1.0:
            piece = audio.window(pos, min(end, pos + 600.0))
            for a, b in split_points(piece):
                if b - a >= 1600:
                    lps.append(log_probs(model, piece[a:b], device).astype(np.float16))
            pos += 600.0
        refs = [ref] + [""] * (len(lps) - 1)
        raw = [" ".join(t.text for t in turns)] + [""] * (len(lps) - 1)
        info = {"id": h["id"], "minutes": round(dur / 60, 1), "scored_minutes": round((end - begin) / 60, 1),
                "offset_s": off, "turns": len(turns), "words": len(ref.split()), "chunks": len(lps)}
        save(part, lps, refs, raw, tok.vocab, info)
        print(info, flush=True)

    lps, refs, raw, infos, groups = [], [], [], [], []
    for g, h in enumerate(test["hearings"]):
        part = cache / f"{prefix}_{h['id']}.npz"
        if not part.exists():
            print("not ready yet:", h["id"])
            return
        d = np.load(part, allow_pickle=True)
        lps += list(d["lp"])
        groups += [g] * len(d["lp"])
        refs += list(d["refs"])
        raw += list(d["raw"])
        infos.append(json.loads(str(d["info"])))
    out = cache / f"{prefix}_test.npz"
    save(out, lps, refs, raw, tok.vocab, infos, groups)
    out.with_suffix(".json").write_text(json.dumps(infos, indent=1), encoding="utf-8")
    print("wrote", out, f"{len(refs)} audio chunks, {sum(i['words'] for i in infos)} words, "
          f"{sum(i['minutes'] for i in infos):.0f} minutes")


def save(path: Path, lps, refs, raw, vocab, info, groups=None) -> None:
    arr = np.empty(len(lps), dtype=object)
    arr[:] = lps
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, lp=arr, refs=np.array(refs, dtype=object), raw=np.array(raw, dtype=object),
             vocab=np.array(vocab, dtype=object), info=np.array(json.dumps(info)),
             groups=np.array(groups if groups is not None else [0] * len(lps)))
    tmp.replace(path)


if __name__ == "__main__":
    main()
