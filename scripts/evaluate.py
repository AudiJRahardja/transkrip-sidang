"""Compare our transcript with a reference and print a quality report.

Reference can be:
  * an MK Risalah Sidang converted to text   (pdftotext -layout risalah.pdf risalah.txt)
  * a plain .txt file with the correct transcript
Hypothesis: the .json written by scripts/transcribe.py or by the app's export.

    python scripts/evaluate.py --ref data/mk/risalah_189.txt --hyp exports/sidang_189.json
    python scripts/evaluate.py --ref ref.txt --hyp exports/x.json --summary-ref human_summary.txt
    python scripts/evaluate.py --ref data/mk/ --hyp exports/ --csv reports/results.csv   # whole folder

Note: an MK risalah often starts the clock at a different moment than the audio file. Use
--offset (seconds to add to reference times) before trusting DER.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sidang.eval import (cer, der, legal_entity_recall, parse_risalah, reference_speaker_turns,  # noqa: E402
                         reference_text, rouge_l, wer)
from sidang.text import normalize_text  # noqa: E402


def load_ref(path: Path, offset: float):
    text = path.read_text(encoding="utf-8", errors="ignore")
    turns = parse_risalah(text)
    if turns:
        for t in turns:
            t.start += offset
            if t.end is not None:
                t.end += offset
        return reference_text(turns), turns
    return " ".join(text.split()), None


def evaluate_pair(ref_path: Path, hyp_path: Path, offset: float = 0.0, summary_ref: Path | None = None) -> dict:
    ref_text, ref_turns = load_ref(ref_path, offset)
    hyp = json.loads(hyp_path.read_text(encoding="utf-8"))
    utts = hyp["utterances"]
    hyp_text = " ".join(u["text"] for u in utts)
    raw_text = " ".join(u.get("raw_text") or u["text"] for u in utts)

    # both sides use written numbers ("Pasal 340"), so spelling of numbers is not counted as an error
    w = wer(normalize_text(ref_text), hyp_text)
    row = {
        "file": hyp_path.name,
        "ref_words": w["ref_len"],
        "wer": round(w["wer"], 4),
        "wer_raw_model": round(wer(ref_text, raw_text)["wer"], 4),   # before our clean-up
        "sub": w["sub"], "del": w["del"], "ins": w["ins"],
        "cer": round(cer(normalize_text(ref_text), hyp_text), 4),
    }
    legal = legal_entity_recall(ref_text, hyp_text)
    row.update({"legal_recall": round(legal["recall"], 4), "legal_total": legal["total"],
                "legal_missed": "; ".join(legal["missed"][:10])})
    if ref_turns:
        last = max(u["end"] for u in utts) if utts else None
        d = der(reference_speaker_turns(ref_turns, last), [(u["start"], u["end"], u["speaker"]) for u in utts])
        row.update({"der": round(d["der"], 4), "der_miss": round(d["miss"], 4),
                    "der_fa": round(d["false_alarm"], 4), "der_conf": round(d["confusion"], 4),
                    "ref_speakers": len({t.role_raw + t.name for t in ref_turns}),
                    "hyp_speakers": len({u["speaker"] for u in utts})})
    if summary_ref and hyp.get("summary"):
        ours = " ".join(p["text"] for p in hyp["summary"].get("overview", []))
        row["rouge_l_f1"] = round(rouge_l(summary_ref.read_text(encoding="utf-8"), ours)["f1"], 4)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--summary-ref")
    ap.add_argument("--csv")
    args = ap.parse_args()

    ref, hyp = Path(args.ref), Path(args.hyp)
    if ref.is_dir():
        pairs = [(r, hyp / f"{r.stem}.json") for r in sorted(ref.glob("*.txt")) if (hyp / f"{r.stem}.json").exists()]
    else:
        pairs = [(ref, hyp)]
    rows = [evaluate_pair(r, h, args.offset, Path(args.summary_ref) if args.summary_ref else None) for r, h in pairs]

    for row in rows:
        print(f"\n== {row['file']} ==")
        for k, v in row.items():
            if k != "file":
                print(f"  {k:14s} {v}")
    if len(rows) > 1:
        words = sum(r["ref_words"] for r in rows)
        print(f"\nOverall WER (word-weighted): {sum(r['wer'] * r['ref_words'] for r in rows) / max(1, words):.4f}")
    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {args.csv}")


if __name__ == "__main__":
    main()
