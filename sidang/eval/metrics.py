"""Quality metrics.

* WER / CER - word / character error rate of the transcript (lower is better)
* legal_entity_recall - share of legal references (Pasal, UU, Rp, dates, case numbers) recognized exactly
* DER - diarization error rate: share of speech time given to the wrong speaker / missed / extra
* ROUGE-L - overlap between a generated and a human-written summary
"""

from __future__ import annotations

import itertools
import re

from ..text.legal import extract_legal_refs
from ..text.normalize import normalize_text


def normalize_for_wer(text: str) -> list[str]:
    text = text.lower().replace("-", " ")
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


def edit_ops(ref: list, hyp: list) -> dict:
    """Levenshtein alignment counts: substitutions, deletions, insertions."""
    n, m = len(ref), len(hyp)
    d = [[(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)]   # (cost, S, D, I)
    for i in range(1, n + 1):
        d[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        d[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                d[i][j] = d[i - 1][j - 1]
                continue
            c, s, de, ins = d[i - 1][j - 1]
            best = (c + 1, s + 1, de, ins)
            c, s, de, ins = d[i - 1][j]
            best = min(best, (c + 1, s, de + 1, ins))
            c, s, de, ins = d[i][j - 1]
            best = min(best, (c + 1, s, de, ins + 1))
            d[i][j] = best
    cost, s, de, ins = d[n][m]
    return {"errors": cost, "sub": s, "del": de, "ins": ins, "ref_len": n}


def wer(reference: str, hypothesis: str) -> dict:
    ops = edit_ops(normalize_for_wer(reference), normalize_for_wer(hypothesis))
    ops["wer"] = ops["errors"] / max(1, ops["ref_len"])
    return ops


def cer(reference: str, hypothesis: str) -> float:
    r = list(" ".join(normalize_for_wer(reference)))
    h = list(" ".join(normalize_for_wer(hypothesis)))
    return edit_ops(r, h)["errors"] / max(1, len(r))


def legal_entity_recall(reference: str, hypothesis: str) -> dict:
    """Both texts are normalized first, so "pasal dua" and "Pasal 2" count as the same."""
    ref = extract_legal_refs(normalize_text(reference))
    hyp = extract_legal_refs(normalize_text(hypothesis))
    total = found = 0
    missed = []
    for kind, items in ref.items():
        for item in items:
            total += 1
            if item in hyp.get(kind, []):
                found += 1
            else:
                missed.append(item)
    return {"recall": found / total if total else 1.0, "total": total, "found": found, "missed": missed}


Turn = tuple[float, float, str]


def der(reference: list[Turn], hypothesis: list[Turn], step: float = 0.01) -> dict:
    """Frame-based diarization error rate with the best one-to-one speaker mapping."""
    end = max([e for _, e, _ in reference + hypothesis] + [0.0])
    n = int(end / step) + 1

    def frames(turns):
        out = [set() for _ in range(n)]
        for s, e, spk in turns:
            for k in range(int(s / step), min(n, int(e / step))):
                out[k].add(spk)
        return out

    ref_f, hyp_f = frames(reference), frames(hypothesis)
    ref_spk = sorted({t[2] for t in reference})
    hyp_spk = sorted({t[2] for t in hypothesis})

    # overlap matrix, then best mapping (exhaustive when small, greedy otherwise)
    overlap = {(r, h): 0 for r in ref_spk for h in hyp_spk}
    for rf, hf in zip(ref_f, hyp_f):
        for r in rf:
            for h in hf:
                overlap[(r, h)] += 1
    if len(hyp_spk) <= 7 and len(ref_spk) <= 7:
        best, mapping = -1, {}
        for perm in itertools.permutations(ref_spk + [None] * max(0, len(hyp_spk) - len(ref_spk)), len(hyp_spk)):
            score = sum(overlap.get((r, h), 0) for h, r in zip(hyp_spk, perm) if r)
            if score > best:
                best, mapping = score, {h: r for h, r in zip(hyp_spk, perm) if r}
    else:
        mapping, used = {}, set()
        for (r, h), _v in sorted(overlap.items(), key=lambda kv: -kv[1]):
            if h not in mapping and r not in used:
                mapping[h] = r
                used.add(r)

    miss = fa = conf = ref_total = 0
    for rf, hf in zip(ref_f, hyp_f):
        ref_total += len(rf)
        mapped = {mapping.get(h) for h in hf}
        n_ref, n_hyp = len(rf), len(hf)
        correct = len(rf & mapped)
        miss += max(0, n_ref - n_hyp)
        fa += max(0, n_hyp - n_ref)
        conf += min(n_ref, n_hyp) - correct
    total = max(1, ref_total)
    return {"der": (miss + fa + conf) / total, "miss": miss / total, "false_alarm": fa / total,
            "confusion": conf / total, "mapping": mapping}


def rouge_l(reference: str, candidate: str) -> dict:
    r, c = normalize_for_wer(reference), normalize_for_wer(candidate)
    if not r or not c:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    prev = [0] * (len(c) + 1)
    for x in r:
        cur = [0]
        for j, y in enumerate(c, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    lcs = prev[-1]
    p, rc = lcs / len(c), lcs / len(r)
    return {"precision": p, "recall": rc, "f1": 0.0 if lcs == 0 else 2 * p * rc / (p + rc)}
