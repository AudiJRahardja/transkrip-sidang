from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..eval.metrics import levenshtein
from .align import TimedWord


@dataclass
class Match:
    start: int
    end: int
    cost: float


def _codes(words: list[str], table: dict) -> tuple[np.ndarray, np.ndarray]:
    full = np.array([table.setdefault(w, len(table)) for w in words], dtype=np.int64)
    head = np.array([table.setdefault("#" + w[:3], len(table)) for w in words], dtype=np.int64)
    return full, head


def _cost_matrix(hyp: list[str], ref: list[str]) -> np.ndarray:
    table: dict = {}
    hf, hh = _codes(hyp, table)
    rf, rh = _codes(ref, table)
    cost = np.ones((len(hyp), len(ref)))
    cost[hh[:, None] == rh[None, :]] = 0.5
    cost[hf[:, None] == rf[None, :]] = 0.0
    return cost


def _free_start_rows(cost: np.ndarray) -> np.ndarray:
    n, m = cost.shape
    row = np.zeros(m + 1)
    steps = np.arange(m + 1, dtype=np.float64)
    for i in range(n):
        diag = np.concatenate(([np.inf], row[:-1] + cost[i]))
        up = row + 1.0
        tmp = np.minimum(diag, up)
        tmp[0] = i + 1.0
        row = steps + np.minimum.accumulate(tmp - steps)
    return row


def locate(hyp: list[str], ref: list[str]) -> Match | None:
    if not hyp or not ref:
        return None
    cost = _cost_matrix(hyp, ref)
    last = _free_start_rows(cost)
    end = int(np.argmin(last[1:])) + 1
    back = _free_start_rows(cost[::-1, :end][:, ::-1])
    start = end - (int(np.argmin(back[1:])) + 1)
    return Match(start, end, float(last[end]))


def segment_hyp(words: list[TimedWord], min_s: float = 4.0, max_s: float = 20.0, pause_s: float = 0.3
                ) -> list[list[TimedWord]]:
    out, cur = [], []
    for w in words:
        if cur and (w.start - cur[-1].end >= pause_s and cur[-1].end - cur[0].start >= min_s
                    or w.end - cur[0].start > max_s):
            out.append(cur)
            cur = []
        cur.append(w)
    if cur:
        out.append(cur)
    return [s for s in out if s[-1].end - s[0].start >= 1.0]


def char_error(ref: str, hyp: str) -> float:
    return levenshtein(ref, hyp) / max(1, len(ref))


def ref_word_times(turns: list[tuple[float, float, str]]) -> tuple[list[str], np.ndarray]:
    words, times = [], []
    for start, end, text in turns:
        ws = text.split()
        if not ws:
            continue
        span = max(end - start, 0.5)
        for k, w in enumerate(ws):
            words.append(w)
            times.append(start + span * (k + 0.5) / len(ws))
    return words, np.asarray(times)
