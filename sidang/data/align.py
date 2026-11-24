from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NEG_INF = -1e30


@dataclass
class TokenSpan:
    token: int
    start: int
    end: int
    score: float


@dataclass
class TimedWord:
    text: str
    start: float
    end: float
    score: float


@dataclass
class Segment:
    start: float
    end: float
    text: str
    score: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def ctc_forced_align(log_probs: np.ndarray, targets: list[int], blank: int = 0
                     ) -> tuple[list[TokenSpan], float]:
    lp = np.asarray(log_probs, dtype=np.float64)
    T = lp.shape[0]
    L = len(targets)
    if L == 0:
        raise ValueError("empty target")
    ext = np.full(2 * L + 1, blank, dtype=np.int64)
    ext[1::2] = targets
    S = len(ext)
    repeats = sum(1 for a, b in zip(targets, targets[1:]) if a == b)
    if T < L + repeats:
        raise ValueError(f"audio too short: {T} frames for {L} tokens")

    can_skip = np.zeros(S, dtype=bool)
    can_skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])

    alpha = np.full(S, NEG_INF)
    alpha[0] = lp[0, ext[0]]
    alpha[1] = lp[0, ext[1]]
    back = np.zeros((T, S), dtype=np.int8)
    for t in range(1, T):
        stay = alpha
        step = np.concatenate(([NEG_INF], alpha[:-1]))
        skip = np.where(can_skip, np.concatenate(([NEG_INF, NEG_INF], alpha[:-2])), NEG_INF)
        cand = np.stack([stay, step, skip])
        choice = cand.argmax(axis=0)
        alpha = cand[choice, np.arange(S)] + lp[t, ext]
        back[t] = choice

    s = S - 1 if alpha[S - 1] >= alpha[S - 2] else S - 2
    total = alpha[s]
    path = np.empty(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= back[t, s]

    spans: list[TokenSpan] = []
    for i in range(L):
        frames = np.nonzero(path == 2 * i + 1)[0]
        tok = int(ext[2 * i + 1])
        spans.append(TokenSpan(tok, int(frames[0]), int(frames[-1]), float(lp[frames, tok].mean())))
    return spans, float(total / T)


def word_times(spans: list[TokenSpan], targets: list[int], space_id: int, id_to_char: dict[int, str],
               frame_s: float, offset: float = 0.0) -> list[TimedWord]:
    words: list[TimedWord] = []
    cur: list[TokenSpan] = []

    def close():
        if cur:
            text = "".join(id_to_char[s.token] for s in cur)
            words.append(TimedWord(text, offset + cur[0].start * frame_s, offset + (cur[-1].end + 1) * frame_s,
                                   float(np.mean([s.score for s in cur]))))

    for span, tok in zip(spans, targets):
        if tok == space_id:
            close()
            cur = []
        else:
            cur.append(span)
    close()
    return words


def cut_segments(words: list[TimedWord], min_s: float = 5.0, max_s: float = 20.0, pause_s: float = 0.25,
                 pad_s: float = 0.15) -> list[Segment]:
    segments: list[Segment] = []
    start = 0
    n = len(words)
    while start < n:
        best_cut = None
        for end in range(start, n):
            dur = words[end].end - words[start].start
            if dur > max_s:
                break
            gap = (words[end + 1].start - words[end].end) if end + 1 < n else float("inf")
            if dur >= min_s and gap >= pause_s:
                best_cut = end
                if gap == float("inf"):
                    break
        if best_cut is None:
            best_cut = start
            while best_cut + 1 < n and words[best_cut + 1].end - words[start].start <= max_s:
                best_cut += 1
        chunk = words[start:best_cut + 1]
        segments.append(Segment(max(0.0, chunk[0].start - pad_s), chunk[-1].end + pad_s,
                                " ".join(w.text for w in chunk), float(np.mean([w.score for w in chunk]))))
        start = best_cut + 1
    return segments


def turn_windows(turns, audio_duration: float, margin_s: float = 2.0) -> list[tuple[float, float, object]]:
    out = []
    for i, t in enumerate(turns):
        end = t.end if t.end is not None else (turns[i + 1].start if i + 1 < len(turns) else audio_duration)
        s, e = max(0.0, t.start - margin_s), min(audio_duration, end + margin_s)
        if e > s:
            out.append((s, e, t))
    return out
