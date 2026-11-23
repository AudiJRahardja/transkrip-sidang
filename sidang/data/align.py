"""Long-audio alignment: turn MK hearings (audio + Risalah Sidang) into short training segments.

Risalah turns are minutes long, too long to train on. Procedure (Phase 13):

1. `turn_windows`: each Risalah turn gives a time window (its timestamp until the next turn's timestamp).
2. Our round-1 acoustic model computes per-frame log-probabilities for the window.
3. `ctc_forced_align` (Viterbi over the CTC posteriors, our own implementation) finds where each character
   of the turn text is spoken.
4. `word_times` + `cut_segments` cut the turn into 5–20 s segments at pauses between words.
5. Segments with a low alignment score are dropped (the Risalah is lightly edited, so some text was never
   said exactly like that).

Everything here works on plain arrays, so it is tested with synthetic posteriors (no model needed).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NEG_INF = -1e30


@dataclass
class TokenSpan:
    token: int
    start: int        # first frame (inclusive)
    end: int          # last frame (inclusive)
    score: float      # mean log-probability of the token over its frames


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
    """Best CTC path that spells exactly `targets`.

    log_probs: [T, V] log-softmax output of the acoustic model.
    Returns one span per target token and the mean log-probability of the whole path
    (a quality score: close to 0 = confident, very negative = text and audio do not match).
    Raises ValueError if the audio is too short for the text.
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    T = lp.shape[0]
    L = len(targets)
    if L == 0:
        raise ValueError("empty target")
    ext = np.full(2 * L + 1, blank, dtype=np.int64)       # blank y1 blank y2 ... yL blank
    ext[1::2] = targets
    S = len(ext)
    repeats = sum(1 for a, b in zip(targets, targets[1:]) if a == b)
    if T < L + repeats:
        raise ValueError(f"audio too short: {T} frames for {L} tokens")

    # a skip from s-2 to s is allowed when s is a token different from the token at s-2
    can_skip = np.zeros(S, dtype=bool)
    can_skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])

    alpha = np.full(S, NEG_INF)
    alpha[0] = lp[0, ext[0]]
    alpha[1] = lp[0, ext[1]]
    back = np.zeros((T, S), dtype=np.int8)                # 0 = stay, 1 = from s-1, 2 = from s-2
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
    """Group character spans into words (split at the space token)."""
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
    """Cut a long aligned turn into segments of min_s..max_s seconds, preferring cuts at pauses."""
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
            # no pause in range: take as many words as fit (at least one)
            best_cut = start
            while best_cut + 1 < n and words[best_cut + 1].end - words[start].start <= max_s:
                best_cut += 1
        chunk = words[start:best_cut + 1]
        segments.append(Segment(max(0.0, chunk[0].start - pad_s), chunk[-1].end + pad_s,
                                " ".join(w.text for w in chunk), float(np.mean([w.score for w in chunk]))))
        start = best_cut + 1
    return segments


def turn_windows(turns, audio_duration: float, margin_s: float = 2.0) -> list[tuple[float, float, object]]:
    """(start, end, turn) per Risalah turn. Timestamps in the Risalah are rounded to the second and not
    always exact, so every window gets a margin on both sides (alignment finds the exact place)."""
    out = []
    for i, t in enumerate(turns):
        end = t.end if t.end is not None else (turns[i + 1].start if i + 1 < len(turns) else audio_duration)
        s, e = max(0.0, t.start - margin_s), min(audio_duration, end + margin_s)
        if e > s:
            out.append((s, e, t))
    return out
