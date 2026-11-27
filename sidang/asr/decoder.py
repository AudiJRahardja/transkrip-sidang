from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field

import numpy as np

from ..models import Word

NEG = -1e30


def logadd(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    if b <= NEG:
        return a
    return a + math.log1p(math.exp(b - a))


@dataclass
class Hotwords:
    words: set[str] = field(default_factory=set)
    bonus: float = 2.0

    def __post_init__(self):
        self.prefixes = {w[:i] for w in self.words for i in range(1, len(w) + 1)}

    @classmethod
    def from_text(cls, text: str, bonus: float = 2.0, min_len: int = 3) -> Hotwords:
        from ..data.textnorm import normalize_training_text

        norm = normalize_training_text(text) or ""
        return cls({w for w in norm.split() if len(w) >= min_len}, bonus)

    def partial(self, piece: str) -> float:
        return self.bonus * len(piece) / 4.0 if piece in self.prefixes else 0.0

    def done(self, word: str) -> float:
        return self.bonus if word in self.words else 0.0


@dataclass
class Beam:
    p_b: float
    p_nb: float
    lm: float = 0.0
    hot: float = 0.0
    n_words: int = 0
    history: tuple = ()
    piece: str = ""
    words: tuple = ()
    start: int = -1
    last: int = -1
    conf: float = 0.0
    n_chars: int = 0

    def total(self) -> float:
        return logadd(self.p_b, self.p_nb)


class BeamDecoder:
    def __init__(self, vocab: list[str], blank: int = 0, space: int | None = None, beam_size: int = 16,
                 lm=None, lm_weight: float = 0.5, word_bonus: float = 1.0, hotwords: Hotwords | None = None,
                 oov_penalty: float = 10.0, prune_log: float = -12.0, max_chars: int = 12,
                 blank_skip: float = 0.999):
        self.vocab = vocab
        self.blank = blank
        self.space = vocab.index(" ") if space is None else space
        self.beam_size = beam_size
        self.lm = lm
        self.alpha = lm_weight
        self.beta = word_bonus
        self.hot = hotwords
        self.oov = oov_penalty
        self.prune = prune_log
        self.max_chars = max_chars
        self.blank_skip = math.log(blank_skip)
        self._cache: dict = {}
        self._ids: dict = {}
        self._char_id = {ch: i for i, ch in enumerate(vocab) if i != blank}
        self._words = sorted(w for w in lm.vocab if not w.startswith("<")) if lm is not None else []
        self._prefix: dict = {}

    def _known_prefix(self, piece: str) -> bool:
        ok = self._prefix.get(piece)
        if ok is None:
            i = bisect.bisect_left(self._words, piece)
            ok = i < len(self._words) and self._words[i].startswith(piece)
            if self.hot is not None and piece in self.hot.prefixes:
                ok = True
            if len(self._prefix) > 1_000_000:
                self._prefix.clear()
            self._prefix[piece] = ok
        return ok

    def _word_id(self, word: str) -> int:
        i = self._ids.get(word)
        if i is None:
            i = self.lm.word_id(word)
            self._ids[word] = i
        return i

    def _lm_word(self, history: tuple, word: str) -> tuple[float, tuple]:
        if self.lm is None:
            return 0.0, history
        wid = self._word_id(word)
        key = (history, wid)
        s = self._cache.get(key)
        if s is None:
            s = self.lm.score(history, wid)
            if wid == self.lm.unk and not (self.hot is not None and word in self.hot.words):
                s -= self.oov
            if len(self._cache) > 500_000:
                self._cache.clear()
            self._cache[key] = s
        return s, (history + (wid,))[-(self.lm.order - 1):]

    def _start_history(self) -> tuple:
        return (self.lm.bos,) if self.lm is not None else ()

    def _score(self, b: Beam) -> float:
        hot = b.hot + (self.hot.partial(b.piece) if self.hot else 0.0)
        oov = 0.0
        if self.lm is not None and b.piece and not self._known_prefix(b.piece):
            oov = self.alpha * self.oov
        return b.total() + self.alpha * b.lm + self.beta * b.n_words + hot - oov

    def _close_word(self, b: Beam, t_end: int) -> Beam:
        if not b.piece:
            return b
        s, hist = self._lm_word(b.history, b.piece)
        hot = self.hot.done(b.piece) if self.hot else 0.0
        conf = math.exp(b.conf / max(b.n_chars, 1))
        word = (b.piece, b.start, t_end, conf)
        return Beam(b.p_b, b.p_nb, b.lm + s, b.hot + hot, b.n_words + 1, hist, "", b.words + (word,))

    def decode(self, log_probs: np.ndarray) -> list[tuple[str, int, int, float]]:
        lp = np.asarray(log_probs, dtype=np.float64)
        T, V = lp.shape
        beams: dict[str, Beam] = {"": Beam(0.0, NEG, history=self._start_history())}
        for t in range(T):
            row = lp[t]
            if row[self.blank] >= self.blank_skip:
                nxt = {}
                for key, b in beams.items():
                    p_nb = b.p_nb + row[self.vocab_index_last(key)] if key else NEG
                    nb = Beam(b.total() + row[self.blank], p_nb, b.lm, b.hot, b.n_words, b.history, b.piece,
                              b.words, b.start, b.last, b.conf, b.n_chars)
                    nxt[key] = nb
                beams = nxt
                continue
            cand = np.argsort(row)[::-1][: self.max_chars]
            cand = [int(c) for c in cand if row[c] >= self.prune or c == self.blank]
            nxt: dict[str, Beam] = {}

            def get(key: str, like: Beam) -> Beam:
                nb = nxt.get(key)
                if nb is None:
                    nb = Beam(NEG, NEG, like.lm, like.hot, like.n_words, like.history, like.piece, like.words,
                              like.start, like.last, like.conf, like.n_chars)
                    nxt[key] = nb
                return nb

            for key, b in beams.items():
                total = b.total()
                last = self.vocab_index_last(key) if key else None
                for c in cand:
                    p = row[c]
                    if c == self.blank:
                        nb = get(key, b)
                        nb.p_b = logadd(nb.p_b, total + p)
                        continue
                    if c == last:
                        nb = get(key, b)
                        nb.p_nb = logadd(nb.p_nb, b.p_nb + p)
                        nb.last = t
                        if b.p_b <= NEG:
                            continue
                        ext = b.p_b + p
                    else:
                        ext = total + p
                    ch = self.vocab[c]
                    if c == self.space:
                        if not key or key.endswith(" "):
                            continue
                        new_key = key + " "
                        if new_key in nxt:
                            nb = nxt[new_key]
                        else:
                            closed = self._close_word(b, b.last + 1)
                            nb = Beam(NEG, NEG, closed.lm, closed.hot, closed.n_words, closed.history, "",
                                      closed.words, -1, t)
                            nxt[new_key] = nb
                        nb.p_nb = logadd(nb.p_nb, ext)
                        continue
                    new_key = key + ch
                    if new_key in nxt:
                        nb = nxt[new_key]
                    else:
                        start = t if not b.piece else b.start
                        nb = Beam(NEG, NEG, b.lm, b.hot, b.n_words, b.history, b.piece + ch, b.words, start, t,
                                  b.conf + p, b.n_chars + 1)
                        nxt[new_key] = nb
                    nb.p_nb = logadd(nb.p_nb, ext)
                    nb.last = max(nb.last, t)
            ranked = sorted(nxt.items(), key=lambda kv: self._score(kv[1]), reverse=True)
            beams = dict(ranked[: self.beam_size])

        finals = []
        for key, b in beams.items():
            closed = self._close_word(b, b.last + 1)
            score = self._score(closed)
            if self.lm is not None:
                score += self.alpha * self.lm.score(closed.history, self.lm.eos)
            finals.append((score, closed))
        if not finals:
            return []
        best = max(finals, key=lambda x: x[0])[1]
        return list(best.words)

    def vocab_index_last(self, key: str) -> int:
        return self.space if key[-1] == " " else self._char_id[key[-1]]

    def text(self, log_probs: np.ndarray) -> str:
        return " ".join(w for w, *_ in self.decode(log_probs))

    def words(self, log_probs: np.ndarray, frame_s: float, offset: float = 0.0) -> list[Word]:
        return [Word(offset + s * frame_s, offset + max(e, s + 1) * frame_s, w, c)
                for w, s, e, c in self.decode(log_probs)]
