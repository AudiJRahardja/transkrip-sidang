from __future__ import annotations

import gzip
import math
import shutil
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np

BOS, EOS, UNK = "<s>", "</s>", "<unk>"
BITS = 21
MASK = (1 << BITS) - 1
LN10 = math.log(10.0)


def pack(ids: list[int]) -> int:
    key = 0
    for i in ids:
        key = (key << BITS) | i
    return key


def unpack(key: int, n: int) -> list[int]:
    out = []
    for _ in range(n):
        out.append(key & MASK)
        key >>= BITS
    return out[::-1]


def build_vocab(sentences: Iterable[str], min_count: int = 2, max_size: int = 500_000,
                keep: Iterable[str] = ()) -> list[str]:
    counts: Counter = Counter()
    for s in sentences:
        counts.update(s.split())
    words = [w for w, c in counts.most_common(max_size) if c >= min_count]
    have = set(words)
    words += [w for w in keep if w not in have]
    return [BOS, EOS, UNK] + sorted(set(words) - {BOS, EOS, UNK})


def encode_corpus(sentences: Iterable[str], vocab: list[str]) -> np.ndarray:
    index = {w: i for i, w in enumerate(vocab)}
    unk, bos, eos = index[UNK], index[BOS], index[EOS]
    chunks, buf = [], []
    for s in sentences:
        buf.append(bos)
        buf.extend(index.get(w, unk) for w in s.split())
        buf.append(eos)
        if len(buf) > 2_000_000:
            chunks.append(np.asarray(buf, dtype=np.int32))
            buf = []
    if buf:
        chunks.append(np.asarray(buf, dtype=np.int32))
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int32)


def _ngram_keys(ids: np.ndarray, n: int, bos: int, eos: int) -> np.ndarray:
    if len(ids) < n:
        return np.zeros(0, dtype=np.int64)
    size = len(ids) - n + 1
    key = np.zeros(size, dtype=np.int64)
    ok = np.ones(size, dtype=bool)
    for j in range(n):
        part = ids[j: j + size]
        key <<= BITS
        key |= part
        if j < n - 1:
            ok &= part != eos
        if j > 0:
            ok &= part != bos
    return key[ok]


def _discounts(counts: np.ndarray) -> tuple[float, float, float]:
    n = [int((counts == k).sum()) for k in (1, 2, 3, 4)]
    if min(n) == 0:
        return 0.5, 1.0, 1.5
    y = n[0] / (n[0] + 2 * n[1])
    d1 = 1 - 2 * y * n[1] / n[0]
    d2 = 2 - 3 * y * n[2] / n[1]
    d3 = 3 - 4 * y * n[3] / n[2]
    return max(d1, 0.05), max(d2, 0.05), max(d3, 0.05)


def _context_stats(keys: np.ndarray, counts: np.ndarray, d: tuple[float, float, float]):
    uctx, inv = np.unique(keys >> BITS, return_inverse=True)
    total = np.bincount(inv, weights=counts)
    n1 = np.bincount(inv, weights=(counts == 1))
    n2 = np.bincount(inv, weights=(counts == 2))
    n3 = np.bincount(inv, weights=(counts >= 3))
    gamma = (d[0] * n1 + d[1] * n2 + d[2] * n3) / total
    disc = np.where(counts == 1, d[0], np.where(counts == 2, d[1], d[2]))
    alpha = np.maximum(counts - disc, 0) / total[inv]
    return uctx, gamma, alpha


class NGramLM:
    def __init__(self, vocab: list[str], order: int, keys: list[np.ndarray], logp: list[np.ndarray],
                 backoff: list[np.ndarray]):
        self.vocab = vocab
        self.order = order
        self.index = {w: i for i, w in enumerate(vocab)}
        self.keys = keys
        self.logp = logp
        self.backoff = backoff
        self.bos = self.index[BOS]
        self.eos = self.index[EOS]
        self.unk = self.index[UNK]
        p = self._get(0, self.unk)[0]
        self._unk_logp = p if p is not None else -7.0

    def _get(self, n: int, key: int) -> tuple[float | None, float]:
        arr = self.keys[n]
        i = int(arr.searchsorted(key))
        if i < len(arr) and int(arr[i]) == key:
            bo = float(self.backoff[n][i]) if n < self.order - 1 else 0.0
            return float(self.logp[n][i]), bo
        return None, 0.0

    def word_id(self, word: str) -> int:
        return self.index.get(word, self.unk)

    def log10_prob(self, history: tuple[int, ...], word: int) -> float:
        history = tuple(history[-(self.order - 1):]) if self.order > 1 else ()
        bo = 0.0
        while True:
            n = len(history)
            p, _ = self._get(n, pack(list(history) + [word]))
            if p is not None:
                return p + bo
            if not history:
                return self._unk_logp + bo
            bo += self._get(n - 1, pack(list(history)))[1]
            history = history[1:]

    def score(self, history: tuple[int, ...], word: int) -> float:
        return self.log10_prob(history, word) * LN10

    def sentence_log10(self, sentence: str) -> float:
        hist: tuple[int, ...] = (self.bos,)
        total = 0.0
        for w in sentence.split() + [EOS]:
            i = self.eos if w == EOS else self.word_id(w)
            total += self.log10_prob(hist, i)
            hist = (hist + (i,))[-(self.order - 1):]
        return total

    def perplexity(self, sentences: Iterable[str]) -> float:
        total, n = 0.0, 0
        for s in sentences:
            total += self.sentence_log10(s)
            n += len(s.split()) + 1
        return 10 ** (-total / max(n, 1))

    def num_ngrams(self) -> list[int]:
        return [len(k) for k in self.keys]

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        tmp = folder.with_name(folder.name + ".partial")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        for n in range(self.order):
            np.save(tmp / f"keys{n + 1}.npy", np.asarray(self.keys[n], dtype=np.int64))
            np.save(tmp / f"logp{n + 1}.npy", np.asarray(self.logp[n], dtype=np.float32))
            if n < self.order - 1:
                np.save(tmp / f"backoff{n + 1}.npy", np.asarray(self.backoff[n], dtype=np.float32))
        (tmp / "vocab.txt").write_text("\n".join(self.vocab) + "\n", encoding="utf-8")
        (tmp / "order.txt").write_text(str(self.order), encoding="utf-8")
        if folder.exists():
            shutil.rmtree(folder)
        tmp.replace(folder)

    @classmethod
    def load(cls, path: str | Path) -> NGramLM:
        path = Path(path)
        if path.suffix in (".arpa", ".gz"):
            return read_arpa(path)
        order = int((path / "order.txt").read_text(encoding="utf-8"))
        vocab = (path / "vocab.txt").read_text(encoding="utf-8").splitlines()
        keys = [np.load(path / f"keys{n + 1}.npy", mmap_mode="r") for n in range(order)]
        logp = [np.load(path / f"logp{n + 1}.npy", mmap_mode="r") for n in range(order)]
        backoff = [np.load(path / f"backoff{n + 1}.npy", mmap_mode="r") for n in range(order - 1)]
        return cls(vocab, order, keys, logp, backoff)

    def write_arpa(self, path: str | Path) -> None:
        path = Path(path)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "wt", encoding="utf-8") as fh:
            fh.write("\\data\\\n")
            for n in range(self.order):
                fh.write(f"ngram {n + 1}={len(self.keys[n])}\n")
            for n in range(self.order):
                fh.write(f"\n\\{n + 1}-grams:\n")
                for i in range(len(self.keys[n])):
                    words = " ".join(self.vocab[j] for j in unpack(int(self.keys[n][i]), n + 1))
                    p = float(self.logp[n][i])
                    if n < self.order - 1 and self.backoff[n][i] != 0:
                        fh.write(f"{p:.6f}\t{words}\t{float(self.backoff[n][i]):.6f}\n")
                    else:
                        fh.write(f"{p:.6f}\t{words}\n")
            fh.write("\n\\end\\\n")


def read_arpa(path: str | Path) -> NGramLM:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    entries: list[list[tuple[list[str], float, float]]] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        n = 0
        for line in fh:
            line = line.strip()
            if not line or line.startswith("ngram ") or line in ("\\data\\", "\\end\\"):
                continue
            if line.startswith("\\") and line.endswith("-grams:"):
                n = int(line[1:line.index("-")])
                while len(entries) < n:
                    entries.append([])
                continue
            parts = line.split("\t")
            bo = float(parts[2]) if len(parts) > 2 else 0.0
            entries[n - 1].append((parts[1].split(" "), float(parts[0]), bo))
    words = sorted({w for e in entries[0] for w in e[0]} | {BOS, EOS, UNK})
    vocab = [BOS, EOS, UNK] + [w for w in words if w not in (BOS, EOS, UNK)]
    index = {w: i for i, w in enumerate(vocab)}
    order = len(entries)
    keys, logp, backoff = [], [], []
    for n, rows in enumerate(entries):
        table = {pack([index[w] for w in ws]): (p, bo) for ws, p, bo in rows}
        if n == 0:
            table.setdefault(pack([index[UNK]]), (-7.0, 0.0))
        k = np.array(sorted(table), dtype=np.int64)
        keys.append(k)
        logp.append(np.array([table[int(x)][0] for x in k], dtype=np.float32))
        if n < order - 1:
            backoff.append(np.array([table[int(x)][1] for x in k], dtype=np.float32))
    return NGramLM(vocab, order, keys, logp, backoff)


def train_kneser_ney(ids: np.ndarray, vocab: list[str], order: int = 3, prune: tuple[int, ...] = (),
                     unk_log10: float | None = None, log=print) -> NGramLM:
    bos, eos, unk = vocab.index(BOS), vocab.index(EOS), vocab.index(UNK)
    raw: list[tuple[np.ndarray, np.ndarray]] = []
    for n in range(1, order + 1):
        keys, counts = np.unique(_ngram_keys(ids, n, bos, eos), return_counts=True)
        raw.append((keys, counts.astype(np.float64)))
        log(f"{n}-grams: {len(keys):,} distinct")

    adjusted: list = [None] * order
    adjusted[order - 1] = raw[order - 1]
    for n in range(order - 1, 0, -1):
        skeys, cc = np.unique(raw[n][0] & ((1 << (BITS * n)) - 1), return_counts=True)
        keys, counts = raw[n - 1]
        first = keys >> (BITS * (n - 1))
        pos = np.clip(np.searchsorted(skeys, keys), 0, max(len(skeys) - 1, 0))
        if len(skeys):
            cont = np.where(skeys[pos] == keys, cc[pos], 0)
        else:
            cont = np.zeros(len(keys))
        adj = np.where(first == bos, counts, cont).astype(np.float64)
        keep = adj > 0
        adjusted[n - 1] = (keys[keep], adj[keep])

    uni_keys, uni_counts = adjusted[0]
    not_bos = uni_keys != bos
    uni_keys, uni_counts = uni_keys[not_bos], uni_counts[not_bos]
    d = _discounts(uni_counts)
    disc = np.where(uni_counts == 1, d[0], np.where(uni_counts == 2, d[1], d[2]))
    total = uni_counts.sum()
    gamma0 = (d[0] * (uni_counts == 1).sum() + d[1] * (uni_counts == 2).sum()
              + d[2] * (uni_counts >= 3).sum()) / total
    uniform = gamma0 / (len(vocab) - 1)
    probs = [(uni_keys, np.maximum(uni_counts - disc, 0) / total + uniform)]
    gammas = []
    for n in range(2, order + 1):
        keys, counts = adjusted[n - 1]
        dn = _discounts(counts)
        uctx, gamma, alpha = _context_stats(keys, counts, dn)
        lower_keys, lower_p = probs[n - 2]
        lower_part = keys & ((1 << (BITS * (n - 1))) - 1)
        pos = np.clip(np.searchsorted(lower_keys, lower_part), 0, len(lower_keys) - 1)
        lower = np.where(lower_keys[pos] == lower_part, lower_p[pos], uniform)
        probs.append((keys, alpha + gamma[np.searchsorted(uctx, keys >> BITS)] * lower))
        gammas.append((uctx, np.log10(gamma)))
        log(f"{n}-gram discounts {dn[0]:.3f} {dn[1]:.3f} {dn[2]:.3f}")
    del adjusted

    out_keys, out_logp, out_bo = [], [], []
    for n, (keys, p) in enumerate(probs):
        lp = np.log10(p).astype(np.float32)
        if n >= 1 and len(prune) >= n and prune[n - 1] > 1:
            rk, rc = raw[n]
            rpos = np.clip(np.searchsorted(rk, keys), 0, len(rk) - 1)
            ok = rc[rpos] >= prune[n - 1]
            if n < order - 1:
                ok |= np.isin(keys, gammas[n][0])
            keys, lp = keys[ok], lp[ok]
        if n == 0:
            extra_k, extra_p = [bos], [-99.0]
            if not np.any(keys == unk):
                extra_k.append(unk)
                extra_p.append(math.log10(uniform))
            keys = np.concatenate([keys, np.array(extra_k, dtype=keys.dtype)])
            lp = np.concatenate([lp, np.array(extra_p, dtype=np.float32)])
            srt = np.argsort(keys)
            keys, lp = keys[srt], lp[srt]
            if unk_log10 is not None:
                lp[np.searchsorted(keys, unk)] = unk_log10
        out_keys.append(keys)
        out_logp.append(lp)
        if n < order - 1:
            uctx, lg = gammas[n]
            bo = np.zeros(len(keys), dtype=np.float32)
            if len(uctx):
                pos = np.clip(np.searchsorted(uctx, keys), 0, len(uctx) - 1)
                hit = uctx[pos] == keys
                bo[hit] = lg[pos[hit]]
            out_bo.append(bo)
    return NGramLM(vocab, order, out_keys, out_logp, out_bo)
