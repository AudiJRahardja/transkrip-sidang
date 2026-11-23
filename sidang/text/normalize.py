"""Clean up raw speech-to-text output into the written style of a court record.

    pasal tiga ratus empat puluh ayat satu KUHP   -> Pasal 340 ayat (1) KUHP
    undang undang nomor dua puluh tahun dua ribu dua puluh lima -> Undang-Undang Nomor 20 Tahun 2025
    lima ratus juta rupiah                        -> Rp500.000.000
    pukul sembilan tiga puluh                     -> pukul 09.30
    penasehat hukum                               -> Penasihat Hukum
"""

from __future__ import annotations

import re

from .glossary import FILLERS, MISSPELLINGS, TERMS
from .numbers import parse_number

MONTHS = ["januari", "februari", "maret", "april", "mei", "juni", "juli", "agustus",
          "september", "oktober", "november", "desember"]

_TOKEN = re.compile(r"\S+")
_EDGE = re.compile(r"^([\"'(\[]*)(.*?)([\"')\].,;:?!]*)$")


class _Tok:
    __slots__ = ("pre", "core", "post")

    def __init__(self, raw: str):
        m = _EDGE.match(raw)
        self.pre, self.core, self.post = m.group(1), m.group(2), m.group(3)

    @property
    def low(self) -> str:
        return self.core.lower()


def _rupiah(n: int) -> str:
    return "Rp" + f"{n:,}".replace(",", ".")


def _num(toks: list[_Tok], i: int) -> tuple[int, int] | None:
    """Parse a number at i, stopping at tokens that carry punctuation (a comma ends the number)."""
    lows = []
    for t in toks[i:]:
        lows.append(t.low)
        if t.post:
            break
    res = parse_number(lows, 0)
    if res is None:
        return None
    value, used = res
    return value, i + used


def normalize_numbers(text: str) -> str:
    toks = [_Tok(t) for t in _TOKEN.findall(text)]
    out: list[str] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        low = t.low

        # Pasal <n> [ayat (<n>)] [huruf <x>]
        if low == "pasal" and (res := _num(toks, i + 1)):
            n, j = res
            parts = [f"{t.pre}Pasal {n}"]
            post = toks[j - 1].post
            while j < len(toks) and not post:
                if toks[j].low == "ayat" and (r2 := _num(toks, j + 1)):
                    parts.append(f"ayat ({r2[0]})")
                    j = r2[1]
                    post = toks[j - 1].post
                elif toks[j].low == "huruf" and j + 1 < len(toks) and len(toks[j + 1].core) == 1:
                    parts.append(f"huruf {toks[j + 1].low}")
                    post = toks[j + 1].post
                    j += 2
                else:
                    break
            out.append(" ".join(parts) + post)
            i = j
            continue

        # standalone "ayat satu" -> "ayat (1)"
        if low == "ayat" and (res := _num(toks, i + 1)):
            n, j = res
            out.append(f"{t.pre}ayat ({n}){toks[j - 1].post}")
            i = j
            continue

        # Undang-Undang / UU
        is_uu2 = low == "undang" and i + 1 < len(toks) and toks[i + 1].low == "undang" and not t.post
        if low in ("undang-undang", "uu") or is_uu2:
            j = i + (2 if is_uu2 else 1)
            label = "Undang-Undang" if low != "uu" else "UU"
            post = toks[j - 1].post
            parts = [t.pre + label]
            while j < len(toks) and not post:
                key = toks[j].low
                if key in ("nomor", "no") and (r2 := _num(toks, j + 1)):
                    parts.append(f"Nomor {r2[0]}")
                    j = r2[1]
                elif key == "tahun" and (r2 := _num(toks, j + 1)):
                    parts.append(f"Tahun {r2[0]}")
                    j = r2[1]
                else:
                    break
                post = toks[j - 1].post
            out.append(" ".join(parts) + post)
            i = j
            continue

        # Nomor <n> (case numbers etc.)
        if low in ("nomor", "no") and (res := _num(toks, i + 1)):
            n, j = res
            word = "Nomor" if t.core[:1].isupper() else "nomor"
            out.append(f"{t.pre}{word} {n}{toks[j - 1].post}")
            i = j
            continue

        # tahun <n>
        if low == "tahun" and (res := _num(toks, i + 1)):
            n, j = res
            out.append(f"{t.pre}{t.core} {n}{toks[j - 1].post}")
            i = j
            continue

        # tanggal <n> [bulan [tahun]]
        if low == "tanggal" and (res := _num(toks, i + 1)):
            n, j = res
            text_out = f"{t.pre}{t.core} {n}"
            post = toks[j - 1].post
            if not post and j < len(toks) and toks[j].low in MONTHS:
                text_out += f" {toks[j].core.capitalize()}"
                post = toks[j].post
                j += 1
                if not post and (r2 := _num(toks, j)) and r2[0] > 1900:
                    text_out += f" {r2[0]}"
                    j = r2[1]
                    post = toks[j - 1].post
            out.append(text_out + post)
            i = j
            continue

        # pukul <h> [<m>]
        if low == "pukul" and (res := _num(toks, i + 1)):
            h, j = res
            minute = 0
            if not toks[j - 1].post and j < len(toks) and (r2 := _num(toks, j)) and r2[0] < 60:
                minute, j = r2
            out.append(f"{t.pre}{t.core} {h:02d}.{minute:02d}{toks[j - 1].post}")
            i = j
            continue

        # <n> rupiah  /  Rp <n>
        if (res := _num(toks, i)) and res[1] < len(toks) and toks[res[1]].low == "rupiah" and not toks[res[1] - 1].post:
            n, j = res
            out.append(f"{t.pre}{_rupiah(n)}{toks[j].post}")
            i = j + 1
            continue

        # <n> <month>  (e.g. "dua belas januari" -> "12 Januari")
        if (res := _num(toks, i)) and res[1] < len(toks) and toks[res[1]].low in MONTHS and not toks[res[1] - 1].post:
            n, j = res
            if 1 <= n <= 31:
                out.append(f"{t.pre}{n} {toks[j].core.capitalize()}{toks[j].post}")
                i = j + 1
                continue

        out.append(t.pre + t.core + t.post)
        i += 1
    return " ".join(out)


def _phrase_regex(phrase: str) -> re.Pattern:
    return re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, phrase.split())) + r"(?!\w)", re.IGNORECASE)


_MISSPELL = [(_phrase_regex(k), v) for k, v in sorted(MISSPELLINGS.items(), key=lambda kv: -len(kv[0]))]
_TERMS = [(_phrase_regex(k), v) for k, v in sorted(TERMS.items(), key=lambda kv: -len(kv[0])) if k != v]


def fix_glossary(text: str) -> str:
    for pattern, repl in _MISSPELL + _TERMS:
        text = pattern.sub(repl, text)
    return text


def remove_fillers(text: str) -> str:
    kept = [tok for tok in text.split() if re.sub(r"\W", "", tok.lower()) not in FILLERS]
    text = " ".join(kept)
    return re.sub(r"\b(\w+)( \1\b)+", r"\1", text, flags=re.IGNORECASE)  # "saya saya" -> "saya"


def normalize_text(text: str, numbers: bool = True, glossary: bool = True, fillers: bool = False) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if fillers:
        text = remove_fillers(text)
    if glossary:
        text = fix_glossary(text)
    if numbers:
        text = normalize_numbers(text)
    text = re.sub(r"\s+([,.?!;:])", r"\1", text)
    text = re.sub(r"([.?!]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)  # new sentence
    return text[:1].upper() + text[1:] if text else text


def make_normalizer(settings):
    cfg = settings.text
    return lambda t: normalize_text(t, cfg.normalize_numbers, cfg.fix_glossary, cfg.remove_fillers)
