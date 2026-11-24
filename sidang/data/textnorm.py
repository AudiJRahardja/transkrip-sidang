from __future__ import annotations

import re
import unicodedata

ALLOWED = set("abcdefghijklmnopqrstuvwxyz '-")

_ONES = ["nol", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan"]
_SCALES = [(10**12, "triliun"), (10**9, "miliar"), (10**6, "juta")]


def _below_thousand(n: int) -> list[str]:
    words: list[str] = []
    hundreds, rest = divmod(n, 100)
    if hundreds == 1:
        words.append("seratus")
    elif hundreds > 1:
        words += [_ONES[hundreds], "ratus"]
    if rest == 0:
        return words
    if rest < 10:
        words.append(_ONES[rest])
    elif rest == 10:
        words.append("sepuluh")
    elif rest == 11:
        words.append("sebelas")
    elif rest < 20:
        words += [_ONES[rest - 10], "belas"]
    else:
        tens, ones = divmod(rest, 10)
        words += [_ONES[tens], "puluh"]
        if ones:
            words.append(_ONES[ones])
    return words


def number_to_words(n: int) -> str:
    if n < 0:
        return "minus " + number_to_words(-n)
    if n == 0:
        return "nol"
    words: list[str] = []
    for value, name in _SCALES:
        if n >= value:
            q, n = divmod(n, value)
            words += _number_words(q) + [name]
    if n >= 1000:
        q, n = divmod(n, 1000)
        words += ["seribu"] if q == 1 else _number_words(q) + ["ribu"]
    words += _below_thousand(n)
    return " ".join(words)


def _number_words(n: int) -> list[str]:
    return number_to_words(n).split()


def digits_to_words(digits: str) -> str:
    return " ".join(_ONES[int(d)] for d in digits)


_OLD_SPELLING = [("tj", "\x01"), ("dj", "\x02"), ("ch", "kh"), ("j", "y"), ("oe", "u"),
                 ("\x01", "c"), ("\x02", "j")]


def modernize_spelling(text: str) -> str:
    text = text.lower()
    for old, new in _OLD_SPELLING:
        text = text.replace(old, new)
    return text


_ORDINAL = re.compile(r"\bke-?(\d+)(?!\d)")
_RUPIAH = re.compile(r"\brp\.?\s*(\d[\d.]*(?:,\d+)?)")
_PERCENT = re.compile(r"(\d[\d.,]*)\s*%")
_DECIMAL = re.compile(r"(?<!\d)(\d+),(\d+)(?!\d)")
_THOUSANDS = re.compile(r"(?<![\d.])\d{1,3}(?:\.\d{3})+(?!\d)")
_NUMBER = re.compile(r"\d+")


def _int_words(token: str) -> str:
    if len(token) > 1 and token.startswith("0"):
        return digits_to_words(token)
    if len(token) > 15:
        return digits_to_words(token)
    return number_to_words(int(token))


def expand_numbers(text: str) -> str:
    text = _RUPIAH.sub(lambda m: f"{m.group(1)} rupiah", text)
    text = _PERCENT.sub(lambda m: f"{m.group(1)} persen", text)
    text = _ORDINAL.sub(lambda m: "pertama" if m.group(1) == "1" else "ke" + number_to_words(int(m.group(1))), text)
    text = _THOUSANDS.sub(lambda m: m.group(0).replace(".", ""), text)
    text = _DECIMAL.sub(lambda m: f"{_int_words(m.group(1))} koma {digits_to_words(m.group(2))}", text)
    return _NUMBER.sub(lambda m: f" {_int_words(m.group(0))} ", text)


_SYMBOLS = {"&": " dan ", "+": " tambah ", "=": " sama dengan ", "@": " at "}
_JOINER = re.compile(r"(?<![a-z])['-]+|['-]+(?![a-z])")
_SPACE = re.compile(r"\s+")


def strip_accents(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c))


def normalize_training_text(text: str, old_spelling: bool = False) -> str | None:
    text = strip_accents(text)
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'").replace("\u2013", "-").replace("\u2014", " ")
    text = text.lower()
    if old_spelling:
        text = modernize_spelling(text)
    for sym, word in _SYMBOLS.items():
        text = text.replace(sym, word)
    text = expand_numbers(text)
    text = "".join(c if (c.isalpha() or c in " '-") else " " for c in text)
    text = _JOINER.sub(" ", text)
    text = _SPACE.sub(" ", text).strip()
    if not text or any(c not in ALLOWED for c in text):
        return None
    return text
