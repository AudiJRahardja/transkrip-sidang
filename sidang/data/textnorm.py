"""Normalize text for training the speech model and the language model.

The acoustic model writes what it hears, so the training text must look like speech:

    "Pasal 340 KUHP, ayat (1)."  ->  "pasal tiga ratus empat puluh kuhp ayat satu"

Rules (the same function is used for ASR transcripts, LM text and evaluation references):
* Unicode accents removed (é -> e), everything lower case
* numbers written as Indonesian words: 2.500 -> "dua ribu lima ratus", 3,5 -> "tiga koma lima",
  ke-2 -> "kedua", 50% -> "lima puluh persen"
* only the characters a-z, space, apostrophe and hyphen are kept; hyphen and apostrophe only between
  letters (anak-anak, jum'at)
* sentences that still contain other letters (e.g. non-Latin script) are rejected (returns None)

Old Indonesian spelling (Van Ophuijsen / Soewandi, before 1972: "djalan", "oemoer", "jang") can be
converted to modern EYD spelling first; LibriVox-Indonesia needs this.
"""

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
    """Indonesian cardinal number: 1999 -> "seribu sembilan ratus sembilan puluh sembilan"."""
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
    """Read digit by digit (phone numbers, leading zeros): "021" -> "nol dua satu"."""
    return " ".join(_ONES[int(d)] for d in digits)


# ---------------------------------------------------------------------------------------------- old spelling
_OLD_SPELLING = [("tj", "\x01"), ("dj", "\x02"), ("ch", "kh"), ("j", "y"), ("oe", "u"),
                 ("\x01", "c"), ("\x02", "j")]


def modernize_spelling(text: str) -> str:
    """Pre-1972 spelling -> EYD: tj->c, dj->j, j->y, nj->ny, sj->sy, ch->kh, oe->u."""
    text = text.lower()
    for old, new in _OLD_SPELLING:
        text = text.replace(old, new)
    return text


# ---------------------------------------------------------------------------------------------- numbers in text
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


# ---------------------------------------------------------------------------------------------- main entry
_SYMBOLS = {"&": " dan ", "+": " tambah ", "=": " sama dengan ", "@": " at "}
_JOINER = re.compile(r"(?<![a-z])['-]+|['-]+(?![a-z])")
_SPACE = re.compile(r"\s+")


def strip_accents(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c))


def normalize_training_text(text: str, old_spelling: bool = False) -> str | None:
    """Speech-like lower-case text, or None when the sentence cannot be used."""
    text = strip_accents(text)
    text = text.replace("’", "'").replace("‘", "'").replace("`", "'").replace("–", "-").replace("—", " ")
    text = text.lower()
    if old_spelling:
        text = modernize_spelling(text)
    for sym, word in _SYMBOLS.items():
        text = text.replace(sym, word)
    text = expand_numbers(text)
    # punctuation becomes a space; keep apostrophe and hyphen for now
    text = "".join(c if (c.isalpha() or c in " '-") else " " for c in text)
    text = _JOINER.sub(" ", text)          # hyphen/apostrophe only between letters
    text = _SPACE.sub(" ", text).strip()
    if not text or any(c not in ALLOWED for c in text):
        return None
    return text
