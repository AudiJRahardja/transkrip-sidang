"""Read Indonesian number words: "tiga ratus empat puluh" -> 340, "dua ribu dua puluh lima" -> 2025."""

from __future__ import annotations

import re

DIGITS = {"nol": 0, "kosong": 0, "satu": 1, "dua": 2, "tiga": 3, "empat": 4, "lima": 5,
          "enam": 6, "tujuh": 7, "delapan": 8, "sembilan": 9}
SPECIAL = {"sepuluh": 10, "sebelas": 11, "seratus": 100}
SMALL_MULT = {"belas": None, "puluh": 10, "ratus": 100}
BIG_MULT = {"ribu": 1_000, "juta": 1_000_000, "miliar": 1_000_000_000, "milyar": 1_000_000_000,
            "triliun": 1_000_000_000_000}
SE_BIG = {"seribu": 1_000, "sejuta": 1_000_000, "semiliar": 1_000_000_000}

NUMBER_WORDS = set(DIGITS) | set(SPECIAL) | set(SMALL_MULT) | set(BIG_MULT) | set(SE_BIG)
_DIGIT_TOKEN = re.compile(r"^\d+(?:[.,]\d{3})*$")


def is_number_token(tok: str) -> bool:
    return tok in NUMBER_WORDS or bool(_DIGIT_TOKEN.match(tok))


def parse_number(tokens: list[str], i: int = 0) -> tuple[int, int] | None:
    """Parse a number starting at tokens[i] (lower-case, no punctuation).
    Returns (value, index after the number) or None."""
    if i >= len(tokens):
        return None
    if _DIGIT_TOKEN.match(tokens[i]):
        return int(re.sub(r"[.,]", "", tokens[i])), i + 1

    total = 0
    current = 0
    last_digit = 0
    prev = None   # "digit" | "mult" | None
    j = i
    while j < len(tokens):
        tok = tokens[j]
        if tok in DIGITS:
            if prev == "digit":
                break             # "satu dua" is counting, not one number
            last_digit = DIGITS[tok]
            current += last_digit
            prev = "digit"
        elif tok in SPECIAL:
            if prev == "digit":
                break
            current += SPECIAL[tok]
            last_digit = 0
            prev = "mult"
        elif tok == "belas":
            if prev != "digit":
                break
            current += 10
            prev = "mult"
        elif tok in ("puluh", "ratus"):
            if prev != "digit":
                break
            current += last_digit * (SMALL_MULT[tok] - 1)
            prev = "mult"
        elif tok in BIG_MULT:
            if prev is None:
                break
            total += (current or 1) * BIG_MULT[tok]
            current = 0
            prev = "mult"
        elif tok in SE_BIG:
            if prev == "digit":
                break
            total += SE_BIG[tok]
            prev = "mult"
        else:
            break
        j += 1
    if j == i:
        return None
    return total + current, j
