"""Find legal references in (normalized) text: articles, laws, money, case numbers, dates.

Used by the summary (list of everything cited) and by evaluation (legal-entity recall).
"""

from __future__ import annotations

import re

PATTERNS = {
    "pasal": re.compile(
        r"Pasal \d+[A-Z]?(?: ayat \(\d+\))?(?: huruf [a-z])?"
        r"(?: (?:KUHP|KUHAP|UU [\w-]+|Undang-Undang Nomor \d+ Tahun \d{4}))?"),
    "undang_undang": re.compile(r"Undang-Undang Nomor \d+ Tahun \d{4}"),
    "uang": re.compile(r"Rp\s?\d{1,3}(?:\.\d{3})*(?:,\d+)?"),
    "nomor_perkara": re.compile(r"\d+/[A-Za-z][\w.\-]*(?:/[\w.\-]+)+(?: [A-Z][\w.]+)?"),
    "tanggal": re.compile(r"\b\d{1,2} (?:Januari|Februari|Maret|April|Mei|Juni|Juli|Agustus|September|"
                          r"Oktober|November|Desember)(?: \d{4})?"),
}


def extract_legal_refs(text: str) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for kind, pattern in PATTERNS.items():
        items = list(dict.fromkeys(m.group(0).strip() for m in pattern.finditer(text)))
        if items:
            found[kind] = items
    return found
