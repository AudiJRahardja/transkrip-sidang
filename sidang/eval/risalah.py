"""Parse a Mahkamah Konstitusi "Risalah Sidang" into reference turns.

MK publishes a verbatim transcript for each hearing (PDF on mkri.id) with this pattern:

    1. KETUA: SUHARTOYO [00:44]
         Kita buka persidangan. ...
    2. KUASA HUKUM PEMOHON: VIKTOR SANTOSO TANDIASA [01:12]
         Terima kasih, Yang Mulia. ...

Convert the PDF to text first:   pdftotext -layout risalah.pdf risalah.txt
Then:                            turns = parse_risalah(open("risalah.txt").read())
"""

from __future__ import annotations

import re
from dataclasses import dataclass

HEADER = re.compile(
    r"^\s*(\d{1,4})\.\s+([A-Z][A-Z .,'/()&-]{1,80}?)\s*:\s*([A-Z][A-Za-z .,'’`()-]{0,80}?)?\s*"
    r"\[(\d{1,2}:\d{2}(?::\d{2})?)\]\s*$")
NOISE = [
    re.compile(r"^\s*\d{1,3}\s*$"),                                  # page numbers
    re.compile(r"^\s*[ivx]+\s*$", re.IGNORECASE),                    # roman page numbers
    re.compile(r"Risalah persidangan ini adalah bentuk tertulis", re.IGNORECASE),
    re.compile(r"silakan mendengarkan rekaman suara", re.IGNORECASE),
    re.compile(r"Dokumen ditandatangani secara elektronik", re.IGNORECASE),
    re.compile(r"^\s*\d{4}-\d{2}-\d{2}T\d{2}:\d{2}"),                 # signature timestamp
    re.compile(r"^\s*Mahkamah Konstitusi Republik Indonesia\s*$", re.IGNORECASE),
]
END = re.compile(r"SIDANG DITUTUP PUKUL|KETUK PALU", re.IGNORECASE)

ROLE_MAP = {
    "KETUA": "Hakim Ketua",
    "HAKIM ANGGOTA": "Hakim Anggota",
    "AHLI": "Ahli",
    "SAKSI": "Saksi",
    "PANITERA": "Panitera",
}


@dataclass
class RefTurn:
    index: int
    start: float
    end: float | None
    role_raw: str     # e.g. "KUASA HUKUM PEMOHON"
    role: str         # mapped to our roles (others -> "Lainnya")
    name: str
    text: str


def _seconds(stamp: str) -> float:
    parts = [int(p) for p in stamp.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, s = parts
    return h * 3600 + m * 60 + s


def _map_role(raw: str) -> str:
    raw = raw.strip().upper()
    for key, role in ROLE_MAP.items():
        if raw == key or raw.startswith(key + " "):
            return role
    return "Lainnya"


def parse_risalah(text: str) -> list[RefTurn]:
    turns: list[RefTurn] = []
    cur: RefTurn | None = None
    buf: list[str] = []

    def close():
        if cur is not None:
            body = " ".join(" ".join(buf).split())
            body = re.sub(r"(\w)- (\w)", r"\1-\2", body)  # "Undang- Undang" broken over lines
            cur.text = body
            turns.append(cur)

    for line in text.splitlines():
        m = HEADER.match(line)
        if m:
            close()
            idx, role_raw, name, stamp = m.groups()
            cur = RefTurn(int(idx), _seconds(stamp), None, role_raw.strip(), _map_role(role_raw),
                          (name or "").strip().title(), "")
            buf = []
            continue
        if cur is None or any(p.search(line) for p in NOISE):
            continue
        if END.search(line):
            buf.append(line.strip())
            close()
            cur = None
            buf = []
            continue
        buf.append(line.strip())
    close()

    for a, b in zip(turns, turns[1:]):
        a.end = b.start
    return [t for t in turns if t.text]


def reference_text(turns: list[RefTurn]) -> str:
    return " ".join(t.text for t in turns)


def reference_speaker_turns(turns: list[RefTurn], last_end: float | None = None) -> list[tuple[float, float, str]]:
    """(start, end, speaker) for DER. A speaker is role + name."""
    out = []
    for t in turns:
        end = t.end if t.end is not None else (last_end or t.start + 10)
        if end > t.start:
            out.append((t.start, end, f"{t.role_raw}:{t.name}"))
    return out
