"""Summary data structures. Every point keeps the ids of the transcript lines it came from."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from ..models import Utterance


@dataclass
class Point:
    text: str
    sources: list[int] = field(default_factory=list)   # utterance ids
    time: float | None = None                          # start time of first source
    speaker: str | None = None


@dataclass
class Summary:
    engine: str = "structured"
    overview: list[Point] = field(default_factory=list)          # narrative summary
    agenda: list[str] = field(default_factory=list)              # stages of the hearing detected
    parties: dict[str, list[str]] = field(default_factory=dict)  # role -> speakers
    key_points: dict[str, list[Point]] = field(default_factory=dict)  # role -> points
    decisions: list[Point] = field(default_factory=list)
    next_hearing: Point | None = None
    legal_refs: dict[str, list[dict]] = field(default_factory=dict)   # kind -> [{"text", "sources"}]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Sentence:
    text: str
    utt_id: int
    start: float
    speaker: str | None
    role: str | None


_SPLIT = re.compile(r"(?<=[.?!])\s+(?=[A-Z0-9\"'(])")


def split_sentences(utterances: list[Utterance]) -> list[Sentence]:
    out: list[Sentence] = []
    for u in utterances:
        for s in _SPLIT.split(u.text.strip()):
            s = s.strip()
            if len(s) > 2:
                out.append(Sentence(s, u.id, u.start, u.speaker, u.role))
    return out


def speaker_name(u_or_s, roles_display: dict[str, str] | None = None) -> str:
    if u_or_s.role:
        return u_or_s.role
    if roles_display and u_or_s.speaker in roles_display:
        return roles_display[u_or_s.speaker]
    return f"Pembicara {u_or_s.speaker[1:]}" if u_or_s.speaker else "Pembicara"


def summary_to_markdown(s: Summary) -> str:
    def src(p: Point) -> str:
        return f" _[baris {', '.join(map(str, p.sources))}]_" if p.sources else ""

    lines = ["# Ringkasan Sidang (DRAF)", ""]
    if s.agenda:
        lines += ["## Agenda", ", ".join(s.agenda), ""]
    if s.parties:
        lines += ["## Pihak yang berbicara"] + [f"- **{r}**: {', '.join(v)}" for r, v in s.parties.items()] + [""]
    if s.overview:
        lines += ["## Ringkasan"] + [f"- {p.text}{src(p)}" for p in s.overview] + [""]
    if s.key_points:
        lines += ["## Pokok keterangan per pihak"]
        for role, pts in s.key_points.items():
            lines.append(f"**{role}**")
            lines += [f"- {p.text}{src(p)}" for p in pts]
        lines.append("")
    if s.decisions:
        lines += ["## Keputusan / penetapan di persidangan"] + [f"- {p.text}{src(p)}" for p in s.decisions] + [""]
    if s.next_hearing:
        lines += ["## Sidang berikutnya", f"{s.next_hearing.text}{src(s.next_hearing)}", ""]
    if s.legal_refs:
        lines += ["## Rujukan hukum dan angka penting"]
        names = {"pasal": "Pasal", "undang_undang": "Undang-Undang", "uang": "Jumlah uang",
                 "nomor_perkara": "Nomor perkara", "tanggal": "Tanggal"}
        for kind, items in s.legal_refs.items():
            lines.append(f"- {names.get(kind, kind)}: " + "; ".join(
                f"{i['text']} (baris {', '.join(map(str, i['sources']))})" for i in items))
        lines.append("")
    if s.warnings:
        lines += ["## Catatan"] + [f"- {w}" for w in s.warnings] + [""]
    lines.append("_Ringkasan ini dibuat otomatis dan wajib diperiksa oleh Panitera Pengganti._")
    return "\n".join(lines)
