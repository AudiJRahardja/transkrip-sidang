"""Rule-based structured summary of a hearing: agenda, parties, key points per role,
decisions, next hearing date and every legal reference, each linked to its source lines."""

from __future__ import annotations

import re
from collections import defaultdict

from ..models import Utterance
from ..text.legal import extract_legal_refs
from .base import Point, Summary, split_sentences, speaker_name
from .extractive import top_sentences

AGENDA = [
    ("Pembacaan surat dakwaan", r"(membacakan|pembacaan|bacakan) (surat )?dakwaan"),
    ("Eksepsi", r"\beksepsi\b|keberatan atas (surat )?dakwaan"),
    ("Putusan sela", r"putusan sela"),
    ("Pemeriksaan saksi", r"(pemeriksaan|menghadirkan|mendengar(kan)?) (keterangan )?saksi"),
    ("Pemeriksaan ahli", r"(keterangan|pemeriksaan|menghadirkan) ahli|selaku ahli"),
    ("Pemeriksaan terdakwa", r"(pemeriksaan|keterangan) terdakwa"),
    ("Pembacaan tuntutan", r"(membacakan|pembacaan|bacakan) (surat )?tuntutan|requisitoir"),
    ("Pledoi", r"\bpledoi\b|nota pembelaan"),
    ("Replik", r"\breplik\b"),
    ("Duplik", r"\bduplik\b"),
    ("Pembacaan putusan", r"(membacakan|pembacaan) putusan|\bmengadili\b"),
]

DECISION = [
    r"keberatan (ditolak|diterima|dikabulkan)",
    r"sidang .{0,40}(ditunda|dilanjutkan|diskors|ditutup|dibuka kembali)",
    r"majelis .{0,30}(mengabulkan|menolak|menetapkan|memutuskan|memerintahkan)",
    r"menyatakan terdakwa",
]

NEXT_HEARING = re.compile(r"(ditunda|dilanjutkan)", re.IGNORECASE)
WHEN = re.compile(
    r"((?:hari \w+,? )?(?:tanggal \d{1,2} \w+(?: \d{4})?)?(?:,? pukul \d{1,2}\.\d{2})?(?: WIB)?)"
    r"|(minggu depan|pekan depan|besok)", re.IGNORECASE)

_AGENDA_RE = [(name, re.compile(p, re.IGNORECASE)) for name, p in AGENDA]
_DECISION_RE = [re.compile(p, re.IGNORECASE) for p in DECISION]


def _point(sent) -> Point:
    return Point(sent.text, [sent.utt_id], sent.start, sent.speaker)


def structured_summary(utterances: list[Utterance], per_role: int = 3) -> Summary:
    s = Summary(engine="structured")
    sentences = split_sentences(utterances)

    # agenda in order of first mention
    seen: dict[str, float] = {}
    for sent in sentences:
        for name, rx in _AGENDA_RE:
            if name not in seen and rx.search(sent.text):
                seen[name] = sent.start
    s.agenda = sorted(seen, key=seen.get)

    # parties
    parties: dict[str, list[str]] = defaultdict(list)
    for u in utterances:
        role = u.role or "Belum ditentukan"
        label = f"Pembicara {u.speaker[1:]}" if u.speaker else "Pembicara"
        if label not in parties[role]:
            parties[role].append(label)
    s.parties = dict(parties)

    # decisions & next hearing
    for sent in sentences:
        if any(rx.search(sent.text) for rx in _DECISION_RE):
            s.decisions.append(_point(sent))
    for sent in reversed(sentences):
        if NEXT_HEARING.search(sent.text):
            when = [m.group(0).strip(" ,") for m in WHEN.finditer(sent.text) if m.group(0).strip(" ,")]
            if when:
                s.next_hearing = Point(max(when, key=len), [sent.utt_id], sent.start, sent.speaker)
                break

    # key points per role (best sentences of each role, judges' procedural lines excluded)
    by_role: dict[str, list] = defaultdict(list)
    procedural = re.compile(r"^(baik|silakan|terima kasih)\b|terbuka untuk umum|dinyatakan ditutup", re.IGNORECASE)
    for sent in sentences:
        if not procedural.search(sent.text) and len(sent.text.split()) >= 5:
            by_role[speaker_name(sent)].append(sent)
    s.key_points = {role: [_point(x) for x in top_sentences(sents, per_role)] for role, sents in by_role.items()}

    # legal references with their source lines
    refs: dict[str, dict[str, list[int]]] = defaultdict(dict)
    for u in utterances:
        for kind, items in extract_legal_refs(u.text).items():
            for item in items:
                refs[kind].setdefault(item, []).append(u.id)
    s.legal_refs = {k: [{"text": t, "sources": ids} for t, ids in v.items()] for k, v in refs.items()}

    if not s.agenda:
        s.warnings.append("Agenda sidang tidak terdeteksi otomatis.")
    if any(u.role is None for u in utterances):
        s.warnings.append("Sebagian pembicara belum diberi peran.")
    return s
