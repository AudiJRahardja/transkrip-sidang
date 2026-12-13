from __future__ import annotations

import io
import json
from datetime import datetime

from ..models import SessionInfo, Utterance

DRAFT_NOTE = ("DRAF yang dibuat otomatis dari rekaman persidangan. Wajib diperiksa dan disahkan oleh "
              "Panitera Pengganti dan Hakim Ketua sebelum digunakan sebagai Berita Acara Sidang.")


def _clock(sec: float) -> str:
    s = int(sec)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _who(u: Utterance, speakers: dict[str, dict]) -> str:
    sp = speakers.get(u.speaker or "", {})
    # Saran peran otomatis tidak ditulis sebagai fakta: hanya peran yang sudah dikonfirmasi pengguna.
    role = sp.get("role") if u.speaker in speakers else u.role
    name = sp.get("display_name")
    base = role or (f"Pembicara {u.speaker[1:]}" if u.speaker else "Pembicara")
    return f"{base} ({name})" if name else base


def _speaker_map(speakers: list[dict] | None) -> dict[str, dict]:
    return {s["label"]: s for s in speakers or []}


def _unconfirmed(utts: list[Utterance], speakers: dict[str, dict]) -> list[str]:
    used = {u.speaker for u in utts}
    return [f"Pembicara {label[1:]}: saran peran {s['suggested_role']}, belum dikonfirmasi"
            for label, s in speakers.items() if label in used and s.get("suggested_role") and not s.get("role")]


def to_txt(info: SessionInfo, utts: list[Utterance], speakers: list[dict] | None = None) -> str:
    sp = _speaker_map(speakers)
    head = [f"TRANSKRIP SIDANG: {info.case_number or 'tanpa nomor'}", info.court, info.agenda,
            f"Mulai: {info.started_at or '-'}", DRAFT_NOTE, *_unconfirmed(utts, sp), ""]
    body = [f"[{_clock(u.start)}] {_who(u, sp)}: {u.text}" for u in utts]
    return "\n".join([h for h in head if h is not None] + body) + "\n"


def to_srt(utts: list[Utterance], speakers: list[dict] | None = None) -> str:
    sp = _speaker_map(speakers)

    def ts(x: float) -> str:
        ms = int(round(x * 1000))
        return f"{ms // 3_600_000:02d}:{ms % 3_600_000 // 60_000:02d}:{ms % 60_000 // 1000:02d},{ms % 1000:03d}"

    blocks = [f"{i}\n{ts(u.start)} --> {ts(u.end)}\n{_who(u, sp)}: {u.text}\n" for i, u in enumerate(utts, 1)]
    return "\n".join(blocks)


def to_json(info: SessionInfo, utts: list[Utterance], speakers: list[dict] | None = None,
            summary: dict | None = None) -> str:
    sp = _speaker_map(speakers)
    data = {
        "session": info.__dict__,
        "speakers": speakers or [],
        "utterances": [{**u.to_dict(), "who": _who(u, sp)} for u in utts],
        "summary": summary,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "note": DRAFT_NOTE,
    }
    return json.dumps(data, ensure_ascii=False, indent=2)


def to_docx(info: SessionInfo, utts: list[Utterance], speakers: list[dict] | None = None,
            summary: dict | None = None) -> bytes:
    try:
        from docx import Document
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.shared import Pt, RGBColor
    except ImportError as exc:
        raise RuntimeError("Install python-docx to export Word files: pip install python-docx") from exc

    sp = _speaker_map(speakers)
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)

    header = doc.sections[0].header.paragraphs[0]
    header.text = "DRAF (belum disahkan)"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    header.runs[0].font.color.rgb = RGBColor(0x99, 0x22, 0x22)
    header.runs[0].font.size = Pt(9)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("BERITA ACARA SIDANG")
    run.bold = True
    run.font.size = Pt(14)
    if info.case_number:
        p = doc.add_paragraph(f"Nomor Perkara: {info.case_number}")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    note = doc.add_paragraph()
    r = note.add_run(DRAFT_NOTE)
    r.italic = True
    r.font.size = Pt(9)

    table = doc.add_table(rows=0, cols=2)
    table.style = "Table Grid"
    start = info.started_at or ""
    for k, v in [("Pengadilan", info.court), ("Agenda", info.agenda),
                 ("Tanggal / mulai", start.replace("T", " pukul ")),
                 ("Selesai", (info.ended_at or "").replace("T", " pukul ")),
                 ("Durasi rekaman", _clock(utts[-1].end) if utts else "-")]:
        row = table.add_row().cells
        row[0].text, row[1].text = k, v or "-"

    doc.add_heading("Pihak yang berbicara", level=2)
    roles: dict[str, list[str]] = {}
    for u in utts:
        roles.setdefault(_who(u, sp), [])
    for who in roles:
        doc.add_paragraph(who, style="List Bullet")
    for line in _unconfirmed(utts, sp):
        doc.add_paragraph(line).runs[0].italic = True

    doc.add_heading("Jalannya persidangan", level=2)
    for u in utts:
        p = doc.add_paragraph()
        t = p.add_run(f"[{_clock(u.start)}] ")
        t.font.size = Pt(9)
        t.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
        p.add_run(f"{_who(u, sp).upper()}: ").bold = True
        p.add_run(u.text)
        p.paragraph_format.space_after = Pt(4)

    if summary:
        doc.add_heading("Ringkasan (draf)", level=2)
        if summary.get("agenda"):
            doc.add_paragraph("Agenda: " + ", ".join(summary["agenda"]))
        for label, key in [("Ringkasan", "overview"), ("Keputusan di persidangan", "decisions")]:
            points = summary.get(key) or []
            if points:
                doc.add_paragraph(label + ":").runs[0].bold = True
                for pt in points:
                    at = f" [{_clock(pt['time'])}]" if pt.get("time") is not None else ""
                    doc.add_paragraph(f"{pt['text']}{at}", style="List Bullet")
        if summary.get("next_hearing"):
            doc.add_paragraph("Sidang berikutnya: " + summary["next_hearing"]["text"])

    doc.add_paragraph()
    sign = doc.add_table(rows=1, cols=2)
    sign.rows[0].cells[0].text = "Hakim Ketua,\n\n\n\n(.................................)"
    sign.rows[0].cells[1].text = "Panitera Pengganti,\n\n\n\n(.................................)"

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


MEDIA = {
    "txt": "text/plain; charset=utf-8",
    "srt": "application/x-subrip; charset=utf-8",
    "json": "application/json; charset=utf-8",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


def export(fmt: str, info: SessionInfo, utts: list[Utterance], speakers: list[dict] | None = None,
           summary: dict | None = None) -> bytes:
    if fmt == "txt":
        return to_txt(info, utts, speakers).encode()
    if fmt == "srt":
        return to_srt(utts, speakers).encode()
    if fmt == "json":
        return to_json(info, utts, speakers, summary).encode()
    if fmt == "docx":
        return to_docx(info, utts, speakers, summary)
    raise ValueError(f"Unknown format: {fmt}")
