"""Suggest each speaker's courtroom role from what they say.

Courtroom speech is very formulaic: the presiding judge opens and adjourns the hearing,
witnesses take an oath, lawyers say "keberatan, Yang Mulia". We count those cues per speaker.
The clerk always confirms; this only saves clicks.
"""

from __future__ import annotations

import re
from collections import defaultdict

CUES: dict[str, list[tuple[str, float]]] = {
    "Hakim Ketua": [
        (r"sidang .{0,60}(dibuka|ditutup)", 3.0),
        (r"terbuka untuk umum", 3.0),
        (r"sidang (kita )?(ditunda|dilanjutkan|diskors|diskor)", 2.5),
        (r"saudara (terdakwa|saksi|penuntut umum|penasihat hukum|ahli)", 1.0),
        (r"apakah saudara (dalam keadaan )?(sehat|mengerti|siap)", 1.5),
        (r"majelis (akan|memberi|memberikan|mempertimbangkan)", 1.0),
        (r"(silakan|dipersilakan) (penuntut umum|penasihat hukum|saudara)", 1.0),
    ],
    "Penuntut Umum": [
        (r"kami,? (selaku )?(jaksa )?penuntut umum", 3.0),
        (r"(membacakan|bacakan) (surat )?(dakwaan|tuntutan|requisitoir)", 2.0),
        (r"surat dakwaan", 1.0),
        (r"menuntut (supaya|agar)", 2.0),
        (r"(replik|surat tuntutan)", 1.0),
    ],
    "Penasihat Hukum": [
        (r"(kami|saya),? (selaku )?penasihat hukum", 3.0),
        (r"(nota )?(eksepsi|pledoi|pembelaan|duplik)", 1.5),
        (r"keberatan,? yang mulia", 2.0),
        (r"klien kami", 2.0),
    ],
    "Saksi": [
        (r"(demi allah|demi tuhan)?,? ?saya bersumpah", 3.0),
        (r"saya (melihat|mendengar|mengetahui|menyaksikan) (sendiri|langsung)?", 1.0),
        (r"saya kenal (dengan )?terdakwa", 2.0),
        (r"pada (saat|waktu) (itu|kejadian)", 0.5),
    ],
    "Terdakwa": [
        (r"saya (menyesal|mengaku|mengakui|tidak akan mengulangi)", 2.5),
        (r"mohon keringanan", 2.0),
        (r"saya (sudah )?didampingi penasihat hukum", 2.0),
    ],
    "Ahli": [
        (r"(sebagai|selaku) ahli", 2.5),
        (r"menurut (keahlian|pendapat) saya", 2.0),
        (r"secara (ilmiah|keilmuan|teoritis)", 1.0),
    ],
    "Panitera": [
        (r"majelis hakim memasuki ruang sidang", 3.0),
        (r"hadirin (dimohon|diharap|dimohonkan) (untuk )?berdiri", 3.0),
    ],
}

# Saying "Yang Mulia" means you are talking TO the judges, so you are probably not one.
NEGATIVE = [(r"yang mulia", ["Hakim Ketua", "Hakim Anggota"], 1.5)]

_COMPILED = {role: [(re.compile(p), w) for p, w in cues] for role, cues in CUES.items()}
_NEG = [(re.compile(p), roles, w) for p, roles, w in NEGATIVE]


def score_text(text: str) -> dict[str, float]:
    t = text.lower()
    scores: dict[str, float] = defaultdict(float)
    for role, cues in _COMPILED.items():
        for pattern, weight in cues:
            if pattern.search(t):
                scores[role] += weight
    for pattern, roles, weight in _NEG:
        if pattern.search(t):
            for r in roles:
                scores[r] -= weight
    return dict(scores)


class RoleSuggester:
    def __init__(self, min_score: float = 2.0):
        self.min_score = min_score
        self.scores: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    def update(self, speaker: str, text: str) -> None:
        for role, s in score_text(text).items():
            self.scores[speaker][role] += s

    def suggest_all(self) -> dict[str, tuple[str, float]]:
        """speaker -> (role, confidence 0..1). Only one Hakim Ketua; other judge-like speakers
        become Hakim Anggota."""
        raw: dict[str, tuple[str, float, float]] = {}
        for spk, roles in self.scores.items():
            positive = {r: s for r, s in roles.items() if s > 0}
            if not positive:
                continue
            role, best = max(positive.items(), key=lambda kv: kv[1])
            if best < self.min_score:
                continue
            raw[spk] = (role, best, best / sum(positive.values()))

        judges = sorted((v[1], k) for k, v in raw.items() if v[0] == "Hakim Ketua")
        for _, spk in judges[:-1]:
            _, best, conf = raw[spk]
            raw[spk] = ("Hakim Anggota", best, conf * 0.8)
        return {spk: (role, round(conf, 2)) for spk, (role, _, conf) in raw.items()}
