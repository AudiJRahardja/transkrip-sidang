"""Small data classes shared by every stage of the pipeline (Word, Utterance, SessionInfo, ROLES).

The neural networks designed and trained by our group live in the submodules of this package
(e.g. `sidang.models.conformer`). They need torch and are only imported when used, so the app, the tests
and the demo still run without torch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

ROLES = [
    "Hakim Ketua",
    "Hakim Anggota",
    "Penuntut Umum",
    "Penasihat Hukum",
    "Terdakwa",
    "Saksi",
    "Ahli",
    "Panitera",
    "Lainnya",
]


@dataclass
class Word:
    start: float  # seconds from session start
    end: float
    text: str
    prob: float = 1.0


@dataclass
class Utterance:
    """One continuous turn by one speaker."""

    start: float
    end: float
    text: str
    raw_text: str = ""
    speaker: str | None = None
    role: str | None = None
    confidence: float = 1.0
    words: list[Word] = field(default_factory=list)
    id: int | None = None
    edited: bool = False

    def to_dict(self, with_words: bool = False) -> dict:
        data = asdict(self)
        if not with_words:
            data.pop("words")
        return data


@dataclass
class SessionInfo:
    case_number: str = ""
    title: str = ""
    court: str = ""
    agenda: str = ""
    id: int | None = None
    started_at: str | None = None
    ended_at: str | None = None
    status: str = "live"
    metadata: dict = field(default_factory=dict)
