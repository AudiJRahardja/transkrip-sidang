"""Character tokenizer for the CTC acoustic model.

Output units: CTC blank (id 0), space, apostrophe, hyphen and a–z: 30 units. The text must already be
normalized with `sidang.data.textnorm.normalize_training_text`.
"""

from __future__ import annotations

BLANK = "<b>"
CHARS = [" ", "'", "-"] + [chr(c) for c in range(ord("a"), ord("z") + 1)]


class CharTokenizer:
    def __init__(self, chars: list[str] | None = None):
        self.chars = list(chars or CHARS)
        self.vocab = [BLANK] + self.chars
        self.blank_id = 0
        self._id = {c: i for i, c in enumerate(self.vocab)}
        self.space_id = self._id[" "]

    def __len__(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        try:
            return [self._id[c] for c in text]
        except KeyError as exc:
            raise ValueError(f"character {exc} is not in the vocabulary; normalize the text first") from None

    def decode(self, ids) -> str:
        """Plain mapping of ids to characters (blanks are skipped, repeats are NOT collapsed)."""
        return "".join(self.vocab[i] for i in ids if i != self.blank_id)

    def id_to_char(self) -> dict[int, str]:
        return {i: c for i, c in enumerate(self.vocab)}

    def to_dict(self) -> dict:
        return {"chars": self.chars}

    @classmethod
    def from_dict(cls, data: dict) -> CharTokenizer:
        return cls(data["chars"])
