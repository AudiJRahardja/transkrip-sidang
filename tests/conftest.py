import pytest

from sidang.demo_data import MOCK_HEARING, SECONDS_PER_WORD
from sidang.models import Utterance
from sidang.text import normalize_text

SPEAKER = {"A": "S1", "B": "S2", "C": "S3", "D": "S4", "E": "S5"}


@pytest.fixture
def hearing():
    """The fictional mock hearing as finished, cleaned utterances with roles."""
    t, utts = 0.5, []
    for i, (voice, role, text) in enumerate(MOCK_HEARING, 1):
        d = len(text.split()) * SECONDS_PER_WORD
        utts.append(Utterance(t, t + d, normalize_text(text), text, SPEAKER[voice], role, id=i))
        t += d + 1.2
    return utts
