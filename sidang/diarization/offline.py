"""After the hearing: give every utterance the speaker of the turn it overlaps most.

The turns come from our own offline speaker pass (clustering of all speaker embeddings of the
hearing, added in Phase 15) or from a hand-made reference.
"""

from __future__ import annotations

from ..models import Utterance

Turn = tuple[float, float, str]


def relabel_by_overlap(utterances: list[Utterance], turns: list[Turn]) -> list[Utterance]:
    """Give each utterance the label of the turn it overlaps most. Labels become S1, S2 ... in
    order of first appearance, so they look the same as live labels."""
    mapping: dict[str, str] = {}
    for u in utterances:
        best, best_overlap = None, 0.0
        for s, e, spk in turns:
            overlap = min(u.end, e) - max(u.start, s)
            if overlap > best_overlap:
                best, best_overlap = spk, overlap
        if best is None:
            continue
        if best not in mapping:
            mapping[best] = f"S{len(mapping) + 1}"
        u.speaker = mapping[best]
    return utterances
