"""How wrong a text is."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


def edit_distance(a: Sequence[object], b: Sequence[object]) -> int:
    """The smallest number of insertions, deletions and replacements that turn a into b.

    Wagner and Fischer's table, row by row: each cell only needs the row above it.
    """
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        above_left, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            above_left, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, above_left + (x != y))
    return row[-1]


def cer(predicted: str, target: str) -> float:
    """Character error rate. It can be above 1 if far too much was read."""
    return edit_distance(predicted, target) / max(len(target), 1)


def wer(predicted: str, target: str) -> float:
    """Word error rate."""
    return edit_distance(predicted.split(), target.split()) / max(len(target.split()), 1)


@dataclass(frozen=True)
class ReadingScore:
    """Errors in all texts divided by the length of all texts.

    The mean of the rates of single texts would count an error in a short text several times.
    """

    cer: float
    wer: float
    exact: float

    @classmethod
    def of(cls, predicted: Sequence[str], targets: Sequence[str]) -> ReadingScore:
        pairs = list(zip(predicted, targets, strict=True))
        return cls(
            cer=sum(edit_distance(p, t) for p, t in pairs) / max(sum(len(t) for _, t in pairs), 1),
            wer=sum(edit_distance(p.split(), t.split()) for p, t in pairs) / max(sum(len(t.split()) for _, t in pairs), 1),
            exact=sum(p == t for p, t in pairs) / max(len(pairs), 1),
        )
