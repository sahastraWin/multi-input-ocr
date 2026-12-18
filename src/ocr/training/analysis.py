"""Which images are read badly, and which characters are taken for which."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence

from pydantic import BaseModel

from src.ocr.data.synthetic_generator import MAX_BLUR, MAX_NOISE, MAX_ROTATION, Metadata, Sample
from src.ocr.training.metrics import ReadingScore


class DamageGroup(BaseModel):
    damage: str
    group: str
    images: int
    cer: float


class Confusion(BaseModel):
    """`read` is "" if the character was left out, and `truth` is "" if there was none."""

    truth: str
    read: str
    times: int


def _thirds(value: Callable[[Metadata], float], most: float, least: float = 0.0) -> Callable[[Metadata], str]:
    return lambda m: ("little", "medium", "much")[min(2, int(3 * (value(m) - least) / (most - least)))]


GROUPS: dict[str, Callable[[Metadata], str]] = {
    "blur": _thirds(lambda m: m.blur_sigma, MAX_BLUR),
    "noise": _thirds(lambda m: m.noise_rate, MAX_NOISE),
    "rotation": _thirds(lambda m: abs(m.rotation_deg), MAX_ROTATION),
    "font size": lambda m: "16 to 26" if m.font_size < 27 else "27 to 37" if m.font_size < 38 else "38 to 48",
    "underline": lambda m: "yes" if m.has_underline else "no",
    "strikethrough": lambda m: "yes" if m.has_strikethrough else "no",
}
ORDER = ("little", "medium", "much", "no", "yes", "16 to 26", "27 to 37", "38 to 48")


def by_damage(samples: Sequence[Sample], predicted: Sequence[str]) -> list[DamageGroup]:
    result = []
    for damage, group_of in GROUPS.items():
        groups: dict[str, list[int]] = {}
        for i, sample in enumerate(samples):
            groups.setdefault(group_of(sample.metadata), []).append(i)
        for group in sorted(groups, key=ORDER.index):
            chosen = groups[group]
            score = ReadingScore.of([predicted[i] for i in chosen], [samples[i].text for i in chosen])
            result.append(DamageGroup(damage=damage, group=group, images=len(chosen), cer=score.cer))
    return result


def align(read: str, truth: str) -> list[tuple[str, str]]:
    """Pairs (truth, read) along one of the shortest ways from one text to the other."""
    table = [[max(i, j) if not i or not j else 0 for j in range(len(read) + 1)] for i in range(len(truth) + 1)]
    for i, t in enumerate(truth, 1):
        for j, r in enumerate(read, 1):
            table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1, table[i - 1][j - 1] + (t != r))
    i, j, pairs = len(truth), len(read), []
    while i or j:
        if i and j and table[i][j] == table[i - 1][j - 1] + (truth[i - 1] != read[j - 1]):
            i, j = i - 1, j - 1
            pairs.append((truth[i], read[j]))
        elif i and table[i][j] == table[i - 1][j] + 1:
            i -= 1
            pairs.append((truth[i], ""))
        else:
            j -= 1
            pairs.append(("", read[j]))
    return pairs[::-1]


def confusions(predicted: Sequence[str], truths: Sequence[str], most: int = 16) -> list[Confusion]:
    """The most frequent mistakes."""
    counted = Counter(
        pair for read, truth in zip(predicted, truths, strict=True) if read != truth for pair in align(read, truth) if pair[0] != pair[1]
    )
    return [Confusion(truth=t, read=r, times=n) for (t, r), n in counted.most_common(most)]
