"""How probable a character is after the ones before it, counted in the training texts."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable


class CharacterModel:
    """An n-gram model with Witten-Bell smoothing: what has been seen in a long context counts,
    and the shorter context fills in for the rest. It starts from a uniform distribution, so that
    nothing is impossible."""

    def __init__(self, texts: Iterable[str], order: int = 4, characters: int = 150) -> None:
        self.order, self.characters = order, characters
        self.counts: dict[str, Counter[str]] = defaultdict(Counter)
        for text in texts:
            padded = "\n" + text
            for i in range(1, len(padded)):
                for n in range(order):
                    if i - n >= 0:
                        self.counts[padded[i - n : i]][padded[i]] += 1
        self._known: dict[tuple[str, str], float] = {}

    def _prob(self, context: str, character: str) -> float:
        shorter = self._prob(context[1:], character) if context else 1 / self.characters
        seen = self.counts.get(context)
        if not seen:
            return shorter
        total, kinds = seen.total(), len(seen)
        return (seen[character] + kinds * shorter) / (total + kinds)

    def log_prob(self, before: str, character: str) -> float:
        context = ("\n" + before)[-(self.order - 1) :] if self.order > 1 else ""
        key = (context, character)
        if key not in self._known:
            self._known[key] = math.log(self._prob(context, character))
        return self._known[key]
