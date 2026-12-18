"""From log probabilities to text."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Optional, Protocol

import numpy as np
import torch

from src.ocr.data.vocab import BLANK, UNK, CharVocab, collapse


class LanguageModel(Protocol):
    def log_prob(self, before: str, character: str) -> float: ...


def greedy_path(log_probs: torch.Tensor) -> list[int]:
    """The best character at each step, [T, vocabulary] to T numbers."""
    return log_probs.argmax(dim=-1).tolist()


def greedy_decode(log_probs: torch.Tensor, vocab: CharVocab) -> str:
    """The text of the most probable path. Fast, but one text can have many paths, and only their
    sum says how probable the text is."""
    return vocab.decode(collapse(greedy_path(log_probs)))


def _add(a: float, b: float) -> float:
    """log(exp(a) + exp(b))"""
    if a < b:
        a, b = b, a
    return a if b == -math.inf else a + math.log1p(math.exp(b - a))


def beam_search(
    log_probs: torch.Tensor,
    vocab: CharVocab,
    width: int = 10,
    language_model: Optional[LanguageModel] = None,
    lm_weight: float = 0.5,
    length_bonus: float = 1.0,
    cutoff: float = 1e-4,
) -> list[tuple[str, float]]:
    """The most probable texts with their scores, best first.

    Each candidate is a text and not a path. Two numbers are kept for it: the probability of all
    paths so far that end in a blank, and of those that end in its last character. They differ in
    what another copy of that character means: after a blank it is a doubled letter, otherwise it is
    the same letter, seen for longer.

    A language model adds `lm_weight` * log P(character | text so far). It makes long texts less
    probable, and `length_bonus` per character makes up for that.
    """
    steps = log_probs.double().numpy()
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -math.inf)}
    extra: dict[tuple[int, ...], float] = {(): 0.0}

    def score(text: tuple[int, ...]) -> float:
        return _add(*beams[text]) + extra[text]

    for step in steps:
        likely = [int(c) for c in np.flatnonzero(step > math.log(cutoff)) if c == BLANK or c >= UNK]
        following: dict[tuple[int, ...], list[float]] = defaultdict(lambda: [-math.inf, -math.inf])
        for text, (blank, letter) in beams.items():
            same = following[text]
            same[0] = _add(same[0], _add(blank, letter) + step[BLANK])
            for c in likely:
                if c == BLANK:
                    continue
                repeated = bool(text) and text[-1] == c
                if repeated:
                    same[1] = _add(same[1], letter + step[c])
                    if blank == -math.inf:
                        continue  # without a blank before it, this is no second letter
                longer = (*text, c)
                if longer not in extra:
                    bonus = 0.0
                    if language_model is not None:
                        before = vocab.decode(text)
                        bonus = lm_weight * language_model.log_prob(before, vocab.decode([c])) + length_bonus
                    extra[longer] = extra[text] + bonus
                before_it = blank if repeated else _add(blank, letter)
                following[longer][1] = _add(following[longer][1], before_it + step[c])
        beams = {text: (p[0], p[1]) for text, p in following.items()}
        best = sorted(beams, key=score, reverse=True)[:width]
        beams = {text: beams[text] for text in best}
    return [(vocab.decode(text), score(text)) for text in sorted(beams, key=score, reverse=True)]
