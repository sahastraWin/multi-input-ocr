"""Characters to numbers and back."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable

BLANK, PAD, UNK = 0, 1, 2

ASCII = "".join(chr(c) for c in range(ord(" "), ord("~") + 1))
# Spanish, French and German cannot be written without these.
ACCENTED = "áéíóúñü¿¡àâçèêëîïôùûœäöß€ÁÉÍÓÚÑÜÀÂÇÈÊËÎÏÔÙÛÄÖº°"


class CharVocab:
    """The index of the CTC blank is 0. It never stands for a character."""

    def __init__(self, characters: str = ASCII + ACCENTED) -> None:
        self.characters = characters
        self._index = {c: i + 3 for i, c in enumerate(characters)}

    @property
    def size(self) -> int:
        return len(self.characters) + 3

    def encode(self, text: str) -> list[int]:
        # An é can also be written as an e followed by an accent. NFC makes that one character.
        return [self._index.get(c, UNK) for c in unicodedata.normalize("NFC", text)]

    def decode(self, indices: Iterable[int]) -> str:
        """The text of an index list, as it is.

        Repeats are not merged here. That belongs to the CTC path and happens before the blanks
        are removed. Doing it again afterwards would turn "hello" into "helo".
        """
        return "".join(self.characters[i - 3] if i > UNK else "\N{REPLACEMENT CHARACTER}" for i in indices if i not in (BLANK, PAD))


def collapse(path: Iterable[int]) -> list[int]:
    """A CTC path to its labels: first merge repeats, then drop blanks.

    h h e _ l l _ l o  becomes  h e _ l _ l o  becomes  h e l l o
    """
    labels, previous = [], BLANK
    for index in path:
        if index != previous and index != BLANK:
            labels.append(index)
        previous = index
    return labels


def steps_needed(labels: list[int]) -> int:
    """The shortest CTC path for these labels. A doubled letter needs a blank in between."""
    return len(labels) + sum(a == b for a, b in zip(labels, labels[1:], strict=False))
