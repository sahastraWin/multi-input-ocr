"""Random texts in four languages."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

import numpy as np
import yaml

from src.config import PROJECT_ROOT

Language = Literal["en", "es", "fr", "de"]
LANGUAGES: tuple[Language, ...] = ("en", "es", "fr", "de")
MIN_LENGTH, MAX_LENGTH = 4, 20

FORMS: dict[str, dict[str, list[str]]] = {
    "en": {
        "label": ["Invoice #{n}", "Order {n}", "Total: ${p}", "Page {s} of {s}", "Due: {m}/{d}/{y}", "Room {s}"],
        "title": ["Dr. {W}", "Mrs. {W}", "The {W}", "{W} & {W}", "Your {w}", "For {w}"],
    },
    "es": {
        "label": ["Factura n.º {n}", "Pedido {n}", "Total: {p} €", "Página {s} de {s}", "Fecha: {d}/{m}/{y}", "Sala {s}"],
        "title": ["Sr. {W}", "Sra. {W}", "El {w}", "¿{W}?", "¡{W}!", "Para {w}"],
    },
    "fr": {
        "label": ["Facture n° {n}", "Commande {n}", "Total : {p} €", "Page {s} sur {s}", "Le {d}/{m}/{y}", "Salle {s}"],
        "title": ["M. {W}", "Mme {W}", "Les {w}", "{W} et {w}", "Votre {w}", "Pour {w}"],
    },
    "de": {
        "label": ["Rechnung {n}", "Bestellung {n}", "Summe: {p} €", "Seite {s} von {s}", "Datum: {d}.{m}.{y}", "Raum {s}"],
        "title": ["Dr. {W}", "Frau {W}", "Das {W}", "{W} und {W}", "Ihr {W}", "Für {W}"],
    },
}


@lru_cache
def words(language: str, part: Literal["train", "held_out"]) -> tuple[str, ...]:
    """Every fifth word is kept for validation and tests."""
    listed = yaml.safe_load((PROJECT_ROOT / "assets" / "words.yaml").read_text(encoding="utf-8"))
    known = list(dict.fromkeys(listed[language].split()))
    # A word that exists in two languages could be in both parts. It stays in training.
    elsewhere = {w.lower() for other in LANGUAGES if other != language for w in listed[other].split()}
    held = {w for w in known[::5] if w.lower() not in elsewhere}
    return tuple(w for w in known if (w in held) == (part == "held_out"))


def _price(rng: np.random.Generator, language: str) -> str:
    text = f"{rng.integers(1, 3000) + rng.integers(0, 100) / 100:,.2f}"
    # 1,234.50 in English and 1.234,50 elsewhere
    return text if language == "en" else text.translate(str.maketrans(",.", ".,"))


def _word(rng: np.random.Generator, pool: tuple[str, ...], part: str) -> str:
    """In training, every third word is made of the halves of two others.

    With a few hundred words the model could learn them by heart instead of reading letters.
    """
    word = str(rng.choice(pool))
    if part == "train" and rng.random() < 1 / 3:
        other = str(rng.choice(pool))
        return word[: (len(word) + 1) // 2] + other[len(other) // 2 :].lower()
    return word


def random_text(rng: np.random.Generator, language: str, part: Literal["train", "held_out"]) -> str:
    """Half of them are plain words, the rest are the kinds of text found on receipts and forms."""
    pool = words(language, part)
    while True:
        kind = rng.random()
        if kind < 0.5:
            chosen = [_word(rng, pool, part) for _ in range(rng.integers(1, 5))]
            text = " ".join(chosen)
            style = rng.random()
            text = text.upper() if style < 0.12 and "ß" not in text else text[0].upper() + text[1:] if style < 0.6 else text
            text += str(rng.choice(["", "", "", ".", ",", "!", "?", ":"]))
        else:
            form = str(rng.choice(FORMS[language]["label" if kind < 0.75 else "title"]))
            while "{" in form:
                at = form.index("{")
                word = _word(rng, pool, part)
                value = {
                    "n": str(rng.integers(100, 100_000)),
                    "s": str(rng.integers(1, 200)),
                    "p": _price(rng, language),
                    "d": f"{rng.integers(1, 29):02d}",
                    "m": f"{rng.integers(1, 13):02d}",
                    "y": str(rng.integers(1990, 2031)),
                    "w": word,
                    "W": word[0].upper() + word[1:],
                }[form[at + 1]]
                form = form[:at] + value + form[at + 3 :]
            text = form
        if MIN_LENGTH <= len(text) <= MAX_LENGTH:
            return text
