import io
import itertools
import math

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from src.ocr.data.synthetic_generator import Metadata, font_files, load_font, make_sample
from src.ocr.data.vocab import CharVocab, collapse
from src.ocr.inference.ctc_decoder import beam_search, greedy_decode
from src.ocr.inference.language_model import CharacterModel
from src.ocr.inference.predictor import UnusableImage, decode, open_image, predict
from src.ocr.models.multi_input_ocr import MultiInputOCR
from src.ocr.training.analysis import align, by_damage, confusions
from src.ocr.training.metrics import ReadingScore, cer, edit_distance, wer

AB = CharVocab("ab")  # blank 0, a 3, b 4


def log_probs(*rows):
    """Rows of (blank, a, b)."""
    full = torch.full((len(rows), 5), 1e-12)
    full[:, [0, 3, 4]] = torch.tensor(rows, dtype=torch.float32).clamp_min(1e-12)
    return full.log()


def peaky(path, vocab, sure=0.999):
    p = torch.full((len(path), vocab.size), (1 - sure) / (vocab.size - 1))
    p[range(len(path)), path] = sure
    return p.log()


def test_greedy_merges_repeats_and_removes_blanks(vocab):
    h, e, ell, o = vocab.encode("helo")
    path = [h, h, 0, e, ell, ell, 0, ell, o, 0]
    assert greedy_decode(peaky(path, vocab), vocab) == "hello"
    assert greedy_decode(peaky([0] * 5, vocab), vocab) == ""


@pytest.mark.parametrize("width", [1, 5])
def test_beam_search_agrees_with_greedy_when_the_model_is_sure(vocab, width):
    for text in ("hello", "Total: 5.50 €", "a", ""):
        path = [s for c in vocab.encode(text) for s in (c, c, 0)] or [0]
        p = peaky(path, vocab)
        assert beam_search(p, vocab, width)[0][0] == greedy_decode(p, vocab) == text


def test_beam_search_finds_what_greedy_misses():
    """The best path is blank, blank (0.36). But "a" has three paths, together 0.64."""
    p = log_probs((0.6, 0.4, 0), (0.6, 0.4, 0))
    assert greedy_decode(p, AB) == ""
    text, score = beam_search(p, AB, 5)[0]
    assert text == "a" and math.exp(score) == pytest.approx(0.64, abs=1e-4)


def test_a_wide_beam_gives_the_exact_probabilities():
    p = torch.randn(5, 5).log_softmax(dim=-1)
    exact = {}
    for path in itertools.product((0, 2, 3, 4), repeat=5):
        text = AB.decode(collapse(path))
        exact[text] = exact.get(text, 0) + math.exp(sum(float(p[t, c]) for t, c in enumerate(path)))
    found = {text: math.exp(score) for text, score in beam_search(p, AB, 10_000, cutoff=1e-12)}
    assert found == pytest.approx(exact, rel=1e-4)


def test_the_language_model_decides_between_similar_letters(vocab):
    language = CharacterModel(["hello", "hello there", "hell"])
    o, zero = vocab.encode("o0")
    p = peaky([s for c in vocab.encode("hell") for s in (c, 0)] + [zero], vocab).exp()
    p[-1] = 1e-6
    p[-1, zero], p[-1, o] = 0.5, 0.49
    assert beam_search(p.log(), vocab, 5)[0][0] == "hell0"
    assert beam_search(p.log(), vocab, 5, language)[0][0] == "hello"


def test_language_model_probabilities():
    model = CharacterModel(["aab", "ab"], characters=2)
    for before in ("", "a", "aa", "zz"):
        assert sum(math.exp(model.log_prob(before, c)) for c in "ab") == pytest.approx(1, abs=0.01)
    assert model.log_prob("a", "b") > model.log_prob("a", "a")
    assert math.isfinite(model.log_prob("a", "漢"))
    assert math.exp(CharacterModel(["aab"], order=1).log_prob("xyz", "a")) == pytest.approx(0.4, abs=0.01)


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == edit_distance("abc", "") == 3
    assert edit_distance("same", "same") == 0
    assert edit_distance(["a", "b"], ["b"]) == 1


def test_error_rates():
    assert cer("hello", "hello") == wer("a b", "a b") == 0
    assert cer("", "hello") == 1 and cer("abcd", "a") == 3
    assert cer("", "") == 0 and cer("x", "") == 1
    assert wer("the cot", "the cat") == 0.5


def test_errors_are_counted_over_all_texts():
    score = ReadingScore.of(["x", "long text"], ["a", "long text"])
    assert score.cer == pytest.approx(1 / 10) and score.wer == pytest.approx(1 / 3) and score.exact == 0.5
    assert ReadingScore.of([], []).cer == 0


def test_alignment_and_confusions():
    assert align("cot", "cat") == [("c", "c"), ("a", "o"), ("t", "t")]
    assert align("ct", "cat") == [("c", "c"), ("a", ""), ("t", "t")]
    assert align("xcat", "cat")[0] == ("", "x")
    for read, truth in (("kitten", "sitting"), ("", "ab"), ("abc", "")):
        assert sum(t != r for t, r in align(read, truth)) == edit_distance(read, truth)
    first = confusions(["l0l", "0", "a"], ["lol", "o", "a"])
    assert [(c.truth, c.read, c.times) for c in first] == [("o", "0", 2)]


def test_errors_by_damage():
    samples = [make_sample("test", i)[0] for i in range(60)]
    groups = by_damage(samples, [s.text if s.metadata.blur_sigma < 0.5 else "" for s in samples])
    blur = {g.group: g.cer for g in groups if g.damage == "blur"}
    assert blur == {"little": 0, "medium": 1, "much": 1}
    assert sum(g.images for g in groups if g.damage == "noise") == 60


def picture(text="Hello", size=(400, 120), ink=0, paper=255, mode="L", at=(90, 30), form="PNG"):
    image = Image.new("L", size, paper)
    ImageDraw.Draw(image).text(at, text, font=load_font(font_files("seen")[0], 40), fill=ink)
    out = io.BytesIO()
    image.convert(mode).save(out, form)
    return out.getvalue()


def test_uploads_are_cropped_and_fitted():
    image = open_image(picture())
    assert image.size == (256, 32)
    ink = np.flatnonzero((np.asarray(image) < 128).any(axis=0))
    assert ink[0] < 12  # the empty space on the left is gone


def test_light_text_on_dark_is_turned_around():
    dark, light = np.asarray(open_image(picture(ink=255, paper=0)), int), np.asarray(open_image(picture()), int)
    assert np.abs(dark - light).max() <= 2


def test_transparent_images_are_put_on_white():
    image = Image.new("RGBA", (300, 80), (0, 0, 0, 0))
    ImageDraw.Draw(image).text((10, 10), "Hello", font=load_font(None, 40), fill=(0, 0, 0, 255))
    out = io.BytesIO()
    image.save(out, "PNG")
    assert np.asarray(open_image(out.getvalue())).mean() > 150


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"not an image", "could not be opened"),
        (b"", "could not be opened"),
        (picture()[:200], "could not be opened"),
        (picture(text=""), "nothing to read"),
        (picture(text="l\nl\nl\nl", size=(120, 400), at=(50, 30)), "line of text"),
    ],
)
def test_unusable_images_are_explained(data, message):
    with pytest.raises(UnusableImage, match=message):
        open_image(data)


def test_huge_images_are_refused(monkeypatch):
    monkeypatch.setattr("src.ocr.inference.predictor.MAX_PIXELS", 100)
    with pytest.raises(UnusableImage, match="too large"):
        open_image(picture())


@pytest.mark.parametrize("decoder", ["greedy", "beam", "beam_lm"])
def test_prediction(vocab, config, decoder):
    sample, image = make_sample("test", 0)
    model = MultiInputOCR(config.model_copy(update={"fusion": "cross_attention"}), vocab.size)
    found = predict(model, vocab, image, sample.metadata, decoder, 3)
    assert len(found.steps) == len(found.attention) == 64
    assert all(s.probability >= s.second_probability for s in found.steps)
    assert sum(found.quality.values()) == pytest.approx(1, abs=0.01) and set(found.language) == {"en", "es", "fr", "de"}
    assert found.candidates[0].text == found.text
    assert sum(c.share for c in found.candidates) == pytest.approx(1, abs=0.01)
    assert predict(model, vocab, image, None).text == predict(model, vocab, image, None).text


def test_the_language_model_decoder_reads_clear_text(vocab):
    path = [s for c in vocab.encode("Garten") for s in (c, 0)]
    assert decode(peaky(path, vocab), vocab, "beam_lm")[0][0] == "Garten"
    assert Metadata().quality_score == 1
