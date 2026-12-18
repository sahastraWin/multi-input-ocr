import numpy as np
import pytest
import torch

from src.ocr.data import synthetic_generator as gen
from src.ocr.data.dataset import DataMissing, OCRDataset, collate, metadata_to_tensor, quality_class
from src.ocr.data.texts import LANGUAGES, MAX_LENGTH, MIN_LENGTH, random_text, words
from src.ocr.data.transforms import augment, normalize
from src.ocr.data.vocab import BLANK, PAD, UNK, CharVocab, collapse, steps_needed


def test_vocabulary_round_trip(vocab):
    assert len(set(vocab.characters)) == len(vocab.characters)
    text = "Straße n.º 5, ¿café? ~{}"
    assert vocab.decode(vocab.encode(text)) == text
    assert max(vocab.encode(vocab.characters)) == vocab.size - 1
    assert BLANK not in vocab.encode(vocab.characters)


def test_an_accent_written_separately_is_the_same_letter(vocab):
    assert vocab.encode("e\u0301") == vocab.encode("é")


def test_unknown_characters_are_marked(vocab):
    assert vocab.encode("a漢") == [vocab.encode("a")[0], UNK]
    assert vocab.decode([UNK, PAD, BLANK]) == "\ufffd"


def test_every_text_can_be_written_with_the_vocabulary(vocab):
    for text in gen.training_texts(500):
        assert UNK not in vocab.encode(text), text


def test_collapse_keeps_doubled_letters(vocab):
    h, e, ell, o = vocab.encode("helo")
    assert collapse([h, h, e, 0, ell, ell, 0, ell, o, o]) == [h, e, ell, ell, o]
    assert collapse([h, ell, ell, o]) == [h, ell, o]
    assert collapse([0, 0]) == collapse([]) == []
    assert vocab.decode([h, e, ell, ell, o]) == "hello"


def test_steps_needed(vocab):
    assert steps_needed(vocab.encode("hello")) == 6
    assert steps_needed([]) == 0


@pytest.mark.parametrize("language", LANGUAGES)
def test_test_words_are_not_used_for_training(language):
    train = {w.lower() for other in LANGUAGES for w in words(other, "train")}
    held = {w.lower() for w in words(language, "held_out")}
    assert held and not held & train


def test_texts_have_the_right_length():
    rng = np.random.default_rng(0)
    for language in LANGUAGES:
        for part in ("train", "held_out"):
            assert all(MIN_LENGTH <= len(random_text(rng, language, part)) <= MAX_LENGTH for _ in range(200))


def test_the_same_index_gives_the_same_image():
    (a, first), (b, second) = gen.make_sample("test", 7), gen.make_sample("test", 7)
    assert a == b and np.array_equal(first, second)
    assert gen.make_sample("test", 8)[0].text != a.text
    assert first.size == (256, 32)
    assert gen.training_texts(3) == [gen.make_sample("train", i)[0].text for i in range(3)]


def test_unseen_fonts_are_only_in_their_own_split():
    unseen = {f.stem for f in gen.font_files("unseen")}
    assert unseen and not unseen & {f.stem for f in gen.font_files("seen")}
    assert {gen.make_sample("new_fonts", i)[0].font for i in range(40)} <= unseen
    assert not {gen.make_sample("test", i)[0].font for i in range(40)} & unseen


def test_a_missing_font_does_not_stop_the_generator(tmp_path):
    image = gen.render("Hello", tmp_path / "gone.ttf", gen.Metadata(), np.random.default_rng(0))
    assert np.asarray(image).std() > 5


def test_quality_goes_from_one_to_zero():
    worst = gen.Metadata(blur_sigma=gen.MAX_BLUR, noise_rate=gen.MAX_NOISE, rotation_deg=-gen.MAX_ROTATION)
    assert gen.Metadata().quality_score == 1
    assert worst.quality_score == pytest.approx(0)
    assert [quality_class(v) for v in (0, 0.5, 1)] == [0, 1, 2]


def test_damage_changes_the_image():
    font = gen.font_files("seen")[0]

    def draw(**damage):
        return np.asarray(gen.render("Window", font, gen.Metadata(**damage), np.random.default_rng(1)), dtype=float)

    clean = draw()
    for damage in (
        {"blur_sigma": 1.5},
        {"noise_rate": 0.05},
        {"rotation_deg": 5},
        {"has_underline": True},
        {"has_strikethrough": True},
        {"brightness_factor": 0.6},
    ):
        assert np.abs(draw(**damage) - clean).mean() > 0.5, damage


def test_metadata_outside_the_range_is_clipped():
    wild = gen.Metadata(font_size=500, blur_sigma=99, noise_rate=-1, rotation_deg=-90, brightness_factor=50)
    assert metadata_to_tensor(wild).tolist() == [1, 1, 0, -1, 0, 0, 1]


def test_dataset_and_batches(samples, vocab):
    data = OCRDataset.from_folder(samples, "train", vocab)
    assert len(data) == 64
    item = data[3]
    assert item.image.shape == (32, 256) and item.image.dtype == torch.uint8
    assert item.metadata.shape == (7,)
    assert vocab.decode(item.label.tolist()) == item.sample.text
    assert 0 <= item.quality <= 2 and 0 <= item.language <= 3

    batch = collate([data[i] for i in range(5)])
    # One after the other, and not padded to the same length
    assert batch.labels.ndim == 1
    assert len(batch.labels) == batch.label_lengths.sum() == sum(len(t) for t in batch.texts)
    first = int(batch.label_lengths[0])
    assert vocab.decode(batch.labels[first : first + int(batch.label_lengths[1])].tolist()) == batch.texts[1]
    assert collate([data[0]]).images.shape == (1, 32, 256)


def test_generating_again_removes_old_images(settings):
    gen.generate(settings.samples, {"val": 5})
    gen.generate(settings.samples, {"val": 2})
    assert len(list((settings.samples / "val").glob("*.png"))) == 2

    def stop(done, total):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        gen.generate(settings.samples, {"val": 2}, on_progress=stop)
    assert not (settings.samples / "val" / "samples.jsonl").exists()


def test_missing_data_is_explained(tmp_path, vocab):
    with pytest.raises(DataMissing, match="generate-data"):
        OCRDataset.from_folder(tmp_path, "train", vocab)


def test_transforms():
    images = torch.tensor([0, 255], dtype=torch.uint8).repeat(3, 32, 128)
    x = normalize(images)
    assert x.shape == (3, 1, 32, 256) and x.min() == -1 and x.max() == 1
    changed = augment(x)
    assert changed.shape == x.shape and changed.abs().max() <= 1 and not torch.equal(changed, x)


def test_vocabulary_can_be_smaller():
    small = CharVocab("ab")
    assert small.size == 5 and small.encode("abc") == [3, 4, 2]
