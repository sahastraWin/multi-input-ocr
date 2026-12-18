import pytest
import torch
from pydantic import ValidationError

from src.config import CONFIGS, ExperimentConfig, load_config
from src.ocr.models.fusion import CrossAttentionFusion, FiLMFusion, build_fusion
from src.ocr.models.heads import CTCHead, LineHead
from src.ocr.models.image_encoder import ImageEncoder
from src.ocr.models.metadata_encoder import MetadataEncoder
from src.ocr.models.multi_input_ocr import MultiInputOCR


def test_the_full_size_encoder_has_the_shape_of_the_paper():
    encoder = ImageEncoder(width=1).eval()
    with torch.no_grad():
        assert encoder.cnn(torch.zeros(2, 1, 32, 256)).shape == (2, 512, 1, 64)
        assert encoder(torch.zeros(2, 1, 32, 256)).shape == (2, 64, 512)


def test_the_image_is_read_from_left_to_right():
    """A change on the left must show in the left columns of the CNN only."""
    cnn = ImageEncoder(width=0.125).eval().cnn
    blank, marked = torch.zeros(1, 1, 32, 256), torch.zeros(1, 1, 32, 256)
    marked[..., :20] = 1
    with torch.no_grad():
        change = (cnn(marked) - cnn(blank)).abs().sum(dim=(1, 2))[0]
    assert change[:4].sum() > 0 and change[32:].sum() == 0


def test_metadata_encoder_and_unknown_metadata():
    encoder = MetadataEncoder(7, 256).eval()
    out = encoder(torch.rand(3, 7), torch.tensor([True, False, False]))
    assert out.shape == (3, 256)
    assert torch.equal(out[1], out[2]) and not torch.equal(out[0], out[1])
    assert encoder(torch.rand(1, 7), torch.tensor([True])).shape == (1, 256)


@pytest.mark.parametrize("strategy", ["concat", "film", "cross_attention"])
@pytest.mark.parametrize("steps", [1, 64])
def test_fusion_keeps_the_shape(strategy, steps):
    fused = build_fusion(strategy, 512, 256)(torch.rand(2, steps, 512), torch.rand(2, 256))
    assert fused.features.shape == (2, steps, 512)
    assert (fused.attention is not None) == (strategy == "cross_attention")


def test_film_starts_as_the_identity():
    x = torch.rand(2, 5, 16)
    film = FiLMFusion(16, 8)
    assert torch.equal(film(x, torch.rand(2, 8)).features, x)
    film(x, torch.rand(2, 8)).features.sum().backward()
    assert film.generate.weight.grad.abs().sum() > 0


def test_cross_attention_adds_the_same_vector_at_every_step():
    x = torch.rand(2, 6, 16)
    fused = CrossAttentionFusion(16, 8)(x, torch.rand(2, 8))
    added = fused.features - x
    assert torch.allclose(added, added[:, :1].expand_as(added), atol=1e-5)
    assert torch.allclose(fused.attention.sum(dim=1), torch.ones(2), atol=1e-5)


def test_heads():
    log_probs = CTCHead(16, 10)(torch.rand(2, 4, 16) * 100)
    assert torch.allclose(log_probs.logsumexp(dim=-1), torch.zeros(2, 4), atol=1e-5)
    assert LineHead(16, 3)(torch.rand(2, 4, 16)).shape == (2, 3)


@pytest.mark.parametrize("name", [p.stem for p in CONFIGS.glob("*.yaml")])
def test_every_config_builds_a_model(name):
    config = load_config(CONFIGS / f"{name}.yaml").model_copy(update={"width": 0.125})
    model = MultiInputOCR(config, 40).eval()
    out = model(torch.rand(2, 1, 32, 256), torch.rand(2, 7))
    assert out.log_probs.shape == (2, 64, 40)
    if config.loss == "ctc_only":
        assert out.quality is out.language is None
    else:
        assert out.quality.shape == (2, 3) and out.language.shape == (2, 4)
    assert (out.attention is None) == (config.fusion != "cross_attention")


def test_the_heads_see_the_metadata_only_if_asked_to():
    x, a, b = torch.rand(1, 1, 32, 256), torch.zeros(1, 7), torch.ones(1, 7)
    for sees in (False, True):
        config = ExperimentConfig(name="x", fusion="concat", width=0.125, heads_see_metadata=sees)
        model = MultiInputOCR(config, 10).eval()
        first, second = model(x, a), model(x, b)
        assert torch.equal(first.quality, second.quality) != sees
        assert not torch.equal(first.log_probs, second.log_probs)


def test_no_metadata_is_the_same_as_unknown_metadata():
    model = MultiInputOCR(ExperimentConfig(name="x", width=0.125), 10).eval()
    torch.nn.init.normal_(model.fusion.generate.weight)
    x, meta = torch.rand(2, 1, 32, 256), torch.rand(2, 7)
    assert torch.equal(model(x).log_probs, model(x, meta, torch.tensor([False, False])).log_probs)
    assert not torch.equal(model(x).log_probs, model(x, meta).log_probs)


@pytest.mark.parametrize(
    "wrong",
    [{"fusion": "magic"}, {"width": 5}, {"epochs": 0}, {"name": ""}, {"speed": 1}, {"fusion": "none", "heads_see_metadata": True}],
)
def test_impossible_configs_are_refused(wrong):
    with pytest.raises(ValidationError):
        ExperimentConfig(**{"name": "x", **wrong})
