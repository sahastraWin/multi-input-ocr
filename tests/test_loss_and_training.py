import itertools
import math

import pytest
import torch

from src.ocr.data.dataset import OCRDataset, collate
from src.ocr.data.vocab import collapse
from src.ocr.losses.ctc_loss import ctc_loss
from src.ocr.losses.multi_task_loss import FixedWeights, GradNormWeights, UncertaintyWeights, build_weighting
from src.ocr.models.multi_input_ocr import MultiInputOCR
from src.ocr.training.lr_scheduler import warmup_cosine
from src.ocr.training.trainer import OCRTrainer, TrainingDiverged


def test_ctc_is_the_sum_over_all_paths():
    """Four steps and three symbols are few enough to write down all 81 paths."""
    log_probs = torch.randn(1, 4, 3).log_softmax(dim=-1)
    label = [1, 1]
    total = sum(
        math.exp(sum(float(log_probs[0, t, c]) for t, c in enumerate(path)))
        for path in itertools.product(range(3), repeat=4)
        if collapse(path) == label
    )
    loss = ctc_loss(log_probs, torch.tensor(label), torch.tensor([2]))
    assert float(loss) == pytest.approx(-math.log(total) / len(label), abs=1e-5)


def test_labels_that_do_not_fit_are_left_out():
    log_probs = torch.zeros(2, 4, 5).log_softmax(dim=-1).requires_grad_()
    loss = ctc_loss(log_probs, torch.tensor([1, 2, 1, 2, 1, 2, 3]), torch.tensor([6, 1]))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(log_probs.grad).all()
    assert log_probs.grad[0].abs().sum() == 0 and log_probs.grad[1].abs().sum() > 0


def test_fixed_weights():
    losses = torch.tensor([2.0, 1.0, 1.0])
    assert float(FixedWeights((1, 0.3, 0.2))(losses)) == pytest.approx(2.5)
    assert float(build_weighting("ctc_only", 0.3, 0.2)(losses[:1])) == 2


def test_sigma_settles_at_the_root_of_the_loss():
    weighting = UncertaintyWeights(2)
    assert weighting.log_sigma.requires_grad and weighting.weights() == [0.5, 0.5]
    optimizer = torch.optim.Adam(weighting.parameters(), lr=0.05)
    losses = torch.tensor([4.0, 0.25])
    for _ in range(500):
        optimizer.zero_grad()
        weighting(losses).backward()
        optimizer.step()
    assert torch.exp(weighting.log_sigma).tolist() == pytest.approx([2, 0.5], abs=0.01)
    assert weighting.weights() == pytest.approx([1 / 8, 2], rel=0.05)


def test_log_sigma_stays_in_range():
    weighting = UncertaintyWeights(2)
    with torch.no_grad():
        weighting.log_sigma.copy_(torch.tensor([-50.0, 50.0]))
    weighting.keep_in_range()
    assert weighting.log_sigma.tolist() == [-4, 4]


def test_gradnorm_evens_out_the_pulls():
    """The first loss pulls a hundred times harder, so it has to get the smaller weight."""
    weighting = GradNormWeights(2, alpha=0, learning_rate=0.02)
    shared = torch.ones(3, requires_grad=True)
    for _ in range(800):
        weighting.update(torch.stack([100 * shared.sum(), shared.sum()]), shared)
    strong, weak = weighting.weights()
    assert strong + weak == pytest.approx(2)
    assert weak / strong > 50
    assert float(weighting(torch.tensor([1.0, 1.0]))) == pytest.approx(2)


def test_learning_rate_rises_and_falls():
    rates = [warmup_cosine(i, 100) for i in range(100)]
    assert rates[0] == 0.1 and max(rates) == 1 and rates.index(1) == 9
    assert rates[-1] < 0.02 and rates[10:] == sorted(rates[10:], reverse=True)
    assert warmup_cosine(0, 1) == 1


@pytest.mark.parametrize("loss", ["ctc_only", "fixed", "uncertainty", "gradnorm"])
def test_training_updates_the_model_and_reports(samples, vocab, config, loss):
    config = config.model_copy(update={"loss": loss})
    train, val = (OCRDataset.from_folder(samples, s, vocab) for s in ("train", "val"))
    model = MultiInputOCR(config, vocab.size)
    trainer = OCRTrainer(model, config, vocab)
    seen = []
    history = trainer.fit(train, val, seen.append)
    assert history.epochs == seen and len(seen) == 2
    assert len(seen[0].losses) == len(seen[0].weights) == (1 if loss == "ctc_only" else 3)
    assert seen[1].losses[0] < seen[0].losses[0]
    assert history.best_epoch in (1, 2)


def test_a_model_can_learn_a_few_lines(samples, vocab, config):
    data = OCRDataset.from_folder(samples, "train", vocab)
    batch = collate([data[i] for i in range(4)])
    config = config.model_copy(update={"loss": "ctc_only", "fusion": "none", "learning_rate": 0.003})
    trainer = OCRTrainer(MultiInputOCR(config, vocab.size), config, vocab)
    losses = [float(trainer.train_step(batch)[0][0]) for _ in range(120)]
    assert losses[-1] < 0.35 * losses[10]


def test_gradients_are_clipped(samples, vocab, config):
    config = config.model_copy(update={"clip_norm": 0.01})
    data = OCRDataset.from_folder(samples, "val", vocab)
    trainer = OCRTrainer(MultiInputOCR(config, vocab.size), config, vocab)
    _, before = trainer.train_step(collate([data[i] for i in range(4)]))
    after = torch.stack([p.grad.norm() for p in trainer.model.parameters() if p.grad is not None]).norm()
    assert before > 0.01 and float(after) == pytest.approx(0.01, rel=0.01)


def test_training_can_be_stopped(samples, vocab, config):
    data = OCRDataset.from_folder(samples, "val", vocab)
    history = OCRTrainer(MultiInputOCR(config, vocab.size), config, vocab).fit(data, data, should_stop=lambda: True)
    assert history.cancelled and not history.epochs


def test_a_broken_loss_is_reported(samples, vocab, config, monkeypatch):
    data = OCRDataset.from_folder(samples, "val", vocab)
    trainer = OCRTrainer(MultiInputOCR(config, vocab.size), config, vocab)
    monkeypatch.setattr(trainer, "train_step", lambda batch: (torch.tensor([math.nan]), torch.tensor(1.0)))
    with pytest.raises(TrainingDiverged, match="epoch 1"):
        trainer.fit(data, data)
