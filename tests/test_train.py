import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from daignostic.train import (MaskedBCEWithLogits, compute_pos_weight, lr_factor, predict_probs,
                              train_one_epoch)


def tiny_setup(n=16, seed=0):
    torch.manual_seed(seed)
    images = torch.randn(n, 3, 8, 8)
    labels = (torch.rand(n, 7) > 0.5).float()
    loader = DataLoader(TensorDataset(images, labels), batch_size=4, shuffle=False)
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 7))
    return model, loader


def test_pos_weight_values():
    labels = torch.zeros(10, 2)
    labels[:2, 0] = 1                       # finding 0: 2 positives, 8 negatives
    weights = compute_pos_weight(labels)
    assert weights[0].item() == 4.0
    assert weights[1].item() == 10.0        # no positives: clamped to 1, so 10 / 1


def test_epoch_changes_weights():
    model, loader = tiny_setup()
    before = model[1].weight.clone()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    train_one_epoch(model, loader, opt, nn.BCEWithLogitsLoss())
    assert not torch.equal(before, model[1].weight)


def test_loss_goes_down_when_memorizing():
    model, loader = tiny_setup()
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = nn.BCEWithLogitsLoss()
    first = train_one_epoch(model, loader, opt, loss_fn)
    for _ in range(100):
        last = train_one_epoch(model, loader, opt, loss_fn)
    assert last < 0.5 * first


def test_predict_probs_shape_and_range():
    model, loader = tiny_setup(n=10)        # 10 images, batches of 4: last batch has 2
    probs, labels = predict_probs(model, loader)
    assert probs.shape == (10, 7) and labels.shape == (10, 7)
    assert probs.min() >= 0 and probs.max() <= 1


def test_predict_probs_uses_eval_mode():
    model, loader = tiny_setup()
    model.train()
    predict_probs(model, loader)
    assert model.training is False


def test_pos_weight_skips_ignored_and_power_softens():
    labels = torch.tensor([[1.0], [0.0], [0.0], [0.0], [0.0], [-1.0], [-1.0]])
    assert compute_pos_weight(labels).item() == 4.0              # 4 negatives / 1 positive
    assert compute_pos_weight(labels, power=0.5).item() == 2.0
    assert compute_pos_weight(labels, power=0).item() == 1.0


def test_masked_loss_matches_plain_loss_when_nothing_is_ignored():
    torch.manual_seed(0)
    logits, targets = torch.randn(6, 7), (torch.rand(6, 7) > 0.5).float()
    weight = torch.full((7,), 3.0)
    plain = nn.BCEWithLogitsLoss(pos_weight=weight)(logits, targets)
    assert torch.allclose(plain, MaskedBCEWithLogits(weight)(logits, targets))


def test_ignored_entry_changes_neither_loss_nor_gradient():
    torch.manual_seed(0)
    logits, targets = torch.randn(4, 7, requires_grad=True), (torch.rand(4, 7) > 0.5).float()
    targets[0, 2] = -1.0
    MaskedBCEWithLogits()(logits, targets).backward()
    assert logits.grad[0, 2] == 0 and (logits.grad != 0).sum() == 27


def test_all_ignored_batch_gives_zero_not_nan():
    assert MaskedBCEWithLogits()(torch.randn(2, 7), torch.full((2, 7), -1.0)).item() == 0


def test_cosine_schedule_warms_up_then_decays():
    factors = [lr_factor(s, 100, "cosine") for s in range(100)]
    assert factors[0] == pytest.approx(0.2) and max(factors) == 1.0
    assert factors[5:] == sorted(factors[5:], reverse=True) and factors[-1] < 0.01
    assert lr_factor(50, 100) == 1.0


def test_nan_loss_stops_training():
    model, loader = tiny_setup()
    model[1].weight.data.fill_(float("nan"))
    with pytest.raises(RuntimeError):
        train_one_epoch(model, loader, torch.optim.SGD(model.parameters(), lr=0.1),
                        MaskedBCEWithLogits())
