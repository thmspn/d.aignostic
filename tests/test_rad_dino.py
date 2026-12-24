import pytest
import torch

pytest.importorskip("transformers")
from transformers import Dinov2Config, Dinov2Model

import daignostic.rad_dino as rad_dino
from daignostic.config import TrainConfig
from daignostic.dataset import IMAGENET_MEAN, IMAGENET_STD
from daignostic.evaluate import make_val_loader, predict_average
from daignostic.rad_dino import MEAN, STD, LoRALinear, RadDinoClassifier
from daignostic.run import run_training


def tiny_model():
    """The same architecture as RAD-DINO, shrunk so tests are quick."""
    torch.manual_seed(0)
    config = Dinov2Config(hidden_size=24, num_hidden_layers=2, num_attention_heads=2, image_size=70)
    return RadDinoClassifier(Dinov2Model(config), rank=4)


def test_lora_starts_as_the_original_layer():
    layer = torch.nn.Linear(6, 5)
    x = torch.randn(3, 6)
    assert torch.equal(LoRALinear(layer, rank=2)(x), layer(x))


def test_only_adapters_and_head_are_trainable():
    names = [n for n, p in tiny_model().named_parameters() if p.requires_grad]
    assert all(".down." in n or ".up." in n or n.startswith("head.") for n in names)
    assert sum(".up." in n for n in names) == 4                     # query and value in 2 layers


def test_training_moves_adapters_and_head_but_not_the_backbone():
    model = tiny_model()
    before = {n: p.clone() for n, p in model.named_parameters()}
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    for _ in range(2):                  # "down" gets no gradient until "up" has left 0
        model(torch.randn(2, 3, 42, 42)).square().sum().backward()
        optimizer.step()
        optimizer.zero_grad()
    for name, p in model.named_parameters():
        assert torch.equal(p, before[name]) != p.requires_grad, name


def test_sizes_other_than_the_pretraining_size_work():
    with torch.no_grad():
        assert tiny_model()(torch.randn(2, 3, 42, 42)).shape == (2, 7)


def test_images_are_rescaled_to_rad_dinos_normalization():
    model = tiny_model()
    pixel = torch.rand(3, 4, 4)
    ours = (pixel - torch.tensor(IMAGENET_MEAN).view(3, 1, 1)) / torch.tensor(IMAGENET_STD).view(3, 1, 1)
    assert torch.allclose(ours * model.rescale + model.shift, (pixel - MEAN) / STD, atol=1e-5)


def test_config_refuses_sizes_that_do_not_fit_the_patches():
    TrainConfig(arch="rad-dino", image_size=322)
    with pytest.raises(ValueError):
        TrainConfig(arch="rad-dino", image_size=320)


def test_train_resume_and_evaluate(fake_nih, tmp_path, monkeypatch):
    monkeypatch.setattr(rad_dino, "build_rad_dino", lambda pretrained: tiny_model())
    config = TrainConfig(arch="rad-dino", epochs=1, batch_size=4, image_size=42, pretrained=False,
                         val_fraction=0.2, data_root=str(fake_nih), output_dir=str(tmp_path / "run"))
    run_training(config)
    config.epochs = 2
    out = run_training(config)
    loader, val_df = make_val_loader(config)
    probs, _ = predict_average(tiny_model(), out, [1, 2], loader, "cpu")
    assert probs.shape == (len(val_df), 7)
