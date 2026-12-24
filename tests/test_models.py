import pytest
import torch

from cifar.models import BasicBlock, build_model, resnet18
from trainkit.config import ModelConfig


def test_output_shape():
    model = resnet18(num_classes=10, width=16)
    assert model(torch.randn(4, 3, 32, 32)).shape == (4, 10)


def test_resnet18_parameter_count():
    # The standard CIFAR ResNet-18 has 11,173,962 parameters.
    model = resnet18(num_classes=10, width=64)
    assert sum(p.numel() for p in model.parameters()) == 11_173_962


def test_spatial_size_halves_at_each_new_stage():
    model = resnet18(width=8)
    x = model.stem(torch.randn(2, 3, 32, 32))
    sizes = []
    for block in model.stages:
        x = block(x)
        sizes.append(x.shape[-1])
    assert sizes == [32, 32, 16, 16, 8, 8, 4, 4]


def test_block_shortcut_matches_shapes():
    block = BasicBlock(16, 32, stride=2)
    assert block(torch.randn(2, 16, 32, 32)).shape == (2, 32, 16, 16)


def test_gradients_reach_every_parameter():
    model = resnet18(width=8)
    model(torch.randn(4, 3, 32, 32)).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_build_model_from_config():
    model = build_model(ModelConfig(name="resnet18", width=8))
    assert model(torch.randn(2, 3, 32, 32)).shape == (2, 10)


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build_model(ModelConfig(name="resnet1000"))
