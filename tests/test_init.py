import math

import pytest
import torch
from torch.nn import functional as F

from cifar.models import INIT_SCHEMES, BasicBlock, build_model, init_weights, resnet18
from trainkit.config import ModelConfig


def initial_loss(model) -> float:
    torch.manual_seed(0)
    x = torch.randn(256, 3, 32, 32)
    y = torch.randint(0, 10, (256,))
    with torch.no_grad():
        return F.cross_entropy(model(x), y).item()


@pytest.mark.parametrize("scheme", ["kaiming", "xavier"])
def test_initial_loss_is_close_to_ln10(scheme):
    # With a near-zero head, all 10 classes start equally likely: loss = ln(10) = 2.303.
    torch.manual_seed(0)
    model = build_model(ModelConfig(width=16, init=scheme))
    assert abs(initial_loss(model) - math.log(10)) < 0.05


@pytest.mark.parametrize("scheme", INIT_SCHEMES)
def test_every_scheme_builds_a_working_model(scheme):
    model = build_model(ModelConfig(width=8, init=scheme))
    out = model(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10) and torch.isfinite(out).all()


def test_kaiming_and_xavier_give_different_conv_scales():
    torch.manual_seed(0)
    kaiming = build_model(ModelConfig(width=16, init="kaiming"))
    torch.manual_seed(0)
    xavier = build_model(ModelConfig(width=16, init="xavier"))
    std_k = kaiming.stages[0].conv1.weight.std().item()
    std_x = xavier.stages[0].conv1.weight.std().item()
    assert std_k > std_x  # Kaiming uses a larger scale to make up for ReLU zeroing half the signal


def test_zero_init_residual_makes_identity_blocks():
    block = BasicBlock(16, 16)
    model = torch.nn.Sequential(block)
    model.head = torch.nn.Linear(1, 1)  # init_weights expects a head
    init_weights(model, "kaiming", zero_init_residual=True)
    x = torch.relu(torch.randn(2, 16, 8, 8))  # block inputs are post-ReLU, so non-negative
    assert torch.allclose(block(x), x)


def test_zero_init_residual_only_zeroes_the_last_bn_in_each_block():
    model = build_model(ModelConfig(width=8, zero_init_residual=True))
    for m in model.modules():
        if isinstance(m, BasicBlock):
            assert (m.bn2.weight == 0).all()
            assert (m.bn1.weight == 1).all()


def test_unknown_scheme_raises():
    with pytest.raises(ValueError):
        init_weights(resnet18(width=8), "orthogonal")
