import pytest
import torch
from torch import nn

from cifar.models import resnet18
from trainkit.config import OptimConfig
from trainkit.optim import build_optimizer, param_groups


def test_no_decay_group_holds_exactly_the_1d_parameters():
    model = resnet18(width=8)
    decay, no_decay = param_groups(model, weight_decay=5e-4, decay_norm_and_bias=False)
    assert decay["weight_decay"] == 5e-4 and no_decay["weight_decay"] == 0.0
    assert all(p.ndim > 1 for p in decay["params"])
    assert all(p.ndim == 1 for p in no_decay["params"])
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(model.parameters()))


def test_decay_norm_and_bias_puts_everything_in_one_group():
    model = resnet18(width=8)
    groups = param_groups(model, weight_decay=5e-4, decay_norm_and_bias=True)
    assert len(groups) == 1 and len(groups[0]["params"]) == len(list(model.parameters()))


@pytest.mark.parametrize(
    ("name", "cls"),
    [("sgd", torch.optim.SGD), ("adamw", torch.optim.AdamW), ("adam_l2", torch.optim.Adam)],
)
def test_build_optimizer_types(name, cls):
    opt = build_optimizer(resnet18(width=8), OptimConfig(name=name))
    assert type(opt) is cls


def test_unknown_optimizer_raises():
    with pytest.raises(ValueError):
        build_optimizer(resnet18(width=8), OptimConfig(name="lion"))


def one_step_with_zero_loss_gradient(name: str) -> torch.Tensor:
    """Take one optimizer step where the loss gradient is zero, so only weight decay acts."""
    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, 100.0]]))
    opt = build_optimizer(model, OptimConfig(name=name, lr=0.01, weight_decay=0.1))
    model.weight.grad = torch.zeros_like(model.weight)
    opt.step()
    return model.weight.detach().clone()


def test_adamw_decays_every_weight_by_the_same_fraction():
    w = one_step_with_zero_loss_gradient("adamw")
    shrink = w / torch.tensor([[1.0, 100.0]])
    assert torch.allclose(shrink, torch.full_like(shrink, 1 - 0.01 * 0.1))


def test_adam_l2_decay_is_rescaled_by_adam():
    # With L2, the decay term wd * w passes through Adam's normalization, which on the
    # first step turns any gradient into a step of about lr. Small and large weights
    # then shrink by the same *amount*, not the same *fraction*: decay is no longer
    # proportional to the weight. This is the effect hypothesis H1 is about.
    w = one_step_with_zero_loss_gradient("adam_l2")
    change = torch.tensor([[1.0, 100.0]]) - w
    assert torch.allclose(change, torch.full_like(change, 0.01), atol=1e-4)
