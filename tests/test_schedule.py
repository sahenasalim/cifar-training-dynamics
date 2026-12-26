import math

import pytest
import torch

from trainkit.config import ScheduleConfig
from trainkit.optim import build_scheduler, lr_multiplier

TOTAL = 1000


def curve(name: str, warmup: int = 0, **kwargs) -> list[float]:
    cfg = ScheduleConfig(name=name, **kwargs)
    return [lr_multiplier(step, TOTAL, warmup, cfg) for step in range(TOTAL)]


def test_warmup_rises_linearly_to_one():
    lrs = curve("constant", warmup=100)
    assert lrs[0] == pytest.approx(0.01)  # 1/100 at the first step
    assert lrs[49] == pytest.approx(0.5)
    assert lrs[99] == pytest.approx(1.0)  # last warmup step reaches the full rate
    assert lrs[100] == 1.0


def test_constant_stays_at_one():
    assert set(curve("constant")) == {1.0}


def test_cosine_starts_at_one_halves_midway_and_ends_at_the_floor():
    lrs = curve("cosine", min_lr_ratio=0.0)
    assert lrs[0] == pytest.approx(1.0)
    assert lrs[TOTAL // 2] == pytest.approx(0.5)
    assert lrs[-1] == pytest.approx(0.0, abs=1e-4)
    assert all(a >= b for a, b in zip(lrs[:-1], lrs[1:], strict=True))  # never goes up


def test_cosine_respects_min_lr_ratio():
    assert min(curve("cosine", min_lr_ratio=0.1)) == pytest.approx(0.1, abs=1e-4)


def test_linear_falls_in_a_straight_line():
    lrs = curve("linear")
    assert lrs[0] == pytest.approx(1.0)
    assert lrs[TOTAL // 4] == pytest.approx(0.75)
    assert lrs[TOTAL // 2] == pytest.approx(0.5)


def test_step_drops_at_milestones():
    lrs = curve("step", milestones=[0.5, 0.75], gamma=0.1)
    assert lrs[499] == 1.0
    assert lrs[500] == pytest.approx(0.1)
    assert lrs[750] == pytest.approx(0.01)


def test_cosine_after_warmup_starts_at_one():
    lrs = curve("cosine", warmup=100)
    assert lrs[100] == pytest.approx(1.0)
    assert lrs[-1] == pytest.approx(0.0, abs=1e-3)


def test_unknown_schedule_raises():
    with pytest.raises(ValueError):
        lr_multiplier(0, TOTAL, 0, ScheduleConfig(name="exponential"))


def test_build_scheduler_drives_the_optimizer_lr():
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=0.1)
    sched = build_scheduler(opt, ScheduleConfig(name="cosine", warmup_epochs=1), steps_per_epoch=10, epochs=5)
    lrs = []
    for _ in range(50):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(0.01)  # warmup step 1 of 10
    assert lrs[9] == pytest.approx(0.1)  # end of warmup: full rate
    assert lrs[-1] < 0.001  # nearly zero by the end
    assert math.isclose(max(lrs), 0.1)
