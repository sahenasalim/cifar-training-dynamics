import random

import numpy as np
import torch

from trainkit.utils import count_parameters, epoch_seed, resolve_device, seed_everything


def draw():
    return random.random(), np.random.rand(), torch.rand(1).item()


def test_seed_everything_makes_all_libraries_reproducible():
    seed_everything(123)
    a = draw()
    seed_everything(123)
    b = draw()
    assert a == b


def test_epoch_seeds_are_distinct_and_reproducible():
    seeds = {epoch_seed(s, e) for s in range(3) for e in range(100)}
    assert len(seeds) == 300
    assert epoch_seed(1, 5) == epoch_seed(1, 5)


def test_resolve_device():
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device("auto").type in {"cpu", "cuda", "mps"}


def test_count_parameters():
    assert count_parameters(torch.nn.Linear(10, 5)) == 55
