import numpy as np
import pytest
import torch
from PIL import Image

from cifar.data import AUGMENT_LEVELS, build_transform


def random_image(seed: int = 0) -> Image.Image:
    pixels = np.random.default_rng(seed).integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


@pytest.mark.parametrize("augment", AUGMENT_LEVELS)
@pytest.mark.parametrize("train", [True, False])
def test_output_is_normalized_float_tensor(augment, train):
    x = build_transform(augment, train)(random_image())
    assert x.shape == (3, 32, 32)
    assert x.dtype == torch.float32


@pytest.mark.parametrize("augment", AUGMENT_LEVELS)
def test_evaluation_transform_is_deterministic(augment):
    transform = build_transform(augment, train=False)
    img = random_image()
    assert torch.equal(transform(img), transform(img))


def test_none_level_does_not_augment():
    transform = build_transform("none", train=True)
    img = random_image()
    assert torch.equal(transform(img), transform(img))


@pytest.mark.parametrize("augment", ["standard", "strong"])
def test_training_augmentation_is_random(augment):
    transform = build_transform(augment, train=True)
    img = random_image()
    torch.manual_seed(0)
    outputs = [transform(img) for _ in range(5)]
    assert any(not torch.equal(outputs[0], o) for o in outputs[1:])


def test_augmentation_is_reproducible_with_a_seed():
    transform = build_transform("strong", train=True)
    img = random_image()
    torch.manual_seed(42)
    a = transform(img)
    torch.manual_seed(42)
    b = transform(img)
    assert torch.equal(a, b)


def test_unknown_level_raises():
    with pytest.raises(ValueError):
        build_transform("medium", train=True)
