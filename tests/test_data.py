import numpy as np
import pytest

from cifar.data import stratified_split

LABELS = np.random.default_rng(0).permutation(np.repeat(np.arange(10), 100))


def test_split_sizes():
    train, val = stratified_split(LABELS, val_size=200, train_fraction=1.0, seed=0)
    assert len(val) == 200
    assert len(train) == 800


def test_validation_is_class_balanced():
    _, val = stratified_split(LABELS, val_size=200, train_fraction=1.0, seed=0)
    counts = np.bincount(LABELS[val], minlength=10)
    assert (counts == 20).all()


def test_train_and_val_do_not_overlap():
    train, val = stratified_split(LABELS, val_size=200, train_fraction=1.0, seed=0)
    assert len(np.intersect1d(train, val)) == 0


def test_same_seed_gives_same_split():
    a = stratified_split(LABELS, val_size=200, train_fraction=0.5, seed=3)
    b = stratified_split(LABELS, val_size=200, train_fraction=0.5, seed=3)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_different_seed_gives_different_split():
    _, val_a = stratified_split(LABELS, val_size=200, train_fraction=1.0, seed=0)
    _, val_b = stratified_split(LABELS, val_size=200, train_fraction=1.0, seed=1)
    assert not np.array_equal(val_a, val_b)


def test_smaller_fractions_are_nested_in_larger_ones():
    small, val_small = stratified_split(LABELS, val_size=200, train_fraction=0.1, seed=0)
    medium, val_medium = stratified_split(LABELS, val_size=200, train_fraction=0.25, seed=0)
    full, val_full = stratified_split(LABELS, val_size=200, train_fraction=1.0, seed=0)
    assert set(small) <= set(medium) <= set(full)
    # the validation set must not change with the training fraction
    assert np.array_equal(val_small, val_full) and np.array_equal(val_medium, val_full)


def test_subset_is_class_balanced():
    train, _ = stratified_split(LABELS, val_size=200, train_fraction=0.25, seed=0)
    counts = np.bincount(LABELS[train], minlength=10)
    assert (counts == 20).all()  # 25% of the 80 remaining per class


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.5])
def test_invalid_fraction_raises(fraction):
    with pytest.raises(ValueError):
        stratified_split(LABELS, val_size=200, train_fraction=fraction, seed=0)
