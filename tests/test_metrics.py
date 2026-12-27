import pytest
import torch

from cifar.metrics import expected_calibration_error


def test_confident_and_correct_is_perfectly_calibrated():
    assert expected_calibration_error(torch.ones(100), torch.ones(100)) == pytest.approx(0.0)


def test_half_confident_and_half_correct_is_perfectly_calibrated():
    correct = torch.tensor([1.0, 0.0] * 50)
    assert expected_calibration_error(torch.full((100,), 0.5), correct) == pytest.approx(0.0)


def test_overconfidence_is_measured():
    # Claims 100% confidence but is right half the time: a gap of 0.5.
    correct = torch.tensor([1.0, 0.0] * 50)
    assert expected_calibration_error(torch.ones(100), correct) == pytest.approx(0.5)


def test_bins_are_weighted_by_size():
    # 80 predictions at 0.9 confidence, all correct (gap 0.1); 20 at 0.3, all correct (gap 0.7).
    conf = torch.cat([torch.full((80,), 0.9), torch.full((20,), 0.3)])
    assert expected_calibration_error(conf, torch.ones(100)) == pytest.approx(0.8 * 0.1 + 0.2 * 0.7)
