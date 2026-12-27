"""Classification metrics beyond accuracy."""

from __future__ import annotations

import torch


def expected_calibration_error(confidences: torch.Tensor, correct: torch.Tensor, n_bins: int = 15) -> float:
    """How far the model's confidence is from its actual accuracy (lower is better).

    Predictions are grouped into bins by confidence (the top softmax probability). In
    each bin, compare the average confidence with the fraction actually correct, and
    average those gaps weighted by how many predictions fall in the bin. A model that
    says "90% sure" and is right 90% of the time has an ECE near 0; an overconfident
    model that says 99% but is right 90% of the time has a large ECE.
    """
    confidences = confidences.float()
    correct = correct.float()
    edges = torch.linspace(0, 1, n_bins + 1, device=confidences.device)
    ece = torch.zeros((), device=confidences.device)
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        in_bin = (confidences > lo) & (confidences <= hi)
        if in_bin.any():
            gap = (confidences[in_bin].mean() - correct[in_bin].mean()).abs()
            ece += gap * in_bin.float().mean()
    return ece.item()
