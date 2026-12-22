# cifar-training-dynamics

[![CI](https://github.com/sahenasalim/cifar-training-dynamics/actions/workflows/ci.yml/badge.svg)](https://github.com/sahenasalim/cifar-training-dynamics/actions/workflows/ci.yml)

A controlled study of how optimization and regularization choices interact
with training-set size and model architecture, on CIFAR-10 — built on a
small, reusable PyTorch training template.

> **Status:** building the training template (v0.1). Experiments follow.
> Hypotheses below were written *before* any experiment was run.

## The question

Training recipes are full of choices — weight decay, augmentation, learning
rate schedules — that are usually copied rather than tested. This project asks
when those choices actually matter, and whether the answer depends on how much
data you have and what kind of model you train.

## Hypotheses

| | Hypothesis | Experiment |
|---|---|---|
| **H1** | With Adam, L2 regularization ties the best learning rate to the weight decay value. AdamW (decoupled weight decay) breaks that link, giving a wider region of good settings. | LR × weight-decay grid for Adam+L2 vs AdamW |
| **H2** | Data augmentation helps most when training data is scarce, and the benefit shrinks as data grows. | 3 augmentation levels × 10%, 25%, 100% of the training set |
| **H3** | A small Vision Transformer falls behind a ResNet when data is limited, and strong augmentation closes more of that gap for the ViT than for the ResNet. | ResNet-18 vs ViT-Tiny × augmentation × data size |

## How results will be reported

- Every number is the mean ± std over 3 seeds.
- The learning rate is tuned for every setting, not just the baseline.
- Checkpoints are selected on a held-out validation split; the test set is
  evaluated once per run.
- Every run records its config, seed and git commit, and all tables and
  plots are generated from saved run files.

## Results

Each hypothesis will be marked as supported, not supported, or inconclusive,
with the evidence.

## Repository layout

- `trainkit/` — the generic training template (config, training loop,
  mixed precision, checkpointing, logging)
- `cifar/` — CIFAR-10 data and models
- `configs/` — experiment configurations

## Related work

- [backprop-engine](https://github.com/sahenasalim/backprop-engine) — an
  autograd engine built from scratch in NumPy, checked against PyTorch.