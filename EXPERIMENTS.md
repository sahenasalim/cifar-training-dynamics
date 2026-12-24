# Experiment log

Every run worth remembering, in order: what was run, what I expected, what
happened. Negative and surprising results included.

---

## 2026-12-24 — Phase 4 baseline: constant learning rate

**Commit:** `3b3964d` (branch `feat/training-loop`)
**Hardware:** NVIDIA L4 (Colab Pro), fp32
**Config:** `configs/base.yaml` — ResNet-18 (11.17M params), SGD momentum 0.9,
lr 0.1 constant, weight decay 5e-4, batch 128, standard augmentation, 30 epochs, seed 0

**Result:** final validation accuracy **80.66%** (val loss 0.594).
Final train accuracy 87.85%. 16.8 s/epoch, about 8.5 min in total.

**Observations**
- Validation accuracy swings by up to 10 points between epochs (80.2% → 68.3% →
  78.1% at epochs 9–11). With a fixed lr of 0.1, the weights never settle.
- Train accuracy plateaus near 88%: the model underfits, so the bouncing is not overfitting.
- In a 20-step smoke run, training loss rose above its starting value (≈2.30 → 3.65 on
  average) and validation loss reached 268 with BatchNorm running statistics not yet
  settled. A warmup should reduce this early instability.

**Next:** add a decaying learning-rate schedule (cosine) and warmup (Phase 5), and
compare against this run.