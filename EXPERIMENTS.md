# Experiment log

Every run worth remembering, in order: what was run, what I expected, what
happened. Negative and surprising results included.

---

## Phase 4 baseline: constant learning rate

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


---

## Phase 5: learning-rate schedule and warmup

**Commit:** `8b0346c` (branch `feat/optim`)
**Hardware:** NVIDIA L4 (Colab Pro), fp32
**Setup:** same as the Phase 4 baseline (ResNet-18, SGD momentum 0.9, lr 0.1,
weight decay 5e-4, batch 128, standard augmentation, 30 epochs, seed 0), except:

| Run | Change from Phase 4 | Final val acc | Final train acc |
|---|---|---|---|
| Phase 4 | — (constant lr) | 80.66% | 87.85% |
| A `cosine_only` | cosine decay to 0 | **93.34%** | 99.25% |
| B `baseline_phase5` | cosine + 1-epoch warmup + no decay on norms/biases | **93.44%** | 99.13% |

**Expected:** a decaying learning rate would stop the epoch-to-epoch swings and
raise accuracy, since Phase 4 underfit with a fixed lr of 0.1.

**Observations**
- Cosine decay alone added **+12.7 points**. Validation accuracy still swings while
  the lr is high (A, epoch 10: 75.3%) and settles once it drops below about 0.03,
  which supports the Phase 4 explanation.
- Train accuracy rose from 88% to 99%: the model now fits the training data, with a
  generalization gap of about 6 points.
- Warmup + no decay on norms/biases speeds up early training (epoch 2: 64.1% vs
  57.3%; epoch 3: 66.6% vs 58.6%) but **not the final result**: 93.44% vs 93.34% is
  within the variation expected between seeds, with one seed per run. B also changes
  two things at once, so the early speed-up can't be attributed to warmup alone.

**Decision:** keep run B's recipe (cosine + 1-epoch warmup + no decay on norms/biases)
as the baseline for the ablations. It's standard practice and does no harm here.
Future comparisons use 3 seeds.