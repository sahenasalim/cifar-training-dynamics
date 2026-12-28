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

---

## Phase 6: bf16 mixed precision

**Commit:** `21b9ba2` (branch `feat/amp`)
**Hardware:** NVIDIA L4 (Colab Pro)
**Setup:** Phase 5 run B recipe (cosine + 1-epoch warmup + no decay on norms/biases),
seed 0, now with `precision: auto` (bf16 on the L4).

| | fp32 (Phase 5 run B) | bf16 |
|---|---|---|
| Seconds per epoch | 17.1 | **9.5** |
| Total time (30 epochs) | ~8.6 min | **~4.8 min** |
| Final val accuracy | 93.44% | 93.18% |

**Expected:** a large speed-up from 16-bit matrix maths, with no accuracy cost, since
bf16 keeps fp32's exponent range and needs no loss scaling.

**Observations**
- 1.8x faster per epoch. The GPU, not data loading, was the bottleneck.
- The 0.26-point accuracy gap is within the variation expected between seeds (bf16
  rounding changes the training path slightly); the curves match epoch by epoch.
- The gradient norm stays between about 1 and 1.6 for the whole run, with no spikes:
  this model doesn't need gradient clipping, so it stays off by default.
- A 50-step fp16 run exercised the GradScaler path end to end, with no skipped steps.

**Decision:** use bf16 for all further runs. About 4.8 min per 30-epoch run sets the
budget for the sweeps.


---

## Phase 7: checkpointing and resume, verified on Colab

**Branch:** `feat/checkpointing`
**Hardware:** NVIDIA L4 (Colab Pro), bf16
**Test:** a 6-epoch run (`resume_check`) stopped by hand during epoch 3, then the same
command run again, then a third time.

**Observations**
- The second run resumed from the epoch-2 checkpoint on Google Drive and redid epoch 3
  from the start. The learning rate after epoch 3 was 0.06545, exactly the cosine
  schedule's value at that point, so the scheduler state was restored correctly.
- The third run detected the finished run and skipped it.
- The first resumed epoch took 228 s instead of about 10 s. Stopping a Colab cell with
  the stop button did not fully kill the earlier training process, so two jobs shared
  the GPU. After Runtime → Restart session, epochs were back to about 10 s.

**Decision:** after stopping a run by hand on Colab, restart the session before the next
run. A real disconnect doesn't have this problem, since the whole machine goes away.


---

## Phase 9: official baseline, 3 seeds

**Commit:** `ff2ca1a` (branch `feat/evaluation`)
**Hardware:** NVIDIA L4 (Colab Pro), bf16
**Config:** `configs/base.yaml` — ResNet-18, SGD momentum 0.9, lr 0.1, weight decay 5e-4
(not on norms/biases), cosine schedule with 1-epoch warmup, batch 128, standard
augmentation, 30 epochs. Best epoch chosen on validation; test set evaluated once.

| Seed | Best epoch | Best val acc | Test acc | Test ECE |
|---|---|---|---|---|
| 0 | 28 | 93.28% | 93.10% | 0.0341 |
| 1 | 30 | 93.60% | 93.38% | 0.0347 |
| 2 | 27 | 93.18% | 92.86% | 0.0382 |
| **Mean ± std** | | **93.35 ± 0.22%** | **93.11 ± 0.26%** | **0.036 ± 0.002** |

**Observations**
- Seed-to-seed variation is about ±0.26 points of test accuracy. With 3 seeds per
  setting, differences under about 0.5 points between settings are treated as
  inconclusive in the ablations.
- Validation accuracy tracks test accuracy closely (93.35% vs 93.11%), so the held-out
  validation split is a reliable basis for choosing settings.
- Seed 0 reproduces the Phase 6 bf16 run exactly, epoch by epoch, in a separate session:
  same code, seed and GPU type give identical results.

**This is the reference for all ablations.**


---

## Ablation A plan: weight decay vs L2 with Adam (H1)

**Written before running.** Sweep: `configs/sweeps/wd_vs_l2.yaml` — 4 learning rates ×
4 weight decays for AdamW and for Adam + L2, 3 seeds each (96 runs), otherwise identical
to the baseline (cosine + 1-epoch warmup, 30 epochs, bf16, standard augmentation).

**How H1 will be judged:**
1. Heatmaps of mean validation accuracy over learning rate × weight decay, per optimizer.
2. Coupling: for each weight decay, the best learning rate. H1 predicts it shifts with
   weight decay for Adam + L2 and stays roughly fixed for AdamW.
3. Width: the number of settings within 0.5 points of each optimizer's best validation
   accuracy (the noise threshold from the baseline). H1 predicts more for AdamW.
4. Test accuracy, evaluated once, for each optimizer's best validation setting, compared
   with the SGD baseline (93.11 ± 0.26%).

H1 is supported if (2) and (3) both agree with it, not supported if neither does, and
inconclusive if they disagree or the differences are within noise.