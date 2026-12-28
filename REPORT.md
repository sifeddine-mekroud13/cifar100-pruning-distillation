# Neural network compression on CIFAR-100: pruning and knowledge distillation

Every number comes from `results/bench_val.csv`, `results/bench_test.csv`,
`results/task53_bench.csv` and `runs/*/metrics.csv`. The tables are generated in
`presentation/analysis.md`, and the figures are in `presentation/figures/`.

## 1. Setup and protocol

- **Data:** CIFAR-100. The 50k training images are split once, stratified, into 45k train / 5k
  validation (`split_seed42.json`). Normalisation statistics come from the training split. The 10k test
  set was used **once**, after the selection was frozen (`selection_frozen.json`,
  `task53_frozen.json`, with SHA-256 of every checkpoint).
- **Models:** the teacher is a CIFAR ResNet-34 (64-128-256-512, 21.33M parameters, 1159M MACs). The
  student is a CIFAR ResNet-18 with base width 32 (2.82M parameters, 139M MACs).
- **Training:** SGD with momentum 0.9, lr 0.1, batch 128, 5-epoch warm-up then cosine, wd 5e-4, 200
  epochs, AMP (bf16). Recovery and fine-tuning use 40 epochs, lr 0.01, no warm-up, cosine.
- **Seeds:** 11, 22 and 33 for every model in the Task 7.3 selection. The KD runs of each seed use
  that seed's teacher.
- **Hardware:** a single RTX 3090 Ti (driver 580.196.07), torch 2.11.0+cu128. Total training wall time
  was 15.65 h. The GPU was shared with an unrelated job, so this is an upper bound on GPU-hours. KD
  time includes the teacher forward pass.
- **Deviations** (`DEVIATIONS.md`):
  - The KD sweep ran for 100 epochs. The selected configuration and its seed repeats ran for 200.
  - Latency was measured on a GPU that was *not* idle: an unrelated job used about 25 % of it. This
    breaks the "otherwise idle GPU" rule. Batch-1 latency is affected most.
  - bench.py runs with PyTorch's default TF32 convolutions.
  - Peak training memory was not logged during the runs. It was measured afterwards with 50-step
    probes through the same code path (`presentation/peak_training_memory.csv`).
- **Supplementary material** (`presentation/extras.md`, produced by `extras.py`): the deployment
  challenge, Pareto fronts, per-layer sparsity, layer sensitivity, per-stage compute, KD probability
  plots and peak training memory.

## 2. Dense baselines (Task 3)

Test top-1, mean ± sample sd over 3 seeds:

| Model | Test top-1 | Val top-1 | Params | MACs | Latency b128 |
|---|---|---|---|---|---|
| Teacher ResNet-34 | 78.64 ± 0.31 | 79.63 ± 0.32 | 21.33M | 1159M | 15.6 ms |
| Student ResNet-18-w32 (CE) | 74.44 ± 0.24 | 75.07 ± 0.56 | 2.82M | 139M | 2.9 ms |

The student has 7.56× fewer parameters and is 5.35× faster at batch 128. It costs 4.2 points of test
accuracy. At batch 1 the speed-up is only 1.79×, because both networks are dominated by
kernel-launch overhead at that batch size. Both models train far above chance (1 %), and the teacher
beats the student on validation for every seed. The learning curves are in
`presentation/figures/t3_curves_teacher_student_s{11,22,33}.png`.

**Why the parameter ratio (7.56×) differs from the MAC ratio (8.32×).**
- A 3×3 conv costs H·W·C_in·C_out·9 MACs but has only C_in·C_out·9 parameters.
- In both networks, each stage halves H and W (4× fewer positions) and doubles the width (4× more
  C_in·C_out). So every non-downsampling 3×3 conv costs the same: about 37.7M MACs in the teacher
  (e.g. 32·32·64·64·9 in layer1 and 16·16·128·128·9 in layer2).
- MACs are therefore spread over all four stages in proportion to their number of blocks. The
  teacher's split is 19.5 / 24.6 / 37.6 / 18.1 % for stages 1–4, with 6 blocks in layer3 making it
  the heaviest.
- Parameters, in contrast, concentrate in the last stages: layer3 + layer4 hold 93.5 % of the
  teacher's parameters.
- Halving the width divides MACs and parameters by about 4 per conv, so width affects both ratios
  equally. The difference comes from depth. The student drops 1, 2, 4 and 1 blocks from stages 1–4,
  so 7 of the 8 removed blocks are in stages 1–3. There a block costs as many MACs as in stage 4 but
  has 4–64× fewer parameters. Removing them cuts MACs more than parameters, so the MAC ratio (8.32×)
  exceeds the parameter ratio (7.56×).
- Per-stage table: `presentation/stage_compute.csv`.

**Training cost.**
- Peak training memory (batch 128, AMP): teacher 3.83 GB, CE student 1.64 GB, KD student 3.65 GB
  (the frozen teacher's weights and forward activations are included).
- Training wall time: teacher 0.74–0.87 h per seed, CE student 0.52 h, KD student (200 epochs)
  0.58 h. Runs were packed on a shared GPU, so wall times overstate the GPU-hours of the smaller jobs.

## 3. Unstructured magnitude pruning (Task 4)

Global L1 magnitude pruning of the teacher's conv and linear weights, followed by 40-epoch recovery.
Results are for seed 11 on validation (`presentation/figures/t4_unstructured_sparsity_vs_acc.png`):

| Sparsity | Right after pruning | After 40-epoch fine-tune | Nonzero params | R_nz |
|---|---|---|---|---|
| 30 % one-shot | 79.86 | 79.12 | 14.93M | 1.43 |
| 50 % one-shot | 79.62 | 79.36 | 10.67M | 2.00 |
| 70 % one-shot | 77.20 | 79.18 | 6.41M | 3.33 |
| 90 % one-shot | 19.88 | 78.36 | 2.15M | 9.93 |
| 95 % one-shot | 1.10 | 77.66 | 1.08M | 19.70 |
| 70 % iterative (5 rounds) | — | 79.24 | 6.41M | 3.33 |
| 90 % iterative | — | 78.18 | 2.15M | 9.93 |
| 95 % iterative | — | 76.60 | 1.08M | 19.70 |
| Dense teacher + 40-epoch fine-tune (control) | — | 79.42 | 21.33M | 1.00 |

- **Accuracy vs sparsity.** Accuracy collapses immediately after pruning at 90–95 %. Recovery brings
  it back to within 1–2 points of the dense control. Up to 70 % sparsity, fine-tuning recovers the
  control's accuracy: on test, one-shot 70 % minus teacher_ft40 is +0.09 ± 0.35 over the three seeds.
- **Iterative vs one-shot at the same recovery budget.** Iterative was *worse* at 90 %: −1.04 ± 0.07
  on test and −0.67 ± 0.48 on validation, consistently across seeds. One confounder explains much of
  this. Both methods get 40 epochs on one cosine schedule. In iterative pruning the final sparsity is
  reached only in the last round, so the model gets just 8 low-learning-rate epochs at 90 %. One-shot
  pruning gets all 40 epochs at 90 %.
- **Efficiency.** Unstructured sparsity changes neither the dense MACs (1159M) nor the latency (S ≈ 1.0
  at batch 1 and 128), because the kernels are dense. Dense storage is unchanged (R_size = 1.00). COO
  sparse storage (int64 indices, about 36 B per nonzero) only beats dense storage above about 90 %
  sparsity: 72.7 MiB at 90 % and 36.2 MiB at 95 %, against 81.5 MiB dense.

### 4.3 Verification and interpretation

**Mask checks.** These are built into train.py. A `MaskGuard` snapshots the masks and asserts every
100 steps, and at the end of each run, that no mask changed (no weight reactivated) and that masked
effective weights are exactly zero. The best checkpoint is taken only at the final sparsity. Target
and achieved sparsity per round are logged in `pruning.json`. The cumulative iterative targets are
36.9 / 60.2 / 74.9 / 84.2 / 90.0 %, i.e. 36.9 % of the *remaining* weights per round. Eligible and
total-model sparsity are reported separately in bench_val.csv.

**Per-layer sparsity** (`presentation/figures/t4_per_layer_sparsity.png`). Global thresholding prunes unevenly. At
90 % global sparsity:
- The large late convs are almost emptied: layer4.1.conv2 is 99 % sparse and layer3.4.conv1/conv2
  are 98 %.
- Small, information-dense layers are kept: the fc layer is only 18 % sparse, the projection
  shortcuts 46–48 % and the stem 57 %. These layers have a much smaller fan-in than the 3×3 convs:
  the stem 27, the 1×1 shortcuts 64–256, against 576–4608 for the 3×3 convs. With fan-based (Kaiming)
  scaling their weights are typically larger, so one global threshold spares them.

**Which layers are most sensitive?** (`presentation/figures/t4_layer_sensitivity.png`) Each layer was pruned alone
to 90 % without fine-tuning (teacher_s11, val 80.00):
- **Most sensitive:** the first conv of each downsampling block (layer3.0.conv1 −14.6 points,
  layer2.0.conv1 −6.3, layer4.0.conv1 −4.2) and the stem (−9.0). These layers change the resolution
  or width, and no identity shortcut bypasses them. The shortcut path is a 1×1 projection, so errors
  cannot be routed around.
- **Least sensitive** (≤ 0.4 points): late residual convs such as layer3.4.conv2 and layer3.5.conv2,
  the layer4 projection shortcut, and the fc layer.

**Why magnitude pruning works imperfectly.**
- |w| is a proxy for importance that ignores the input scale, the following BN rescaling and the
  interactions between weights. In a BN network, a small weight can feed a channel that BN amplifies.
- Global thresholds compare magnitudes across layers with different scales and fan-in. Late, wide
  layers (smaller weights) are over-pruned, while the sensitivity test shows that layer *position*
  (downsampling block, stem) matters more than size.
- At 90–95 % the pruned network collapses before recovery (19.9 % and 1.1 %), because removing many
  small weights together shifts the BN statistics. The 40-epoch recovery does most of the work.

**Why a 90 % sparse dense tensor keeps its MACs, storage and latency.**
- Zeros are still stored and multiplied by dense cuDNN kernels: MACs stay at 1159M, the state dict
  stays at 81.5 MiB, and S ≈ 1.0.
- Gains need a sparse format (storage: COO beats dense only above about 90 %) or hardware-supported
  sparse kernels (for example 2:4 structured sparsity), which irregular global masks do not provide.

## 4. Structured pruning (Task 5)

### 5.1 Intermediate channels

This prunes the conv1 output channels of every BasicBlock, using L1 ranking per block. The checks
passed: the physically pruned model equals the masked original, with error below 1e-4 in strict FP32;
the parameter count falls; and a full forward and backward pass runs. Results are for seed 11:

| Channels removed | Val top-1 (after fine-tune) | Params | MACs | Latency b128 | S_b128 |
|---|---|---|---|---|---|
| 25 % | 79.04 | 16.05M | 872M | 12.95 ms | 1.20 |
| 50 % | 78.14 | 10.78M | 584M | 9.52 ms | 1.63 |
| 75 % | 76.20 | 5.51M | 296M | 6.67 ms | 2.33 |

Test top-1 for structured 50 % over 3 seeds is 77.31 ± 0.14. On test it is −1.02 ± 0.12 against the
dense fine-tune control.

### 5.2 Matched comparison

- **At similar nonzero parameters**, unstructured 50 % (10.67M nonzero) reaches 79.36 on validation and
  structured 50 % (10.78M) reaches 78.14. Unstructured pruning is 1.2 points more accurate, but it is
  not faster. Structured pruning cuts MACs by 1.98× and runs 1.63× faster at batch 128.
- **At similar accuracy**, structured 25 % (79.04) is comparable to unstructured 90 % (78.36) or 70 %
  (79.18). Only the structured model gives a real speed-up (1.20× at batch 128).
- **Channel-removal fraction is not the parameter reduction.** Here the two nearly coincide: 50 %
  of the intermediate channels removes 49.5 % of the parameters (R_P = 1.98), because the block convs
  hold almost all of the weights. The stem, block outputs, shortcuts and fc are untouched, so the
  reduction is always slightly smaller than the channel fraction. Accuracy depends on which layers
  lose capacity, not only on the count.

### 5.3 Dependency-graph pruning (stage outputs as well)

This uses Torch-Pruning 1.6.0 with a dependency graph and L1 group importance. The classifier's 100
outputs are excluded, and channels are rounded to multiples of 8. The ratio was bisected to match the
MACs of structured 50 %: the result is 561M against a target of 584M (−3.9 %, the closest achievable
with rounding to 8). Recovery used the same 40-epoch schedule with seed 11.

**Shape consistency.** Each residual stage forms a single dependency group: the stem (for layer1),
every block's conv2 and bn2, the projection shortcut's 1×1 conv and BN, and the input channels of
every downstream conv1 and shortcut. The final stage also includes the fc input. All of these are
pruned with the same channel indices. Otherwise an addition `out + shortcut(x)` would combine tensors
of different widths, or misalign channels. Resulting widths per stage (in → out):

| Layer | Original | Pruned |
|---|---|---|
| Stem → layer1 | 64 | 40 |
| layer2 | 128 | 88 |
| layer3 | 256 | 184 |
| layer4 → fc input | 512 | 376 |

Intermediate channels are pruned to the same widths.

| Model (seed 11) | MACs | Params | Val top-1 | Test top-1 | Latency b128 | Latency b1 |
|---|---|---|---|---|---|---|
| Intermediate-only, 50 % | 584M | 10.78M | 78.14 | 77.30 | 9.52 ms | 3.70 ms |
| Dependency graph | 561M | 11.23M | 78.20 | 76.70 | 10.63 ms | 4.09 ms (3.26 ms on the test run) |

- **Accuracy.** At matched MACs, accuracy is equal on validation (+0.06) and 0.60 lower on test. This
  is a single seed, so the difference is within the seed-to-seed spread (about 0.3).
- **Fewest MACs does not mean lowest latency.** The dependency-graph model has 4 % fewer MACs but is
  11–12 % slower (batch 1 and batch 128). Its widths (40, 88, 184, 376) are less aligned with the GPU's
  preferred tile sizes than the intermediate-only model's power-of-two stage widths. It also keeps more
  parameters, 11.23M against 10.78M. And cuDNN chooses different kernels for those shapes. At batch 1,
  latency hardly follows MACs at all: structured 25 % (872M MACs, 3.99 ms) is slower than the dense
  teacher (1159M, 3.48 ms), because at that size launch overhead and the shared GPU dominate.

## 5. Knowledge distillation (Task 6)

The loss is (1−α)·CE + α·T²·KL(p_t^T ‖ p_s^T), using log-softmax and batchmean. The sweep trained the
student from scratch for 100 epochs (deviation), seed 11, on validation:

| T \ α | 0.25 | 0.5 | 0.75 |
|---|---|---|---|
| 1 | 74.08 | 73.64 | 73.88 |
| 2 | 74.74 | 75.68 | 76.14 |
| 4 | 75.18 | 75.70 | 75.10 |
| 8 | 75.52 | 76.10 | **76.34** |

- **Trends.** T = 1 is clearly worst (≤ 74.1). With T ≥ 2, a larger α is generally better, with T = 4,
  α = 0.75 as the exception.
- **Selection.** T = 8, α = 0.75 had the best validation top-1. The selection is frozen in
  `selection.json`.
- **Retrained at 200 epochs, 3 seeds:** test 75.86 ± 0.18 against 74.44 ± 0.24 for the CE student. The
  paired gain is +1.42 ± 0.41 on test (+1.58 ± 0.43 on validation) and is positive for every seed. The
  KD student closes about a third of the teacher–student gap.
- **Caveat.** The configuration was chosen at 100 epochs, and its ranking might differ at 200.

### 6.1 Gradient of the scaled KL term

Write q_i = p_i^T(z_s) = softmax(z_s/T)_i and p_i = p_i^T(z_t). Then

KL(p‖q) = Σ_j p_j log p_j − Σ_j p_j log q_j, and ∂ log q_j / ∂z_s,i = (δ_ij − q_i)/T.

So ∂KL/∂z_s,i = −Σ_j p_j (δ_ij − q_i)/T = (q_i − p_i)/T, which gives

**∂[T²·KL]/∂z_s,i = T·(q_i − p_i)**,

divided by B under batchmean reduction.

**Behaviour as T grows.**
- Expanding the softmax gives q_i ≈ 1/N + (z_s,i − mean z_s)/(N·T), and similarly for p_i. So the
  gradient tends to (z_s,i − z_t,i)/N for zero-mean logits.
- KD at high T therefore becomes **logit matching**. Without the T² factor the gradient would shrink
  as 1/T. With it, the soft term keeps the same scale as the CE term, so α keeps its meaning across
  temperatures.

**Implementation** (`kd.py`): log-softmax for both distributions, `F.kl_div(log q, log p,
log_target=True, reduction="batchmean")` (= KL(p‖q)), the loss computed in fp32 under AMP, and the
teacher in eval mode with `requires_grad_(False)`.

**Checks** (`tests.py`, all pass):
- identical logits give KL = 0
- α = 0 reduces to CE
- the autograd gradient equals T(q − p)/B analytically
- the teacher receives no gradients
- the teacher's BN running statistics are asserted unchanged after every epoch of every KD run

### 6.2 Soft targets and teacher errors (`presentation/figures/t6_kd_probabilities.png`, `presentation/figures/t6_kd_learning_curves.png`)

Three validation images, chosen by fixed rules:

1. **Confident correct (porcupine):** all three models agree. At T = 8 the teacher's remaining mass
   goes to visually related animals (leopard, possum, shrew, beaver).
2. **Ambiguous (table, teacher 0.51 table / 0.48 television):** the teacher's soft target encodes a
   real visual similarity. The KD student predicts *table*, correctly. The CE student, trained on
   one-hot labels only, predicts *television*.
3. **Teacher error (willow tree, predicted oak tree with p ≈ 1.0):** both students make the same
   mistake. The teacher's next classes (maple tree, willow tree) are the semantically close ones, so
   even the error carries useful inter-class structure.

**Soft targets carry inter-class similarity.** The mass the teacher puts on non-target classes falls
on semantically related classes: trees with trees, furniture with electronics.

**When teacher errors hurt.**
- The KD student agrees with the teacher's top-1 more often than the CE student: 81.9 % against 79.6 %.
- On the 1000 validation images the teacher gets wrong, the KD student repeats the teacher's wrong
  class 47.8 % of the time against 45.1 % for the CE student. So KD transfers some errors, but only
  slightly more than shared data difficulty already does.
- Errors hurt most when the teacher is confidently wrong (case 3) and α is high, because then the
  soft term pushes towards the wrong class.
- The best configuration has a high α (0.75) but also a high T (8), which flattens even confident
  errors. The T = 8 panel shows the true class keeping non-trivial mass.

**Cost.**
- Inference cost is identical to the CE student (same architecture).
- Training adds the teacher's forward pass per step: peak training memory is 3.65 GB against
  1.64 GB, and the teacher must be trained first (0.74–0.87 h per seed on this GPU).
- The full 12-configuration sweep at 100 epochs cost 4.5 h of summed per-run wall time. Runs went
  two at a time, so about 2.3 h elapsed.

## 6. Hybrids (Task 7)

### 7.1 Does KD improve recovery from pruning?

Each KD run and its CE counterpart start from the *same* deterministic pruned checkpoint. Both use the
same 40-epoch schedule and seed. Paired differences, KD minus CE, over 3 seeds:

| Pruned start | Test | Validation |
|---|---|---|
| Unstructured 70 % | +0.48 ± 0.24 (hy_us70_kd 78.91 vs 78.42) | +0.63 ± 0.65 |
| Structured 50 % | +1.41 ± 0.34 (hy_st50_kd 78.72 vs 77.31) | +1.69 ± 0.25 |

KD-assisted recovery is better for every seed. The gain is larger when the pruned model loses more
capacity (structured pruning). Both KD-recovered models match or exceed the dense teacher on test
(78.91 and 78.72 against 78.64), so self-distillation from the unpruned teacher adds a regularising
effect on top of recovery.

**Distillation or extra optimization?** The recovery budget is matched: CE and KD recovery use the same
epochs, schedule and start point. The extra-optimization control, the dense teacher fine-tuned for 40
more epochs, shows no gain: −0.31 ± 0.26 on test. So the improvement is attributable to the
distillation signal, not to longer training.

**Remaining confounders:**
- KD recovery costs about one extra teacher forward pass per step.
- T and α were tuned for training a student from scratch, not for recovery.
- The teacher used is the unpruned version of the same network, so this is closer to self-distillation
  than to classic teacher–student KD.

### 7.2 Does a distilled student tolerate further compression better?

This was done for seed 11 only, so it is indicative. Each student was pruned and then recovered for 40
epochs with CE (validation):

| Start | Unpruned + 40 epochs CE | US 70 % | ST 50 % |
|---|---|---|---|
| Distilled student (76.96 before) | 74.70 | 74.84 | 73.10 |
| CE student (74.98 before) | 75.12 | 74.76 | 72.42 |

- The distilled student loses its KD advantage during CE fine-tuning: it falls from 76.96 to 74.70 in
  the unpruned control. This happens even without pruning.
- Relative to its own control, the distilled student tolerates pruning slightly better: +0.14 against
  −0.36 at US 70 %, and −1.60 against −2.70 at ST 50 %. Against the CE student at the same compression,
  it is +0.08 at US 70 % and +0.68 at ST 50 %.
- These differences are on the order of the seed sd (0.2–0.6) and come from one seed, so they are
  **not conclusive**.
- The main confounder is that recovery uses CE. Recovering with KD would probably keep the distilled
  student's advantage, and that experiment was not run.

## 7. Efficiency summary (Section 8, seed 11, validation; ratios against the teacher)

| Model | Top-1 | R_P | R_nz | R_size | S_b1 | S_b128 | Throughput |
|---|---|---|---|---|---|---|---|
| Teacher | 79.98 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 8.1k img/s |
| Unstructured 90 % | 78.36 | 1.00 | 9.93 | 1.00 | 1.07 | 1.00 | 8.3k |
| Structured 50 % | 78.14 | 1.98 | 1.98 | 1.98 | 0.94 | 1.63 | 13.5k |
| Structured 50 % + KD | 80.08 | 1.98 | 1.98 | 1.98 | 1.05 | 1.64 | 13.1k |
| Dependency-graph 5.3 | 78.20 | 1.90 | 1.90 | 1.90 | 0.85 | 1.46 | 11.2k |
| KD student | 76.96 | 7.56 | 7.56 | 7.53 | 2.02 | 5.34 | 40.2k |
| CE student | 74.98 | 7.56 | 7.56 | 7.53 | 1.79 | 5.35 | 39.8k |

All ratios are in `presentation/section8_val.csv` and `presentation/section8_test.csv`, including
peak inference memory.

### Summary table: one row per configuration (mean ± sample sd over seeds where n = 3)

Latency is the median of three timing-run medians, FP32 eval, on the shared GPU. Training wall hours
come from a shared GPU, with some runs packed together.

| Model | n | Val top-1 | Test top-1 | P (M) | Pnz (M) | MAC (G) | MiB | ms B=1 | ms B=128 | Train h |
|---|---|---|---|---|---|---|---|---|---|---|
| Teacher | 3 | 79.63 ± 0.32 | 78.64 ± 0.31 | 21.33 | 21.33 | 1.159 | 81.5 | 3.45 ± 0.26 | 15.50 ± 0.17 | 0.78 |
| Student CE | 3 | 75.07 ± 0.56 | 74.44 ± 0.24 | 2.82 | 2.82 | 0.139 | 10.8 | 1.82 ± 0.12 | 2.93 ± 0.03 | 0.47 |
| Student KD (T8, α0.75) | 3 | 76.65 ± 0.40 | 75.86 ± 0.18 | 2.82 | 2.82 | 0.139 | 10.8 | 1.80 ± 0.15 | 2.91 ± 0.01 | 0.68 |
| Teacher + 40 ep (control) | 3 | 79.25 ± 0.18 | 78.33 ± 0.11 | 21.33 | 21.33 | 1.159 | 81.5 | 3.51 ± 0.36 | 15.45 ± 0.16 | 0.15 |
| Unstructured 70 % one-shot | 3 | 79.49 ± 0.28 | 78.42 ± 0.42 | 21.33 | 6.41 | 1.159 | 81.5 | 3.33 ± 0.18 | 15.55 ± 0.18 | 0.17 |
| Unstructured 90 % one-shot | 3 | 78.47 ± 0.27 | 77.97 ± 0.31 | 21.33 | 2.15 | 1.159 | 81.5 | 3.22 ± 0.04 | 15.55 ± 0.01 | 0.17 |
| Unstructured 90 % iterative | 3 | 77.81 ± 0.32 | 76.93 ± 0.37 | 21.33 | 2.15 | 1.159 | 81.5 | 3.77 ± 0.13 | 15.32 ± 0.14 | 0.17 |
| Structured 50 % | 3 | 78.12 ± 0.17 | 77.31 ± 0.14 | 10.78 | 10.78 | 0.584 | 41.2 | 3.53 ± 0.18 | 9.56 ± 0.05 | 0.14 |
| Hybrid US70 + KD | 3 | 80.13 ± 0.47 | 78.91 ± 0.24 | 21.33 | 6.41 | 1.159 | 81.5 | 3.48 ± 0.40 | 15.46 ± 0.16 | 0.20 |
| Hybrid ST50 + KD | 3 | 79.81 ± 0.23 | 78.72 ± 0.21 | 10.78 | 10.78 | 0.584 | 41.2 | 3.51 ± 0.36 | 9.56 ± 0.06 | 0.17 |
| Structured 25 % | 1 | 79.04 | — | 16.05 | 16.05 | 0.872 | 61.4 | 3.99 | 12.95 | 0.15 |
| Structured 75 % | 1 | 76.20 | — | 5.51 | 5.51 | 0.296 | 21.1 | 3.10 | 6.67 | 0.14 |
| Unstructured 95 % one-shot | 1 | 77.66 | — | 21.33 | 1.08 | 1.159 | 81.5 | 3.79 | 15.56 | 0.17 |
| Unstructured 95 % iterative | 1 | 76.60 | — | 21.33 | 1.08 | 1.159 | 81.5 | 3.66 | 15.55 | 0.17 |
| Dependency-graph 5.3 | 1 | 78.20 | 76.70 | 11.23 | 11.23 | 0.561 | 42.9 | 4.09 | 10.63 | 0.14 |
| 7.2 KD student → US70 | 1 | 74.84 | — | 2.82 | 0.85 | 0.139 | 10.8 | 2.10 | 3.00 | 0.10 |
| 7.2 KD student → ST50 | 1 | 73.10 | — | 1.45 | 1.45 | 0.071 | 5.6 | 2.04 | 2.01 | 0.09 |
| 7.2 CE student → US70 | 1 | 74.76 | — | 2.82 | 0.85 | 0.139 | 10.8 | 1.79 | 2.95 | 0.12 |
| 7.2 CE student → ST50 | 1 | 72.42 | — | 1.45 | 1.45 | 0.071 | 5.6 | 1.68 | 2.01 | 0.09 |

### Pareto analysis (validation; `presentation/figures/pareto_acc_vs_*.png`, seed mean ± sd error bars)

A model is dominated if another has at least as high accuracy and at most as high cost, with at least
one strict improvement.

| Cost axis | Pareto-optimal models (cheapest first) |
|---|---|
| Size (MiB) | 7.2 KD student → ST50 · KD student · Hybrid ST50+KD · Hybrid US70+KD |
| Dense MACs | 7.2 KD student → ST50 · KD student · Hybrid ST50+KD · Hybrid US70+KD |
| Latency B=128 | 7.2 CE → ST50 · 7.2 KD → ST50 · KD student · Structured 50 % · Hybrid ST50+KD · Hybrid US70+KD |
| Latency B=1 | 7.2 CE → ST50 · 7.2 KD student control · 7.2 CE → US70 · KD student · US 90 % · US 70 % · Teacher · Hybrid US70+KD |

- On the size, MAC and B=128 latency fronts, KD (as a student or as recovery) is on the front at every
  budget, and unstructured models never are (no dense gain).
- The B=1 front is mostly noise. Architecturally identical dense models differ by up to about 10 % at
  batch 1 on the shared GPU (e.g. teacher 3.45 ± 0.26 ms against `teacher_ft40` 3.51 ± 0.36 ms), so the
  unstructured models appear on it by chance. Batch-1 latency is dominated by launch overhead, not by
  MACs.

### Deployment challenge (Section 9)

Both choices were made on **validation** (seed means; rules in `deployment.json`). They were made after
the frozen-selection test evaluation, but both chosen configurations were already part of it, so no
additional test evaluation was needed or run.

**A. Highest accuracy with ≤ ½ teacher MACs and ≤ ½ serialized size.**
- Choice: the KD student (T = 8, α = 0.75): val 76.65 ± 0.40, **test 75.86 ± 0.18**, 139M MACs
  (12 % of the teacher) and 10.8 MiB (13 %).
- Nearest alternatives: structured 50 % and Hybrid ST50 + KD miss the limit by a hair, at 50.35 % of
  the teacher's MACs and 50.6 % of its size. Their 50 % channel removal applies to the intermediate
  convs only, so the untouched stem, shortcuts, block outputs and BN keep them just above half.
- Hybrid ST50 + KD would win by about 3 points (val 79.81) if the limit were 51 %. Removing slightly
  more intermediate channels would probably make it feasible, but that was not run.

**B. Fastest model with ≤ 2 points accuracy loss against the teacher.**
- Ranked by batch-128 latency, because batch-1 differences are within noise (see above). Ties between
  identical architectures were broken by validation accuracy.
- Choice: **Hybrid ST50 + KD**: val 79.81 ± 0.23 (+0.18 against the teacher), **test 78.72 ± 0.21**,
  9.56 ms at batch 128 against 15.50 ms (1.62× faster), 13.1k img/s.
- Structured 50 % (CE) has the same latency but is 1.7 points less accurate. No student model
  qualifies, since the KD student is at −2.98.

## 8. Conclusions (validation selection, test confirmation)

1. **Small, fast model:** KD gives the student a reliable +1.4 points on test at no inference cost.
   It is the best option when 5× throughput matters more than about 2.8 points of accuracy.
2. **Large model, real speed-up:** structured pruning combined with KD recovery (hy_st50_kd) matches
   the dense teacher's accuracy (78.72 against 78.64 on test) with half the parameters and MACs and
   1.6× throughput at batch 128.
3. **Unstructured pruning** keeps accuracy up to about 90 % sparsity, but on dense GPU kernels it
   gives no speed-up or memory benefit. Iterative pruning did not beat one-shot pruning under a
   matched 40-epoch budget.
4. **MACs are a poor latency proxy** at these sizes. Channel alignment and kernel selection matter
   (Task 5.3).

5. **Deployment:**
   - Under ½ MACs and ½ size, the KD student is the best model (test 75.86 ± 0.18).
   - Within 2 points of the teacher, Hybrid ST50 + KD is the fastest (1.62× at batch 128, test
     78.72 ± 0.21).

## 9. Limitations and negative results

**Negative results:**
- Iterative pruning lost to one-shot under the matched budget (−1.04 ± 0.07 test).
- Extra dense fine-tuning did not help the teacher (−0.31 ± 0.26).
- CE fine-tuning erased the distilled student's KD advantage (Task 7.2).
- Dependency-graph pruning was slower than intermediate-only pruning, despite having fewer MACs.

**Protocol deviations:**
- The KD sweep ran at 100 epochs instead of 200. The selected configuration was retrained at 200.
  It cannot be re-swept now without risking a change to the selection after the test evaluation.
- Task 7.2 and Task 5.3 used a single seed. Their differences are of the order of the seed sd.
- Latency was measured on a GPU shared with another job, against the "otherwise idle GPU" rule, with
  PyTorch's default TF32 convolutions. Batch-1 latencies in particular are noisy.
- Peak training memory was measured afterwards with 50-step probes, not logged during the runs.
- Training hours are wall times on a shared GPU, with some runs packed together.
- The deployment-challenge choices were made after the frozen-selection test evaluation, using
  validation only. Both chosen models were already in the frozen selection.

**Not done:**
- The optional research extension (feature distillation or hardware sparse kernels).

**Fixed during the run:**
- A spurious TF32 failure in the structured equivalence check (see `DEVIATIONS.md`). The pruning code itself
  was correct.

## 10. Reproduction

See `REPRODUCE.md` for the commands for every step: environment, tests, training, pruning, KD,
queue, benchmarking, Task 5.3, analysis and figures.
