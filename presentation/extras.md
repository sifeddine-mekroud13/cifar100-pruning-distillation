# Additional deliverables (auto-generated)

## Deployment challenge (Section 9)

Teacher (seed mean, val): 79.63 %, 1159 MMACs, 81.5 MiB.

**A. Best model with ≤ ½ MACs and ≤ ½ size:** `kd_T8_a0.75`: val 76.65 ± 0.40, test 75.86 ± 0.18 (139 MMACs, 10.8 MiB).

Nearest alternatives just over the limit:

| config     |   top1 |   top1_sd |   MMACs |   size_MiB |   MACs_frac |   size_frac |
|:-----------|-------:|----------:|--------:|-----------:|------------:|------------:|
| hy_st50_kd |  79.81 |      0.23 |  583.78 |      41.25 |        0.50 |        0.51 |
| st_0.5     |  78.12 |      0.17 |  583.78 |      41.25 |        0.50 |        0.51 |

**B. Fastest model with ≤ 2 pt loss:** `hy_st50_kd`: val 79.81 ± 0.23, test 78.72 ± 0.21, 9.56 ms at B=128 (teacher 15.50 ms).

Candidates (≤ 2 pt loss), by B=128 latency:

| config       |   top1 |   top1_sd |   lat_b128_ms |   lat_b1_ms |   MMACs |
|:-------------|-------:|----------:|--------------:|------------:|--------:|
| st_0.5       |  78.12 |      0.17 |          9.56 |        3.53 |  583.78 |
| hy_st50_kd   |  79.81 |      0.23 |          9.56 |        3.51 |  583.78 |
| st_0.25      |  79.04 |    nan    |         12.95 |        3.99 |  871.61 |
| us_os_0.3    |  79.12 |    nan    |         15.26 |        3.69 | 1159.45 |
| us_os_0.5    |  79.36 |    nan    |         15.27 |        4.37 | 1159.45 |
| us_it_0.9    |  77.81 |      0.32 |         15.32 |        3.77 | 1159.45 |
| teacher_ft40 |  79.25 |      0.18 |         15.45 |        3.51 | 1159.45 |
| hy_us70_kd   |  80.13 |      0.47 |         15.46 |        3.48 | 1159.45 |

Rules and order: see `deployment.json`. Chosen on validation on 2026-12-08 after the frozen-selection test evaluation; both chosen configurations were already in that frozen selection, so no additional test evaluation was run.

### Pareto front: accuracy vs lat_b1_ms (`figures/pareto_acc_vs_latency_b1.png`)

`p72_ce_st50`, `p72_kd_ft40`, `p72_ce_us70`, `kd_T8_a0.75`, `us_os_0.9`, `us_os_0.7`, `teacher`, `hy_us70_kd`

### Pareto front: accuracy vs lat_b128_ms (`figures/pareto_acc_vs_latency_b128.png`)

`p72_ce_st50`, `p72_kd_st50`, `kd_T8_a0.75`, `st_0.5`, `hy_st50_kd`, `hy_us70_kd`

### Pareto front: accuracy vs size_MiB (`figures/pareto_acc_vs_size.png`)

`p72_kd_st50`, `kd_T8_a0.75`, `hy_st50_kd`, `hy_us70_kd`

### Pareto front: accuracy vs MMACs (`figures/pareto_acc_vs_macs.png`)

`p72_kd_st50`, `kd_T8_a0.75`, `hy_st50_kd`, `hy_us70_kd`

## Per-layer sparsity (`figures/t4_per_layer_sparsity.png`)

Global 90 % one-shot, least pruned layers:

| layer               |   weights |   sparsity |
|:--------------------|----------:|-----------:|
| fc                  |     51200 |       0.18 |
| layer2.0.shortcut.0 |      8192 |       0.46 |
| layer3.0.shortcut.0 |     32768 |       0.48 |
| stem.0              |      1728 |       0.57 |

most pruned layers:

| layer          |   weights |   sparsity |
|:---------------|----------:|-----------:|
| layer4.1.conv2 |   2359296 |       0.99 |
| layer3.4.conv2 |    589824 |       0.98 |
| layer4.1.conv1 |   2359296 |       0.98 |
| layer3.4.conv1 |    589824 |       0.98 |

## Layer sensitivity (`figures/t4_layer_sensitivity.png`)

teacher_s11 (val 80.00); each layer alone pruned by L1 magnitude, no fine-tuning, validation.

Most sensitive at 90 %:

| layer          |   weights |   sparsity |   val_top1 |   drop |
|:---------------|----------:|-----------:|-----------:|-------:|
| layer3.0.conv1 |    294912 |       0.90 |      65.44 |  14.56 |
| stem.0         |      1728 |       0.90 |      71.02 |   8.98 |
| layer2.0.conv1 |     73728 |       0.90 |      73.70 |   6.30 |
| layer2.0.conv2 |    147456 |       0.90 |      73.88 |   6.12 |
| layer4.0.conv1 |   1179648 |       0.90 |      75.80 |   4.20 |
| layer3.0.conv2 |    589824 |       0.90 |      75.94 |   4.06 |

Least sensitive at 90 %:

| layer               |   weights |   sparsity |   val_top1 |   drop |
|:--------------------|----------:|-----------:|-----------:|-------:|
| layer3.4.conv2      |    589824 |       0.90 |      79.86 |   0.14 |
| layer4.0.shortcut.0 |    131072 |       0.90 |      79.86 |   0.14 |
| fc                  |     51200 |       0.90 |      79.84 |   0.16 |
| layer3.5.conv2      |    589824 |       0.90 |      79.70 |   0.30 |
| layer1.1.conv1      |     36864 |       0.90 |      79.66 |   0.34 |
| layer3.2.conv2      |    589824 |       0.90 |      79.60 |   0.40 |

## Compute and parameters per stage (32×32 input, from layer shapes)

A 3×3 conv costs H·W·C_in·C_out·9 MACs. Each stage halves H and W (4× fewer positions) and doubles the width (4× more C_in·C_out), so in the teacher every 3×3 conv costs ~37.7M MACs regardless of stage, and stage MACs scale with the number of blocks (3, 4, 6, 3). Parameters scale with C_in·C_out only, so they concentrate in the last stages. Hence the parameter ratio differs from the MAC ratio.

| model   | stage   |   MMACs |   MACs_pct |   params_M |   params_pct |
|:--------|:--------|--------:|-----------:|-----------:|-------------:|
| teacher | stem    |    1.77 |       0.15 |       0.00 |         0.01 |
| teacher | layer1  |  226.49 |      19.53 |       0.22 |         1.04 |
| teacher | layer2  |  285.21 |      24.60 |       1.12 |         5.23 |
| teacher | layer3  |  436.21 |      37.62 |       6.82 |        31.99 |
| teacher | layer4  |  209.72 |      18.09 |      13.11 |        61.49 |
| teacher | fc      |    0.05 |       0.00 |       0.05 |         0.24 |
| student | stem    |    0.88 |       0.64 |       0.00 |         0.03 |
| student | layer1  |   37.75 |      27.09 |       0.04 |         1.32 |
| student | layer2  |   33.55 |      24.08 |       0.13 |         4.67 |
| student | layer3  |   33.55 |      24.08 |       0.53 |        18.63 |
| student | layer4  |   33.55 |      24.08 |       2.10 |        74.44 |
| student | fc      |    0.03 |       0.02 |       0.03 |         0.91 |

## Teacher/student probabilities (`figures/t6_kd_probabilities.png`)

Images picked by fixed rules on validation (see code). Seed 11 models.

|   val_index | pick                                    | true        | teacher_pred   |   teacher_p | kd_pred   | ce_pred    | teacher_top3                                     |
|------------:|:----------------------------------------|:------------|:---------------|------------:|:----------|:-----------|:-------------------------------------------------|
|        1518 | teacher correct, most confident         | porcupine   | porcupine      |        1.00 | porcupine | porcupine  | porcupine 1.00, leopard 0.00, possum 0.00        |
|         182 | teacher correct, largest 2nd-class mass | table       | table          |        0.51 | table     | television | table 0.51, television 0.48, couch 0.00          |
|        1457 | teacher error, most confident           | willow_tree | oak_tree       |        1.00 | oak_tree  | oak_tree   | oak_tree 1.00, maple_tree 0.00, willow_tree 0.00 |

Top-1 agreement with the teacher on validation: KD student 81.9 %, CE student 79.6 %. On the 1000 validation images the teacher gets wrong, the student predicts the teacher's wrong class in 47.8 % (KD) vs 45.1 % (CE) of cases.

## Peak training memory

torch.cuda.max_memory_allocated over 50 training steps (batch 128, AMP bf16) plus one validation pass, same code path as the real runs (train.py, scratch output). Includes the GPU-resident training set (45k×3×32×32 uint8 ≈ 132 MiB) and, for KD, the frozen teacher. Measured 2026-12-08 after training; not logged during the original runs.

| config                             |   peak_train_alloc_MiB | status   |
|:-----------------------------------|-----------------------:|:---------|
| teacher dense CE                   |                3829.23 | ok       |
| student dense CE                   |                1639.83 | ok       |
| student KD (T8, a0.75)             |                3653.58 | ok       |
| teacher unstructured 70 % recovery |                4136.83 | ok       |
| teacher structured 50 % recovery   |                2788.45 | ok       |
| hybrid US70 + KD                   |                4053.49 | ok       |
| hybrid ST50 + KD                   |                3955.25 | ok       |
