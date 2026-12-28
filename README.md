# Neural network compression: pruning and distillation on CIFAR-100

How small and fast can a ResNet-34 get before it loses accuracy? This project compares unstructured pruning, structured
pruning, knowledge distillation (KD) and their combinations, with 3 seeds for the main results and one frozen test evaluation.

**Main result:** pruning half of the intermediate channels and recovering with distillation matches the original network
(78.72 % against 78.64 % on test) with half the parameters and MACs, and runs 1.6× faster at batch 128.

| Model (test, 3 seeds) | Top-1 | Params | MACs | Latency, batch 128 |
|---|---|---|---|---|
| Teacher, ResNet-34 | 78.64 ± 0.31 | 21.33M | 1159M | 15.50 ms |
| **Structured 50 % + KD** | **78.72 ± 0.21** | 10.78M | 584M | 9.56 ms |
| Structured 50 % | 77.31 ± 0.14 | 10.78M | 584M | 9.56 ms |
| Unstructured 90 % | 77.97 ± 0.31 | 2.15M nonzero | 1159M | 15.55 ms |
| Student ResNet-18 (half width) + KD | 75.86 ± 0.18 | 2.82M | 139M | 2.91 ms |
| Student ResNet-18 (half width) | 74.44 ± 0.24 | 2.82M | 139M | 2.93 ms |

![Accuracy against latency](presentation/figures/pareto_acc_vs_latency_b128.png)

## What I found

- **Distillation helps every time.** It adds 1.4 points to the small student and 1.4 points to the structured-pruned network,
  at no inference cost.
- **Unstructured sparsity does not make a GPU faster.** At 90 % zeros the accuracy holds, but dense kernels still multiply them.
- **Fewer MACs does not always mean lower latency.** Dependency-graph pruning had 4 % fewer MACs and was 11 % slower.
- **Iterative pruning lost to one-shot** under the same 40-epoch recovery budget (−1.04 ± 0.07 points).

Latency was measured on a GPU shared with another job, so treat small differences as noise. The full list of caveats is in
[DEVIATIONS.md](DEVIATIONS.md).

## Read more

| File | Content |
|---|---|
| [REPORT.md](REPORT.md) | Full results, derivations, limitations |
| [REPRODUCE.md](REPRODUCE.md) | Commands for every step |
| [presentation/](presentation/) | Figures and result tables |
| `runs/` | Config and per-epoch metrics of every run (no checkpoints) |

## Code

| File | Role |
|---|---|
| `models.py`, `data.py` | CIFAR ResNets; stratified 45k/5k split and GPU data loader |
| `prune_utils.py` | Magnitude pruning, mask checks, physical channel removal |
| `kd.py` | Temperature-scaled distillation loss |
| `train.py` | Every training run, with auto-resume |
| `bench.py` | Accuracy, MACs, size, latency, throughput, memory |
| `run_queue.py` | Runs the whole protocol in dependency order on one GPU |
| `task53.py` | Dependency-graph pruning with Torch-Pruning |
| `tests.py` | Checks for the loss, its gradient, the masks and the pruned networks |

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python tests.py        # runs on CPU
```

Course lab in machine vision. MIT license.
