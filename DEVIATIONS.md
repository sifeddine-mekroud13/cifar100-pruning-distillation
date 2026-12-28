# Deviations from the protocol

1. **Shared GPU.** The only GPU (RTX 3090 Ti) also ran an unrelated training job (about 25 % utilisation, 6 GB).
   Training was slower, and latency and throughput are noisier than on an idle GPU. Batch-1 latency is affected most.
2. **AMP** for all training. Benchmarks are FP32.
3. **KD sweep at 100 epochs** (`kd_T*_a*_e100_s11`, cosine over 100 epochs). The selected configuration and its seed
   repeats ran for 200 epochs (`kd_T8_a0.75_s*`). The ranking at 100 epochs may differ from the ranking at 200.
4. **Single seed (11)** for Task 5.3 (dependency-graph pruning) and Task 7.2 (pruning a distilled student).
   The Task 5.3 MACs are matched to 561M against a 584M target (-3.9 %, because channels are rounded to 8).
5. **TF32 in `bench.py`.** PyTorch enables TF32 convolutions by default on this GPU, and the benchmark keeps that default.
6. **Peak training memory** was not logged during the runs. It was measured afterwards with 50-step probes
   (`presentation/peak_training_memory.csv`).
7. The optional research extension (feature distillation) was not done.

The test set was evaluated once on the frozen selection (`selection_frozen.json`, 30 checkpoints), and once for the
Task 5.3 model after `task53_frozen.json`.

## Fix made during the runs

`verify_structured` in `prune_utils.py` compares the physically pruned network with its masked reference. Under TF32 the
two differ by about 1e-3, above the 1e-4 tolerance, so the first structured runs stopped with a false error. The check now
runs in strict FP32, where it passes on CPU and GPU. Training and evaluation are unchanged.
