# How to reproduce everything

Run all commands from the project folder. `README.md` gives the overview.
Common flags for every `train.py` run:
`--amp --data-root ./data --out-root ./runs --split-file ./split_seed42.json`.

## 1. Environment
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt tabulate torch-pruning==1.6.0
```
The exact versions are in `environment.txt` (pip freeze + nvidia-smi) and in `runs/*/env.json`.

## 2. Checks and data
```bash
python tests.py                                   # must print ALL TESTS PASSED
python -c "from data import get_data; get_data('./data','./split_seed42.json')"   # CIFAR-100 + split
```

## 3. Training (every run in the protocol)
The queue runs every experiment in dependency order. It skips finished runs and resumes unfinished
ones. Settings (KD sweep epochs, grid, seeds, packing) are in `queue_config.json`.
```bash
tmux new -s lab -d -n queue "python run_queue.py 2>&1 | tee -a logs/queue_console.log"
```
Individual commands (examples; TE = runs/teacher_s11/best.pt, FT = `--epochs 40 --lr 0.01 --warmup 0`):
```bash
python train.py --name teacher_s11 --arch teacher --seed 11 <common>
python train.py --name student_ce_s11 --arch student --seed 11 <common>
python train.py --name us_os_0.9_s11 --seed 11 --init TE --prune unstructured --sparsity 0.9 FT <common>
python train.py --name us_it_0.9_s11 --seed 11 --init TE --prune unstructured --sparsity 0.9 --rounds 5 FT <common>
python train.py --name st_0.5_s11 --seed 11 --init TE --prune structured --ch-ratio 0.5 FT <common>
python train.py --name kd_T8_a0.75_s11 --arch student --seed 11 --teacher TE --T 8 --alpha 0.75 <common>
python train.py --name hy_st50_kd_s11 --seed 11 --init TE --prune structured --ch-ratio 0.5 --teacher TE --T 8 --alpha 0.75 FT <common>
python train.py --name p72_kd_st50_s11 --seed 11 --init runs/kd_T8_a0.75_s11/best.pt --prune structured --ch-ratio 0.5 FT <common>
```
Every run name and its full arguments are in `runs/<name>/config.json`.
The KD selection rule and its table are in `selection.json`.

## 4. Task 5.3 (dependency-graph pruning)
```bash
python task53.py prune-train && python task53.py bench --split val && python task53.py freeze
python task53.py bench --split test        # once only; already done
```

## 5. Benchmarking
```bash
python bench.py --ckpts runs/*/best.pt --out results/bench_val.csv      # validation (the queue does this)
python freeze_and_test.py   # freezes selection_frozen.json, then ONE test evaluation; refuses to run twice
```
The test set has already been evaluated (results/bench_test.csv, results/task53_bench.csv). Do not
rerun it.

## 6. Analysis, tables and figures
```bash
python analysis.py            # presentation/analysis.md, section8_*.csv, seeds/paired CSVs
python make_presentation.py   # presentation/README.md + figures (curves, Task 4/5/6/7)
python extras.py all          # deployment.json, Pareto fronts, per-layer sparsity, sensitivity,
                              # stage compute, KD probabilities, peak training memory
```

## Files
| Path | Content |
|---|---|
| `REPORT.md` | results report |
| `runs/<name>/` | config.json, env.json, metrics.csv, pruning.json / prune_log.json (checkpoints are not in the repo) |
| `results/` | bench_val.csv, bench_test.csv (frozen selection), task53_bench.csv |
| `presentation/` | analysis.md, extras.md, CSV tables, figures/ |
| `selection.json`, `selection_frozen.json`, `task53_frozen.json`, `deployment.json` | selections (validation) |
| `DEVIATIONS.md` | protocol deviations and the fix made during the runs |
