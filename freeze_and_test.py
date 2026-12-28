"""Freeze the validation selection (Task 7.3), then run the one-time test evaluation.

    .venv/bin/python freeze_and_test.py
Refuses to run if results/bench_test.csv already exists (test set is evaluated once).
"""
import hashlib
import json
import os
import subprocess
import sys
import time

OUT = "results/bench_test.csv"
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists: test evaluation already done, refusing to run again")

sel = json.load(open("selection.json"))
kd = f"kd_T{sel['T']}_a{sel['alpha']}"
bases = ["teacher", "student_ce", kd, "us_os_0.9", "us_it_0.9", "st_0.5", "hy_us70_kd", "hy_st50_kd",
         "us_os_0.7", "teacher_ft40"]
ck = [f"runs/{b}_s{s}/best.pt" for b in bases for s in (11, 22, 33)]
missing = [c for c in ck if not os.path.exists(c)]
if missing:
    sys.exit(f"missing checkpoints: {missing}")

frozen = dict(
    frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    rule=("Selection on validation only (Task 7.3). Best KD config = argmax val top-1 of the KD sweep "
          "(selection.json). Selected: best KD, one-shot and iterative 90%, structured 50%, both 7.1 hybrids, "
          "dense baselines (teacher, CE student) and CE controls (one-shot 70% for hy_us70_kd, structured 50% "
          "for hy_st50_kd, teacher_ft40). Seeds 11/22/33. Checkpoint = best.pt (best val top-1 at final "
          "sparsity). Test set evaluated once, after this file was written."),
    kd_selection=dict(T=sel["T"], alpha=sel["alpha"], run=sel["best_run"]),
    checkpoints=ck,
    sha256={c: hashlib.sha256(open(c, "rb").read()).hexdigest() for c in ck},
)
json.dump(frozen, open("selection_frozen.json", "w"), indent=2)
print(len(ck), "checkpoints frozen -> selection_frozen.json", flush=True)

cmd = [sys.executable, "bench.py", "--ckpts", *ck, "--split", "test", "--frozen-selection", "--out", OUT]
rc = subprocess.call(cmd)
print("bench test exit code", rc)
sys.exit(rc)
