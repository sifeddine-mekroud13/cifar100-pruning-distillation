"""Task 5.3: dependency-graph structured pruning (stage output channels too) with Torch-Pruning.

    .venv/bin/python task53.py prune-train      # prune teacher_s11 to the MACs of st_0.5_s11, fine-tune
    .venv/bin/python task53.py bench --split val
    .venv/bin/python task53.py bench --split test   # once, after the config is frozen (task53_frozen.json)

Same recovery protocol as Task 4.1 / 5.1: 40 epochs, SGD momentum 0.9, lr 0.01, no warm-up, cosine,
wd 5e-4, batch 128, AMP (bf16), seed 11. Best checkpoint by validation top-1.
The pruned net no longer fits models.CifarResNet's arch dict (stage widths change inside the
residual groups), so the whole module is saved with torch.save(model).
"""
import argparse
import copy
import csv
import gc
import hashlib
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch_pruning as tp

from bench import count_macs, latency_ms, peak_memory, state_bytes, throughput
from data import GPULoader, get_data, get_test
from prune_utils import rebuild_from_ckpt, sparse_state_bytes, sparsity_report
from train import env_info, evaluate, lr_lambda

RUN = "runs/tp_full_mac_st50_s11"
TE = "runs/teacher_s11/best.pt"
DEV = "cuda"


def target_macs():
    for r in csv.DictReader(open("results/bench_val.csv")):
        if r["ckpt"] == "runs/st_0.5_s11/best.pt":
            return float(r["MMACs_dense"]) * 1e6
    raise SystemExit("st_0.5_s11 not benchmarked")


def tp_prune(model, ratio):
    m = copy.deepcopy(model).to(DEV).eval()
    ex = torch.randn(1, 3, 32, 32, device=DEV)
    kw = dict(importance=tp.importance.MagnitudeImportance(p=1), ignored_layers=[m.fc], round_to=8,
              global_pruning=False)
    try:
        pruner = tp.pruner.MetaPruner(m, ex, pruning_ratio=ratio, **kw)
    except TypeError:                       # older torch-pruning API
        pruner = tp.pruner.MetaPruner(m, ex, ch_sparsity=ratio, **kw)
    pruner.step()
    return m


def widths(m):
    return {n: (c.in_channels, c.out_channels) for n, c in m.named_modules() if isinstance(c, nn.Conv2d)}


def prune_train():
    os.makedirs(RUN, exist_ok=True)
    torch.manual_seed(11); np.random.seed(11)
    torch.backends.cudnn.benchmark = True
    teacher = rebuild_from_ckpt(torch.load(TE, map_location=DEV, weights_only=False)).to(DEV).eval()
    tgt = target_macs()
    lo, hi = 0.0, 0.9
    for _ in range(14):                     # bisection on the uniform channel ratio to match MACs
        mid = (lo + hi) / 2
        macs = count_macs(tp_prune(teacher, mid), DEV)
        lo, hi = (mid, hi) if macs > tgt else (lo, mid)
    ratio = hi
    model = tp_prune(teacher, ratio)
    macs = count_macs(model, DEV)
    P0 = sum(p.numel() for p in teacher.parameters()); P1 = sum(p.numel() for p in model.parameters())
    assert P1 < P0, "parameter count did not decrease"
    x = torch.randn(4, 3, 32, 32, device=DEV)
    model.train(); model(x).sum().backward(); model.zero_grad(set_to_none=True)   # forward/backward check

    d = get_data("./data", "./split_seed42.json")
    train_ld = GPULoader(d["x_train"], d["y_train"], d["mean"], d["std"], 128, True, DEV, 11)
    val_ld = GPULoader(d["x_val"], d["y_val"], d["mean"], d["std"], 500, False, DEV)
    _, v1_before, _ = evaluate(model, val_ld)
    info = dict(ratio=ratio, target_MMACs=tgt / 1e6, achieved_MMACs=macs / 1e6, params_before_M=P0 / 1e6,
                params_after_M=P1 / 1e6, val_top1_before_ft=v1_before, round_to=8,
                importance="L1 magnitude per dependency group (Torch-Pruning MagnitudeImportance p=1)",
                ignored=["fc (100 output classes)"], torch_pruning=tp.__version__,
                conv_in_out=widths(model), recovery=dict(epochs=40, lr=0.01, warmup=0, schedule="cosine",
                                                         wd=5e-4, momentum=0.9, bs=128, amp="bf16", seed=11))
    json.dump(info, open(f"{RUN}/prune_info.json", "w"), indent=1)
    json.dump(env_info(), open(f"{RUN}/env.json", "w"), indent=2)
    print(f"ratio {ratio:.4f} MACs {macs / 1e6:.1f}M (target {tgt / 1e6:.1f}M) params {P0 / 1e6:.2f}M -> "
          f"{P1 / 1e6:.2f}M val@1 before FT {v1_before:.2f}", flush=True)

    epochs = 40
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(0, epochs * len(train_ld)))
    f = open(f"{RUN}/metrics.csv", "w", newline="")
    w = csv.writer(f)
    w.writerow(["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_top1", "val_top5", "eligible_sparsity", "time_s"])
    w.writerow([-1, 0, "", "", "", v1_before, "", 0.0, 0])
    best = -1
    for ep in range(epochs):
        model.train(); train_ld.set_epoch(ep)
        t0, tl, tc, tn = time.time(), 0.0, 0, 0
        for xb, yb in train_ld:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(xb)
            loss = nn.functional.cross_entropy(z.float(), yb)
            loss.backward(); opt.step(); sched.step()
            tl += loss.item() * yb.numel(); tc += (z.argmax(1) == yb).sum().item(); tn += yb.numel()
        vl, v1, v5 = evaluate(model, val_ld)
        w.writerow([ep, sched.get_last_lr()[0], tl / tn, 100 * tc / tn, vl, v1, v5, 0.0, round(time.time() - t0, 1)])
        f.flush()
        if v1 > best:
            best = v1
            torch.save(model, f"{RUN}/best_full.pt")
        print(f"[tp_full] ep {ep} loss {tl / tn:.3f} val@1 {v1:.2f} best {best:.2f}", flush=True)
    f.close()
    print("done, best val top-1:", best)


def bench(split):
    out = "results/task53_bench.csv"
    if split == "test":
        assert os.path.exists("task53_frozen.json"), "freeze the Task 5.3 config first"
        if os.path.exists(out) and any(r["split"] == "test" for r in csv.DictReader(open(out))):
            raise SystemExit("Task 5.3 test evaluation already done")
    torch.backends.cudnn.benchmark = True
    d = get_data("./data", "./split_seed42.json")
    xe, ye = (d["x_val"], d["y_val"]) if split == "val" else get_test("./data")
    env = env_info()
    new = not os.path.exists(out)
    f = open(out, "a", newline=""); w = csv.writer(f)
    cols = ["ckpt", "split", "top1", "top5", "params_M", "nonzero_M", "MMACs_dense", "size_MiB", "size_sparse_MiB",
            "lat_b1_ms", "lat_b1_p95", "lat_b128_ms", "lat_b128_p95", "thr_b128_img_s",
            "peak_mem_b1_MiB", "base_mem_b1_MiB", "peak_mem_b128_MiB", "base_mem_b128_MiB", "gpu", "torch", "cuda", "driver"]
    if new:
        w.writerow(cols)
    path = f"{RUN}/best_full.pt"
    model = torch.load(path, map_location=DEV, weights_only=False).float().eval()
    loader = GPULoader(xe, ye, d["mean"], d["std"], 500, False, DEV)
    _, t1, t5 = evaluate(model, loader)
    del loader; gc.collect(); torch.cuda.empty_cache()
    P = sum(q.numel() for q in model.parameters()); Pnz = sum(int((q != 0).sum()) for q in model.parameters())
    row = dict(ckpt=path, split=split, top1=t1, top5=t5, params_M=P / 1e6, nonzero_M=Pnz / 1e6,
               MMACs_dense=count_macs(model, DEV) / 1e6, size_MiB=state_bytes(model) / 2**20,
               size_sparse_MiB=sparse_state_bytes(model) / 2**20)
    for bs in (1, 128):
        x = torch.randn(bs, 3, 32, 32, device=DEV)
        runs = [latency_ms(model, x) for _ in range(3)]
        row[f"lat_b{bs}_ms"] = float(np.median([r[0] for r in runs]))
        row[f"lat_b{bs}_p95"] = float(np.median([r[1] for r in runs]))
        row[f"peak_mem_b{bs}_MiB"], row[f"base_mem_b{bs}_MiB"] = peak_memory(model, x)
        if bs == 128:
            row["thr_b128_img_s"] = throughput(model, x)
    row.update(gpu=env.get("gpu"), torch=env["torch"], cuda=env["cuda"], driver=env.get("driver"))
    w.writerow([row.get(c) for c in cols]); f.close()
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prune-train", "bench", "freeze"])
    p.add_argument("--split", default="val", choices=["val", "test"])
    a = p.parse_args()
    if a.cmd == "prune-train":
        prune_train()
    elif a.cmd == "freeze":
        path = f"{RUN}/best_full.pt"
        json.dump(dict(frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"), checkpoint=path,
                       sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(),
                       rule="single fixed config (MAC-matched to st_0.5_s11), best val top-1 epoch; "
                            "no selection among variants"), open("task53_frozen.json", "w"), indent=2)
        print("frozen")
    else:
        bench(a.split)
