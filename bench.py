"""Benchmark checkpoints with the Section 8 protocol. Appends one CSV row per model.

  python bench.py --ckpts runs/teacher_s11/best.pt runs/student_ce_s11/best.pt --out results/bench_val.csv
  python bench.py ... --split test --frozen-selection     # only after selection is frozen

FP32, eager, eval mode, inference_mode, synthetic device-resident inputs, batch 1 and 128,
3 timing runs (report median of run medians, and run-level p95), separate throughput loop,
peak memory via reset_peak_memory_stats, dense MACs (conv + linear, 1 MAC = 1 multiply-add).
"""
import argparse
import csv
import gc
import io
import os

import numpy as np
import torch
import torch.nn as nn

from data import GPULoader, get_data, get_test
from prune_utils import export_copy, rebuild_from_ckpt, sparse_state_bytes, sparsity_report
from train import env_info, evaluate


def count_macs(model, device):
    macs = 0

    def conv_hook(m, i, o):
        nonlocal macs
        macs += o.shape[2] * o.shape[3] * m.out_channels * (m.in_channels // m.groups) \
            * m.kernel_size[0] * m.kernel_size[1]

    def lin_hook(m, i, o):
        nonlocal macs
        macs += m.in_features * m.out_features
    hs = [m.register_forward_hook(conv_hook if isinstance(m, nn.Conv2d) else lin_hook)
          for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.inference_mode():
        model(torch.zeros(1, 3, 32, 32, device=device))
    for h in hs:
        h.remove()
    return macs   # per image


@torch.inference_mode()
def latency_ms(model, x, warmup=50, repeats=200):
    model.eval()
    for _ in range(warmup):
        model(x)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(repeats):
        start.record()
        model(x)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return float(np.median(times)), float(np.percentile(times, 95))


@torch.inference_mode()
def throughput(model, x, iters=100):
    for _ in range(10):
        model(x)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        model(x)
    e.record()
    torch.cuda.synchronize()
    return x.size(0) * iters / (s.elapsed_time(e) / 1000)   # images / s


@torch.inference_mode()
def peak_memory(model, x):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    model(x)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**20, base / 2**20   # MiB


def state_bytes(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--out", default="results/bench_val.csv")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--frozen-selection", action="store_true")
    p.add_argument("--data-root", default="./data")
    p.add_argument("--split-file", default="./split_seed42.json")
    p.add_argument("--timing-runs", type=int, default=3)
    a = p.parse_args()
    assert torch.cuda.is_available(), "benchmark needs a GPU"
    if a.split == "test":
        assert a.frozen_selection, "test set is reserved until model selection is frozen"
    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    d = get_data(a.data_root, a.split_file)
    if a.split == "val":
        x_eval, y_eval = d["x_val"], d["y_val"]
    else:
        x_eval, y_eval = get_test(a.data_root)
    env = env_info()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    new = not os.path.exists(a.out)
    f = open(a.out, "a", newline="")
    w = csv.writer(f)
    cols = ["ckpt", "split", "top1", "top5", "params_M", "nonzero_M", "eligible_sparsity",
            "total_sparsity", "MMACs_dense", "size_MiB", "size_sparse_MiB",
            "lat_b1_ms", "lat_b1_p95", "lat_b128_ms", "lat_b128_p95", "thr_b128_img_s",
            "peak_mem_b1_MiB", "base_mem_b1_MiB", "peak_mem_b128_MiB", "base_mem_b128_MiB",
            "gpu", "torch", "cuda", "driver"]
    if new:
        w.writerow(cols)

    for path in a.ckpts:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = export_copy(rebuild_from_ckpt(ck)).to(dev).float().eval()   # masks removed
        sp = sparsity_report(model)
        P = sum(q.numel() for q in model.parameters())
        Pnz = sum(int((q != 0).sum()) for q in model.parameters())
        loader = GPULoader(x_eval, y_eval, d["mean"], d["std"], 500, False, dev)
        _, top1, top5 = evaluate(model, loader)
        del loader
        gc.collect(); torch.cuda.empty_cache()

        row = dict(ckpt=path, split=a.split, top1=top1, top5=top5, params_M=P / 1e6,
                   nonzero_M=Pnz / 1e6, eligible_sparsity=sp["eligible_sparsity"],
                   total_sparsity=sp["total_sparsity"], MMACs_dense=count_macs(model, dev) / 1e6,
                   size_MiB=state_bytes(model) / 2**20,
                   size_sparse_MiB=sparse_state_bytes(model) / 2**20)
        for bs in (1, 128):
            x = torch.randn(bs, 3, 32, 32, device=dev)
            runs = [latency_ms(model, x) for _ in range(a.timing_runs)]
            row[f"lat_b{bs}_ms"] = float(np.median([r[0] for r in runs]))
            row[f"lat_b{bs}_p95"] = float(np.median([r[1] for r in runs]))
            row[f"peak_mem_b{bs}_MiB"], row[f"base_mem_b{bs}_MiB"] = peak_memory(model, x)
            if bs == 128:
                row["thr_b128_img_s"] = throughput(model, x)
            del x
        row.update(gpu=env.get("gpu"), torch=env["torch"], cuda=env["cuda"], driver=env.get("driver"))
        w.writerow([row.get(c) for c in cols])
        f.flush()
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
        del model
        gc.collect(); torch.cuda.empty_cache()   # only the measured model stays on the GPU
    f.close()


if __name__ == "__main__":
    main()
