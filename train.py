"""One script for every training run in the lab.

  dense CE      : python train.py --name teacher_s11 --arch teacher --seed 11
  KD student    : python train.py --name kd_T4_a0.5_s11 --arch student --teacher runs/teacher_s11/best.pt --T 4 --alpha 0.5
  one-shot prune: python train.py --name us70_os --init runs/teacher_s11/best.pt --prune unstructured --sparsity 0.7 --epochs 40 --lr 0.01 --warmup 0
  iterative     : ... --prune unstructured --sparsity 0.9 --rounds 5
  structured    : ... --prune structured --ch-ratio 0.5
  KD recovery   : add --teacher runs/teacher_s11/best.pt --T .. --alpha .. to a pruning run

Resumes automatically from <run>/last.pt. Writes config.json, env.json, metrics.csv,
pruning.json, last.pt, best.pt (best validation top-1).
"""
import argparse
import csv
import json
import math
import os
import platform
import subprocess
import time

import numpy as np
import torch
import torch.nn as nn

from data import GPULoader, get_data
from kd import kd_loss
from models import build_model
from prune_utils import (MaskGuard, add_reparam, export_copy, global_prune_to, is_reparam,
                         iterative_targets, rebuild_from_ckpt, sparsity_report,
                         structured_prune, verify_structured)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--arch", default="teacher", choices=["teacher", "student"])
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=5, help="warm-up epochs (0 for fine-tuning)")
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--amp", action="store_true", help="bf16/fp16 autocast for training only")
    p.add_argument("--init", default=None, help="checkpoint to start from (pruning / fine-tuning)")
    p.add_argument("--prune", default="none", choices=["none", "unstructured", "structured"])
    p.add_argument("--sparsity", type=float, default=0.0)
    p.add_argument("--rounds", type=int, default=1, help="1 = one-shot")
    p.add_argument("--ch-ratio", type=float, default=0.0)
    p.add_argument("--teacher", default=None)
    p.add_argument("--T", type=float, default=4.0)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--data-root", default="./data")
    p.add_argument("--out-root", default="./runs")
    p.add_argument("--split-file", default="./split_seed42.json")
    p.add_argument("--fake-data", action="store_true", help="tiny random data for smoke tests")
    p.add_argument("--max-steps", type=int, default=0, help="debug: steps per epoch cap")
    return p.parse_args()


def env_info():
    info = dict(python=platform.python_version(), torch=torch.__version__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    try:
        import torchvision
        info["torchvision"] = torchvision.__version__
    except ImportError:
        pass
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        try:
            info["driver"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).decode().strip()
        except Exception:
            pass
    return info


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    crit = nn.CrossEntropyLoss(reduction="sum")
    loss = c1 = c5 = n = 0
    for x, y in loader:
        out = model(x).float()
        loss += crit(out, y).item()
        top5 = out.topk(5, 1).indices
        c1 += (top5[:, 0] == y).sum().item()
        c5 += (top5 == y[:, None]).any(1).sum().item()
        n += y.numel()
    return loss / n, 100 * c1 / n, 100 * c5 / n


def lr_lambda(warmup_steps, total_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * t))
    return f


def main():
    a = parse()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run = os.path.join(a.out_root, a.name)
    os.makedirs(run, exist_ok=True)
    json.dump(vars(a), open(os.path.join(run, "config.json"), "w"), indent=2)
    json.dump(env_info(), open(os.path.join(run, "env.json"), "w"), indent=2)
    torch.backends.cudnn.benchmark = True

    d = get_data(a.data_root, a.split_file, fake=a.fake_data)
    train_ld = GPULoader(d["x_train"], d["y_train"], d["mean"], d["std"], a.bs, True, dev, a.seed)
    val_ld = GPULoader(d["x_val"], d["y_val"], d["mean"], d["std"], 500, False, dev)

    last = os.path.join(run, "last.pt")
    resume = torch.load(last, map_location=dev, weights_only=False) if os.path.exists(last) else None
    prune_log = {}

    # ---------------------------------------------------------------- model
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if resume:
        model = rebuild_from_ckpt(resume).to(dev)
        prune_log = resume.get("prune_log", {})
        print(f"resuming {a.name} from epoch {resume['epoch'] + 1}")
    elif a.init:
        src = torch.load(a.init, map_location=dev, weights_only=False)
        model = rebuild_from_ckpt(src).to(dev)
        if a.prune == "structured":
            if is_reparam(model):
                model = export_copy(model)
            orig = model
            model, info = structured_prune(orig, a.ch_ratio)
            prune_log["structured_check"] = verify_structured(orig, model, info, dev)
            prune_log["mid_channels"] = model.arch["mid_channels"]
            print("structured surgery verified:", prune_log["structured_check"])
        elif a.prune == "unstructured":
            add_reparam(model)
    else:
        model = build_model(a.arch).to(dev)

    # ---------------------------------------------------------------- teacher
    teacher = None
    if a.teacher:
        teacher = rebuild_from_ckpt(torch.load(a.teacher, map_location=dev, weights_only=False)).to(dev)
        teacher.eval()
        teacher.requires_grad_(False)
        t_bn = [b.running_mean.clone() for b in teacher.modules() if isinstance(b, nn.BatchNorm2d)]
        if not resume:
            prune_log["teacher_val_top1"] = evaluate(teacher, val_ld)[1]

    # ---------------------------------------------------------------- optimiser
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, weight_decay=a.wd, nesterov=False)
    steps_ep = len(train_ld) if not a.max_steps else min(a.max_steps, len(train_ld))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(a.warmup * steps_ep, a.epochs * steps_ep))
    # bf16 only on Ampere+ (T4 = sm75 -> fp16 + GradScaler)
    amp_dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.get_device_capability()[0] >= 8) \
        else torch.float16
    use_scaler = a.amp and dev == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    start_ep, best = 0, -1.0
    if resume:
        opt.load_state_dict(resume["opt"])
        sched.load_state_dict(resume["sched"])
        scaler.load_state_dict(resume["scaler"])
        start_ep, best = resume["epoch"] + 1, resume["best"]

    # pruning schedule: round k at epoch k * (epochs // rounds)
    targets = iterative_targets(a.sparsity, a.rounds)[0] if a.prune == "unstructured" else []
    round_ep = {k * (a.epochs // a.rounds): k for k in range(a.rounds)} if targets else {}
    select_from = max(round_ep) if round_ep else 0   # only select checkpoints at final sparsity

    def save(epoch, path):
        atomic_save(dict(model=model.state_dict(), arch=model.arch, reparam=is_reparam(model),
                         opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                         epoch=epoch, best=best, prune_log=prune_log, args=vars(a)), path)

    metrics = os.path.join(run, "metrics.csv")
    new_file = not os.path.exists(metrics) or not resume
    fcsv = open(metrics, "w" if new_file else "a", newline="")
    w = csv.writer(fcsv)
    if new_file:
        w.writerow(["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_top1", "val_top5",
                    "eligible_sparsity", "time_s"])
        if a.init and not resume and a.prune != "unstructured":   # 'before recovery' point
            vl, v1, v5 = evaluate(model, val_ld)
            w.writerow([-1, 0, "", "", vl, v1, v5, sparsity_report(model)["eligible_sparsity"], 0])

    guard = MaskGuard(model) if is_reparam(model) else None   # masks stay fixed in every run

    # ---------------------------------------------------------------- loop
    for ep in range(start_ep, a.epochs):
        if ep in round_ep:                                    # (iterative) pruning step
            k = round_ep[ep]
            rep = global_prune_to(model, targets[k])
            guard = MaskGuard(model)
            vl, v1, v5 = evaluate(model, val_ld)              # accuracy right after pruning
            prune_log[f"round{k}"] = dict(epoch=ep, target=targets[k], achieved=rep["eligible_sparsity"],
                                          total_sparsity=rep["total_sparsity"], val_top1_after_prune=v1)
            w.writerow([ep - 0.5, 0, "", "", vl, v1, v5, rep["eligible_sparsity"], 0])
            print(f"prune round {k}: target {targets[k]:.4f} achieved {rep['eligible_sparsity']:.4f} "
                  f"val@1 {v1:.2f}")
            json.dump({"per_layer": rep["per_layer"], **{k2: v for k2, v in prune_log.items()}},
                      open(os.path.join(run, "pruning.json"), "w"), indent=1, default=str)

        model.train()
        train_ld.set_epoch(ep)
        t0, tl, tc, tn = time.time(), 0.0, 0, 0
        for step, (x, y) in enumerate(train_ld):
            if a.max_steps and step >= a.max_steps:
                break
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if dev == "cuda" else "cpu",
                                dtype=amp_dtype, enabled=a.amp and dev == "cuda"):
                zs = model(x)
                if teacher is not None:
                    with torch.no_grad():
                        zt = teacher(x)
                    loss = kd_loss(zs, zt, y, a.T, a.alpha)
                else:
                    loss = nn.functional.cross_entropy(zs.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item() * y.numel()
            tc += (zs.argmax(1) == y).sum().item()
            tn += y.numel()
            if guard is not None and step % 100 == 0:
                with torch.no_grad():
                    model(x[:2])                              # refresh effective weights
                guard.check()

        if teacher is not None:   # teacher must be frozen, BN stats included
            now = [b.running_mean for b in teacher.modules() if isinstance(b, nn.BatchNorm2d)]
            assert all(torch.equal(p, q) for p, q in zip(t_bn, now)), "teacher BN stats changed"
        vl, v1, v5 = evaluate(model, val_ld)
        sp = sparsity_report(model)["eligible_sparsity"]
        w.writerow([ep, sched.get_last_lr()[0], tl / tn, 100 * tc / tn, vl, v1, v5, sp,
                    round(time.time() - t0, 1)])
        fcsv.flush()
        if ep >= select_from and v1 > best:
            best = v1
            save(ep, os.path.join(run, "best.pt"))
        save(ep, last)
        print(f"[{a.name}] ep {ep} loss {tl / tn:.3f} val@1 {v1:.2f} best {best:.2f} "
              f"sparsity {sp:.3f} {time.time() - t0:.0f}s", flush=True)

    if guard is not None:
        guard.check()
    json.dump(prune_log, open(os.path.join(run, "prune_log.json"), "w"), indent=1, default=str)
    fcsv.close()
    print("done, best val top-1:", best)


if __name__ == "__main__":
    main()
