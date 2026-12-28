"""Remaining Section 3-9 deliverables (no new training runs except short memory probes).

    .venv/bin/python extras.py all          # everything below
    .venv/bin/python extras.py deploy|figs|sensitivity|stages|kdprobs|memory

Outputs: presentation/extras.md, presentation/figures/*.png, presentation/*.csv, deployment.json.
Validation data for every choice; test numbers are only looked up for already-frozen choices.
"""
import json
import os
import pickle
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT, FIG = "presentation", "presentation/figures"
os.makedirs(FIG, exist_ok=True)
DEV = "cuda"
MD = []          # markdown sections, written at the end


def md_table(df, idx=False):
    return df.to_markdown(index=idx, floatfmt=".2f", missingval="—")


def sec8():
    v = pd.read_csv(f"{OUT}/section8_val.csv").set_index("run")
    t = pd.read_csv(f"{OUT}/section8_test.csv").set_index("run") if os.path.exists(f"{OUT}/section8_test.csv") else None
    return v, t


def config_of(run):
    return run.rsplit("_s", 1)[0]


def config_stats(v):
    """mean/sd over seeds per configuration (validation)."""
    v = v.copy()
    v["config"] = [config_of(r) for r in v.index]
    g = v.groupby("config")
    s = g.agg(top1=("top1", "mean"), top1_sd=("top1", lambda x: x.std(ddof=1) if len(x) > 1 else np.nan),
              n=("top1", "size"), lat_b1_ms=("lat_b1_ms", "mean"), lat_b1_sd=("lat_b1_ms", lambda x: x.std(ddof=1) if len(x) > 1 else np.nan),
              lat_b128_ms=("lat_b128_ms", "mean"), size_MiB=("size_MiB", "mean"), MMACs=("MMACs", "mean"),
              nonzero_M=("nonzero_M", "mean"), params_M=("params_M", "mean"))
    return s


def pareto(df, cost, acc="top1"):
    """non-dominated: no other point with acc >= and cost <= with one strict."""
    keep = []
    for i, r in df.iterrows():
        dom = ((df[acc] >= r[acc]) & (df[cost] <= r[cost]) & ((df[acc] > r[acc]) | (df[cost] < r[cost]))).any()
        if not dom:
            keep.append(i)
    return df.loc[keep].sort_values(cost)


# ------------------------------------------------------------------ deployment challenge
def deploy():
    v, t = sec8()
    cs = config_stats(v)
    T = cs.loc["teacher"]
    half = cs[(cs.MMACs <= T.MMACs / 2) & (cs.size_MiB <= T.size_MiB / 2)].sort_values("top1", ascending=False)
    a = half.index[0]
    near = cs[(cs.MMACs > T.MMACs / 2) & (cs.MMACs <= 0.55 * T.MMACs)].sort_values("top1", ascending=False)
    ok = cs[cs.top1 >= T.top1 - 2.0].sort_values(["lat_b128_ms", "top1"], ascending=[True, False])
    b = ok.index[0]
    # architectures with identical latency within noise: same MACs -> tie broken by accuracy
    tie = ok[np.isclose(ok.MMACs, ok.loc[b].MMACs)].sort_values("top1", ascending=False)
    b = tie.index[0]
    ok_b1 = cs[cs.top1 >= T.top1 - 2.0].sort_values("lat_b1_ms")

    def test_of(cfg):
        if t is None:
            return None
        r = t[[config_of(i) == cfg for i in t.index]].top1
        return dict(mean=float(r.mean()), sd=float(r.std(ddof=1)) if len(r) > 1 else None, n=int(len(r)),
                    runs=list(r.index)) if len(r) else None

    dep = dict(
        teacher_val_mean=float(T.top1), teacher_MMACs=float(T.MMACs), teacher_size_MiB=float(T.size_MiB),
        rule_A="highest validation top-1 (seed mean) among configurations with dense MACs <= 1/2 teacher and "
               "serialized state-dict size <= 1/2 teacher",
        choice_A=a, choice_A_val=dict(mean=float(cs.loc[a].top1), sd=float(cs.loc[a].top1_sd)),
        nearest_alternatives_A={k: dict(val=float(r.top1), MACs_frac=float(r.MMACs / T.MMACs),
                                         size_frac=float(r.size_MiB / T.size_MiB)) for k, r in near.iterrows()},
        rule_B="lowest batch-128 latency among configurations with validation top-1 (seed mean) >= teacher - 2.0; "
               "configurations with identical architecture (same dense MACs) have the same latency within "
               "measurement noise, tie broken by validation top-1. Batch-1 latency not used: identical dense "
               "architectures differ by up to ~10% at B=1 on the shared GPU (noise).",
        choice_B=b, choice_B_val=dict(mean=float(cs.loc[b].top1), sd=float(cs.loc[b].top1_sd),
                                      lat_b128_ms=float(cs.loc[b].lat_b128_ms)),
        b1_ranking_for_reference=list(ok_b1.index[:5]),
        order_note="Chosen on validation on 2026-12-08 after the frozen-selection test evaluation; both chosen "
                   "configurations were already in that frozen selection, so no additional test evaluation was run.",
        test_A=test_of(a), test_B=test_of(b))
    json.dump(dep, open("deployment.json", "w"), indent=2)
    MD.extend(["## Deployment challenge (Section 9)", "",
               f"Teacher (seed mean, val): {T.top1:.2f} %, {T.MMACs:.0f} MMACs, {T.size_MiB:.1f} MiB.", "",
               f"**A. Best model with ≤ ½ MACs and ≤ ½ size:** `{a}`: val {cs.loc[a].top1:.2f} ± {cs.loc[a].top1_sd:.2f}"
               + (f", test {dep['test_A']['mean']:.2f} ± {dep['test_A']['sd']:.2f}" if dep["test_A"] else "")
               + f" ({cs.loc[a].MMACs:.0f} MMACs, {cs.loc[a].size_MiB:.1f} MiB).", "",
               "Nearest alternatives just over the limit:", "",
               md_table(near[["top1", "top1_sd", "MMACs", "size_MiB"]].assign(
                   MACs_frac=near.MMACs / T.MMACs, size_frac=near.size_MiB / T.size_MiB), idx=True), "",
               f"**B. Fastest model with ≤ 2 pt loss:** `{b}`: val {cs.loc[b].top1:.2f} ± {cs.loc[b].top1_sd:.2f}"
               + (f", test {dep['test_B']['mean']:.2f} ± {dep['test_B']['sd']:.2f}" if dep["test_B"] else "")
               + f", {cs.loc[b].lat_b128_ms:.2f} ms at B=128 (teacher {T.lat_b128_ms:.2f} ms).", "",
               "Candidates (≤ 2 pt loss), by B=128 latency:", "",
               md_table(ok[["top1", "top1_sd", "lat_b128_ms", "lat_b1_ms", "MMACs"]].head(8), idx=True), "",
               f"Rules and order: see `deployment.json`. {dep['order_note']}", ""])
    print("deploy:", a, b)


# ------------------------------------------------------------------ figures: Pareto, per-layer, KD curves
def figs():
    v, _ = sec8()
    cs = config_stats(v)
    cs = cs.drop([c for c in cs.index if c.endswith("_e100")], errors="ignore")   # sweep runs: 100 ep, shown in heatmap
    for cost, lab, fn in [("lat_b1_ms", "median latency, batch 1 (ms)", "pareto_acc_vs_latency_b1.png"),
                          ("lat_b128_ms", "median latency, batch 128 (ms)", "pareto_acc_vs_latency_b128.png"),
                          ("size_MiB", "serialized state-dict size (MiB, dense)", "pareto_acc_vs_size.png"),
                          ("MMACs", "dense MMACs per image", "pareto_acc_vs_macs.png")]:
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for c, r in cs.iterrows():
            xerr = r.lat_b1_sd if cost == "lat_b1_ms" and not np.isnan(r.lat_b1_sd) else None
            ax.errorbar(r[cost], r.top1, yerr=None if np.isnan(r.top1_sd) else r.top1_sd, xerr=xerr,
                        fmt="o", ms=4, capsize=2, color="tab:blue" if r.n > 1 else "tab:gray")
            ax.annotate(c, (r[cost], r.top1), fontsize=6, xytext=(3, 2), textcoords="offset points")
        pf = pareto(cs, cost)
        ax.plot(pf[cost], pf.top1, "r--", lw=1, label="Pareto front")
        ax.set(xlabel=lab, ylabel="val top-1 (%)", title=f"Accuracy vs {cost} (seed mean ± sd; grey = 1 seed)")
        ax.grid(alpha=.3); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(f"{FIG}/{fn}", dpi=150); plt.close(fig)
        MD.extend([f"### Pareto front: accuracy vs {cost} (`figures/{fn}`)", "",
                   ", ".join(f"`{i}`" for i in pf.index), ""])
    # per-layer sparsity (one-shot, seed 11)
    fig, ax = plt.subplots(figsize=(11, 4))
    for s in [0.7, 0.9, 0.95]:
        pl = json.load(open(f"runs/us_os_{s}_s11/pruning.json"))["per_layer"]
        ax.plot(range(len(pl)), [100 * x[2] for x in pl], "o-", ms=3, label=f"global {int(100 * s)} %")
    ax.set_xticks(range(len(pl)), [x[0] for x in pl], rotation=90, fontsize=6)
    ax.set(ylabel="layer sparsity (%)", title="Per-layer sparsity after global magnitude pruning (one-shot, seed 11)")
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{FIG}/t4_per_layer_sparsity.png", dpi=150); plt.close(fig)
    pl9 = json.load(open("runs/us_os_0.9_s11/pruning.json"))["per_layer"]
    d9 = pd.DataFrame(pl9, columns=["layer", "weights", "sparsity"])
    d9.to_csv(f"{OUT}/per_layer_sparsity_us_os_0.9_s11.csv", index=False)
    lo, hi = d9.nsmallest(4, "sparsity"), d9.nlargest(4, "sparsity")
    MD.extend(["## Per-layer sparsity (`figures/t4_per_layer_sparsity.png`)", "",
               "Global 90 % one-shot, least pruned layers:", "", md_table(lo), "", "most pruned layers:", "",
               md_table(hi), ""])
    # KD learning curves
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for n, st in [("student_ce_s11", "-"), ("kd_T8_a0.75_s11", "-"), ("teacher_s11", "-")]:
        d = pd.read_csv(f"runs/{n}/metrics.csv"); d = d[d.epoch >= 0]
        ax[0].plot(d.epoch, d.train_acc, st, label=f"{n} train"); ax[1].plot(d.epoch, d.val_top1, st, label=f"{n} val")
    ax[0].set(xlabel="epoch", ylabel="train top-1 (%)", title="Training accuracy")
    ax[1].set(xlabel="epoch", ylabel="val top-1 (%)", title="Validation accuracy")
    for a_ in ax:
        a_.grid(alpha=.3); a_.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{FIG}/t6_kd_learning_curves.png", dpi=150); plt.close(fig)
    print("figs done")


# ------------------------------------------------------------------ layer sensitivity (no fine-tune)
@torch.no_grad()
def sensitivity():
    from data import GPULoader, get_data
    from prune_utils import rebuild_from_ckpt
    from train import evaluate
    d = get_data("./data", "./split_seed42.json")
    val = GPULoader(d["x_val"], d["y_val"], d["mean"], d["std"], 500, False, DEV)
    m = rebuild_from_ckpt(torch.load("runs/teacher_s11/best.pt", map_location=DEV, weights_only=False)).to(DEV).eval()
    base = evaluate(m, val)[1]
    rows = []
    for name, mod in m.named_modules():
        if not isinstance(mod, (nn.Conv2d, nn.Linear)):
            continue
        w0 = mod.weight.data.clone()
        for s in (0.5, 0.9):
            k = int(round(s * w0.numel()))
            thr = w0.abs().flatten().kthvalue(k).values
            mod.weight.data = torch.where(w0.abs() <= thr, torch.zeros_like(w0), w0)
            rows.append(dict(layer=name, weights=w0.numel(), sparsity=s, val_top1=evaluate(m, val)[1]))
        mod.weight.data = w0
    df = pd.DataFrame(rows)
    df["drop"] = base - df.val_top1
    df.to_csv(f"{OUT}/layer_sensitivity_teacher_s11.csv", index=False)
    p = df[df.sparsity == 0.9].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(range(len(p)), p["drop"])
    ax.set_xticks(range(len(p)), p.layer, rotation=90, fontsize=6)
    ax.set(ylabel="val top-1 drop (pt)", title=f"Single-layer sensitivity: one layer pruned to 90 % (L1, no fine-tune), base {base:.2f}")
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(f"{FIG}/t4_layer_sensitivity.png", dpi=150); plt.close(fig)
    MD.extend(["## Layer sensitivity (`figures/t4_layer_sensitivity.png`)", "",
               f"teacher_s11 (val {base:.2f}); each layer alone pruned by L1 magnitude, no fine-tuning, validation.", "",
               "Most sensitive at 90 %:", "", md_table(p.nlargest(6, "drop")), "",
               "Least sensitive at 90 %:", "", md_table(p.nsmallest(6, "drop")), ""])
    print("sensitivity done, base", base)


# ------------------------------------------------------------------ compute per stage (layer shapes)
def stages():
    from models import build_model
    rows = []
    for arch in ("teacher", "student"):
        m = build_model(arch).eval()
        macs = {}

        def hook(mod, i, o, name=None):
            if isinstance(mod, nn.Conv2d):
                macs[name] = o.shape[2] * o.shape[3] * mod.out_channels * (mod.in_channels // mod.groups) * \
                    mod.kernel_size[0] * mod.kernel_size[1]
            else:
                macs[name] = mod.in_features * mod.out_features
        hs = [mod.register_forward_hook(lambda mo, i, o, n=n: hook(mo, i, o, n))
              for n, mod in m.named_modules() if isinstance(mod, (nn.Conv2d, nn.Linear))]
        with torch.no_grad():
            m(torch.zeros(1, 3, 32, 32))
        for h in hs:
            h.remove()
        params = {n: sum(p.numel() for p in mod.parameters()) for n, mod in m.named_modules()
                  if isinstance(mod, (nn.Conv2d, nn.Linear, nn.BatchNorm2d))}
        for st in ("stem", "layer1", "layer2", "layer3", "layer4", "fc"):
            mm = sum(v for k, v in macs.items() if k.startswith(st))
            pp = sum(v for k, v in params.items() if k.startswith(st))
            rows.append(dict(model=arch, stage=st, MMACs=mm / 1e6, MACs_pct=100 * mm / sum(macs.values()),
                             params_M=pp / 1e6, params_pct=100 * pp / sum(p.numel() for p in m.parameters())))
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/stage_compute.csv", index=False)
    MD.extend(["## Compute and parameters per stage (32×32 input, from layer shapes)", "",
               "A 3×3 conv costs H·W·C_in·C_out·9 MACs. Each stage halves H and W (4× fewer positions) and doubles "
               "the width (4× more C_in·C_out), so in the teacher every 3×3 conv costs ~37.7M MACs regardless of stage, "
               "and stage MACs scale with the number of blocks (3, 4, 6, 3). Parameters scale with C_in·C_out only, "
               "so they concentrate in the last stages. Hence the parameter ratio differs from the MAC ratio.", "",
               md_table(df), ""])
    print("stages done")


# ------------------------------------------------------------------ teacher/student probabilities
@torch.no_grad()
def kdprobs():
    from data import get_data
    from prune_utils import rebuild_from_ckpt
    sel = json.load(open("selection.json"))
    kd = f"runs/kd_T{sel['T']}_a{sel['alpha']}_s11/best.pt"
    T = float(sel["T"])
    names = pickle.load(open("data/cifar-100-python/meta", "rb"), encoding="latin1")["fine_label_names"]
    d = get_data("./data", "./split_seed42.json")
    x = torch.from_numpy(d["x_val"]).to(DEV).permute(0, 3, 1, 2).float() / 255
    x = (x - torch.tensor(d["mean"], device=DEV).view(1, 3, 1, 1)) / torch.tensor(d["std"], device=DEV).view(1, 3, 1, 1)
    y = torch.from_numpy(d["y_val"]).to(DEV)
    load = lambda p: rebuild_from_ckpt(torch.load(p, map_location=DEV, weights_only=False)).to(DEV).eval()
    mods = {"teacher": load("runs/teacher_s11/best.pt"), "KD student": load(kd), "CE student": load("runs/student_ce_s11/best.pt")}
    logits = {k: torch.cat([m(x[i:i + 500]) for i in range(0, len(x), 500)]).float() for k, m in mods.items()}
    pt = logits["teacher"].softmax(1)
    pred, conf = pt.argmax(1), pt.max(1).values
    correct = pred == y
    second = pt.topk(2, 1).values[:, 1]
    # deterministic picks: (1) most confident correct; (2) correct with the largest second-class mass;
    # (3) most confident teacher error
    i1 = int(torch.where(correct, conf, torch.full_like(conf, -1)).argmax())
    i2 = int(torch.where(correct, second, torch.full_like(second, -1)).argmax())
    i3 = int(torch.where(~correct, conf, torch.full_like(conf, -1)).argmax())
    picks = [(i1, "teacher correct, most confident"), (i2, "teacher correct, largest 2nd-class mass"),
             (i3, "teacher error, most confident")]
    fig, ax = plt.subplots(len(picks), 3, figsize=(13, 3.2 * len(picks)), gridspec_kw=dict(width_ratios=[1, 2.2, 2.2]))
    mean, std = np.array(d["mean"]), np.array(d["std"])
    rows = []
    for r, (i, lab) in enumerate(picks):
        img = d["x_val"][i]
        ax[r, 0].imshow(img); ax[r, 0].axis("off")
        ax[r, 0].set_title(f"val #{i}\ntrue: {names[int(y[i])]}\n{lab}", fontsize=8)
        top = logits["teacher"][i].topk(8).indices.tolist()
        if int(y[i]) not in top:
            top[-1] = int(y[i])
        for c, temp in enumerate([1.0, T]):
            w = 0.27
            for k, (nm, lg) in enumerate(logits.items()):
                p = (lg[i] / temp).softmax(0)[top].cpu().numpy()
                ax[r, c + 1].bar(np.arange(len(top)) + (k - 1) * w, p, w, label=nm)
            ax[r, c + 1].set_xticks(range(len(top)), [names[j] + ("*" if j == int(y[i]) else "") for j in top],
                                    rotation=35, ha="right", fontsize=7)
            ax[r, c + 1].set_title(f"probabilities at T = {temp:g} (* = true class)", fontsize=8)
            ax[r, c + 1].legend(fontsize=6)
        rows.append(dict(val_index=i, pick=lab, true=names[int(y[i])], teacher_pred=names[int(pred[i])],
                         teacher_p=float(conf[i]),
                         kd_pred=names[int(logits["KD student"][i].argmax())],
                         ce_pred=names[int(logits["CE student"][i].argmax())],
                         teacher_top3=", ".join(f"{names[j]} {float(pt[i, j]):.2f}" for j in pt[i].topk(3).indices.tolist())))
    fig.tight_layout(); fig.savefig(f"{FIG}/t6_kd_probabilities.png", dpi=150); plt.close(fig)
    # agreement statistics on validation
    agree = {k: float((logits[k].argmax(1) == pred).float().mean() * 100) for k in ("KD student", "CE student")}
    terr = ~correct
    kd_copy = float(((logits["KD student"].argmax(1) == pred) & terr).sum() / terr.sum() * 100)
    ce_copy = float(((logits["CE student"].argmax(1) == pred) & terr).sum() / terr.sum() * 100)
    MD.extend(["## Teacher/student probabilities (`figures/t6_kd_probabilities.png`)", "",
               "Images picked by fixed rules on validation (see code). Seed 11 models.", "",
               md_table(pd.DataFrame(rows)), "",
               f"Top-1 agreement with the teacher on validation: KD student {agree['KD student']:.1f} %, "
               f"CE student {agree['CE student']:.1f} %. On the {int(terr.sum())} validation images the teacher gets "
               f"wrong, the student predicts the teacher's wrong class in {kd_copy:.1f} % (KD) vs {ce_copy:.1f} % (CE) "
               "of cases.", ""])
    print("kdprobs done", agree, kd_copy, ce_copy)


# ------------------------------------------------------------------ peak training memory
PROBE = {
    "teacher dense CE": ["--arch", "teacher"],
    "student dense CE": ["--arch", "student"],
    "student KD (T8, a0.75)": ["--arch", "student", "--teacher", "runs/teacher_s11/best.pt", "--T", "8", "--alpha", "0.75"],
    "teacher unstructured 70 % recovery": ["--init", "runs/teacher_s11/best.pt", "--prune", "unstructured", "--sparsity", "0.7", "--lr", "0.01", "--warmup", "0"],
    "teacher structured 50 % recovery": ["--init", "runs/teacher_s11/best.pt", "--prune", "structured", "--ch-ratio", "0.5", "--lr", "0.01", "--warmup", "0"],
    "hybrid US70 + KD": ["--init", "runs/teacher_s11/best.pt", "--prune", "unstructured", "--sparsity", "0.7", "--teacher", "runs/teacher_s11/best.pt", "--T", "8", "--alpha", "0.75", "--lr", "0.01", "--warmup", "0"],
    "hybrid ST50 + KD": ["--init", "runs/teacher_s11/best.pt", "--prune", "structured", "--ch-ratio", "0.5", "--teacher", "runs/teacher_s11/best.pt", "--T", "8", "--alpha", "0.75", "--lr", "0.01", "--warmup", "0"],
}


def memory():
    scratch = "/tmp/memprobe_runs"
    rows = []
    for k, args in PROBE.items():
        code = ("import sys, torch, train; sys.argv = ['train.py'] + sys.argv[1:]; train.main(); "
                "print('PEAK_MIB', torch.cuda.max_memory_allocated() / 2**20)")
        cmd = [sys.executable, "-c", code, "--name", "probe", "--epochs", "1", "--max-steps", "50", "--amp",
               "--data-root", "./data", "--out-root", scratch, "--split-file", "./split_seed42.json", *args]
        subprocess.run(["rm", "-rf", scratch])
        out = subprocess.run(cmd, capture_output=True, text=True)
        peak = [l for l in out.stdout.splitlines() if l.startswith("PEAK_MIB")]
        rows.append(dict(config=k, peak_train_alloc_MiB=float(peak[0].split()[1]) if peak else None,
                         status="ok" if peak else f"failed: {out.stderr.strip().splitlines()[-1] if out.stderr else ''}"))
        print(rows[-1], flush=True)
    subprocess.run(["rm", "-rf", scratch])
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/peak_training_memory.csv", index=False)
    MD.extend(["## Peak training memory", "",
               "torch.cuda.max_memory_allocated over 50 training steps (batch 128, AMP bf16) plus one validation pass, "
               "same code path as the real runs (train.py, scratch output). Includes the GPU-resident training set "
               "(45k×3×32×32 uint8 ≈ 132 MiB) and, for KD, the frozen teacher. Measured 2026-12-08 after training; "
               "not logged during the original runs.", "", md_table(df), ""])


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    steps = dict(deploy=deploy, figs=figs, sensitivity=sensitivity, stages=stages, kdprobs=kdprobs, memory=memory)
    for k, f in steps.items():
        if what in (k, "all"):
            f()
    name = f"{OUT}/extras.md" if what == "all" else f"{OUT}/extras_{what}.md"
    open(name, "w").write("# Additional deliverables (auto-generated)\n\n" + "\n".join(MD))
    print("wrote", name)
