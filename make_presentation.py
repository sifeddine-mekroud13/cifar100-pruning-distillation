"""Build presentation material from finished runs (validation numbers only).

    .venv/bin/python make_presentation.py            # writes presentation/
Only DONE runs are used (last metrics row = epochs-1 and best.pt present). Unfinished runs are
listed as such, never filled in. No test-set numbers anywhere.
"""
import glob
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "presentation"
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)


def load(name):
    p = f"runs/{name}/metrics.csv"
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    cfg = json.load(open(f"runs/{name}/config.json")) if os.path.exists(f"runs/{name}/config.json") else {}
    epochs = int(cfg.get("epochs", 200))
    ep = df[(df.epoch >= 0) & (df.epoch == df.epoch.round())]
    done = len(ep) > 0 and int(ep.epoch.iloc[-1]) == epochs - 1 and os.path.exists(f"runs/{name}/best.pt")
    info = dict(name=name, epochs=epochs, done=done, last_epoch=int(ep.epoch.iloc[-1]) if len(ep) else -1)
    if len(ep):
        # same rule as train.py for best.pt: only epochs at the final sparsity (iterative pruning
        # passes through lower sparsities first; those epochs must not count)
        sel = ep[ep.eligible_sparsity >= ep.eligible_sparsity.iloc[-1] - 1e-4]
        i = sel.val_top1.idxmax()
        info.update(best_val_top1=ep.val_top1[i], val_top5_at_best=ep.val_top5[i], best_epoch=int(ep.epoch[i]),
                    sparsity=ep.eligible_sparsity.iloc[-1])
    pre = df[df.epoch < 0]
    if len(pre) and int(cfg.get("rounds", 1)) == 1:
        info["val_top1_before_ft"] = pre.val_top1.iloc[0]   # immediately after one-shot pruning / init
    info["df"] = ep
    return info


def done(name):
    r = load(name)
    return r if r and r["done"] else None


def runs_all():
    return sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob("runs/*/metrics.csv"))


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=150)
    plt.close(fig)
    return f"figures/{name}"


figs = {}

# ---- all runs table
rows = []
for n in runs_all():
    r = load(n)
    rows.append(dict(run=n, status="DONE" if r["done"] else f"running/unfinished (epoch {r['last_epoch']}/{r['epochs'] - 1})",
                     best_val_top1=r.get("best_val_top1"), val_top5=r.get("val_top5_at_best"),
                     best_epoch=r.get("best_epoch"), before_ft_top1=r.get("val_top1_before_ft"),
                     sparsity=r.get("sparsity")))
table = pd.DataFrame(rows)
table.to_csv(os.path.join(OUT, "all_runs_val.csv"), index=False)

# ---- Task 3: baselines curves
for s in [11, 22, 33]:
    t, st = load(f"teacher_s{s}"), load(f"student_ce_s{s}")
    if t is None or st is None:
        continue
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for r in (t, st):
        d = r["df"]
        ax[0].plot(d.epoch, d.train_loss, label=f"{r['name']} train")
        ax[0].plot(d.epoch, d.val_loss, "--", label=f"{r['name']} val")
        ax[1].plot(d.epoch, d.train_acc, label=f"{r['name']} train")
        ax[1].plot(d.epoch, d.val_top1, "--", label=f"{r['name']} val")
    ax[0].set(xlabel="epoch", ylabel="loss", title="Loss")
    ax[1].set(xlabel="epoch", ylabel="top-1 (%)", title="Accuracy (validation dashed)")
    for a in ax:
        a.grid(alpha=.3); a.legend(fontsize=7)
    figs[f"curves_s{s}"] = savefig(fig, f"t3_curves_teacher_student_s{s}.png")

# ---- Task 4: unstructured
os_ = {s: done(f"us_os_{s}_s11") for s in [0.3, 0.5, 0.7, 0.9, 0.95]}
it_ = {s: done(f"us_it_{s}_s11") for s in [0.7, 0.9, 0.95]}
ft = done("teacher_ft40_s11")
te = done("teacher_s11")
if any(os_.values()):
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = [s for s, r in os_.items() if r]
    ax.plot([100 * s for s in xs], [os_[s]["val_top1_before_ft"] for s in xs], "o--", label="one-shot, before fine-tune")
    ax.plot([100 * s for s in xs], [os_[s]["best_val_top1"] for s in xs], "o-", label="one-shot, after 40-ep fine-tune")
    xi = [s for s, r in it_.items() if r]
    if xi:
        ax.plot([100 * s for s in xi], [it_[s]["best_val_top1"] for s in xi], "s-", label="iterative (5 rounds), after")
    if ft:
        ax.axhline(ft["best_val_top1"], color="k", ls=":", label="dense teacher + 40-ep fine-tune")
    if te:
        ax.axhline(te["best_val_top1"], color="gray", ls="-.", label="dense teacher")
    ax.set(xlabel="global sparsity (%)", ylabel="val top-1 (%)", title="Unstructured magnitude pruning (seed 11)")
    ax.grid(alpha=.3); ax.legend(fontsize=7)
    figs["t4"] = savefig(fig, "t4_unstructured_sparsity_vs_acc.png")

# ---- Task 5: structured
st_ = {r: done(f"st_{r}_s11") for r in [0.25, 0.5, 0.75]}
if any(st_.values()):
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = [r for r, v in st_.items() if v]
    ax.plot([100 * r for r in xs], [st_[r]["val_top1_before_ft"] for r in xs], "o--", label="before fine-tune")
    ax.plot([100 * r for r in xs], [st_[r]["best_val_top1"] for r in xs], "o-", label="after 40-ep fine-tune")
    if ft:
        ax.axhline(ft["best_val_top1"], color="k", ls=":", label="dense teacher + 40-ep fine-tune")
    ax.set(xlabel="intermediate channels removed (%)", ylabel="val top-1 (%)", title="Structured channel pruning (seed 11)")
    ax.grid(alpha=.3); ax.legend(fontsize=7)
    figs["t5"] = savefig(fig, "t5_structured_ratio_vs_acc.png")

# ---- Task 6: KD heatmap (sweep runs, any epoch budget suffix)
kd = {}
for n in runs_all():
    if n.startswith("kd_T") and n.endswith("_s11") and "_e" in n:
        r = done(n)
        if r:
            p = n.split("_")
            kd[(float(p[1][1:]), float(p[2][1:]))] = r["best_val_top1"]
if kd:
    Ts = sorted({k[0] for k in kd}); As = sorted({k[1] for k in kd})
    M = np.full((len(Ts), len(As)), np.nan)
    for (T, a), v in kd.items():
        M[Ts.index(T), As.index(a)] = v
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(M, cmap="viridis")
    for i in range(len(Ts)):
        for j in range(len(As)):
            ax.text(j, i, "—" if np.isnan(M[i, j]) else f"{M[i, j]:.2f}", ha="center", va="center",
                    color="w", fontsize=9)
    ax.set_xticks(range(len(As)), [str(a) for a in As]); ax.set_yticks(range(len(Ts)), [str(int(t)) for t in Ts])
    ax.set(xlabel="alpha (weight of KD term)", ylabel="temperature T", title="KD sweep, best val top-1 (100 ep)")
    fig.colorbar(im, ax=ax)
    figs["t6"] = savefig(fig, "t6_kd_sweep_heatmap.png")

sel = json.load(open("selection.json")) if os.path.exists("selection.json") else None

# ---- Task 7.1 / 7.2 bars
def bars(pairs, title, fname):
    got = [(lbl, done(n)) for lbl, n in pairs]
    got = [(lbl, r["best_val_top1"]) for lbl, r in got if r]
    if not got:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(got)), [v for _, v in got], color="tab:blue")
    for i, (_, v) in enumerate(got):
        ax.text(i, v + 0.3, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(got)), [l for l, _ in got], rotation=20, ha="right", fontsize=8)
    lo = min(v for _, v in got)
    ax.set(ylim=(max(0, lo - 10), max(v for _, v in got) + 3), ylabel="val top-1 (%)", title=title)
    ax.grid(alpha=.3, axis="y")
    return savefig(fig, fname)

figs["t71"] = bars([("US 70% + CE", "us_os_0.7_s11"), ("US 70% + KD", "hy_us70_kd_s11"),
                    ("ST 50% + CE", "st_0.5_s11"), ("ST 50% + KD", "hy_st50_kd_s11")],
                   "7.1 Pruning recovery: CE vs KD (seed 11)", "t71_hybrid_recovery.png")
figs["t72"] = bars([(f"{s} student, {k}", f"p72_{s}_{k2}_s11") for s in ["kd", "ce"]
                    for k, k2 in [("unpruned +40ep", "ft40"), ("US 70%", "us70"), ("ST 50%", "st50")]],
                   "7.2 Pruning a distilled vs CE-trained student", "t72_prune_student.png")

# ---- seeds table
seed_rows = []
names = ["teacher", "student_ce", "us_os_0.9", "us_it_0.9", "st_0.5", "us_os_0.7", "hy_us70_kd", "hy_st50_kd", "teacher_ft40"]
if sel:
    names.insert(2, f"kd_T{sel['T']}_a{sel['alpha']}")
for base in names:
    vals = {s: done(f"{base}_s{s}") for s in [11, 22, 33]}
    v = [r["best_val_top1"] for r in vals.values() if r]
    seed_rows.append(dict(run=base, n_seeds_done=len(v),
                          **{f"s{s}": (vals[s]["best_val_top1"] if vals[s] else None) for s in [11, 22, 33]},
                          mean=np.mean(v) if v else None, std=np.std(v, ddof=1) if len(v) > 1 else None))
seeds = pd.DataFrame(seed_rows)
seeds.to_csv(os.path.join(OUT, "seeds_val.csv"), index=False)

# ---- bench
bench = pd.read_csv("results/bench_val.csv") if os.path.exists("results/bench_val.csv") else None
if bench is not None:
    keep = ["ckpt", "top1", "params_M", "nonzero_M", "MMACs_dense", "size_MiB", "size_sparse_MiB",
            "lat_b1_ms", "lat_b128_ms", "thr_b128_img_s"]
    bench = bench[keep].copy()
    bench["ckpt"] = bench.ckpt.str.replace("runs/", "").str.replace("/best.pt", "")
    bench.to_csv(os.path.join(OUT, "efficiency_val.csv"), index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(bench.MMACs_dense, bench.top1, s=15)
    for _, r in bench.iterrows():
        ax.annotate(r.ckpt, (r.MMACs_dense, r.top1), fontsize=5)
    ax.set(xlabel="dense MMACs / image", ylabel="val top-1 (%)", title="Accuracy vs compute (validation)")
    ax.grid(alpha=.3)
    figs["eff"] = savefig(fig, "t8_acc_vs_macs.png")


# ---- markdown
def md(df):
    return df.to_markdown(index=False, floatfmt=".2f") if len(df) else "_none yet_"


n_done = int((table.status == "DONE").sum()) if len(table) else 0
L = [f"# Presentation material (auto-generated {time.strftime('%Y-%m-%d %H:%M')})", "",
     "All numbers: **validation split** (5k images held out of the 50k training set). The test set has "
     "not been used. Protocol deviations: see `../DEVIATIONS.md`.", "",
     f"Runs DONE: **{n_done} / {len(table)}** started. Unfinished runs are listed as such, never filled in.", ""]
L += ["## Slide outline", "",
      "1. **Setup**: CIFAR-100, 45k/5k split (seed 42), teacher ResNet-34 (21.3M params), student ResNet-18 "
      "width 32 (2.8M), 200 epochs SGD + cosine, AMP; benchmarks FP32 on RTX 3090 Ti (shared GPU).",
      "2. **Baselines (Task 3)**: teacher vs CE student, curves + accuracy/params/MACs/latency.",
      "3. **Unstructured pruning (Task 4)**: accuracy vs sparsity before/after fine-tune; one-shot vs iterative; "
      "teacher_ft40 control.",
      "4. **Structured pruning (Task 5)**: accuracy vs channels removed, MACs and real latency.",
      "5. **Knowledge distillation (Task 6)**: T x alpha heatmap, selected config, KD vs CE student.",
      "6. **Hybrids (Task 7)**: 7.1 KD-assisted recovery; 7.2 pruning a distilled vs CE student.",
      "7. **Efficiency summary (Section 8)**: accuracy vs MACs / size / latency.",
      "8. **Seeds**: mean ± std over seeds 11/22/33 where finished.",
      "9. **Limitations**: deviations (KD sweep 100 ep, Task 5.3 skipped, shared GPU, AMP).", ""]
L += ["## Figures", ""] + [f"- `{v}`" for v in figs.values() if v] + [""]
if sel:
    L += ["## KD selection (validation, frozen)", "", f"Rule: {sel['rule']}", "",
          f"Selected: **{sel['best_run']}** (T = {sel['T']}, alpha = {sel['alpha']})", "",
          md(pd.DataFrame(sorted(sel["table"].items(), key=lambda x: -x[1]), columns=["run", "best_val_top1"])), ""]
L += ["## Seeds (best val top-1)", "", md(seeds), ""]
if bench is not None:
    L += ["## Efficiency (bench.py, validation, FP32)", "", md(bench), ""]
L += ["## All runs", "", md(table), ""]
open(os.path.join(OUT, "README.md"), "w").write("\n".join(L))
print("wrote", OUT, "| figures:", len([v for v in figs.values() if v]), "| runs done:", n_done)
