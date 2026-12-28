"""Learning curves for one or more runs:  python plot_curves.py runs/teacher_s11 runs/student_ce_s11"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

runs = sys.argv[1:]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for r in runs:
    df = pd.read_csv(os.path.join(r, "metrics.csv"))
    df = df[df.epoch == df.epoch.round()]            # drop the pruning-step rows (x.5)
    df = df[df.epoch >= 0]
    name = os.path.basename(r.rstrip("/"))
    ax[0].plot(df.epoch, df.train_loss, label=f"{name} train")
    ax[0].plot(df.epoch, df.val_loss, "--", label=f"{name} val")
    ax[1].plot(df.epoch, df.train_acc, label=f"{name} train")
    ax[1].plot(df.epoch, df.val_top1, "--", label=f"{name} val")
ax[0].set(xlabel="epoch", ylabel="loss", title="Loss")
ax[1].set(xlabel="epoch", ylabel="top-1 accuracy (%)", title="Accuracy")
for a in ax:
    a.grid(alpha=0.3)
    a.legend(fontsize=7)
plt.tight_layout()
os.makedirs("figures", exist_ok=True)
out = "figures/curves_" + "_".join(os.path.basename(r.rstrip("/")) for r in runs) + ".png"
plt.savefig(out, dpi=150)
print("saved", out)
