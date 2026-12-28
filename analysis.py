"""Section 8 / Task 7.3 analysis tables -> presentation/analysis.md (+ CSVs).

Ratios vs teacher (R_P, R_nz, R_size, S at B=1 and B=128), training GPU-hours per run,
mean ± sample std over seeds, paired per-seed differences for matched comparisons.
Validation always; test only for the frozen selection (results/bench_test.csv), if present.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

OUT = "presentation"
os.makedirs(OUT, exist_ok=True)
SEEDS = (11, 22, 33)


def name(ck):
    return ck.replace("runs/", "").replace("/best.pt", "").replace("/best_full.pt", "")


def load_bench(path):
    if not os.path.exists(path):
        return None
    b = pd.read_csv(path)
    b["run"] = b.ckpt.map(name)
    return b.drop_duplicates("run", keep="last").set_index("run")


val = load_bench("results/bench_val.csv")
test = load_bench("results/bench_test.csv")
t53 = load_bench("results/task53_bench.csv") if os.path.exists("results/task53_bench.csv") else None
if t53 is not None:
    t53v = t53[t53.split == "val"] if "split" in t53 else t53
    val = pd.concat([val, t53v[[c for c in val.columns if c in t53v.columns]]])

# ---- GPU-hours (sum of per-epoch wall time; GPU shared with other jobs -> upper bound)
gh = {}
for m in glob.glob("runs/*/metrics.csv"):
    r = os.path.basename(os.path.dirname(m))
    df = pd.read_csv(m)
    gh[r] = df.time_s.sum() / 3600
gh = pd.Series(gh, name="train_wall_h")

# ---- ratios vs teacher (per seed teacher where available, else s11)
def ratios(b):
    rows = []
    for r, x in b.iterrows():
        s = r.rsplit("_s", 1)[-1]
        t = f"teacher_s{s}" if f"teacher_s{s}" in b.index else "teacher_s11"
        T = b.loc[t]
        rows.append(dict(run=r, top1=x.top1, params_M=x.params_M, nonzero_M=x.nonzero_M, MMACs=x.MMACs_dense,
                         size_MiB=x.size_MiB, R_P=T.params_M / x.params_M, R_nz=T.nonzero_M / x.nonzero_M,
                         R_size=T.size_MiB * 2**20 / (x.size_MiB * 2**20), S_b1=T.lat_b1_ms / x.lat_b1_ms,
                         S_b128=T.lat_b128_ms / x.lat_b128_ms, lat_b1_ms=x.lat_b1_ms, lat_b128_ms=x.lat_b128_ms,
                         thr_img_s=x.thr_b128_img_s, peak_mem_b128_MiB=x.peak_mem_b128_MiB,
                         train_wall_h=gh.get(r, np.nan)))
    return pd.DataFrame(rows).set_index("run")


rv = ratios(val)
rv.round(3).to_csv(f"{OUT}/section8_val.csv")
rt = ratios(test) if test is not None else None
if rt is not None:
    rt.round(3).to_csv(f"{OUT}/section8_test.csv")

# ---- seed stats + paired differences
sel = json.load(open("selection.json"))
KD = f"kd_T{sel['T']}_a{sel['alpha']}"
FAM = ["teacher", "student_ce", KD, "us_os_0.7", "us_os_0.9", "us_it_0.9", "st_0.5", "hy_us70_kd", "hy_st50_kd",
       "teacher_ft40"]
PAIRS = [  # (A, B, question)
    (KD, "student_ce", "KD vs CE student (Task 6)"),
    ("us_it_0.9", "us_os_0.9", "iterative vs one-shot at 90% (Task 4)"),
    ("hy_us70_kd", "us_os_0.7", "7.1 KD vs CE recovery, unstructured 70%"),
    ("hy_st50_kd", "st_0.5", "7.1 KD vs CE recovery, structured 50%"),
    ("us_os_0.7", "teacher_ft40", "unstructured 70% vs dense fine-tune control"),
    ("st_0.5", "teacher_ft40", "structured 50% vs dense fine-tune control"),
    ("teacher_ft40", "teacher", "extra 40-ep optimization on the dense teacher"),
]


def seed_table(b):
    rows = []
    for f in FAM:
        v = [b.top1.get(f"{f}_s{s}", np.nan) for s in SEEDS]
        x = np.array([q for q in v if not np.isnan(q)])
        rows.append(dict(model=f, **{f"s{s}": q for s, q in zip(SEEDS, v)}, n=len(x),
                         mean=x.mean() if len(x) else np.nan, sd=x.std(ddof=1) if len(x) > 1 else np.nan))
    return pd.DataFrame(rows)


def paired(b):
    rows = []
    for A, B, q in PAIRS:
        d = [b.top1.get(f"{A}_s{s}", np.nan) - b.top1.get(f"{B}_s{s}", np.nan) for s in SEEDS]
        x = np.array([v for v in d if not np.isnan(v)])
        rows.append(dict(comparison=q, A=A, B=B, **{f"d_s{s}": v for s, v in zip(SEEDS, d)}, n=len(x),
                         mean_diff=x.mean() if len(x) else np.nan, sd_diff=x.std(ddof=1) if len(x) > 1 else np.nan))
    return pd.DataFrame(rows)


def single(b, pairs):
    rows = []
    for A, B, q in pairs:
        if A in b.index and B in b.index:
            rows.append(dict(comparison=q, A=A, B=B, top1_A=b.top1[A], top1_B=b.top1[B], diff=b.top1[A] - b.top1[B]))
    return pd.DataFrame(rows)


P72 = [("p72_kd_us70_s11", "p72_ce_us70_s11", "7.2 unstructured 70%: distilled vs CE student"),
       ("p72_kd_st50_s11", "p72_ce_st50_s11", "7.2 structured 50%: distilled vs CE student"),
       ("p72_kd_ft40_s11", "p72_ce_ft40_s11", "7.2 unpruned +40 ep controls: distilled vs CE student"),
       ("p72_kd_us70_s11", "p72_kd_ft40_s11", "7.2 distilled student: US70 vs its unpruned control"),
       ("p72_ce_us70_s11", "p72_ce_ft40_s11", "7.2 CE student: US70 vs its unpruned control"),
       ("p72_kd_st50_s11", "p72_kd_ft40_s11", "7.2 distilled student: ST50 vs its unpruned control"),
       ("p72_ce_st50_s11", "p72_ce_ft40_s11", "7.2 CE student: ST50 vs its unpruned control")]
T53 = [("tp_full_mac_st50_s11", "st_0.5_s11", "5.3 dependency-graph (stage outputs too) vs intermediate-only, matched MACs")]


def md(df):
    return df.to_markdown(index=False, floatfmt=".2f", missingval="—") if len(df) else "_none_"


L = ["# Analysis tables (auto-generated)", "",
     "Top-1 from bench.py (FP32 eval; TF32 convolutions are the PyTorch default on this GPU). "
     "Latency measured on a GPU shared with an unrelated job. Training wall-hours = sum of per-epoch "
     "time on a shared GPU (upper bound of GPU-hours; KD includes the teacher forward). Peak training "
     "memory was not logged by train.py and is not reported.", ""]
for split, b in [("validation", val), ("test (frozen selection, evaluated once)", test)]:
    if b is None:
        continue
    st, pr = seed_table(b), paired(b)
    st.to_csv(f"{OUT}/seeds_{split.split()[0]}.csv", index=False)
    pr.to_csv(f"{OUT}/paired_{split.split()[0]}.csv", index=False)
    L += [f"## Seeds 11/22/33, top-1 on {split}: mean ± sample sd", "", md(st), "",
          f"## Paired per-seed differences (A − B, top-1 points), {split}", "", md(pr), ""]
    s1 = single(b, P72 + T53)
    if len(s1):
        L += [f"## Single-seed comparisons (seed 11), {split}", "", md(s1), ""]
cols = ["top1", "params_M", "nonzero_M", "MMACs", "size_MiB", "R_P", "R_nz", "R_size", "S_b1", "S_b128",
        "lat_b1_ms", "lat_b128_ms", "thr_img_s", "train_wall_h"]
L += ["## Section 8 metrics vs teacher (validation, seed 11 runs)", "",
      md(rv[rv.index.str.endswith("_s11")][cols].reset_index()), ""]
if rt is not None:
    L += ["## Section 8 metrics vs teacher (test, frozen selection)", "", md(rt[cols].reset_index()), ""]
L += [f"Total training wall-hours, all runs: {gh.sum():.2f} h", ""]
open(f"{OUT}/analysis.md", "w").write("\n".join(L))
print("wrote presentation/analysis.md; total training wall-h", round(gh.sum(), 2))
