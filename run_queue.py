"""Run queue for the compression lab (single shared GPU).

Run inside tmux:  tmux new-window -t lab -n queue '.venv/bin/python run_queue.py'
Safe to restart at any time: DONE runs are skipped, running ones (found via ps) are not
started twice, unfinished ones resume from last.pt (train.py auto-resume).

Tunables live in queue_config.json and are re-read every loop (edit without restarting).
"""
import csv
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
PY = os.path.join(ROOT, ".venv", "bin", "python")
COMMON = ["--amp", "--data-root", "./data", "--out-root", "./runs", "--split-file", "./split_seed42.json"]
FT = ["--epochs", "40", "--lr", "0.01", "--warmup", "0"]
STATE = "queue_state.json"
LOG = "queue.log"
CFG = "queue_config.json"

DEFAULT_CFG = {
    "capacity": 1.0,                  # total GPU share my jobs may use
    "cost": {"teacher": 1.0, "student": 0.34, "kd": 0.5},
    "min_free_mib": 3000,             # do not launch if the GPU has less free memory
    "kd_sweep_epochs": 200,           # deviation cut 2 -> 100
    "kd_T": [1, 2, 4, 8],             # deviation cut 3 -> [2, 4, 8]
    "kd_alpha": [0.25, 0.5, 0.75],    # deviation cut 3 -> [0.5, 0.75]
    "seeds_extra": [22, 33],
    "seed_set": "full",               # deviation cut 4 -> "reduced"
    "pause": False,
    "poll_s": 60,
}


def cfg():
    c = dict(DEFAULT_CFG)
    if os.path.exists(CFG):
        c.update(json.load(open(CFG)))
    else:
        json.dump(c, open(CFG, "w"), indent=2)
    return c


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def load_state():
    return json.load(open(STATE)) if os.path.exists(STATE) else {"attempts": {}, "failed": []}


def save_state(s):
    json.dump(s, open(STATE + ".tmp", "w"), indent=2)
    os.replace(STATE + ".tmp", STATE)


# ---------------------------------------------------------------- run status
def epochs_of(args):
    return int(args[args.index("--epochs") + 1]) if "--epochs" in args else 200


def is_done(name, epochs):
    m, b = f"runs/{name}/metrics.csv", f"runs/{name}/best.pt"
    if not (os.path.exists(m) and os.path.exists(b)):
        return False
    rows = list(csv.reader(open(m)))
    if len(rows) < 2:
        return False
    try:
        return float(rows[-1][0]) == epochs - 1
    except ValueError:
        return False


def running_names():
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    names = set()
    for line in out.splitlines():
        parts = line.split()
        # only real python processes: the tmux server keeps its first command line in argv,
        # which also contains "train.py --name ...", and must not count as a running job
        if (len(parts) > 2 and os.path.basename(parts[0]).startswith("python")
                and parts[1].endswith("train.py") and "--name" in parts):
            names.add(parts[parts.index("--name") + 1])
    return names


def best_val(name):
    """max val_top1 over epoch rows (epoch >= 0; x.5 rows are post-prune evals)."""
    vals = [float(r["val_top1"]) for r in csv.DictReader(open(f"runs/{name}/metrics.csv"))
            if float(r["epoch"]) >= 0 and float(r["epoch"]) == int(float(r["epoch"]))]
    return max(vals)


def gpu_free_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout
        return int(out.split()[0])
    except Exception:
        return 0


# ---------------------------------------------------------------- run list
def TE(s):
    return f"runs/teacher_s{s}/best.pt"


def build_runs(c):
    """Ordered by priority. Each run: name, args, kind (cost class), deps (run names)."""
    R = []

    def add(name, args, kind, deps=()):
        R.append(dict(name=name, args=args, kind=kind, deps=list(deps)))

    # A
    add("teacher_s11", ["--arch", "teacher", "--seed", "11"], "teacher")
    add("student_ce_s11", ["--arch", "student", "--seed", "11"], "student")

    # B (seed 11 core). KD sweep first: students pack, so they fill the GPU efficiently.
    ke = c["kd_sweep_epochs"]
    sfx = "" if ke == 200 else f"_e{ke}"
    sweep = []
    for T in c["kd_T"]:
        for a in c["kd_alpha"]:
            n = f"kd_T{T}_a{a}{sfx}_s11"
            sweep.append(n)
            add(n, ["--arch", "student", "--seed", "11", "--teacher", TE(11), "--T", str(T),
                    "--alpha", str(a)] + (["--epochs", str(ke)] if ke != 200 else []), "kd", ["teacher_s11"])
    add("teacher_ft40_s11", ["--seed", "11", "--init", TE(11)] + FT, "teacher", ["teacher_s11"])
    for s in [0.3, 0.5, 0.7, 0.9, 0.95]:
        add(f"us_os_{s}_s11", ["--seed", "11", "--init", TE(11), "--prune", "unstructured",
                               "--sparsity", str(s)] + FT, "teacher", ["teacher_s11"])
    for s in [0.7, 0.9, 0.95]:
        add(f"us_it_{s}_s11", ["--seed", "11", "--init", TE(11), "--prune", "unstructured",
                               "--sparsity", str(s), "--rounds", "5"] + FT, "teacher", ["teacher_s11"])
    for r in [0.25, 0.5, 0.75]:
        add(f"st_{r}_s11", ["--seed", "11", "--init", TE(11), "--prune", "structured",
                            "--ch-ratio", str(r)] + FT, "teacher", ["teacher_s11"])

    # C: needs the sweep finished (selection.json)
    sel = select_kd(sweep)
    if sel:
        T, a = sel["T"], sel["alpha"]
        kd = ["--teacher", TE(11), "--T", str(T), "--alpha", str(a)]
        add("hy_us70_kd_s11", ["--seed", "11", "--init", TE(11), "--prune", "unstructured",
                               "--sparsity", "0.7"] + kd + FT, "teacher", ["teacher_s11"])
        add("hy_st50_kd_s11", ["--seed", "11", "--init", TE(11), "--prune", "structured",
                               "--ch-ratio", "0.5"] + kd + FT, "teacher", ["teacher_s11"])
        kd_best = f"kd_T{T}_a{a}_s11"   # 200-epoch run (same as sweep run if sweep was at 200)
        if sfx:
            add(kd_best, ["--arch", "student", "--seed", "11"] + kd, "kd", ["teacher_s11"])
        for tag, src in [("kd", kd_best), ("ce", "student_ce_s11")]:
            S = f"runs/{src}/best.pt"
            add(f"p72_{tag}_us70_s11", ["--seed", "11", "--init", S, "--prune", "unstructured",
                                        "--sparsity", "0.7"] + FT, "student", [src])
            add(f"p72_{tag}_st50_s11", ["--seed", "11", "--init", S, "--prune", "structured",
                                        "--ch-ratio", "0.5"] + FT, "student", [src])
            add(f"p72_{tag}_ft40_s11", ["--seed", "11", "--init", S] + FT, "student", [src])

    # D: seed repeats (teachers first, they gate everything else)
    for s in c["seeds_extra"]:
        add(f"teacher_s{s}", ["--arch", "teacher", "--seed", str(s)], "teacher")
        add(f"student_ce_s{s}", ["--arch", "student", "--seed", str(s)], "student")
    for s in c["seeds_extra"]:
        t = f"teacher_s{s}"
        add(f"us_os_0.9_s{s}", ["--seed", str(s), "--init", TE(s), "--prune", "unstructured",
                                "--sparsity", "0.9"] + FT, "teacher", [t])
        add(f"us_it_0.9_s{s}", ["--seed", str(s), "--init", TE(s), "--prune", "unstructured",
                                "--sparsity", "0.9", "--rounds", "5"] + FT, "teacher", [t])
        if sel:
            T, a = sel["T"], sel["alpha"]
            kd = ["--teacher", TE(s), "--T", str(T), "--alpha", str(a)]
            add(f"kd_T{T}_a{a}_s{s}", ["--arch", "student", "--seed", str(s)] + kd, "kd", [t])
            if c["seed_set"] == "full":
                add(f"hy_us70_kd_s{s}", ["--seed", str(s), "--init", TE(s), "--prune", "unstructured",
                                         "--sparsity", "0.7"] + kd + FT, "teacher", [t])
                add(f"hy_st50_kd_s{s}", ["--seed", str(s), "--init", TE(s), "--prune", "structured",
                                         "--ch-ratio", "0.5"] + kd + FT, "teacher", [t])
        if c["seed_set"] == "full":
            add(f"st_0.5_s{s}", ["--seed", str(s), "--init", TE(s), "--prune", "structured",
                                 "--ch-ratio", "0.5"] + FT, "teacher", [t])
            add(f"us_os_0.7_s{s}", ["--seed", str(s), "--init", TE(s), "--prune", "unstructured",
                                    "--sparsity", "0.7"] + FT, "teacher", [t])
            add(f"teacher_ft40_s{s}", ["--seed", str(s), "--init", TE(s)] + FT, "teacher", [t])
    return R


def select_kd(sweep):
    if os.path.exists("selection.json"):
        sel = json.load(open("selection.json"))
        if sorted(sel["runs"]) == sorted(sweep):
            return sel
    if not all(os.path.exists(f"runs/{n}/best.pt") and _done_by_name(n) for n in sweep):
        return None
    table = {n: best_val(n) for n in sweep}
    best = max(table, key=table.get)
    cfgj = json.load(open(f"runs/{best}/config.json")) if os.path.exists(f"runs/{best}/config.json") else {}
    T = cfgj.get("T") or float(best.split("_")[1][1:])
    a = cfgj.get("alpha") or float(best.split("_")[2][1:])
    T = int(T) if float(T).is_integer() else T
    sel = dict(rule="argmax over the KD sweep of best validation top-1 (max val_top1 over epoch rows "
                    "of metrics.csv, = val acc of best.pt); validation split only, no test data",
               runs=sweep, table=table, best_run=best, T=T, alpha=float(a),
               time=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(sel, open("selection.json", "w"), indent=2)
    log(f"SELECTION KD best {best} T={T} alpha={a} val={table[best]:.2f}")
    return sel


_EPOCHS = {}


def _done_by_name(n):
    return is_done(n, _EPOCHS.get(n, 200))


# ---------------------------------------------------------------- bench (phase E)
def bench_pending(runs):
    done_ck = set()
    if os.path.exists("results/bench_val.csv"):
        done_ck = {r["ckpt"] for r in csv.DictReader(open("results/bench_val.csv"))}
    return [f"runs/{r['name']}/best.pt" for r in runs
            if _done_by_name(r["name"]) and f"runs/{r['name']}/best.pt" not in done_ck]


# ---------------------------------------------------------------- main loop
def launch(r, attempt):
    os.makedirs("logs", exist_ok=True)
    cmd = [PY, "train.py", "--name", r["name"]] + r["args"] + COMMON
    lf = open(f"logs/{r['name']}.log", "a")
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    log(f"START {r['name']} gpu=0 attempt={attempt} pid={p.pid} cmd={' '.join(cmd[1:])}")
    return p


def main():
    st = load_state()
    procs = {}          # name -> Popen (only for jobs this process started)
    bench_proc, bench_ck = None, None
    log("queue started")
    while True:
        c = cfg()
        runs = build_runs(c)
        for r in runs:
            _EPOCHS[r["name"]] = epochs_of(r["args"])
        byname = {r["name"]: r for r in runs}

        # reap finished children
        for n, p in list(procs.items()):
            rc = p.poll()
            if rc is None:
                continue
            del procs[n]
            ok = _done_by_name(n)
            log(f"END {n} exit={rc} done={ok}")
            if not ok:
                st["attempts"][n] = st["attempts"].get(n, 0)
                if st["attempts"][n] >= 2:
                    st["failed"].append(n)
                    log(f"FAILED {n} (crashed twice, see logs/{n}.log)")
            save_state(st)
        if bench_proc is not None and bench_proc.poll() is not None:
            log(f"END bench {bench_ck} exit={bench_proc.returncode}")
            if bench_proc.returncode != 0:
                st.setdefault("bench_failed", []).append(bench_ck)
                log(f"FAILED bench {bench_ck}")
                save_state(st)
            bench_proc = None

        running = running_names()
        used = sum(c["cost"][byname[n]["kind"]] for n in running if n in byname)
        all_done = True
        for r in runs:
            n = r["name"]
            if _done_by_name(n) or n in st["failed"]:
                continue
            all_done = False
            if n in running or c["pause"]:
                continue
            if not all(_done_by_name(d) for d in r["deps"]):
                continue
            cost = c["cost"][r["kind"]]
            if used + cost > c["capacity"] + 1e-6:
                continue
            if bench_proc is not None or gpu_free_mib() < c["min_free_mib"]:
                break
            st["attempts"][n] = st["attempts"].get(n, 0) + 1
            if st["attempts"][n] > 2:
                st["failed"].append(n)
                log(f"FAILED {n} (attempts exhausted)")
                save_state(st)
                continue
            save_state(st)
            procs[n] = launch(r, st["attempts"][n])
            running.add(n)
            used += cost
            time.sleep(20)   # let it allocate before the next memory check

        # E: bench one model at a time, only when none of my training jobs run
        if not running and bench_proc is None and not c["pause"]:
            pend = [x for x in bench_pending(runs) if x not in st.get("bench_failed", [])]
            if pend:
                cmd = [PY, "bench.py", "--ckpts", pend[0], "--out", "results/bench_val.csv",
                       "--data-root", "./data", "--split-file", "./split_seed42.json"]
                bench_proc = subprocess.Popen(cmd, stdout=open("logs/bench.log", "a"),
                                              stderr=subprocess.STDOUT, start_new_session=True)
                bench_ck = pend[0]
                log(f"START bench {pend[0]}")
            elif all_done:
                log("queue finished: all runs DONE or failed, all benched")
                return
        time.sleep(c["poll_s"])


if __name__ == "__main__":
    sys.exit(main())
