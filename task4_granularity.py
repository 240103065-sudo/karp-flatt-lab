"""Task 4: Skewed (heavy-tailed) workload & chunksize granularity.

M tasks = M pixel rows of an escape-time (Mandelbrot) image over an
asymmetric region of the complex plane. Rows are ordered from the cheap
outer edge towards the expensive interior, so per-row cost is heavy-tailed
and concentrated at the end -> contiguous static blocks create stragglers.

Runs (10 timed trials):
  p = 1 baseline (single chunk)                       x 1
  p in {2, 4, 8} x chunksize in {M//p, M//(8p), 1}    x 9
Every run's output hash must equal the p = 1 hash.
"""
import os
import sys
import json
import time
import hashlib
import resource
from multiprocessing import Pool

M = 1024                     # number of tasks (rows)
MAX_ITER = 1500
RE_MIN, RE_MAX = -2.1, 0.7   # asymmetric region
IM_TOP, IM_BOT = 1.35, 0.0   # top (cheap) -> real axis (expensive)
TARGET_T1 = 240.0
QUICK = os.environ.get("KF_QUICK") == "1"


def rusage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return {"ru_utime": r.ru_utime, "ru_stime": r.ru_stime,
            "ru_maxrss": r.ru_maxrss, "ru_nvcsw": r.ru_nvcsw,
            "ru_nivcsw": r.ru_nivcsw}


def row_cost(args):
    """Escape-time iteration counts for one row; returns (row, sum, digest)."""
    row, width, m = args
    ci = IM_TOP + (IM_BOT - IM_TOP) * row / (m - 1)
    dx = (RE_MAX - RE_MIN) / width
    total = 0
    h = hashlib.sha256()
    for k in range(width):
        cr = RE_MIN + k * dx
        zr = zi = 0.0
        it = 0
        while it < MAX_ITER:
            zr2 = zr * zr
            zi2 = zi * zi
            if zr2 + zi2 > 4.0:
                break
            zi = 2.0 * zr * zi + ci
            zr = zr2 - zi2 + cr
            it += 1
        total += it
        h.update(it.to_bytes(2, "little"))
    return row, total, h.hexdigest(), os.getpid()


def _pid(_):
    return os.getpid()


def worker_info(_):
    return {"pid": os.getpid(), "process_time_ns": time.process_time_ns(),
            **rusage()}


def run(p, width, chunksize, label):
    pt0 = time.process_time_ns()
    t0 = time.perf_counter_ns()
    pool = Pool(p)
    pids = sorted(set(pool.map(_pid, range(2 * p), chunksize=1)))
    t_setup = time.perf_counter_ns()
    out = pool.map(row_cost, [(r, width, M) for r in range(M)],
                   chunksize=chunksize)
    t_par = time.perf_counter_ns()
    h = hashlib.sha256()
    iters = 0
    per_pid = {}
    for row, total, d, pid in out:
        h.update(d.encode())
        iters += total
        per_pid[pid] = per_pid.get(pid, 0) + total
    sha = h.hexdigest()
    t1 = time.perf_counter_ns()
    workers = pool.map(worker_info, range(p), chunksize=1)
    pool.close()
    pool.join()
    loads = sorted(per_pid.values())
    return {
        "task": 4, "p": p, "M": M, "width": width, "max_iter": MAX_ITER,
        "chunking": label, "chunksize": chunksize,
        "Tsetup": (t_setup - t0) / 1e9, "Tparallel": (t_par - t_setup) / 1e9,
        "Treduce": (t1 - t_par) / 1e9, "Tp": (t1 - t0) / 1e9,
        "wall_ns": t1 - t0, "process_time_ns": time.process_time_ns() - pt0,
        "total_iterations": iters,
        "load_imbalance": (loads[-1] / (iters / p)) if iters else None,
        "iterations_per_worker": loads,
        "sha256": sha, "parent_pid": os.getpid(), "worker_pids": pids,
        "parent_rusage": rusage(), "workers": workers,
        "unix_end": time.time(),
    }


def calibrate():
    if QUICK:
        return 24
    width = 16
    while True:
        t0 = time.perf_counter()
        for r in range(M):
            row_cost((r, width, M))
        t = time.perf_counter() - t0
        print(f"Calibration probe: width={width}, T1={t:.2f}s", flush=True)
        if t >= 15.0:
            break
        width = int(width * min(8.0, 18.0 / t))
    return max(8, int(width * TARGET_T1 / t))


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("logs", exist_ok=True)
    width = calibrate()
    print(f"Calibration completed: M={M} rows x width={width}, "
          f"max_iter={MAX_ITER}", flush=True)
    with open("logs/task4.jsonl", "w") as log:
        base = run(1, width, M, "single")
        base.update(trial=1, T1=base["Tp"], S=1.0, E=1.0, e=None,
                    matches_p1=True)
        log.write(json.dumps(base) + "\n")
        log.flush()
        t1 = base["Tp"]
        print(f"p=1 baseline: T1={t1:.2f}s sha={base['sha256'][:12]}",
              flush=True)
        for p in (2, 4, 8):
            for label, cs in (("static", M // p), ("medium", M // (8 * p)),
                              ("dynamic", 1)):
                r = run(p, width, cs, label)
                r["trial"] = 1
                r["T1"] = t1
                r["S"] = t1 / r["Tp"]
                r["E"] = r["S"] / p
                r["e"] = (p * r["Tp"] - t1) / (t1 * (p - 1))
                r["matches_p1"] = r["sha256"] == base["sha256"]
                log.write(json.dumps(r) + "\n")
                log.flush()
                print(f"p={p} {label:7s} chunksize={cs:4d}: Tp={r['Tp']:.2f}s "
                      f"S={r['S']:.3f} E={r['E']:.3f} e={r['e']:.4f} "
                      f"imbalance={r['load_imbalance']:.2f} "
                      f"match={r['matches_p1']}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
