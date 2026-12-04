"""Task 2: Serialization & IPC pipe saturation (Karp-Flatt).

500-step 1-D periodic stencil over a flat bytearray:
    new[i] = (a[i-1] + 3*a[i] + 5*a[i+1] + step) & 0xFF
The domain is split into p contiguous slices. At EVERY step the parent ships
each slice plus its two ghost cells to a worker through Pool.map (pickled
arguments) and receives the new slice back as a pickled return value.
"""
import os
import sys
import json
import time
import random
import hashlib
import resource
from multiprocessing import Pool

STEPS = 500
TARGET_T1 = 300.0
P_VALUES = [1, 2, 4, 8]
TRIALS = 3
QUICK = os.environ.get("KF_QUICK") == "1"


def login_name():
    try:
        return os.getlogin()
    except OSError:
        return os.environ.get("USER", "unknown")


def initial_grid(n):
    seed = hashlib.sha256(
        f"{os.uname().nodename}:{login_name()}:stencil:{n}".encode()).hexdigest()
    rng = random.Random(seed)
    return bytearray(rng.getrandbits(8) for _ in range(n))


def rusage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return {"ru_utime": r.ru_utime, "ru_stime": r.ru_stime,
            "ru_maxrss": r.ru_maxrss, "ru_nvcsw": r.ru_nvcsw,
            "ru_nivcsw": r.ru_nivcsw}


def stencil(src, step):
    """src = left ghost + slice + right ghost; returns new slice."""
    n = len(src) - 2
    out = bytearray(n)
    for i in range(n):
        out[i] = (src[i] + 3 * src[i + 1] + 5 * src[i + 2] + step) & 0xFF
    return out


def ipc_task(args):
    src, step = args                       # pickled in, pickled out
    return bytes(stencil(src, step))


def worker_info(_):
    return {"pid": os.getpid(), "process_time_ns": time.process_time_ns(),
            **rusage()}


def bounds(n, p):
    return [(k * n // p, (k + 1) * n // p) for k in range(p)]


def run(p, n):
    grid = initial_grid(n)
    sl = bounds(n, p)
    pt0 = time.process_time_ns()
    t0 = time.perf_counter_ns()
    pool = Pool(p)
    pids = sorted(set(pool.map(_pid, range(2 * p), chunksize=1)))
    t_setup = time.perf_counter_ns()
    bytes_moved = 0
    for step in range(STEPS):
        jobs = []
        for lo, hi in sl:
            src = bytes((grid[lo - 1],)) + bytes(grid[lo:hi]) + \
                bytes((grid[hi % n],))
            jobs.append((src, step))
            bytes_moved += 2 * (hi - lo) + 2
        out = pool.map(ipc_task, jobs, chunksize=1)
        grid = bytearray().join(out)
    t_par = time.perf_counter_ns()
    sha = hashlib.sha256(grid).hexdigest()
    t1 = time.perf_counter_ns()
    workers = pool.map(worker_info, range(p), chunksize=1)
    pool.close()
    pool.join()
    return {
        "task": 2, "mode": "pool_map_ipc", "p": p, "N": n, "steps": STEPS,
        "Tsetup": (t_setup - t0) / 1e9, "Tparallel": (t_par - t_setup) / 1e9,
        "Treduce": (t1 - t_par) / 1e9, "Tp": (t1 - t0) / 1e9,
        "wall_ns": t1 - t0, "process_time_ns": time.process_time_ns() - pt0,
        "ipc_payload_bytes": bytes_moved, "sha256": sha,
        "parent_pid": os.getpid(), "worker_pids": pids,
        "parent_rusage": rusage(), "workers": workers,
        "unix_end": time.time(),
    }


def _pid(_):
    return os.getpid()


def calibrate():
    if QUICK:
        return 3000
    n = 2000
    while True:
        grid = initial_grid(n + 2)
        t0 = time.perf_counter()
        for s in range(20):
            stencil(grid, s)
        t = (time.perf_counter() - t0) / 20 * STEPS
        print(f"Calibration probe: N={n}, projected T1={t:.1f}s", flush=True)
        if t >= 20.0:
            break
        n = int(n * min(10.0, 25.0 / t))
    return int(n * TARGET_T1 / t)


def add_metrics(rec, t1):
    p = rec["p"]
    rec["T1"] = t1
    rec["S"] = t1 / rec["Tp"]
    rec["E"] = rec["S"] / p
    rec["e"] = (p * rec["Tp"] - t1) / (t1 * (p - 1)) if p > 1 else None


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("logs", exist_ok=True)
    n = calibrate()
    print(f"Calibration completed: N={n} cells, {STEPS} steps", flush=True)
    t1s = []
    base_sha = None
    with open("logs/task2.jsonl", "w") as log:
        for p in P_VALUES:
            for trial in range(1, TRIALS + 1):
                r = run(p, n)
                r["trial"] = trial
                if p == 1:
                    t1s.append(r["Tp"])
                    base_sha = base_sha or r["sha256"]
                add_metrics(r, sum(t1s) / len(t1s))
                r["matches_p1"] = r["sha256"] == base_sha
                log.write(json.dumps(r) + "\n")
                log.flush()
                e = "  -   " if r["e"] is None else f"{r['e']:.4f}"
                print(f"p={p} trial={trial}: Tp={r['Tp']:.2f}s S={r['S']:.3f} "
                      f"E={r['E']:.3f} e={e} sha={r['sha256'][:12]} "
                      f"match={r['matches_p1']}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
