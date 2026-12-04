"""Task 3: Zero-copy SharedMemory + Barrier refactor of Task 2.

Same 500-step periodic stencil and the same N and initial grid as Task 2
(N is read from logs/task2.jsonl). Workers attach to one pre-allocated
SharedMemory block holding two buffers A and B: read from the current
buffer, write own slice into the other, synchronize with
multiprocessing.Barrier(p), swap. The final grid's SHA-256 must equal
Task 2's bit-for-bit for every p.
"""
import os
import sys
import json
import time
import random
import hashlib
import resource
from multiprocessing import Process, Barrier, Queue
from multiprocessing import shared_memory

STEPS = 500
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
    """Identical arithmetic to Task 2."""
    n = len(src) - 2
    out = bytearray(n)
    for i in range(n):
        out[i] = (src[i] + 3 * src[i + 1] + 5 * src[i + 2] + step) & 0xFF
    return out


def shm_worker(wid, n, name, lo, hi, start_barrier, barrier, q):
    shm = shared_memory.SharedMemory(name=name)
    buf = shm.buf
    bufs = (buf[0:n], buf[n:2 * n])        # A, B views (zero-copy)
    pt0 = time.process_time_ns()
    t_wait = 0
    start_barrier.wait()
    for step in range(STEPS):
        cur = bufs[step & 1]
        nxt = bufs[(step + 1) & 1]
        src = bytes((cur[lo - 1 if lo else n - 1],)) + bytes(cur[lo:hi]) + \
            bytes((cur[hi % n],))
        nxt[lo:hi] = stencil(src, step)
        tw = time.perf_counter_ns()
        barrier.wait()                      # all writes to nxt complete
        t_wait += time.perf_counter_ns() - tw
    q.put({"worker_id": wid, "pid": os.getpid(), "lo": lo, "hi": hi,
           "barrier_wait_s": t_wait / 1e9,
           "process_time_ns": time.process_time_ns() - pt0, **rusage()})
    del cur, nxt, bufs
    buf.release()
    shm.close()


def run(p, n):
    grid = initial_grid(n)
    pt0 = time.process_time_ns()
    t0 = time.perf_counter_ns()
    shm = shared_memory.SharedMemory(create=True, size=2 * n)
    shm.buf[0:n] = grid
    start_barrier = Barrier(p + 1)
    barrier = Barrier(p)
    q = Queue()
    procs = [Process(target=shm_worker,
                     args=(w, n, shm.name, w * n // p, (w + 1) * n // p,
                           start_barrier, barrier, q))
             for w in range(p)]
    for pr in procs:
        pr.start()
    start_barrier.wait()
    t_setup = time.perf_counter_ns()
    workers = [q.get() for _ in procs]
    for pr in procs:
        pr.join()
    t_par = time.perf_counter_ns()
    final = bytes(shm.buf[(STEPS & 1) * n:(STEPS & 1) * n + n])
    sha = hashlib.sha256(final).hexdigest()
    t1 = time.perf_counter_ns()
    shm.close()
    shm.unlink()
    workers.sort(key=lambda w: w["worker_id"])
    return {
        "task": 3, "mode": "shared_memory_barrier", "p": p, "N": n,
        "steps": STEPS,
        "Tsetup": (t_setup - t0) / 1e9, "Tparallel": (t_par - t_setup) / 1e9,
        "Treduce": (t1 - t_par) / 1e9, "Tp": (t1 - t0) / 1e9,
        "wall_ns": t1 - t0, "process_time_ns": time.process_time_ns() - pt0,
        "max_barrier_wait_s": max(w["barrier_wait_s"] for w in workers),
        "sha256": sha, "parent_pid": os.getpid(),
        "worker_pids": [w["pid"] for w in workers],
        "parent_rusage": rusage(), "workers": workers,
        "unix_end": time.time(),
    }


def task2_reference():
    ref = {}
    n = None
    with open("logs/task2.jsonl") as f:
        for line in f:
            r = json.loads(line)
            n = r["N"]
            ref.setdefault(r["p"], r["sha256"])
            ref.setdefault(("e", r["p"]), []).append(r["e"])
    return n, ref


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    n, ref = task2_reference()
    print(f"Using Task 2 domain: N={n} cells, {STEPS} steps", flush=True)
    t1s = []
    with open("logs/task3.jsonl", "w") as log:
        for p in P_VALUES:
            for trial in range(1, TRIALS + 1):
                r = run(p, n)
                r["trial"] = trial
                if p == 1:
                    t1s.append(r["Tp"])
                t1 = sum(t1s) / len(t1s)
                r["T1"] = t1
                r["S"] = t1 / r["Tp"]
                r["E"] = r["S"] / p
                r["e"] = (p * r["Tp"] - t1) / (t1 * (p - 1)) if p > 1 else None
                r["task2_sha256"] = ref.get(p)
                r["matches_task2"] = r["sha256"] == ref.get(p)
                log.write(json.dumps(r) + "\n")
                log.flush()
                e = "  -   " if r["e"] is None else f"{r['e']:.4f}"
                print(f"p={p} trial={trial}: Tp={r['Tp']:.2f}s S={r['S']:.3f} "
                      f"E={r['E']:.3f} e={e} barrier_wait="
                      f"{r['max_barrier_wait_s']:.2f}s "
                      f"match_task2={r['matches_task2']}", flush=True)

    print("\ne(p) comparison  Task 2 (Pool.map IPC)  vs  Task 3 (SharedMemory)")
    with open("logs/task3.jsonl") as f:
        t3 = [json.loads(l) for l in f]
    for p in P_VALUES[1:]:
        e2 = [x for x in ref[("e", p)] if x is not None]
        e3 = [r["e"] for r in t3 if r["p"] == p]
        print(f"  p={p}:  e_ipc={sum(e2) / len(e2):.4f}   "
              f"e_shm={sum(e3) / len(e3):.4f}", flush=True)
    ok = all(r["matches_task2"] for r in t3)
    print("All Task 3 hashes match Task 2:", ok, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
