"""Task 1: Calibration & GIL vs. process isolation (Karp-Flatt).

Pure-Python proof-of-work kernel: for every item i a SHA-256 digest of
(machine seed, i) gives a base and an exponent; a hand-written
square-and-multiply modular exponentiation mod the Mersenne prime 2^61-1 is
evaluated, then the residue is sieved against a small-prime table
(prime-gap count). Results are combined order-independently, so the output
digest is identical for any partitioning and any p.

Phases
  1. calibration: find N with T1(N) in [720 s, 900 s] (full serial run)
  2. baseline:   p = 1 serial run of the sweep workload N/4, 3 trials
  3. sweep:      p in {2, 4, 8} x {ThreadPoolExecutor, ProcessPoolExecutor},
                 3 trials each, on N/4 (Apple Silicon: < 8 performance cores)
"""
import os
import sys
import json
import time
import hashlib
import resource
import threading
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

MOD = (1 << 61) - 1
MASK64 = (1 << 64) - 1
T1_LO, T1_HI, T1_TARGET = 720.0, 900.0, 810.0
P_VALUES = [2, 4, 8]
TRIALS = 3
QUICK = os.environ.get("KF_QUICK") == "1"
if QUICK:
    T1_LO, T1_HI, T1_TARGET = 0.5, 3.0, 1.0


def login_name():
    try:
        return os.getlogin()
    except OSError:
        return os.environ.get("USER", "unknown")


def machine_seed():
    return hashlib.sha256(
        f"{os.uname().nodename}:{login_name()}".encode()).hexdigest()


def _small_primes(limit=1000):
    sieve = bytearray([1]) * (limit + 1)
    sieve[0] = sieve[1] = 0
    for i in range(2, int(limit ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = bytearray(len(sieve[i * i::i]))
    return frozenset(i for i in range(limit + 1) if sieve[i])


SMALL_PRIMES = _small_primes()


def rusage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return {"ru_utime": r.ru_utime, "ru_stime": r.ru_stime,
            "ru_maxrss": r.ru_maxrss, "ru_nvcsw": r.ru_nvcsw,
            "ru_nivcsw": r.ru_nivcsw}


def kernel(seed_hex, start, count):
    """Returns (residue_sum mod 2^64, prime_hits, telemetry)."""
    t0 = time.perf_counter_ns()
    th0 = time.thread_time_ns()
    seed = bytes.fromhex(seed_hex)
    sha = hashlib.sha256
    primes = SMALL_PRIMES
    acc = 0
    hits = 0
    for i in range(start, start + count):
        h = sha(seed + i.to_bytes(8, "little")).digest()
        b = int.from_bytes(h[:8], "little") % MOD or 1
        e = int.from_bytes(h[8:16], "little")
        r = 1
        while e:                          # square-and-multiply, pure Python
            if e & 1:
                r = r * b % MOD
            b = b * b % MOD
            e >>= 1
        if r % 1000 in primes:            # prime-gap sieve hit
            hits += 1
        acc = (acc + r) & MASK64
    return acc, hits, {
        "pid": os.getpid(),
        "thread_ident": threading.get_ident(),
        "start": start,
        "count": count,
        "wall_ns": time.perf_counter_ns() - t0,
        "thread_time_ns": time.thread_time_ns() - th0,
        **rusage(),
    }


def digest(acc, hits, n):
    return hashlib.sha256(f"{n}:{acc}:{hits}".encode()).hexdigest()


def parts(n, p):
    return [(k * n // p, (k + 1) * n // p - k * n // p) for k in range(p)]


def run_serial(seed, n):
    pt0 = time.process_time_ns()
    t0 = time.perf_counter_ns()
    acc, hits, tel = kernel(seed, 0, n)
    t1 = time.perf_counter_ns()
    return {
        "executor": "serial", "p": 1, "N": n,
        "Tsetup": 0.0, "Tp": (t1 - t0) / 1e9, "wall_ns": t1 - t0,
        "process_time_ns": time.process_time_ns() - pt0,
        "sha256": digest(acc, hits, n), "prime_hits": hits,
        "worker_pids": [tel["pid"]], "workers": [tel],
    }


def run_pool(kind, seed, n, p):
    pt0 = time.process_time_ns()
    t0 = time.perf_counter_ns()
    Ex = ThreadPoolExecutor if kind == "thread" else ProcessPoolExecutor
    with Ex(max_workers=p) as ex:
        if kind == "process":             # spawn workers before timing work
            warm = [ex.submit(os.getpid) for _ in range(p)]
            [f.result() for f in warm]
        t_setup = time.perf_counter_ns()
        futs = [ex.submit(kernel, seed, s, c) for s, c in parts(n, p)]
        res = [f.result() for f in futs]
    t1 = time.perf_counter_ns()
    acc = 0
    hits = 0
    for a, h, _ in res:
        acc = (acc + a) & MASK64
        hits += h
    tels = [t for _, _, t in res]
    return {
        "executor": kind, "p": p, "N": n,
        "Tsetup": (t_setup - t0) / 1e9, "Tp": (t1 - t0) / 1e9,
        "wall_ns": t1 - t0,
        "process_time_ns": time.process_time_ns() - pt0,
        "sha256": digest(acc, hits, n), "prime_hits": hits,
        "worker_pids": sorted({t["pid"] for t in tels}),
        "workers": tels,
    }


def finish(rec, phase, trial, t1_ref):
    p = rec["p"]
    rec.update({"task": 1, "phase": phase, "trial": trial,
                "parent_pid": os.getpid(), "parent_rusage": rusage(),
                "perf_counter_ns_end": time.perf_counter_ns(),
                "unix_end": time.time(), "T1": t1_ref})
    if t1_ref:
        s = t1_ref / rec["Tp"]
        rec["S"] = s
        rec["E"] = s / p
        rec["e"] = (p * rec["Tp"] - t1_ref) / (t1_ref * (p - 1)) if p > 1 else None
    return rec


def calibrate(seed, log):
    n = 2000 if QUICK else 20000
    while True:                            # quick probes, extrapolate
        r = run_serial(seed, n)
        print(f"Calibration probe: N={n}, {r['Tp']:.2f}s", flush=True)
        if r["Tp"] >= (0.2 if QUICK else 20.0):
            break
        n = int(n * min(10.0, (0.3 if QUICK else 25.0) / r["Tp"]))
    n = int(n * T1_TARGET / r["Tp"])
    while True:                            # full-length verification run
        r = finish(run_serial(seed, n), "calibration", 0, None)
        log.write(json.dumps(r) + "\n")
        log.flush()
        print(f"Calibration: N={n}, T1={r['Tp']:.2f}s "
              f"(target [{T1_LO:.0f}, {T1_HI:.0f}] s)", flush=True)
        if T1_LO <= r["Tp"] <= T1_HI:
            return n
        n = int(n * T1_TARGET / r["Tp"])


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("logs", exist_ok=True)
    seed = machine_seed()
    with open("logs/task1.jsonl", "w") as log:
        n = calibrate(seed, log)
        n_sweep = n // 4
        print(f"Calibration completed: N={n}; sweep workload N/4={n_sweep}",
              flush=True)

        base = []
        for trial in range(1, TRIALS + 1):
            r = run_serial(seed, n_sweep)
            base.append(r["Tp"])
            r = finish(r, "baseline", trial, None)
            r["T1"] = r["Tp"]
            log.write(json.dumps(r) + "\n")
            log.flush()
            print(f"baseline p=1 trial={trial}: T1={r['Tp']:.2f}s "
                  f"sha={r['sha256'][:12]}", flush=True)
        t1 = sum(base) / len(base)

        for kind in ("thread", "process"):
            for p in P_VALUES:
                for trial in range(1, TRIALS + 1):
                    r = finish(run_pool(kind, seed, n_sweep, p), "sweep",
                               trial, t1)
                    log.write(json.dumps(r) + "\n")
                    log.flush()
                    print(f"{kind:7s} p={p} trial={trial}: Tp={r['Tp']:.2f}s "
                          f"S={r['S']:.3f} E={r['E']:.3f} e={r['e']:.4f} "
                          f"sha={r['sha256'][:12]}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
