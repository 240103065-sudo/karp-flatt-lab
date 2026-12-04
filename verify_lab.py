"""Karp-Flatt lab verifier.

- parses logs/task1..4.jsonl
- checks every multi-worker output hash against its p = 1 baseline hash
  (and Task 3 against Task 2 bit-for-bit)
- gates total recorded wall-clock execution >= 7000 s
- prints a unified ASCII table of T1, Tp, S(p), E(p), e(p)
"""
import os
import sys
import json

LOGS = {1: "logs/task1.jsonl", 2: "logs/task2.jsonl",
        3: "logs/task3.jsonl", 4: "logs/task4.jsonl"}
MIN_TOTAL = 7000.0
REQUIRED = ["p", "Tp", "wall_ns", "process_time_ns", "sha256", "worker_pids"]


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def mean(xs):
    return sum(xs) / len(xs)


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    errors = []
    data = {}
    for t, path in LOGS.items():
        if not os.path.exists(path):
            errors.append(f"missing {path}")
            continue
        data[t] = load(path)
        for i, r in enumerate(data[t], 1):
            miss = [k for k in REQUIRED if k not in r]
            if miss:
                errors.append(f"{path} record {i}: missing {miss}")
            ru = r.get("parent_rusage", {})
            if "ru_nvcsw" not in ru or "ru_nivcsw" not in ru:
                errors.append(f"{path} record {i}: no context-switch telemetry")

    rows = []
    checks = []

    if 1 in data:
        recs = [r for r in data[1] if r.get("phase") != "calibration"]
        base = [r for r in recs if r["phase"] == "baseline"]
        bsha = base[0]["sha256"]
        t1 = mean([r["Tp"] for r in base])
        rows.append(("T1-serial", 1, "-", t1, t1, 1.0, 1.0, None, len(base)))
        for kind in ("thread", "process"):
            for p in (2, 4, 8):
                rs = [r for r in recs if r.get("executor") == kind and r["p"] == p]
                if not rs:
                    errors.append(f"task1: no {kind} runs for p={p}")
                    continue
                tp = mean([r["Tp"] for r in rs])
                s = t1 / tp
                rows.append((f"T1-{kind}", p, "-", t1, tp, s, s / p,
                             (p * tp - t1) / (t1 * (p - 1)), len(rs)))
        bad = [r for r in recs if r["sha256"] != bsha]
        checks.append(f"Task 1: {len(recs) - len(bad)}/{len(recs)} runs match "
                      f"p=1 hash {bsha[:12]}")
        if bad:
            errors.append(f"task1: {len(bad)} hash mismatches")

    for t in (2, 3):
        if t not in data:
            continue
        recs = data[t]
        base = [r for r in recs if r["p"] == 1]
        bsha = base[0]["sha256"]
        t1 = mean([r["Tp"] for r in base])
        name = "T2-ipc" if t == 2 else "T3-shm"
        for p in (1, 2, 4, 8):
            rs = [r for r in recs if r["p"] == p]
            if not rs:
                errors.append(f"task{t}: no runs for p={p}")
                continue
            tp = mean([r["Tp"] for r in rs])
            s = t1 / tp
            e = (p * tp - t1) / (t1 * (p - 1)) if p > 1 else None
            rows.append((name, p, "-", t1, tp, s, s / p, e, len(rs)))
        bad = [r for r in recs if r["sha256"] != bsha]
        checks.append(f"Task {t}: {len(recs) - len(bad)}/{len(recs)} runs match "
                      f"p=1 hash {bsha[:12]}")
        if bad:
            errors.append(f"task{t}: {len(bad)} hash mismatches")
    if 2 in data and 3 in data:
        same = data[2][0]["sha256"] == data[3][0]["sha256"]
        checks.append(f"Task 3 vs Task 2 final grid: "
                      f"{'bit-for-bit MATCH' if same else 'MISMATCH'}")
        if not same:
            errors.append("task3 grid hash differs from task2")

    if 4 in data:
        recs = data[4]
        base = [r for r in recs if r["p"] == 1][0]
        t1 = base["Tp"]
        rows.append(("T4", 1, "single", t1, t1, 1.0, 1.0, None, 1))
        for r in recs:
            if r["p"] == 1:
                continue
            p = r["p"]
            s = t1 / r["Tp"]
            rows.append(("T4", p, f"{r['chunking']}({r['chunksize']})", t1,
                         r["Tp"], s, s / p,
                         (p * r["Tp"] - t1) / (t1 * (p - 1)), 1))
        bad = [r for r in recs if r["sha256"] != base["sha256"]]
        checks.append(f"Task 4: {len(recs) - len(bad)}/{len(recs)} runs match "
                      f"p=1 hash {base['sha256'][:12]}")
        if bad:
            errors.append(f"task4: {len(bad)} hash mismatches")

    total = sum(r["wall_ns"] for recs in data.values() for r in recs) / 1e9

    widths = (11, 2, 14, 8, 8, 7, 7, 8, 4)
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    fmt = ("| {:<11} | {:>2} | {:<14} | {:>8} | {:>8} | {:>7} | {:>7} "
           "| {:>8} | {:>4} |")
    print("KARP-FLATT LAB - VERIFICATION SUMMARY")
    print(sep)
    print(fmt.format("Experiment", "p", "chunking", "T1 [s]", "Tp [s]",
                     "S(p)", "E(p)", "e(p)", "runs"))
    print(sep)
    last = None
    for name, p, ch, t1, tp, s, e_, kf, n in rows:
        if last and name.split("-")[0] != last.split("-")[0]:
            print(sep)
        last = name
        print(fmt.format(name, p, ch, f"{t1:.2f}", f"{tp:.2f}", f"{s:.3f}",
                         f"{e_:.3f}", "-" if kf is None else f"{kf:.4f}", n))
    print(sep)
    print()
    print("Output hash verification:")
    for c in checks:
        print("  " + c)
    print()
    print(f"Total recorded wall-clock execution: {total:.1f} s "
          f"({total / 60:.1f} min)  [gate >= {MIN_TOTAL:.0f} s]")
    if total < MIN_TOTAL:
        errors.append(f"total runtime {total:.1f}s < {MIN_TOTAL:.0f}s")
    print()
    if errors:
        print("VERIFICATION FAILED:")
        for e in errors:
            print("  -", e)
        return 1
    print("VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
