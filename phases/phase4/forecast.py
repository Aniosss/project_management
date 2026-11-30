"""Reproduce the phase 4 forecast with Python's standard library."""
import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def read_rows(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def run(trials=50_000, seed=345):
    if trials < 1:
        raise ValueError("trials must be positive")
    historical = read_rows("weekly_history.csv")
    work = read_rows("phase5_work.csv")
    counts = [int(row["completed"]) for row in historical]
    capacity = [float(row["hours"]) for row in historical]
    estimates = [tuple(float(row[key]) for key in ("low", "mode", "high")) for row in work]
    if min(counts) < 0 or min(capacity) < 0 or not max(counts) or not max(capacity):
        raise ValueError("weekly history must be nonnegative and include positive observations")
    if any(not 0 < low <= mode <= high for low, mode, high in estimates):
        raise ValueError("invalid triangular estimate")

    def completion_weeks(demand, weekly_values, rng):
        weeks = 0
        while demand > 0:
            weeks += 1
            demand -= rng.choice(weekly_values)
        return weeks

    rng_count, rng_hours = random.Random(seed), random.Random(seed + 1)
    count_hist = Counter(completion_weeks(len(work), counts, rng_count) for _ in range(trials))
    hours_hist = Counter()
    for _ in range(trials):
        demand = sum(rng_hours.triangular(low, high, mode) for low, mode, high in estimates)
        hours_hist[completion_weeks(demand, capacity, rng_hours)] += 1

    def summary(hist):
        weeks = sorted(hist)
        def quantile(p):
            cumulative = 0
            for week in weeks:
                cumulative += hist[week]
                if cumulative >= math.ceil(p * trials):
                    return week
        return {
            "p50": quantile(0.5), "p80": quantile(0.8), "p90": quantile(0.9),
            "histogram": [[week, hist[week]] for week in range(1, max(weeks) + 1)],
        }

    return {
        "trials": trials, "seed": seed, "tasks": len(work),
        "mean_hours": sum(mean(estimate) for estimate in estimates),
        "count": summary(count_hist), "hours": summary(hours_hist),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=345)
    args = parser.parse_args()
    print(json.dumps(run(args.trials, args.seed), indent=2))
