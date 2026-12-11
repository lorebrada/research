"""Benchmark workloads with uniform output lengths (vllm bench serve --random-range-ratio r).

For input length I and output length O the output lengths are taken uniform on the integers from
floor(O (1 - r)) to floor(O (1 + r)), independent of the prompts, whose mean is I. We find the
smallest range ratio r at which the eviction-free equilibrium is stable, check on a grid that every
larger ratio is stable too, and write results/bench.json. Then, for each setting, the threshold rounded up
to three decimals is checked together with every distinct law up to 0.06 above it, and the laws on the
two sides of the threshold are recorded (they differ by one token at one end of the range).

    python experiments/exp_bench.py              everything
    python experiments/exp_bench.py --ends-only  only the second step, on the existing results/bench.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kvstab import theory as Th  # noqa: E402

CONFIGS = [(1024, 128), (2048, 256), (1024, 1024), (8192, 1024), (1024, 2048), (128, 2048)]


def uniform_law(O: int, r: float) -> dict:
    lo, hi = max(1, math.floor(O * (1 - r))), math.floor(O * (1 + r))
    return {l: 1.0 / (hi - lo + 1) for l in range(lo, hi + 1)}


def p_star(O: int, r: float) -> float:
    law = Th.OutputLaw(uniform_law(O, r))
    if law.g > 1:                      # a single length: unstable at every prompt
        return math.inf
    return Th.critical_prompt_fine(law)["critical_prompt"]


def main():
    rows = []
    grid = [i / 50 for i in range(1, 50)]
    for I, O in CONFIGS:
        ps = [p_star(O, r) for r in grid]
        stable = [I > p for p in ps]
        first = next((i for i, s in enumerate(stable) if s), None)
        if first is None:
            r_star, monotone = None, None
        else:
            monotone = all(stable[first:])
            lo, hi = (grid[first - 1] if first > 0 else 0.0), grid[first]
            for _ in range(16):
                mid = 0.5 * (lo + hi)
                if I > p_star(O, mid):
                    hi = mid
                else:
                    lo = mid
            r_star = hi
        cv_star = r_star / math.sqrt(3) if r_star else None
        kappa = I / O
        rule_r = math.sqrt(3 / (2 * math.pi ** 2 * (kappa + 0.5)))
        row = {"input": I, "output": O, "kappa": kappa, "smallest_stable_range_ratio": r_star,
               "stable_above_on_grid": monotone, "cv_at_threshold": cv_star,
               "rule_range_ratio": rule_r, "fixed_cycle_ratio": (2 * I + O + 1) / (2 * (I + O)),
               "p_star_grid": dict(zip(grid, ps))}
        rows.append(row)
        print(f"{I:5d}/{O:<5d} kappa={kappa:7.3f}  r*={r_star}  CV*={cv_star}  rule r={rule_r:.4f}  "
              f"stable for all larger r on grid: {monotone}  "
              f"fixed-length cycle throughput={row['fixed_cycle_ratio']:.4f}", flush=True)
    json.dump(ends(rows), open(ROOT / "results" / "bench.json", "w"), indent=1)


def ends(rows):
    for row in rows:
        I, O, r_star = row["input"], row["output"], row["smallest_stable_range_ratio"]
        if r_star is None:
            continue
        rc = math.ceil(r_star * 1000) / 1000
        laws, unstable = set(), []
        for k in range(61):
            r = round(rc + k / 1000, 3)
            law = tuple(sorted(uniform_law(O, r)))
            key = (law[0], law[-1])
            if key in laws:
                continue
            laws.add(key)
            if not I > p_star(O, r):
                unstable.append(r)
        # change points of the integer range are multiples of 1/O, far wider than the bisection's resolution
        at, below = uniform_law(O, r_star), uniform_law(O, r_star - 1e-5)
        row.update({"rounded_up_ratio": rc, "laws_checked_from_rounded_up": len(laws),
                    "unstable_from_rounded_up": unstable,
                    "law_at_threshold": [min(at), max(at)], "p_star_at_threshold": p_star(O, r_star),
                    "law_below_threshold": [min(below), max(below)], "p_star_below_threshold": p_star(O, r_star - 1e-5)})
        print(f"{I:5d}/{O:<5d} rounded up {rc:.3f}: {len(laws)} laws up to {rc + 0.06:.3f}, unstable at {unstable}; "
              f"lengths {min(below)}..{max(below)} p*={row['p_star_below_threshold']:.1f}, "
              f"{min(at)}..{max(at)} p*={row['p_star_at_threshold']:.1f}", flush=True)
    return rows


if __name__ == "__main__":
    if "--ends-only" in sys.argv:
        path = ROOT / "results" / "bench.json"
        json.dump(ends(json.load(open(path))), open(path, "w"), indent=1)
    else:
        main()
