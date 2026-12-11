"""Critical prompt ratios kappa* = p*/E[L] for proportional output-length laws L = round(m X).

X has mean one and is gamma, lognormal, Weibull or uniform. For every law we compute the critical
mean prompt from the boundary curve (theory.critical_prompt_fine) at m = 250 and m = 1000, the
rule of thumb 1/(2 pi^2 CV^2) - 1/2, and, for each family, the coefficient of variation above
which the equilibrium is stable with empty prompts. Writes results/families.json.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import gamma as G

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kvstab import theory as Th  # noqa: E402

TABLE = {
    "gamma": [1, 2, 4, 8, 10, 12, 14, 16, 20, 24, 32, 64, 128, 256],
    "lognormal": [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0],
    "weibull": [1, 1.5, 2, 3, 4, 5, 6, 8, 12],
    "uniform": [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
}
SCALES = [250, 1000]


def dist(family: str, a: float):
    if family == "gamma":
        return stats.gamma(a, scale=1.0 / a)
    if family == "lognormal":
        return stats.lognorm(a, scale=math.exp(-a * a / 2))
    if family == "weibull":
        return stats.weibull_min(a, scale=1.0 / G(1 + 1.0 / a))
    if family == "uniform":
        return stats.uniform(loc=1 - a, scale=2 * a)
    raise ValueError(family)


def cv(family: str, a: float) -> float:
    if family == "gamma":
        return 1 / math.sqrt(a)
    if family == "lognormal":
        return math.sqrt(math.expm1(a * a))
    if family == "weibull":
        return math.sqrt(G(1 + 2 / a) / G(1 + 1 / a) ** 2 - 1)
    return a / math.sqrt(3)


def param_for_cv(family: str, c: float) -> float:
    if family == "gamma":
        return 1 / c ** 2
    if family == "lognormal":
        return math.sqrt(math.log1p(c * c))
    if family == "uniform":
        return c * math.sqrt(3)
    lo, hi = 0.3, 200.0          # Weibull: CV decreases in the shape
    for _ in range(100):
        mid = math.sqrt(lo * hi)
        if cv("weibull", mid) > c:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def kappa_star(family: str, a: float, m: int) -> dict:
    law = Th.OutputLaw(Th.discretize(dist(family, a), m))
    n = None if law.d <= 4096 else 1 << 23
    r = Th.critical_prompt_fine(law, n=n)
    return {"kappa_star": r["critical_prompt"] / law.mean, "p_star": r["critical_prompt"],
            "harmonic": (r["theta"] * law.mean / (2 * math.pi)) if r["theta"] else None,
            "mean": law.mean, "cv_discrete": math.sqrt(law.var) / law.mean, "support_max": law.d}


def main():
    t0 = time.time()
    out = {"table": [], "curves": {}, "cv_broad": {}}
    for family, params in TABLE.items():
        for a in params:
            row = {"family": family, "param": a, "cv": cv(family, a),
                   "rule": 1 / (2 * math.pi ** 2 * cv(family, a) ** 2) - 0.5}
            for m in SCALES:
                row[f"m{m}"] = kappa_star(family, a, m)
            out["table"].append(row)
            print(f"{family:9s} {a:7.3f} CV={row['cv']:.4f}  k*(250)={row['m250']['kappa_star']:9.4f}  "
                  f"k*(1000)={row['m1000']['kappa_star']:9.4f}  harmonic={row['m1000']['harmonic']}  "
                  f"rule={row['rule']:8.4f}  ({time.time()-t0:.0f}s)", flush=True)
    # curves for the phase diagram, at m = 1000
    grid = np.geomspace(0.03, 0.6, 30)
    for family in TABLE:
        pts = []
        for c in grid:
            if family == "uniform" and c > 1 / math.sqrt(3):
                continue
            a = param_for_cv(family, float(c))
            k = kappa_star(family, a, 1000)
            pts.append({"cv": float(c), "param": a, "kappa_star": k["kappa_star"]})
        out["curves"][family] = pts
        print(f"curve {family}: {len(pts)} points ({time.time()-t0:.0f}s)", flush=True)
    # smallest CV above which the law is stable with empty prompts (p* < 0), m = 1000
    for family in TABLE:
        cs = [p["cv"] for p in out["curves"][family]]
        ks = [p["kappa_star"] for p in out["curves"][family]]
        unstable = [c for c, k in zip(cs, ks) if k > 0]
        if not unstable:
            out["cv_broad"][family] = None
            continue
        lo = max(unstable)
        above = [c for c in cs if c > lo]
        if not above:
            out["cv_broad"][family] = {"cv": None, "note": "unstable at kappa = 0 over the whole family"}
            print(f"cv_broad {family}: not reached", flush=True)
            continue
        hi = min(above)
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            if kappa_star(family, param_for_cv(family, mid), 1000)["kappa_star"] > 0:
                lo = mid
            else:
                hi = mid
        later_unstable = [c for c, k in zip(cs, ks) if c > hi and k > 0]
        out["cv_broad"][family] = {"cv": hi, "param": param_for_cv(family, hi),
                                   "monotone_on_grid": not later_unstable}
        print(f"cv_broad {family}: {hi:.4f} (param {param_for_cv(family, hi):.4f})", flush=True)
    json.dump(out, open(ROOT / "results" / "families.json", "w"), indent=1)
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
