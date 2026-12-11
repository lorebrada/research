"""Simulations of the finite stochastic system; writes results/sim_*.json.

  python experiments/exp_sim.py adls      the fixed-length workload of Ao et al. (Section 9)
  python experiments/exp_sim.py sweep     gamma output lengths, CV sweep at three prompt ratios
  python experiments/exp_sim.py traces    the nine production traces, and trace d's two stable controls
  python experiments/exp_sim.py traces40  the three batch traces and the two controls at ten times the memory
  python experiments/exp_sim.py replicate40  trace d and its spread-cap control again, with another seed
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kvstab import simulate as S  # noqa: E402
from kvstab import theory as Th  # noqa: E402

ITERS, BURN = 250_000, 50_000


def run_pair(P, L, M, seed):
    out = {}
    xs = S.fluid_rate(P, L, M)
    for resume in (False, True):
        r = S.run(P, L, M, ITERS, BURN, seed=seed, resume=resume)
        decoded = r["mean_active"]            # every active request decodes one token per iteration
        r["throughput_ratio"] = r["completions_per_iter"] / xs
        r["recompute_per_decoded"] = r["recompute_tokens_per_iter"] / max(decoded, 1e-12)
        out["resume" if resume else "restart"] = r
    out["x_star"] = xs
    return out


def adls():
    res = {}
    for l0, l1 in ((100, 400), (400, 100), (1000, 1000), (50, 2000)):
        N = 200_000
        P, L = np.full(N, l0), np.full(N, l1)
        M = 200_000 if l0 + l1 < 4000 else 400_000
        r = run_pair(P, L, M, seed=1)
        pred = (2 * l0 + l1 + 1) / (2 * (l0 + l1))
        res[f"{l0}/{l1}"] = {"M": M, "predicted_cycle_ratio": pred, **r}
        print(f"fixed {l0}/{l1}: restart {r['restart']['throughput_ratio']:.4f} (cycle {pred:.4f}); "
              f"resume {r['resume']['throughput_ratio']:.4f}, recompute/decoded {r['resume']['recompute_per_decoded']:.3f}",
              flush=True)
    json.dump(res, open(ROOT / "results" / "sim_adls.json", "w"), indent=1)


def gamma_lengths(mean, cv, n, rng):
    if cv == 0:
        return np.full(n, int(mean))
    k = 1 / cv**2
    return np.maximum(1, np.rint(rng.gamma(k, mean / k, n))).astype(np.int64)


def critical_cv(kappa, mean):
    """Smallest CV of a gamma law (mean `mean`) at which the prompt kappa*mean is above threshold."""
    def stable(cv):
        pmf = Th.discretize(stats.gamma(1 / cv**2, scale=cv**2), mean, tail=1e-9)
        return kappa * mean > Th.critical_prompt_fine(Th.OutputLaw(pmf))["critical_prompt"]
    lo, hi = 0.01, 1.0
    if stable(lo):
        return lo
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if stable(mid):
            hi = mid
        else:
            lo = mid
    return hi


def sweep():
    mean = 200
    cvs = [0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0]
    res = {"mean_output": mean, "cvs": cvs, "runs": []}
    for kappa, xstar_target in ((0.25, 4), (1.0, 4), (4.0, 4), (1.0, 40)):
        crit = critical_cv(kappa, mean)
        print(f"kappa={kappa} x*~{xstar_target}: fluid critical CV = {crit:.4f}", flush=True)
        for cv in cvs:
            rows = []
            for seed in (1, 2):
                rng = np.random.default_rng(1000 * seed + int(100 * cv))
                L = gamma_lengths(mean, cv, 300_000, rng)
                P = np.full(len(L), int(round(kappa * mean)))
                g = L * (P + 1.0) + L * (L - 1.0) / 2
                M = int(xstar_target * g.mean())
                rows.append(run_pair(P, L, M, seed))
            agg = {sem: {k: float(np.mean([r[sem][k] for r in rows]))
                         for k in ("throughput_ratio", "recompute_per_decoded", "evictions_per_iter",
                                   "frac_iters_with_eviction", "mean_active")}
                   for sem in ("restart", "resume")}
            res["runs"].append({"kappa": kappa, "x_star_target": xstar_target, "critical_cv": crit, "cv": cv, **agg})
            print(f"  cv={cv:.3f}  restart thr={agg['restart']['throughput_ratio']:.4f}  "
                  f"resume recompute/decoded={agg['resume']['recompute_per_decoded']:.4f}  "
                  f"evictions/iter={agg['restart']['evictions_per_iter']:.3f}", flush=True)
    json.dump(res, open(ROOT / "results" / "sim_sweep.json", "w"), indent=1)


CAP_VARIANTS = ("without capped requests", "cap spread over the last tenth")


def cap_variant(P, L, variant):
    """Trace d's two stable controls: drop the requests that stop at the cap, or spread their lengths
    uniformly over the last tenth of the range (the same draw, seed 5, as experiments/exp_caps.py)."""
    d = int(L.max())
    capped = L == d
    if variant == "without capped requests":
        return P[~capped], L[~capped]
    rng = np.random.default_rng(5)
    spread = L.copy()
    spread[capped] = rng.integers(int(0.9 * d), d + 1, size=int(capped.sum()))
    return P, spread


def slack(P, L, x_star):
    """Expected memory surplus per iteration, x*(E[P]+1), over the typical fluctuation of the memory that
    completions release in an iteration, sqrt(x* E[(P+L)^2]). Small values mean frequent evictions whatever
    the fluid criterion says."""
    P, L = np.asarray(P, dtype=float), np.asarray(L, dtype=float)
    return math.sqrt(x_star) * (P.mean() + 1) / math.sqrt(np.mean((P + L) ** 2))


def traces(folder, xstar=4, names=None, out_name="sim_traces.json", variants=CAP_VARIANTS, seed=3):
    """Each trace resampled with replacement, memory sized for about `xstar` admissions per iteration;
    then trace d's stable controls."""
    from kvstab import traces as T
    cases = [(name, None) for name in (T.TRACES if names is None else names)]
    cases += [("servegen-offline-d", v) for v in variants]
    res = []
    for name, variant in cases:
        P, L = T.load(name, folder)
        if variant:
            P, L = cap_variant(P, L, variant)
        g = L * (P + 1.0) + L * (L - 1.0) / 2
        M = int(max(xstar * g.mean(), 4 * int((P + L).max())))
        t0 = time.time()
        r = run_pair(P, L, M, seed=seed)
        res.append({"name": name, "variant": variant, "seed": seed, "M": M, "x_star": r["x_star"],
                    "slack": slack(P, L, r["x_star"]), **r})
        print(f"{name:24s} {variant or '':32s} M={M:9d} x*={r['x_star']:7.3f}  restart thr={r['restart']['throughput_ratio']:.4f} "
              f"evict/iter={r['restart']['evictions_per_iter']:.3f} | resume thr={r['resume']['throughput_ratio']:.4f} "
              f"recompute/decoded={r['resume']['recompute_per_decoded']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if out_name:
        json.dump(res, open(ROOT / "results" / out_name, "w"), indent=1)
    return res


if __name__ == "__main__":
    os.makedirs(ROOT / "results", exist_ok=True)
    what = sys.argv[1]
    t0 = time.time()
    if what == "adls":
        adls()
    elif what == "sweep":
        sweep()
    elif what == "traces":
        traces(sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "data" / "traces"))
    elif what == "traces40":
        traces(sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "data" / "traces"), xstar=40,
               names=["servegen-offline-d", "servegen-offline-e", "servegen-offline-f"], out_name="sim_traces40.json")
    elif what == "replicate40":
        traces(sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "data" / "traces"), xstar=40,
               names=["servegen-offline-d"], out_name="sim_traces40_seed4.json",
               variants=("cap spread over the last tenth",), seed=4)
    print(f"{time.time() - t0:.0f}s")
