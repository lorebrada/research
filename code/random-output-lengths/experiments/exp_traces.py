"""Apply the stability criterion to public production traces; writes results/traces.json.

For every trace we report
  * the critical mean prompt p* of its empirical output-length law (prompts independent of L),
  * the number of zeros of G in the unit disk for its empirical joint law of (P, L), certified,
  * the cap test: with d = max L, stability requires c_{d-1} < c_0, that is
    E[(P + d) 1{L = d}] < E[P] + 1; a ratio c_{d-1}/c_0 > 1 proves instability.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kvstab import theory as Th  # noqa: E402
from kvstab import traces as T  # noqa: E402


def joint_weights(P: np.ndarray, L: np.ndarray) -> np.ndarray:
    """c_s = E[(P + 1 + s) 1{L > s}], s = 0..max L - 1, for the empirical joint law."""
    d = int(L.max())
    a_by_l = np.bincount(L, weights=(P + 1).astype(float), minlength=d + 1) / len(L)
    s_by_l = np.bincount(L, minlength=d + 1) / len(L)
    A = np.cumsum(a_by_l[::-1])[::-1]       # A[l] = E[(P+1) 1{L >= l}]
    S = np.cumsum(s_by_l[::-1])[::-1]       # S[l] = P(L >= l)
    s = np.arange(d)
    return A[s + 1] + s * S[s + 1]


def fine_grid(law) -> int:
    """FFT size for critical_prompt_fine: 2048 points per unit of the largest length, at most 2^24."""
    return min(1 << max(21, int(math.ceil(math.log2(2048 * law.d)))), 1 << 24)


def p_star_of(pmf: dict) -> tuple:
    """Critical mean prompt and the period (tokens) of its resonance, for an output pmf."""
    law = Th.OutputLaw(pmf)
    if law.g > 1:
        return math.inf, None
    r = Th.critical_prompt_fine(law, n=fine_grid(law))
    return r["critical_prompt"], (2 * math.pi / r["theta"]) if r["theta"] else None


def pmf_of(L: np.ndarray) -> dict:
    vals, cnts = np.unique(L, return_counts=True)
    return {int(v): float(c) / len(L) for v, c in zip(vals, cnts)}


def smooth_pmf(pmf: dict, sigma: float = 2.0) -> dict:
    """Convolve an output pmf with a discrete Gaussian of width sigma tokens (mass below 1 goes to 1).

    This removes the high-frequency part of the characteristic function, which in an empirical
    law of n requests is sampling noise of size about n^(-1/2), and keeps features that are wider
    than a few tokens or that recur at low frequency (modes, and the low harmonics of atoms).
    """
    d = max(pmf)
    w = int(math.ceil(5 * sigma))
    arr = np.zeros(d + 1)
    for l, q in pmf.items():
        arr[l] = q
    k = np.arange(-w, w + 1)
    ker = np.exp(-k ** 2 / (2 * sigma ** 2))
    ker /= ker.sum()
    sm = np.convolve(arr, ker)                 # index i corresponds to length i - w
    lengths = np.arange(len(sm)) - w
    out = {}
    for l, q in zip(lengths, sm):
        if q <= 1e-15:
            continue
        key = int(max(l, 1))
        out[key] = out.get(key, 0.0) + float(q)
    tot = sum(out.values())
    return {k: v / tot for k, v in out.items()}


CORE_WINDOWS = {"servegen-offline-f": (380, 520)}     # the narrow mode of trace f, read off a histogram


def innermost_zero_modulus(c: np.ndarray) -> float:
    """Smallest |w| over the zeros of G in the unit disk, by bisection on the radius of the circle
    on which the certified argument principle is applied (G(r w) has coefficients c_s r^s)."""
    s = np.arange(len(c))
    lo, hi = 0.5, 1.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        z = Th.zeros_in_disk(c * mid ** s)
        if z["certified"] and z["zeros_in_disk"] == 0:
            lo = mid
        else:
            hi = mid
    return hi


def cap_stats(pmf: dict, mean_p: float, mean_p_at_cap: float | None = None) -> dict:
    d = max(pmf)
    alpha = pmf[d]
    pc = mean_p if mean_p_at_cap is None else mean_p_at_cap
    return {"cap": int(d), "cap_share": alpha, "mean_prompt_at_cap": pc,
            "cap_ratio": alpha * (pc + d) / (mean_p + 1),            # c_{d-1} / c_0
            "cap_bound_indep": (alpha * d - 1) / (1 - alpha) if alpha < 1 else math.inf}


def analyse(name: str, P: np.ndarray, L: np.ndarray) -> dict:
    vals, cnts = np.unique(L, return_counts=True)
    order = np.argsort(-cnts)
    pmf = {int(v): float(c) / len(L) for v, c in zip(vals, cnts)}
    law = Th.OutputLaw(pmf)
    t0 = time.time()
    crit = Th.critical_prompt_fine(law, n=fine_grid(law))
    c = joint_weights(P, L)
    joint = Th.zeros_in_disk(c)
    mean_p, mean_l = float(P.mean()), float(L.mean())
    d = int(L.max())
    g = L * (P + 1.0) + L * (L - 1.0) / 2
    out = {
        "name": name, "requests": int(len(L)), "mean_prompt": mean_p, "mean_output": mean_l,
        "cv_output": float(L.std() / mean_l), "max_output": d, "kappa": mean_p / mean_l,
        "top_output_length": int(vals[order[0]]), "top_output_share": float(cnts[order[0]] / len(L)),
        "lattice_span": int(law.g), "critical_prompt": crit["critical_prompt"],
        "critical_theta_times_mean": (crit["theta"] * law.mean / (2 * np.pi)) if crit["theta"] else None,
        "mean_g": float(g.mean()), "joint": joint, "seconds": time.time() - t0,
    }
    out.update(cap_stats(pmf, mean_p, float(P[L == d].mean())))
    out["critical_period"] = (2 * math.pi / crit["theta"]) if crit["theta"] else None
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(L))
    out["critical_prompt_halves"] = [p_star_of(pmf_of(L[idx[: len(L) // 2]]))[0],
                                     p_star_of(pmf_of(L[idx[len(L) // 2:]]))[0]]
    sm = p_star_of(smooth_pmf(pmf)) if law.g == 1 else (math.inf, None)
    out["critical_prompt_smoothed"], out["critical_period_smoothed"] = sm
    out["stable_indep"] = bool(mean_p > crit["critical_prompt"])
    out["stable_joint"] = bool(joint["certified"] and joint["zeros_in_disk"] == 0)
    out["unstable_joint"] = bool((joint["certified"] and joint["zeros_in_disk"] > 0) or out["cap_ratio"] > 1)
    if out["unstable_joint"] and joint["certified"] and joint["zeros_in_disk"]:
        r = innermost_zero_modulus(c)
        out["innermost_zero_modulus"] = r
        out["growth_per_iteration"] = 1 / r
    if name in CORE_WINDOWS:
        a, b = CORE_WINDOWS[name]
        core = (L >= a) & (L <= b)
        out["core"] = {"window": [a, b], "share": float(core.mean()), "mean": float(L[core].mean()),
                       "sd": float(L[core].std()), "mean_prompt": float(P[core].mean())}
    if len(vals) == 1:                      # a single output length: the cycle of Ao et al.
        l0, l1 = mean_p, float(vals[0])
        out["fixed_cycle_ratio_at_mean_prompt"] = (2 * l0 + l1 + 1) / (2 * (l0 + l1))
    return out


def main(folder: str) -> None:
    T.fetch(folder)
    res = []
    for name in T.TRACES:
        P, L = T.load(name, folder)
        r = analyse(name, P, L)
        res.append(r)
        j = r["joint"]
        print(f"{name:24s} n={r['requests']:8d} E[P]={r['mean_prompt']:8.1f} E[L]={r['mean_output']:7.1f} "
              f"CV={r['cv_output']:.3f} p*={r['critical_prompt']:9.2f} cap={r['cap']} share={r['cap_share']:.4f} "
              f"cap ratio={r['cap_ratio']:.3f} zeros(joint)={j['zeros_in_disk']} cert={j['certified']} "
              f"(arcs {j['arcs_refined']}, levels {j['levels']}) period={r['critical_period']} "
              f"halves={r['critical_prompt_halves']} smoothed={r['critical_prompt_smoothed']} ({r['seconds']:.1f}s)",
              flush=True)
    marg = []
    for name in T.MARGINALS:
        for win in ("0", "21600", "43200", "64800"):
            try:
                pin, pout = T.load_marginals(name, folder, win)
            except Exception as exc:  # a window may be missing in a file
                print(name, win, "skipped:", exc)
                continue
            if not pout or not pin:
                print(name, win, "skipped: empty distribution")
                continue
            law = Th.OutputLaw(pout)
            crit = Th.critical_prompt_fine(law, n=fine_grid(law))
            mean_p = sum(k * v for k, v in pin.items())
            r = {"name": name, "window_s": int(win), "mean_prompt": mean_p, "mean_output": law.mean,
                 "cv_output": math.sqrt(law.var) / law.mean, "max_output": law.d, "kappa": mean_p / law.mean,
                 "critical_prompt": crit["critical_prompt"], "stable_indep": bool(mean_p > crit["critical_prompt"]),
                 "support": int(len(law.ls))}
            r.update(cap_stats({int(k): float(v) for k, v in pout.items()}, mean_p))
            r["requests_est"] = int(round(1 / min(pout.values())))
            r["critical_period"] = (2 * math.pi / crit["theta"]) if crit["theta"] else None
            sm = p_star_of(smooth_pmf({int(k): float(v) for k, v in pout.items()}))
            r["critical_prompt_smoothed"], r["critical_period_smoothed"] = sm
            r["stable_smoothed"] = bool(mean_p > sm[0])
            marg.append(r)
            print(f"{name:18s} window {win:>5s} E[P]={mean_p:7.1f} E[L]={law.mean:8.1f} CV={r['cv_output']:.3f} "
                  f"p*={crit['critical_prompt']:9.2f} cap={r['cap']} share={r['cap_share']:.4f} "
                  f"cap bound={r['cap_bound_indep']:.1f} stable={r['stable_indep']} n~{r['requests_est']} "
                  f"period={r['critical_period']} smoothed p*={r['critical_prompt_smoothed']:.2f} "
                  f"stable(smoothed)={r['stable_smoothed']}", flush=True)
    os.makedirs(ROOT / "results", exist_ok=True)
    json.dump({"traces": res, "marginals": marg}, open(ROOT / "results" / "traces.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data" / "traces"))
