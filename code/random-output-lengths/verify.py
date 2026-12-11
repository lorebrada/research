"""Checks every statement of the paper that code can check; exits with status 1 if any check fails.

    python verify.py           quick mode, for continuous integration (a few minutes)
    python verify.py --full    the sample sizes quoted in the paper; writes results/verify.json

Each check prints PASS or FAIL with the numbers behind it.
"""

from __future__ import annotations

import json
import math
import sys
import time
from fractions import Fraction as Fr
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.special import gamma as Gamma
from scipy.special import roots_genlaguerre

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from kvstab import core as C  # noqa: E402
from kvstab import theory as Th  # noqa: E402

FULL = "--full" in sys.argv
RESULTS: dict = {"mode": "full" if FULL else "quick"}
FAILED: list = []


def report(name: str, ok: bool, **info):
    RESULTS[name] = {"pass": bool(ok), **info}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: " + ", ".join(f"{k}={v}" for k, v in info.items()), flush=True)
    if not ok:
        FAILED.append(name)


def rho_mp(c, dps: int = 60) -> mp.mpf:
    """Spectral radius of F(z) = sum_s c_s z^{d-1-s} in high precision."""
    with mp.workdps(dps):
        coeffs = [mp.mpf(x.numerator) / x.denominator if isinstance(x, Fr) else mp.mpf(x) for x in c]
        if len(coeffs) <= 1:
            return mp.mpf(0)
        roots = mp.polyroots(coeffs, maxsteps=500, extraprec=4 * dps)
        return max(abs(r) for r in roots)


def random_exact_law(rng, dmax=25, kmax=5, pmax=60, independent=False, even=False, span=1):
    if even:
        span = 2
    top = max(2, dmax // span)
    k = int(rng.integers(1, kmax + 1))
    ls = rng.choice(np.arange(1, top + 1), size=min(k, top), replace=False) * span
    ws = rng.integers(1, 10, size=len(ls))
    tot = int(ws.sum())
    if independent:
        p = int(rng.integers(0, pmax + 1))
        return C.Law({(p, int(l)): Fr(int(w), tot) for l, w in zip(ls, ws)})
    ps = rng.integers(0, pmax + 1, size=len(ls))
    return C.Law({(int(p), int(l)): Fr(int(w), tot) for p, l, w in zip(ps, ls, ws)})


# --------------------------------------------------------------------------- checks

def check_examples():
    """Examples 4 and 5 of Ao et al., two-class thresholds, and the (2, 7) remark."""
    def two(l0, a, b):
        return C.Law({(l0, a): Fr(1, 2), (l0, b): Fr(1, 2)})
    r4 = rho_mp(C.memory_weights(two(50, 2, 3)))
    r5 = rho_mp(C.memory_weights(two(50, 2, 4)))
    s4 = C.is_stable(two(50, 2, 3), exact=True)
    s5 = C.is_stable(two(50, 2, 4), exact=True)
    mins = {}
    for a, b in ((2, 3), (3, 5), (2, 5), (2, 7)):
        verdict = [C.is_stable(two(l0, a, b), exact=True) for l0 in range(0, 61)]
        first = verdict.index(True)
        mins[f"{a},{b}"] = first if all(verdict[first:]) else None
    r17 = rho_mp(C.memory_weights(two(17, 2, 7)))
    r18 = rho_mp(C.memory_weights(two(18, 2, 7)))
    ok = (abs(float(r4) - 0.7208) < 5e-5 and abs(float(r5) - 1.0194) < 5e-5 and s4 and not s5
          and mins == {"2,3": 2, "3,5": 10, "2,5": 7, "2,7": 18} and r17 > 1 > r18)
    report("examples", ok, rho_ex4=mp.nstr(r4, 6), rho_ex5=mp.nstr(r5, 6), l0_min=mins,
           rho_27_l0_17=mp.nstr(r17, 11), rho_27_l0_18=mp.nstr(r18, 12))


def check_schur(n, rng):
    """Exact Schur-Cohn test in rational arithmetic against floating-point roots."""
    agree = skipped = 0
    bad = []
    for _ in range(n):
        law = random_exact_law(rng)
        c = C.memory_weights(law)
        z = C.roots_z(c)
        if len(z) and abs(np.max(np.abs(z)) - 1) < 1e-9:
            skipped += 1
            continue
        exact = C.schur_cohn_exact(C.char_poly_ascending(c))
        flt = (len(z) == 0) or bool(np.max(np.abs(z)) < 1)
        if exact == flt:
            agree += 1
        else:
            bad.append(law.pairs)
    report("schur_cohn_vs_roots", not bad, laws=n, agree=agree, skipped_near_circle=skipped,
           disagreements=len(bad))


def check_fluid(n, rng):
    """Theorem 1 against the nonlinear fluid map with LPF eviction."""
    stable_ok = unstable_ok = 0
    bad = 0
    tested = 0
    while tested < n:
        law = random_exact_law(rng, dmax=20, kmax=4, pmax=int(rng.choice([40, 400])))
        law = C.Law({k: float(v) for k, v in law.pairs.items()})
        c = C.memory_weights(law)
        rho = C.spectral_radius(c)
        if abs(rho - 1) <= 0.01:
            continue
        tested += 1
        M = 1e6
        Y0 = C.fluid_perturbed_start(law, M, 1e-4, rng)
        adm, ev, _ = C.fluid_run(law, M, Y0, 4000)
        xs = M / sum(c)
        if rho < 1:
            if ev.sum() == 0 and abs(adm[-1] - xs) / xs < 1e-3:
                stable_ok += 1
            else:
                bad += 1
        else:
            if ev.sum() > 0:
                unstable_ok += 1
            else:
                bad += 1
    report("fluid_map_vs_criterion", bad == 0, laws=n, stable_no_eviction=stable_ok,
           unstable_evicted=unstable_ok, mismatches=bad)


def cm_numerator(q, pi, p, ctx=None):
    """Numerator of G for a mixture of geometric laws, sum_k pi_k (p_k (1 - q_k w) + 1) prod_{j!=k} (1 - q_j w)^2.

    Ascending coefficients; with ctx=mpmath the arithmetic is done in its working precision.
    """
    one = 1.0 if ctx is None else ctx.mpf(1)
    conv = np.convolve if ctx is None else (lambda a, b: [sum(a[i] * b[k - i] for i in range(len(a)) if 0 <= k - i < len(b))
                                                        for k in range(len(a) + len(b) - 1)])
    K = len(q)
    num = [0 * one] * (2 * K)
    for k in range(K):
        qk, pk = q[k] * one, p[k] * one
        term = [pk + one, -pk * qk]
        for j in range(K):
            if j != k:
                qj = q[j] * one
                term = list(conv(term, conv([one, -qj], [one, -qj])))
        num = [num[i] + pi[k] * one * term[i] for i in range(len(term))]
    return num


def check_cm(n, rng):
    """Theorem 3 on random mixtures of geometric laws, independent or component-dependent prompts.

    G is a rational function whose poles 1/q_j lie outside the closed disk, so its zeros there are
    the zeros of the numerator. Roots are found in double precision; any root that double
    precision puts within 5% of the circle is recomputed from a numerator built in 60-digit
    arithmetic, because clustered q_j make the double-precision coefficients ill-conditioned.
    """
    worst = math.inf
    refined = 0
    for _ in range(n):
        K = int(rng.integers(1, 7))
        q = 1 - 10 ** (-rng.uniform(0.3, 3.0, size=K))
        pi = rng.dirichlet(np.ones(K))
        p = np.full(K, rng.uniform(0, 2000)) if rng.random() < 0.5 else rng.uniform(0, 2000, size=K)
        num = np.array(cm_numerator(q, pi, p), dtype=float)
        roots = np.roots(num[::-1])
        m = float(np.min(np.abs(roots))) if len(roots) else math.inf
        if m < 1.05:
            refined += 1
            with mp.workdps(60):
                coeffs = cm_numerator([mp.mpf(x) for x in q], [mp.mpf(x) for x in pi], [mp.mpf(x) for x in p], mp)
                rr = mp.polyroots(coeffs[::-1], maxsteps=2000, extraprec=300)
                m = float(min(abs(r) for r in rr))
        worst = min(worst, m)
    report("completely_monotone_mixtures", worst > 1, mixtures=n, min_zero_modulus=round(worst, 6),
           recomputed_in_60_digits=refined)


def check_power_law():
    """Theorem 3's sector inequality for survival functions (1 + s/beta)^(-alpha)."""
    worst = math.inf
    quad_err = 0.0
    theta = np.concatenate([np.geomspace(1e-3, 0.1, 300), np.linspace(0.1, np.pi, 3000)])
    w = np.exp(1j * theta)
    rot = (1 - w) / np.abs(1 - w)
    for alpha in (2.5, 3.0, 4.0):
        x, wt = roots_genlaguerre(150, alpha - 1)
        wt = wt / Gamma(alpha)
        for beta in (10.0, 100.0):
            q = np.exp(-x / beta)
            qw = np.outer(w, q)
            for pbar in (0.0, 100.0, 1e4):
                G = ((pbar + 1) / (1 - qw) + qw / (1 - qw) ** 2) @ wt
                cosang = (G * rot).real / np.abs(G)
                if not np.all(np.isfinite(cosang)):
                    worst = -math.inf
                else:
                    worst = min(worst, float(np.min(cosang)))
                if alpha == 4.0 and beta == 10.0:
                    s = np.arange(2_000_000, dtype=float)
                    for th in (0.05, 0.7, 2.5):
                        direct = np.sum((pbar + 1 + s) * (1 + s / beta) ** (-alpha) * np.exp(1j * th * s))
                        quad = ((pbar + 1) / (1 - q * np.exp(1j * th)) + q * np.exp(1j * th)
                                / (1 - q * np.exp(1j * th)) ** 2) @ wt
                        quad_err = max(quad_err, abs(direct - quad) / abs(direct))
    report("power_law_tails", worst > 0 and quad_err < 1e-6, laws=18,
           min_cos_of_rotated_G=round(worst, 6), quadrature_vs_series_rel_err=f"{quad_err:.1e}")


def check_even(n, rng):
    """Theorem 4: G(-1) = -E[L]/2 for every law on even lengths, whatever the prompts."""
    bad = 0
    for _ in range(n):
        law = random_exact_law(rng, dmax=30, kmax=5, pmax=500, even=True)
        c = C.memory_weights(law)
        g_minus = sum(x * (-1) ** s for s, x in enumerate(c))
        if g_minus != -law.mean_output() / 2 or C.is_stable(law, exact=True):
            bad += 1
    report("even_lengths", bad == 0, laws=n, violations=bad)


def check_odd_lattice(n, rng):
    """Lattice laws with spans 3, 5 and 7: no stable example at prompts from 0 to 300."""
    stable = []
    for i in range(n):
        g = (3, 5, 7)[i % 3]
        while True:
            law = random_exact_law(rng, dmax=8 * g, kmax=4, pmax=0, independent=True, span=g)
            out = law.output_pmf()
            if math.gcd(*out.keys()) == g:
                break
        for p in (0, 3, 10, 30, 100, 300):
            c = C.memory_weights(C.Law.constant_prompt(p, out))
            rho = C.spectral_radius(c)
            if rho < 1 - 1e-9 or (abs(rho - 1) <= 1e-9 and C.schur_cohn_exact(C.char_poly_ascending(c))):
                stable.append((dict(out), p))
    report("odd_lattices", not stable, laws=n, prompts_per_law=6, stable_found=len(stable))


def check_cap(n, rng):
    """Proposition on the largest length: stable implies c_{d-1} < c_0; c_{d-1} > c_0 implies unstable."""
    bad = above = stable_n = 0
    for _ in range(n):
        law = random_exact_law(rng, dmax=25, kmax=5, pmax=60)
        if law.d < 2:
            continue
        c = C.memory_weights(law)
        st = C.schur_cohn_exact(C.char_poly_ascending(c))
        stable_n += st
        above += c[-1] > c[0]
        if (st and not c[-1] < c[0]) or (c[-1] > c[0] and st):
            bad += 1
    report("cap_condition", bad == 0, laws=n, stable=stable_n, with_c_last_above_c0=above, violations=bad)


def check_crossing(n, rng, pmax=400):
    """The crossing rule against exact stability at every integer prompt, and no stable islands."""
    agree = ties = islands = beyond = 0
    bad = []
    for _ in range(n):
        law = random_exact_law(rng, dmax=40, kmax=5, pmax=0, independent=True)
        out = law.output_pmf()
        ol = Th.OutputLaw({l: float(q) for l, q in out.items()})
        if ol.g > 1:
            continue
        pst = Th.critical_prompt_fine(ol)["critical_prompt"]
        verdict = []
        for p in range(pmax + 1):
            c = C.memory_weights(C.Law.constant_prompt(p, out))
            rho = C.spectral_radius(c)
            verdict.append(rho < 1 if abs(rho - 1) > 1e-9 else C.schur_cohn_exact(C.char_poly_ascending(c)))
        if True not in verdict:
            beyond += 1
            continue
        first = verdict.index(True)
        if not all(verdict[first:]):
            islands += 1
            bad.append(dict(out))
            continue
        predicted = 0 if pst < 0 else math.floor(pst) + 1
        if predicted == first:
            agree += 1
        elif abs(pst - round(pst)) < 1e-6:
            ties += 1
        else:
            bad.append(dict(out))
    report("crossing_rule_and_no_islands", not bad, laws=n, agree=agree, integer_ties=ties,
           islands=islands, threshold_beyond_range=beyond)


def check_jitter():
    """Theorem 5: exact Schur-Cohn confirmation of thresholds in results/jitter.json."""
    import exp_jitter as EJ
    data = json.load(open(ROOT / "results" / "jitter.json"))
    ells = None if FULL else {25}
    bad = []
    count = 0
    for entry in data["jitter_exact_checks"]:
        name, ell, p, smallest = entry[:4]
        if ells is not None and ell not in ells:
            continue
        count += 1
        lo = smallest - 1
        if EJ.exact_stable(EJ.JITTERS[name], ell, lo) or not EJ.exact_stable(EJ.JITTERS[name], ell, lo + 1):
            bad.append((name, ell))
    rows = data["jitter"]
    dev = {e: max(abs(r["ratio"] - 1) for r in rows if r["ell"] == e) for e in (100, 800)}
    harmonic = max(abs(r["theta_times_mean"] - 1) for r in rows)
    report("jitter_threshold", not bad and dev[800] < 0.005 and harmonic < 5e-3, exact_checks=count,
           failures=len(bad), max_dev_ell100=round(dev[100], 4), max_dev_ell800=round(dev[800], 5),
           max_harmonic_offset=f"{harmonic:.1e}")


def check_methods():
    """Two implementations of the critical prompt (refined coarse grid, fine grid) agree."""
    import exp_families as EF
    worst = 0.0
    for fam, a, m in (("gamma", 16, 250), ("gamma", 128, 250), ("lognormal", 0.15, 250),
                      ("weibull", 6, 250), ("uniform", 0.2, 100), ("uniform", 0.5, 100)):
        law = Th.OutputLaw(Th.discretize(EF.dist(fam, a), m))
        a1 = Th.critical_prompt(law)["critical_prompt"]
        a2 = Th.critical_prompt_fine(law)["critical_prompt"]
        worst = max(worst, abs(a1 - a2) / max(1.0, abs(a1)))
    report("two_methods_agree", worst < 1e-4, cases=6, max_rel_diff=f"{worst:.1e}")


def check_zero_counter(n, rng):
    """The certified zero counter against polynomial roots."""
    bad = 0
    for _ in range(n):
        law = random_exact_law(rng, dmax=40, kmax=5, pmax=80)
        c = np.array([float(x) for x in C.memory_weights(law)])
        z = C.roots_z(c)
        if len(z) and np.min(np.abs(np.abs(z) - 1)) < 1e-9:
            continue
        r = Th.zeros_in_disk(c)
        if not r["certified"] or r["zeros_in_disk"] != int(np.sum(np.abs(z) > 1)):
            bad += 1
    report("certified_zero_counter", bad == 0, laws=n, mismatches=bad)


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261211)
    k = 1 if FULL else 0
    check_examples()
    check_schur((300, 3000)[k], rng)
    check_fluid((60, 400)[k], rng)
    check_cm((500, 10000)[k], rng)
    check_power_law()
    check_even((300, 3000)[k], rng)
    check_odd_lattice((150, 1500)[k], rng)
    check_cap((300, 3000)[k], rng)
    check_crossing((40, 500)[k], rng)
    check_jitter()
    check_methods()
    check_zero_counter((100, 1000)[k], rng)
    RESULTS["seconds"] = round(time.time() - t0, 1)
    if FULL:
        json.dump(RESULTS, open(ROOT / "results" / "verify.json", "w"), indent=1)
    print(f"{len(FAILED)} failed: {FAILED}" if FAILED else f"all checks passed ({RESULTS['seconds']} s)")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
