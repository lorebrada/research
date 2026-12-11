"""Theorem 5 (jittered output lengths): exact critical prompts against m^3 / (2 pi^2 v).

L = ell + J with a fixed aperiodic integer jitter J, prompts independent of L. For each J and
ell we compute the critical mean prompt from the boundary curve and compare it with the
theorem's leading term; for nine entries the threshold is confirmed by the exact Schur-Cohn test
at the two integer prompts around it. Writes results/jitter.json.
"""

from __future__ import annotations

import json
import math
import sys
from fractions import Fraction as Fr
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kvstab import core as C  # noqa: E402
from kvstab import theory as Th  # noqa: E402

JITTERS = {
    "two consecutive {0,1}, p=1/2": {0: Fr(1, 2), 1: Fr(1, 2)},
    "two consecutive {0,1}, p=1/5": {0: Fr(1, 5), 1: Fr(4, 5)},
    "uniform {-1,0,1}": {-1: Fr(1, 3), 0: Fr(1, 3), 1: Fr(1, 3)},
    "uniform {-2,...,2}": {j: Fr(1, 5) for j in range(-2, 3)},
    "binomial(4,1/2)-2": {j - 2: Fr(math.comb(4, j), 16) for j in range(5)},
    "skewed {0,1,3}": {0: Fr(1, 2), 1: Fr(3, 10), 3: Fr(1, 5)},
}
ELLS = [25, 50, 100, 200, 400, 800]
EXACT = [("two consecutive {0,1}, p=1/2", [25, 50, 100]), ("uniform {-2,...,2}", [25, 50, 100]),
         ("skewed {0,1,3}", [25, 50, 100])]


def moments(J):
    m = sum(j * q for j, q in J.items())
    v = sum(j * j * q for j, q in J.items()) - m * m
    return float(m), float(v)


def exact_stable(J, ell, prompt):
    out = {ell + j: q for j, q in J.items()}
    law = C.Law.constant_prompt(prompt, out)
    return C.schur_cohn_exact(C.char_poly_ascending(C.memory_weights(law)))


def main(exact_ells=None):
    rows = []
    for name, J in JITTERS.items():
        mj, v = moments(J)
        for ell in ELLS:
            law = Th.OutputLaw({ell + j: float(q) for j, q in J.items()})
            r = Th.critical_prompt_fine(law)
            m = law.mean
            formula = m ** 3 / (2 * math.pi ** 2 * v)
            rows.append({"jitter": name, "v": v, "ell": ell, "mean": m, "critical_prompt": r["critical_prompt"],
                         "formula": formula, "ratio": r["critical_prompt"] / formula,
                         "theta_times_mean": r["theta"] * m / (2 * math.pi)})
            print(f"{name:30s} ell={ell:4d} p*={r['critical_prompt']:14.3f} formula={formula:14.3f} "
                  f"ratio={r['critical_prompt'] / formula:.4f} harmonic={r['theta'] * m / (2 * math.pi):.4f}",
                  flush=True)
    checks = []
    for name, ells in EXACT:
        for ell in ells:
            if exact_ells is not None and ell not in exact_ells:
                continue
            p = next(r["critical_prompt"] for r in rows if r["jitter"] == name and r["ell"] == ell)
            lo = math.floor(p)
            ok = (not exact_stable(JITTERS[name], ell, lo)) and exact_stable(JITTERS[name], ell, lo + 1)
            checks.append([name, ell, round(p, 2), lo + 1, bool(ok)])
            print(f"exact check {name} ell={ell}: unstable at {lo}, stable at {lo + 1}: {ok}", flush=True)
    json.dump({"jitter": rows, "jitter_exact_checks": checks}, open(ROOT / "results" / "jitter.json", "w"), indent=1)


if __name__ == "__main__":
    main()
