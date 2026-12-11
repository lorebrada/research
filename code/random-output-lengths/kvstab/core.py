"""The eviction-free equilibrium of greedy KV-cache admission with random lengths.

Model (Ao, Dong, Luo and Simchi-Levi, arXiv:2606.15555, Section 2, with random lengths):
a request with prompt length P and output length L occupies P + 1 + j tokens of KV-cache
memory at decoding stage j = 0, ..., L - 1. In the saturated fluid model the server admits
new requests until memory is full, and requests are i.i.d. draws from a joint law of (P, L)
that the scheduler does not see. A cohort admitted s iterations ago then holds memory
c_s per unit of admitted mass, where

    c_s = E[(P + 1 + s) 1{L > s}],   s = 0, 1, 2, ...

and the eviction-free admission sequence a_n satisfies sum_s c_s a_{n-s} = M.

Everything here is exact when the inputs are Fractions, and floating point otherwise.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np

Number = (int, float, Fraction)


# ---------------------------------------------------------------------------
# Laws
# ---------------------------------------------------------------------------

class Law:
    """A joint law of (prompt P, output L) with finite support.

    pairs maps (p, l) -> probability, with integers p >= 0 and l >= 1.
    Probabilities may be Fractions (exact) or floats.
    """

    def __init__(self, pairs: Mapping[Tuple[int, int], object]):
        clean = {}
        for (p, l), q in pairs.items():
            if q == 0:
                continue
            if p < 0 or l < 1:
                raise ValueError(f"bad support point {(p, l)}")
            clean[(int(p), int(l))] = clean.get((int(p), int(l)), 0) + q
        total = sum(clean.values())
        if isinstance(total, float):
            if abs(total - 1.0) > 1e-9:
                raise ValueError(f"probabilities sum to {total}")
        elif total != 1:
            raise ValueError(f"probabilities sum to {total}")
        self.pairs = clean
        self.d = max(l for (_, l) in clean)

    # constructors ---------------------------------------------------------
    @classmethod
    def independent(cls, prompt: Mapping[int, object], output: Mapping[int, object]) -> "Law":
        return cls({(p, l): qp * ql for p, qp in prompt.items() for l, ql in output.items()})

    @classmethod
    def constant_prompt(cls, p0: int, output: Mapping[int, object]) -> "Law":
        return cls({(p0, l): q for l, q in output.items()})

    @classmethod
    def from_samples(cls, prompts: Iterable[int], outputs: Iterable[int]) -> "Law":
        """Empirical joint law of observed (prompt, output) pairs, exact weights 1/n."""
        counts: Dict[Tuple[int, int], int] = {}
        n = 0
        for p, l in zip(prompts, outputs):
            counts[(int(p), int(l))] = counts.get((int(p), int(l)), 0) + 1
            n += 1
        return cls({k: Fraction(v, n) for k, v in counts.items()})

    # moments ----------------------------------------------------------------
    def output_pmf(self) -> Dict[int, object]:
        pmf: Dict[int, object] = {}
        for (_, l), q in self.pairs.items():
            pmf[l] = pmf.get(l, 0) + q
        return pmf

    def mean(self, f) -> object:
        return sum(q * f(p, l) for (p, l), q in self.pairs.items())

    def mean_prompt(self):
        return self.mean(lambda p, l: p)

    def mean_output(self):
        return self.mean(lambda p, l: l)

    def lifetime_memory(self):
        """E[g] with g = sum_{j<L} (P + 1 + j) = L (P + 1) + L (L - 1) / 2."""
        return sum(memory_weights(self))

    def cv_output(self) -> float:
        m = float(self.mean_output())
        v = float(self.mean(lambda p, l: l * l)) - m * m
        return float(np.sqrt(max(v, 0.0)) / m)


def law_output_only(output: Mapping[int, object], p0: int = 0) -> Law:
    return Law.constant_prompt(p0, output)


# ---------------------------------------------------------------------------
# Memory weights and the characteristic polynomial
# ---------------------------------------------------------------------------

def memory_weights(law: Law) -> list:
    """c_s = E[(P + 1 + s) 1{L > s}] for s = 0, ..., d - 1 (exact if the law is exact)."""
    d = law.d
    # A_s = E[(P+1) 1{L>s}],  S_s = P(L > s); build from the output-length "tail" sums
    a_by_l: Dict[int, object] = {}
    s_by_l: Dict[int, object] = {}
    for (p, l), q in law.pairs.items():
        a_by_l[l] = a_by_l.get(l, 0) + q * (p + 1)
        s_by_l[l] = s_by_l.get(l, 0) + q
    c = [0] * d
    A = 0
    S = 0
    for s in range(d - 1, -1, -1):          # running sums over l > s
        A = A + a_by_l.get(s + 1, 0)
        S = S + s_by_l.get(s + 1, 0)
        c[s] = A + s * S
    return c


def equilibrium_admission(law: Law, M) -> object:
    """x* = M / E[g]: admissions (and completions) per iteration at the eviction-free point."""
    return M / sum(memory_weights(law))


def char_poly_ascending(c: Sequence) -> list:
    """Coefficients of F(z) = sum_s c_s z^{d-1-s} in ascending powers of z."""
    return list(reversed(list(c)))


# ---------------------------------------------------------------------------
# Stability tests
# ---------------------------------------------------------------------------

def schur_cohn_exact(asc: Sequence[Fraction]) -> bool:
    """True iff every root of sum_k asc[k] z^k lies strictly inside the unit disk.

    Cohn's theorem: p is Schur stable iff |a_0| < |a_n| and the reduced polynomial
    (a_n p(z) - a_0 p*(z)) / z is Schur stable, p*(z) = z^n p(1/z) for real coefficients.
    Exact for rational input. Boundary cases (a root on the circle) return False.
    """
    a = [Fraction(x) for x in asc]
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    while len(a) > 1:
        n = len(a) - 1
        a0, an = a[0], a[n]
        if abs(a0) >= abs(an):
            return False
        # q_k = an * a_{k+1} - a0 * a_{n-1-k}, k = 0..n-1
        b = [an * a[k + 1] - a0 * a[n - 1 - k] for k in range(n)]
        # normalise to keep integers small: divide by the gcd-like scale (exact)
        scale = max(abs(x) for x in b)
        a = [x / scale for x in b]
    return True


def roots_z(c: Sequence) -> np.ndarray:
    """Roots of F(z) = sum_s c_s z^{d-1-s} (eigenvalues of the companion matrix)."""
    cf = np.array([float(x) for x in c], dtype=float)
    if len(cf) <= 1:
        return np.array([], dtype=complex)
    return np.roots(cf)


def spectral_radius(c: Sequence) -> float:
    r = roots_z(c)
    return float(np.max(np.abs(r))) if len(r) else 0.0


def is_stable(law: Law, exact: bool | None = None) -> bool:
    """Local asymptotic stability of the eviction-free equilibrium (Theorem 1)."""
    c = memory_weights(law)
    if exact is None:
        exact = all(isinstance(x, (int, Fraction)) for x in c) and len(c) <= 80
    if exact:
        return schur_cohn_exact(char_poly_ascending(c))
    return spectral_radius(c) < 1.0


# ---------------------------------------------------------------------------
# Generating functions on the unit circle
# ---------------------------------------------------------------------------

def G_on_circle(c: Sequence, n_points: int) -> np.ndarray:
    """G(e^{i theta_j}) = sum_s c_s e^{i s theta_j} at theta_j = 2 pi j / n_points (n_points >= len(c))."""
    cf = np.array([float(x) for x in c], dtype=float)
    if n_points < len(cf):
        raise ValueError("n_points must be at least the number of coefficients")
    return np.conj(np.fft.fft(cf, n_points))


def resonance(output: Mapping[int, float], thetas: np.ndarray) -> np.ndarray:
    """Q(theta) = Re[ E[L e^{i theta L}] / (1 - E[e^{i theta L}]) ] for the output law.

    With a prompt independent of L and mean pbar, the equilibrium is stable whenever
    pbar + 1/2 > sup_theta Q(theta) (Proposition 2).
    """
    ls = np.array(sorted(output), dtype=float)
    ps = np.array([float(output[int(l)]) for l in ls])
    e = np.exp(1j * np.outer(thetas, ls))
    phi = e @ ps
    dphi = e @ (ps * ls)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.real(dphi / (1.0 - phi))
    return q


# ---------------------------------------------------------------------------
# The fluid map of Ao et al. (continuous mass, LPF eviction, greedy admission)
# ---------------------------------------------------------------------------

def fluid_run(law: Law, M: float, Y0: np.ndarray, steps: int):
    """Iterate the saturated fluid map in cohort coordinates.

    Y[s] is the mass admitted s iterations ago (before survival thinning); the memory it
    holds is c_s Y[s]. One iteration: execute (age every cohort; the fraction with L = s + 1
    completes), evict least-progressed first (youngest cohorts, proportionally within a
    cohort) until memory <= M, then admit (M - memory) / c_0 at stage 0.

    Returns (admissions, evicted mass, completions) per iteration.
    """
    c = np.array([float(x) for x in memory_weights(law)])
    d = len(c)
    pmf = law.output_pmf()
    f = np.zeros(d + 1)
    for l, q in pmf.items():
        f[l] = float(q)
    Y = np.array(Y0, dtype=float).copy()
    adm = np.zeros(steps)
    ev = np.zeros(steps)
    comp = np.zeros(steps)
    for n in range(steps):
        comp[n] = float(np.dot(Y, f[1:d + 1]))       # cohort of age s completes w.p. P(L = s+1)
        Y = np.concatenate(([0.0], Y[:-1]))           # age by one (mass past d is gone)
        mem = float(np.dot(c, Y))
        evicted = 0.0
        s = 1
        while mem > M * (1 + 1e-15) and s < d:
            if Y[s] > 0:
                take = min(Y[s], (mem - M) / c[s])
                Y[s] -= take
                mem -= take * c[s]
                evicted += take
            s += 1
        a = (M - mem) / c[0]
        Y[0] = a
        adm[n] = a
        ev[n] = evicted
    return adm, ev, comp


def fluid_perturbed_start(law: Law, M: float, eps: float, rng: np.random.Generator) -> np.ndarray:
    """An eviction-free history near equilibrium: x* (1 + eps * noise), rescaled to fill M."""
    c = np.array([float(x) for x in memory_weights(law)])
    xs = M / c.sum()
    Y = xs * (1 + eps * rng.uniform(-1, 1, size=len(c)))
    Y *= M / float(np.dot(c, Y))
    return Y
