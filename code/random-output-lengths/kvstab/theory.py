"""Thresholds: the critical mean prompt length for a given output-length law.

For prompts independent of the output length L, with mean pbar, the generating function of
the memory weights is G(w) = (pbar + 1) T(w) + w T'(w), T(w) = sum_s P(L > s) w^s, so the
eviction-free equilibrium is stable iff -(pbar + 1) lies outside R(closed disk), where

    R(w) = w T'(w) / T(w) = w / (1 - w) - w Phi'(w) / (1 - Phi(w)),   Phi(w) = E[w^L].

On the unit circle Re R = -1/2 - Q(theta), Q(theta) = Re[E[L e^{i theta L}] / (1 - E[e^{i theta L}])].
The boundary curve R(e^{i theta}) crosses the negative real axis at -(1/2 + Q(theta)) where
Im R = 0; the largest such crossing is the critical value of pbar + 1.

The continuum analogue (output length = ell * X, prompt = kappa * ell, ell -> infinity) replaces
R by rho(sigma) = -phi'(sigma) / (1 - phi(sigma)) - 1/sigma with phi the Laplace transform of X,
and the critical kappa is the largest crossing of rho(i omega) with the positive real axis.
"""

from __future__ import annotations

import math
from typing import Callable, Mapping, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Discrete: the boundary curve R(e^{i theta}) for an output-length pmf
# ---------------------------------------------------------------------------

def boundary_curve(output: Mapping[int, float], n: int | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """theta in (0, pi] and R(e^{i theta}) for the output pmf (prompts independent of L)."""
    ls = np.array(sorted(output), dtype=np.int64)
    ps = np.array([float(output[int(l)]) for l in ls])
    d = int(ls.max())
    if n is None:
        n = 1 << int(math.ceil(math.log2(64 * d)))
    pmf = np.zeros(n)
    np.add.at(pmf, ls % n, ps)
    lpmf = np.zeros(n)
    np.add.at(lpmf, ls % n, ps * ls)
    # E[e^{i theta_j L}] = sum_l p_l e^{2 pi i j l / n}  = conj(fft(pmf))[j] for real pmf
    phi = np.conj(np.fft.fft(pmf))
    nphi = np.conj(np.fft.fft(lpmf))
    j = np.arange(1, n // 2 + 1)
    theta = 2 * np.pi * j / n
    w = np.exp(1j * theta)
    R = w / (1 - w) - nphi[j] / (1 - phi[j])
    return theta, R


def critical_mean_prompt(output: Mapping[int, float], n: int | None = None) -> dict:
    """Critical pbar from the boundary curve: stable iff pbar + 1 > t_cross (if no islands).

    Returns t_cross - 1 (the critical mean prompt), the sufficient bound sup Q - 1/2, and the
    angle of the dominant crossing.
    """
    theta, R = boundary_curve(output, n)
    im = R.imag
    re = R.real
    best = -math.inf
    best_theta = None
    sgn = np.sign(im)
    idx = np.where(sgn[:-1] * sgn[1:] < 0)[0]
    for i in idx:
        # linear interpolation of the crossing
        t = im[i] / (im[i] - im[i + 1])
        x = re[i] + t * (re[i + 1] - re[i])
        if x < 0 and -x > best:
            best = -x
            best_theta = theta[i] + t * (theta[i + 1] - theta[i])
    q_sup = float(np.max(-re - 0.5))
    return {"critical_prompt": (best - 1) if best > -math.inf else -math.inf,
            "sufficient_prompt": q_sup - 0.5, "theta": best_theta}


# ---------------------------------------------------------------------------
# Continuum: rho(i omega) for a law given by its Laplace transform
# ---------------------------------------------------------------------------

def rho_on_axis(phi: Callable[[np.ndarray], np.ndarray], dphi: Callable[[np.ndarray], np.ndarray],
                omega: np.ndarray) -> np.ndarray:
    s = 1j * omega
    return -dphi(s) / (1 - phi(s)) - 1 / s


def critical_kappa(phi, dphi, omega_max: float = 400.0, n: int = 400001) -> dict:
    """Largest crossing of rho(i omega), omega > 0, with the positive real axis."""
    omega = np.linspace(1e-6, omega_max, n)
    r = rho_on_axis(phi, dphi, omega)
    im, re = r.imag, r.real
    sgn = np.sign(im)
    idx = np.where(sgn[:-1] * sgn[1:] < 0)[0]
    best, where = 0.0, None
    for i in idx:
        t = im[i] / (im[i] - im[i + 1])
        x = re[i] + t * (re[i + 1] - re[i])
        if x > best:
            best, where = x, omega[i] + t * (omega[i + 1] - omega[i])
    return {"kappa_star": best, "omega": where}


# Laplace transforms E[e^{-s X}] and their derivatives for mean-one families -------------

def gamma_lt(k: float):
    phi = lambda s: (1 + s / k) ** (-k)
    dphi = lambda s: -(1 + s / k) ** (-k - 1)
    return phi, dphi


def uniform_lt(w: float):
    """X uniform on [1 - w, 1 + w]."""
    a, b = 1 - w, 1 + w
    def phi(s):
        return (np.exp(-a * s) - np.exp(-b * s)) / ((b - a) * s)
    def dphi(s):
        # derivative of (e^{-as} - e^{-bs}) / ((b-a) s)
        num = (-a * np.exp(-a * s) + b * np.exp(-b * s)) * s - (np.exp(-a * s) - np.exp(-b * s))
        return num / ((b - a) * s * s)
    return phi, dphi


def lognormal_lt(sig: float, nodes: int = 200):
    """X = exp(sig Z - sig^2/2): Laplace transform by Gauss-Hermite quadrature."""
    z, wts = np.polynomial.hermite_e.hermegauss(nodes)
    wts = wts / wts.sum()
    x = np.exp(sig * z - sig * sig / 2)
    def phi(s):
        s = np.atleast_1d(s)
        return (np.exp(-np.outer(s, x)) @ wts).reshape(s.shape)
    def dphi(s):
        s = np.atleast_1d(s)
        return -(np.exp(-np.outer(s, x)) @ (wts * x)).reshape(s.shape)
    return phi, dphi


def weibull_lt(kshape: float, nodes: int = 400):
    """Weibull with mean one, by Gauss-Laguerre quadrature in u = (x / scale)^k."""
    scale = 1 / math.gamma(1 + 1 / kshape)
    u, wts = np.polynomial.laguerre.laggauss(nodes)
    x = scale * u ** (1 / kshape)
    def phi(s):
        s = np.atleast_1d(s)
        return (np.exp(-np.outer(s, x)) @ wts).reshape(s.shape)
    def dphi(s):
        s = np.atleast_1d(s)
        return -(np.exp(-np.outer(s, x)) @ (wts * x)).reshape(s.shape)
    return phi, dphi


def eta1(phi) -> float:
    """-log |phi(2 pi i)|: the damping of the first resonance of a mean-one law."""
    return float(-np.log(np.abs(phi(np.array([2j * math.pi]))[0])))


# ---------------------------------------------------------------------------
# Discrete thresholds with refinement (exact evaluation of R at chosen angles)
# ---------------------------------------------------------------------------

class OutputLaw:
    """An output-length pmf on {1, ..., d} stored as arrays, with exact evaluation of R."""

    def __init__(self, output: Mapping[int, float]):
        ls = np.array(sorted(k for k, v in output.items() if v > 0), dtype=np.int64)
        ps = np.array([float(output[int(l)]) for l in ls])
        self.ls, self.ps = ls, ps / ps.sum()
        self.mean = float(np.dot(self.ls, self.ps))
        self.var = float(np.dot(self.ls.astype(float) ** 2, self.ps) - self.mean ** 2)
        self.d = int(ls.max())
        self.g = int(np.gcd.reduce(ls))

    def R(self, theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_1d(np.asarray(theta, dtype=float))
        out = np.empty(theta.shape, dtype=complex)
        for i0 in range(0, len(theta), 256):
            th = theta[i0:i0 + 256]
            e = np.exp(1j * np.outer(th, self.ls))
            phi = e @ self.ps
            nphi = e @ (self.ps * self.ls)
            w = np.exp(1j * th)
            out[i0:i0 + 256] = w / (1 - w) - nphi / (1 - phi)
        return out

    def R_fft(self, n: int):
        pmf = np.zeros(n)
        np.add.at(pmf, self.ls % n, self.ps)
        lpmf = np.zeros(n)
        np.add.at(lpmf, self.ls % n, self.ps * self.ls)
        phi = np.conj(np.fft.rfft(pmf))
        nphi = np.conj(np.fft.rfft(lpmf))
        j = np.arange(1, n // 2 + 1)
        theta = 2 * np.pi * j / n
        w = np.exp(1j * theta)
        return theta, w / (1 - w) - nphi[j] / (1 - phi[j])


def critical_prompt(law: OutputLaw, n: int | None = None, refine: int = 4001) -> dict:
    """Critical mean prompt p*: the equilibrium is stable iff pbar > p* (no-islands assumption).

    p* + 1 is the largest t with -t on the boundary curve R(e^{i theta}). Crossings of the real
    axis are located on an FFT grid, then refined: around every crossing and every local peak
    of |R| the curve is resampled finely and the crossing is solved by bisection on Im R.
    """
    if law.g > 1:
        return {"critical_prompt": math.inf, "theta": None, "reason": f"lattice span {law.g}"}
    if n is None:
        n = 1 << int(math.ceil(math.log2(max(4096, 256 * law.d))))
    theta, R = law.R_fft(n)
    h = 2 * np.pi / n
    cand = set()
    s = np.sign(R.imag)
    cand.update(np.where(s[:-1] * s[1:] < 0)[0].tolist())
    a = np.abs(R)
    peaks = np.where((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:]) & (a[1:-1] > 4 * np.median(a)))[0] + 1
    cand.update(peaks.tolist())
    best, best_theta = -math.inf, None
    for i in sorted(cand):
        lo_t = max(theta[max(i - 2, 0)], 1e-12)
        hi_t = theta[min(i + 2, len(theta) - 1)]
        tt = np.linspace(lo_t, hi_t, refine)
        rr = law.R(tt)
        si = np.sign(rr.imag)
        for k in np.where(si[:-1] * si[1:] < 0)[0]:
            a0, b0 = tt[k], tt[k + 1]
            fa = law.R(np.array([a0]))[0].imag
            for _ in range(60):
                mid = 0.5 * (a0 + b0)
                fm = law.R(np.array([mid]))[0].imag
                if fa * fm <= 0:
                    b0 = mid
                else:
                    a0, fa = mid, fm
            r = law.R(np.array([0.5 * (a0 + b0)]))[0]
            if r.real < 0 and -r.real > best:
                best, best_theta = -r.real, 0.5 * (a0 + b0)
    # theta = pi (w = -1) is always on the real axis: the curve is symmetric about it
    r_pi = law.R(np.array([np.pi]))[0].real
    if r_pi < 0 and -r_pi > best:
        best, best_theta = -r_pi, np.pi
    return {"critical_prompt": (best - 1) if best > -math.inf else -1.0, "theta": best_theta}


def critical_prompt_fine(law: OutputLaw, n: int | None = None, top: int = 6, peaks: int = 8,
                         refine: int = 1001) -> dict:
    """Same quantity as critical_prompt, from a very fine FFT grid.

    R is evaluated on n/2 equally spaced angles (n >= 2048 * d, at least 2^21). Crossings of the
    real axis are located by sign changes of Im R and linear interpolation, and the `top` most
    negative crossings are refined by bisection on the exact R. A resonance of a very concentrated
    law can be narrower than the grid spacing, so the `peaks` largest local maxima of |R| are also
    resampled on `refine` points across four grid spacings and their crossings refined in the same
    way. The angle pi is always a crossing and is added separately.
    """
    if law.g > 1:
        return {"critical_prompt": math.inf, "theta": None, "reason": f"lattice span {law.g}"}
    if n is None:
        n = 1 << max(21, int(math.ceil(math.log2(2048 * law.d))))
    theta, R = law.R_fft(n)
    im, re_ = R.imag, R.real
    k = np.where(np.sign(im[:-1]) * np.sign(im[1:]) < 0)[0]
    t = im[k] / (im[k] - im[k + 1])
    rc = re_[k] + t * (re_[k + 1] - re_[k])
    keep = rc < 0
    k, rc = k[keep], rc[keep]
    brackets = [(theta[k[j]], theta[k[j] + 1]) for j in np.argsort(rc)[:top]]
    a = np.abs(R)
    pk = np.where((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:]))[0] + 1
    for i in pk[np.argsort(-a[pk])][:peaks]:
        tt = np.linspace(theta[max(i - 2, 0)], theta[min(i + 2, len(theta) - 1)], refine)
        si = np.sign(law.R(tt).imag)
        brackets += [(tt[j], tt[j + 1]) for j in np.where(si[:-1] * si[1:] < 0)[0]]
    best, best_theta = -math.inf, None
    for a0, b0 in brackets:
        fa = law.R(np.array([a0]))[0].imag
        for _ in range(60):
            mid = 0.5 * (a0 + b0)
            fm = law.R(np.array([mid]))[0].imag
            if fa * fm <= 0:
                b0 = mid
            else:
                a0, fa = mid, fm
        r = law.R(np.array([0.5 * (a0 + b0)]))[0]
        if r.real < 0 and -r.real > best:
            best, best_theta = -r.real, 0.5 * (a0 + b0)
    r_pi = law.R(np.array([np.pi]))[0].real
    if r_pi < 0 and -r_pi > best:
        best, best_theta = -r_pi, np.pi
    return {"critical_prompt": (best - 1) if best > -math.inf else -1.0, "theta": best_theta}


def zeros_in_disk(c, n: int | None = None, max_level: int = 40, max_bad: int = 50000,
                  n_max: int = 1 << 23) -> dict:
    """Number of zeros of G(w) = sum_s c_s w^s in the open unit disk, with a certificate.

    The argument principle on the unit circle, made rigorous by a Taylor bound. On the arc from
    theta_j to theta_j + h, |G(theta) - G(theta_j)| <= D_j := |G'(theta_j)| h + |G''(theta_j)| h^2/2
    + L3 h^3/6 with L3 = sum_s s^3 |c_s| (derivatives in theta). If D_j < |G(theta_j)|, G stays in a
    disk around G(theta_j) that excludes 0, so the phase change along the arc is the principal
    value of arg(G(theta_j + h) / G(theta_j)). The grid is refined until few arcs fail the test,
    and failing arcs are bisected with exact evaluations. certified=False means some arc still
    fails (a zero on or extremely close to the circle).
    """
    c = np.asarray(c, dtype=float)
    c = c / np.abs(c).sum()
    d = len(c)
    s = np.arange(d, dtype=float)
    L3 = float(np.dot(s ** 3, np.abs(c)))
    if n is None:
        n = 1 << max(16, int(math.ceil(math.log2(64 * d))))
    while True:
        G = np.conj(np.fft.fft(c, n))
        G1 = 1j * np.conj(np.fft.fft(s * c, n))
        G2 = -np.conj(np.fft.fft(s * s * c, n))
        h = 2 * np.pi / n
        D = np.abs(G1) * h + np.abs(G2) * h * h / 2 + L3 * h ** 3 / 6
        ok = D < np.abs(G)
        if int((~ok).sum()) <= max_bad or n >= n_max:
            break
        n *= 2
    Gn = np.roll(G, -1)
    total = float(np.angle(Gn[ok] / G[ok]).sum())
    bad = np.where(~ok)[0]
    arcs_refined = int(len(bad))
    if arcs_refined > max_bad:
        return {"zeros_in_disk": None, "winding_raw": None, "certified": False, "grid": n,
                "arcs_refined": arcs_refined, "levels": 0, "min_abs_G_on_grid": float(np.abs(G).min())}

    def ev(theta):
        out = np.empty((3, len(theta)), complex)
        for i0 in range(0, len(theta), 64):
            e = np.exp(1j * np.outer(theta[i0:i0 + 64], s))
            out[0, i0:i0 + 64] = e @ c
            out[1, i0:i0 + 64] = 1j * (e @ (s * c))
            out[2, i0:i0 + 64] = -(e @ (s * s * c))
        return out

    a = 2 * np.pi * bad / n
    ga, g1a, g2a, gb = G[bad], G1[bad], G2[bad], Gn[bad]
    level, width = 0, h
    while len(a) and level < max_level:
        level += 1
        width /= 2
        mid = a + width
        gm, g1m, g2m = ev(mid)
        bound = L3 * width ** 3 / 6
        left_ok = np.abs(g1a) * width + np.abs(g2a) * width ** 2 / 2 + bound < np.abs(ga)
        right_ok = np.abs(g1m) * width + np.abs(g2m) * width ** 2 / 2 + bound < np.abs(gm)
        total += float(np.angle(gm[left_ok] / ga[left_ok]).sum())
        total += float(np.angle(gb[right_ok] / gm[right_ok]).sum())
        a = np.concatenate([a[~left_ok], mid[~right_ok]])
        ga, gb = np.concatenate([ga[~left_ok], gm[~right_ok]]), np.concatenate([gm[~left_ok], gb[~right_ok]])
        g1a = np.concatenate([g1a[~left_ok], g1m[~right_ok]])
        g2a = np.concatenate([g2a[~left_ok], g2m[~right_ok]])
    winding = total / (2 * np.pi)
    return {"zeros_in_disk": int(round(winding)), "winding_raw": winding, "certified": len(a) == 0,
            "grid": n, "arcs_refined": arcs_refined, "levels": level,
            "min_abs_G_on_grid": float(np.abs(G).min())}


def discretize(dist, mean_tokens: float, tail: float = 1e-9) -> dict:
    """pmf of L = max(1, round(mean_tokens * X)) for a scipy frozen distribution X (mean one)."""
    xmax = float(dist.isf(tail))
    d = int(math.ceil(mean_tokens * xmax)) + 1
    edges = (np.arange(0, d + 1) + 0.5) / mean_tokens       # L = l  <=>  X in [(l-1/2)/m, (l+1/2)/m)
    cdf = dist.cdf(edges)
    p = np.diff(np.concatenate(([0.0], cdf)))
    p[0] += 0.0
    pmf = {int(l): float(p[l]) for l in range(1, d + 1) if p[l] > 0}
    pmf[1] = pmf.get(1, 0.0) + float(cdf[0])                  # mass below 1/2 goes to L = 1
    tot = sum(pmf.values())
    return {k: v / tot for k, v in pmf.items()}
