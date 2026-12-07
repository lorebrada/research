"""Verification suite.   Every check is exact (integer or rational arithmetic).

Run:   python3 verify.py           (full suite, a few minutes)
        python3 verify.py --quick   (reduced parameters, under a minute)

Each check prints one PASS line with the number of cases it covered and the
script exits non-zero on the first failed assertion. The numbers quoted in the
paper are written to results.json.
"""
import itertools
import json
import math
import random
import sys
import time
from fractions import Fraction as F
from functools import lru_cache

from kvmodel import (simulate, progress_from_trace, spt, spt_slots, opt_exact,
                    slot_regime, trunc_geom, doubling_rr_cost, doubling_rr_virtual)
from algorithms import (zoo, RunToCompletion, GeometricRR, DelayedCommit, IdleThenRun)

QUICK = "--quick" in sys.argv
RESULTS = {}
LOG = []


def passed(cid, text, cases, t0):
    line = f"PASS {cid:4s} {text} [{cases} cases, {time.time() - t0:.1f}s]"
    print(line, flush=True)
    LOG.append({"id": cid, "check": text, "cases": cases})


# ---------------------------------------------------------------- V1
def v1_slot_regime_and_optimum():
    """Lemma 2 (slots) and Lemma 5: in the slot regime the clairvoyant optimum,
    computed by exhaustive search over all schedules, equals the cost of the
    round-robin shortest-first schedule."""
    t0 = time.time()
    grid = [(1, 4, 5), (1, 6, 4), (2, 3, 5), (2, 4, 4), (3, 2, 5), (3, 3, 4)]
    if QUICK:
        grid = [(1, 4, 4), (2, 3, 4), (3, 2, 4)]
    cases = 0
    for k, L, n in grid:
        for s, M in (slot_regime(k, L), (k * L - k, k * (k * L - k + L))):
            assert (k + 1) * (s + 1) > M >= k * (s + L)
            for o in itertools.product(range(1, L + 1), repeat=n):
                assert opt_exact(n, s, M, o) == spt_slots(o, k), (k, L, s, M, o)
                assert k * spt_slots(o, k) >= spt(o)
                cases += 1
    passed("V1", "exhaustive optimum = shortest-first on k slots (Lemmas 2, 5)", cases, t0)


# ---------------------------------------------------------------- V2
def v2_spt_identities():
    """Lemma 3: SPT(x) = sum x + sum_{i<j} min; SPT <= (n+1)/2 sum x;
    SPT(x) <= SPT(x_Q) + |R| sum x; and the bound of Lemma 5."""
    t0 = time.time()
    cases = 0
    rng = random.Random(7)
    vectors = [x for n in range(1, 6) for x in itertools.product(range(1, 5), repeat=n)]
    vectors += [tuple(rng.randint(1, 50) for _ in range(rng.randint(1, 12))) for _ in range(3000)]
    for x in vectors:
        n = len(x)
        S = spt(x)
        assert S == sum(x) + sum(min(x[i], x[j]) for i in range(n) for j in range(i + 1, n))
        assert 2 * S <= (n + 1) * sum(x)
        for k in (1, 2, 3, 4):
            assert k * spt_slots(x, k) <= k * sum(x) + S - sum(x)
        for _ in range(4):
            R = {i for i in range(n) if rng.random() < 0.4}



            xQ = [x[i] for i in range(n) if i not in R]
            assert S <= spt(xQ) + len(R) * sum(x)
        cases += 1
    passed("V2", "identities and inequalities for SPT (Lemmas 3, 5)", cases, t0)


# ---------------------------------------------------------------- V3
def v3_volume_bound():
    """Lemma 4 on schedules produced by pseudo-random algorithms: for every
    time a, the jobs whose successful run starts at or after a satisfy
    sum C >= |Q| a + SPT(o_Q)/k."""
    t0 = time.time()
    rng = random.Random(11)
    cases = 0
    algs = list(zoo(range(6)).values())
    for trial in range(120 if QUICK else 600):
        k = rng.randint(1, 3)
        L = rng.randint(2, 25)
        n = rng.randint(1, 9)
        s, M = slot_regime(k, L)
        o = tuple(rng.randint(1, L) for _ in range(n))
        C, tr = simulate(rng.choice(algs), n, s, M, o)
        assert all(len(B) <= k for B in tr)
        starts = [C[j] - o[j] for j in range(n)]
        for a in sorted(set(starts)) + [0]:
            Q = [j for j in range(n) if starts[j] >= a]
            assert k * sum(C[j] for j in Q) >= k * len(Q) * a + spt([o[j] for j in Q])
            cases += 1
    passed("V3", "volume bound on simulated schedules (Lemma 4)", cases, t0)


# ---------------------------------------------------------------- V4
def adversary_thm1(make_alg, n, eps):
    """The adversary of Theorem 1 against one algorithm; asserts every step."""
    eps = F(eps)
    T = math.ceil(F(2 * n * n) / eps)
    c = (n - 1) * (n + 2) // 2
    L = (2 * n - 1) * c * T
    s, M = slot_regime(1, L)
    rho = F(3) - F(2, n + 1)
    C, tr = simulate(make_alg, n, s, M, (L,) * n, stop_at_first=True)
    Cstar = len(tr)
    winners = [j for j in range(n) if C[j] is not None]
    assert len(winners) == 1 and C[winners[0]] == Cstar
    j0 = winners[0]
    a = Cstar - L
    assert a >= 0 and all(tr[r] == (j0,) for r in range(a, Cstar))
    assert a == 0 or j0 not in tr[a - 1]
    ua, m = progress_from_trace(tr, n, a)
    assert ua[j0] == 0 and sum(m) <= a and max(m) <= L - 1
    case = 1 if a >= T else 2
    o2 = [mj + 1 for mj in m]
    if case == 2:
        o2[j0] = L
    assert all(1 <= x <= L for x in o2)
    C2, tr2 = simulate(make_alg, n, s, M, tuple(o2))
    A, S = sum(C2), spt(o2)
    if case == 1:
        assert tr2[:a + 1] == tr[:a + 1] and min(C2) > a            # Lemma 6
        assert A >= n * a + S                                       # Lemma 4
        assert 2 * S <= (n + 1) * (n + a)                           # Lemma 3(b)
        assert F(A, S) >= 1 + F(2 * n * a, (n + 1) * (n + a)) >= rho - eps
    else:
        assert tr2[:Cstar] == tr[:Cstar] and min(C2) >= Cstar       # Lemma 6
        assert A >= n * L and S <= c * T + L
        assert F(n * L, c * T + L) == F(2 * n - 1, 2) >= rho
    assert F(A, S) >= rho - eps
    return case, a, F(A, S), len(tr2)


def v4_theorem1():
    t0 = time.time()





    grid = [(3, F(1, 2)), (3, F(1, 5)), (4, F(1, 2)), (4, F(1, 5)), (5, F(1, 2)), (5, F(1, 5)), (6, F(1,
    2))]
    seeds = range(12)
    if QUICK:
        grid, seeds = [(3, F(1, 2)), (4, F(1, 2))], range(3)
    cases = 0
    table = {}
    for n, eps in grid:
        T = math.ceil(F(2 * n * n) / eps)
        algs = dict(zoo(seeds))
        for a0 in (1, T - 1, T, T + 1, 3 * T):
            algs[f"delayed-commit({a0})"] = (lambda a0: lambda n, s, M: DelayedCommit(n, s, M, a0))(a0)
            algs[f"idle-then-run({a0})"] = (lambda a0: lambda n, s, M: IdleThenRun(n, s, M, a0))(a0)
        worst, split = None, [0, 0]
        for name, mk in algs.items():
            case, a, ratio, rounds = adversary_thm1(mk, n, eps)
            split[case - 1] += 1
            if worst is None or ratio < worst[0]:
                worst = (ratio, name, case)
            cases += 1
        rho = F(3) - F(2, n + 1)
        table[f"n={n},eps={eps}"] = {
            "bound": float(rho - eps), "rho_n": float(rho),
            "smallest_forced_ratio": float(worst[0]), "by": worst[1],
            "case1": split[0], "case2": split[1], "algorithms": len(algs)}
    RESULTS["theorem1_adversary"] = table
    passed("V4", "adversary of Theorem 1 forces ratio >= 3 - 2/(n+1) - eps", cases, t0)


# ---------------------------------------------------------------- V5
def adversary_thm2(make_alg, n, k, eps):
    """The adversary of Theorem 2 against one algorithm; asserts every step."""
    assert n >= 2 * k + 1
    eps = F(eps)
    T = math.ceil(F(2 * n + 12) / eps)
    L = T + 1
    s, M = slot_regime(k, L)
    rho = F(3 * n + 1, n + 4 * k + 1)
    C, tr = simulate(make_alg, n, s, M, (L,) * n, horizon=T + 1)
    assert len(tr) == T + 1 and all(c is None or c > T for c in C)
    uT, m = progress_from_trace(tr, n, T)
    assert max(m) <= T and sum(m) <= k * T
    R = [j for j in range(n) if uT[j] > 0]
    Q = [j for j in range(n) if uT[j] == 0]
    assert set(R) <= set(tr[T - 1]) and len(R) <= k
    o2 = tuple(mj + 1 for mj in m)
    C2, tr2 = simulate(make_alg, n, s, M, o2)
    assert tr2[:T + 1] == tr[:T + 1] and min(C2) > T                 # Lemma 6
    A = sum(C2)
    W = F(spt([o2[j] for j in Q]), k)
    assert A >= n * T + W                                             # Lemma 4
    opt_ub = spt_slots(o2, k)
    assert opt_ub <= W + 2 * sum(o2) <= W + 2 * (n + k * T)          # Lemmas 3(c), 5
    assert W <= F(n + 1, 2 * k) * (n + k * T)                        # Lemma 3(b)
    assert F(A, opt_ub) >= rho - eps
    return F(A, opt_ub)


def v5_theorem2():
    t0 = time.time()
    grid = [(3, 1), (5, 1), (9, 1), (25, 1), (5, 2), (9, 2), (17, 2), (33, 2),
            (7, 3), (13, 3), (25, 3), (9, 4), (40, 4)]
    epss = [F(1, 2), F(1, 5)]
    seeds = range(12)
    if QUICK:
        grid, epss, seeds = [(3, 1), (5, 2), (9, 2), (7, 3)], [F(1, 2)], range(3)
    cases = 0
    table = {}
    for n, k in grid:
        for eps in epss:
            T = math.ceil(F(2 * n + 12) / eps)
            algs = dict(zoo(seeds))
            for a0 in (1, T - 1, T, T + 1):




                algs[f"delayed-commit({a0})"] = (lambda a0: lambda n, s, M: DelayedCommit(n, s, M, a0))(a0
    )
                algs[f"idle-then-run({a0})"] = (lambda a0: lambda n, s, M: IdleThenRun(n, s, M, a0))(a0)
            worst = None
            for name, mk in algs.items():
                ratio = adversary_thm2(mk, n, k, eps)
                if worst is None or ratio < worst[0]:
                    worst = (ratio, name)
                cases += 1
            rho = F(3 * n + 1, n + 4 * k + 1)
            table[f"n={n},k={k},eps={eps}"] = {
                "bound": float(rho - eps), "rho_nk": float(rho),
                "smallest_forced_ratio": float(worst[0]), "by": worst[1], "algorithms": len(algs)}
    RESULTS["theorem2_adversary"] = table
    passed("V5", "adversary of Theorem 2 forces ratio >= (3n+1)/(n+4k+1) - eps", cases, t0)


# ---------------------------------------------------------------- V6
def v6_exhaustive_theorem1(n, L, amax):
    """All possible behaviours of an algorithm before its first successful run
    (every sequence of 'idle or job j' of length a <= amax), with the best
    possible continuation computed exactly. Checks the two cases of the proof
    of Theorem 1 as inequalities in a, for every behaviour."""
    s, M = slot_regime(1, L)
    c = (n - 1) * (n + 2) // 2
    cases = 0
    for a in range(amax + 1):
        for P in itertools.product(range(-1, n), repeat=a):
            u, m, ok = [0] * n, [0] * n, True
            for x in P:
                for i in range(n):
                    u[i] = u[i] + 1 if i == x else 0
                    if u[i] > m[i]:
                        m[i] = u[i]
                if x >= 0 and u[x] >= L:
                    ok = False
                    break
            if not ok:
                continue
            assert sum(m) <= a
            for j0 in range(n):
                if a > 0 and P[-1] == j0:
                    continue
                # Case 1: o'_j = m_j + 1; the algorithm is forced through round a.
                o1 = tuple(mj + 1 for mj in m)
                st = [0] * n
                st[j0] = 1 if o1[j0] > 1 else -1
                best = n * (a + 1) + opt_exact(n, s, M, o1, tuple(st))
                S = spt(o1)
                assert opt_exact(n, s, M, o1) == S
                assert best >= n * a + S
                assert 2 * S <= (n + 1) * (n + a)
                assert F(best, S) >= 1 + F(2 * n * a, (n + 1) * (n + a))
                # Case 2: o'_{j0} = L; the algorithm is forced through round a + L - 1.
                o2 = list(o1)
                o2[j0] = L
                st2 = [0] * n
                st2[j0] = -1
                best2 = n * (a + L) + opt_exact(n, s, M, tuple(o2), tuple(st2))
                assert best2 >= n * L
                assert spt(o2) <= c * (a + 1) + L
                cases += 1
    return cases


def v6():
    t0 = time.time()
    grid = [(3, 5, 8), (4, 4, 6)] if not QUICK else [(3, 4, 5), (4, 3, 4)]
    cases = sum(v6_exhaustive_theorem1(*g) for g in grid)
    passed("V6", "proof of Theorem 1 on every behaviour up to the first successful run", cases, t0)


# ---------------------------------------------------------------- V7




def v7_exhaustive_theorem2(n, k, T):
    """All batch sequences of length T on n jobs with at most k per round."""
    L = T + 1
    s, M = slot_regime(k, L)
    batches = [B for r in range(k + 1) for B in itertools.combinations(range(n), r)]
    cases = 0
    for seq in itertools.product(batches, repeat=T):
        u, m = [0] * n, [0] * n
        for B in seq:
            for i in range(n):
                u[i] = u[i] + 1 if i in B else 0
                if u[i] > m[i]:
                    m[i] = u[i]
        assert sum(m) <= k * T and max(m) <= T
        o2 = tuple(mj + 1 for mj in m)
        Q = [j for j in range(n) if u[j] == 0]
        assert n - len(Q) <= k
        W = F(spt([o2[j] for j in Q]), k)
        best = n * T + opt_exact(n, s, M, o2, tuple(u))
        assert best >= n * T + W
        opt = opt_exact(n, s, M, o2)
        assert opt == spt_slots(o2, k)
        assert opt <= W + 2 * sum(o2) <= W + 2 * (n + k * T)
        cases += 1
    return cases


def v7():
    t0 = time.time()
    grid = [(3, 1, 6), (4, 2, 4), (5, 2, 3), (4, 3, 3), (4, 2, 5)] if not QUICK else [(3, 1, 4), (4, 2, 3)
    ]
    cases = sum(v7_exhaustive_theorem2(*g) for g in grid)
    passed("V7", "proof of Theorem 2 on every batch sequence up to time T", cases, t0)


# ---------------------------------------------------------------- V8
def expected_cost(make_alg, n, k, L, q):
    s, M = slot_regime(k, L)
    pmf = trunc_geom(q, L)
    EA = EO = F(0)
    for o in itertools.product(range(1, L + 1), repeat=n):
        p = F(1)
        for x in o:
            p *= pmf[x]
        C, _ = simulate(make_alg, n, s, M, o)
        EA += p * sum(C)
        EO += p * spt_slots(o, k)
    return EA, EO


def mdp_optimum(n, L, q):
    """Minimum expected total completion time over ALL deterministic
    non-clairvoyant algorithms on one slot under the truncated geometric prior.
    State: record of every unfinished job (-1 = finished) and the job whose
    current progress equals its record."""
    q = F(q)

    @lru_cache(maxsize=None)
    def V(rec, cur):
        alive = [i for i in range(n) if rec[i] >= 0]
        if not alive:
            return F(0)
        best = None
        seen = set()
        for j in alive:
            key = (rec[j], j == cur)
            if key in seen:
                continue                       # jobs with equal records are exchangeable
            seen.add(key)
            d = 1 if j == cur else rec[j] + 1
            new = rec[j] + 1
            h = q if new <= L - 1 else F(1)
            done = list(rec)




            done[j] = -1
            val = len(alive) * d + h * V(tuple(done), -1)
            if h < 1:
                up = list(rec)
                up[j] = new
                val += (1 - h) * V(tuple(up), j)
            if best is None or val < best:
                best = val
        return best

    return V((0,) * n, -1)


def v8_randomized():
    t0 = time.time()
    cases = 0
    table = {}
    grid = [(3, 1, 6, F(1, 3)), (3, 1, 8, F(1, 4)), (4, 1, 5, F(1, 3)), (4, 2, 5, F(1, 3)),
            (5, 2, 4, F(1, 2)), (4, 3, 4, F(1, 2))]
    if QUICK:
        grid = [(3, 1, 5, F(1, 3)), (4, 2, 4, F(1, 2))]
    algs = {"run-to-completion": RunToCompletion,
            "geometric-rr(b=2)": lambda n, s, M: GeometricRR(n, s, M, 2.0),
            "geometric-rr(b=3)": lambda n, s, M: GeometricRR(n, s, M, 3.0)}
    for sd in range(3):
        algs[f"pseudo-random({sd})"] = list(zoo(range(3)).values())[5 + 2 * sd]
    for n, k, L, q in grid:
        delta = (1 - q) ** (L - 1)
        lb_alg = (F(n * (n + 1), 2) - n * n * delta) / (k * q)
        ub_opt = F(n) / q + F(n * (n - 1)) / (2 * k * q * (2 - q))
        row = {}
        for name, mk in algs.items():
            EA, EO = expected_cost(mk, n, k, L, q)
            assert EA >= lb_alg, (name, n, k, L, q)
            assert EO <= ub_opt
            row[name] = float(EA / EO)
            cases += 1
        table[f"n={n},k={k},L={L},q={q}"] = {
            "lemma9_lower_bound_on_E[ALG]": float(lb_alg), "upper_bound_on_E[OPT]": float(ub_opt),
            "E[ALG]/E[OPT]": row}
    RESULTS["randomized_exact_expectations"] = table

    # (c) optimum over all algorithms on one slot
    mdp = {}
    grid = [(n, L, q) for n in (2, 3, 4) for L in (3, 5, 8) for q in (F(1, 2), F(1, 4), F(1, 8))]
    grid += [(5, 6, F(1, 4)), (6, 5, F(1, 3))]
    if QUICK:
        grid = [(3, 4, F(1, 3)), (4, 4, F(1, 2))]
    for n, L, q in grid:
        delta = (1 - q) ** (L - 1)
        lb_alg = (F(n * (n + 1), 2) - n * n * delta) / q
        best = mdp_optimum(n, L, q)
        assert best >= lb_alg, (n, L, q)
        pmf = trunc_geom(q, L)
        EO = F(0)
        for o in itertools.product(range(1, L + 1), repeat=n):
            p = F(1)
            for x in o:
                p *= pmf[x]
            EO += p * spt(o)
        mdp[f"n={n},L={L},q={q}"] = {"best_E[ALG]": float(best), "lemma9_lower_bound": float(lb_alg),
                                    "E[OPT]": float(EO), "best_ratio": float(best / EO)}
        cases += 1
    RESULTS["randomized_optimal_algorithm_one_slot"] = mdp

    # (d) the parameter choice of Theorem 3
    for n in list(range(1, 40)) + [100, 1000, 10**5]:
        for k in (1, 2, 3, 5, 10):
            g = F(2 * (n + 1), n + 4 * k - 1)
            for eps in (F(1, 2), F(1, 5), F(1, 20), F(1, 100)):
                q = eps / 2
                L = 1 + math.ceil(2 / float(eps) * math.log(8 / float(eps)))
                delta = (1 - q) ** (L - 1)




                assert delta <= eps / 8
                ratio = (F(n + 1, 2) - n * delta) / (k + F(n - 1) / (2 * (2 - q)))
                assert ratio >= g - q - 4 * delta >= g - eps
                cases += 1
    for n in (1, 2, 3, 5, 10, 50, 1000):
        for k in (1, 2, 4, 9):
            g = F(2 * (n + 1), n + 4 * k - 1)
            for q in (F(1, 2), F(1, 3), F(1, 10), F(1, 50), F(9, 10)):
                for L in (2, 3, 5, 20, 100):
                    delta = (1 - q) ** (L - 1)
                    ratio = (F(n + 1, 2) - n * delta) / (k + F(n - 1) / (2 * (2 - q)))
                    assert ratio >= g - q - 4 * delta
                    cases += 1
    passed("V8", "randomized bound: exact expectations, optimal algorithm, parameters (Lemma 9, Theorem 3)", cases, t0)


# ---------------------------------------------------------------- V9
def v9_doubling_upper_bound():
    t0 = time.time()
    grid = [(1, 200), (2, 64), (3, 24), (4, 12), (5, 8), (6, 5)]
    if QUICK:
        grid = [(2, 20), (3, 10), (4, 6)]
    cases = 0
    worst = (F(0), None)
    for n, L in grid:
        for o in itertools.product(range(1, L + 1), repeat=n):
            S = spt(o)
            virt = sum(doubling_rr_virtual(o))
            real = sum(doubling_rr_cost(o))
            assert real <= virt <= 3 * sum(o) + 7 * (S - sum(o)) <= 7 * S
            if F(real, S) > worst[0]:
                worst = (F(real, S), o)
            cases += 1
    rng = random.Random(3)
    for _ in range(2000 if QUICK else 20000):
        n = rng.randint(2, 40)
        o = tuple(rng.choice((1, 2, 3, 5, 9, 17, 33, 65, 129, 257, 513)) + rng.randint(0, 3) for _ in
    range(n))
        S = spt(o)
        real = sum(doubling_rr_cost(o))
        assert real <= sum(doubling_rr_virtual(o)) <= 7 * S
        if F(real, S) > worst[0]:
            worst = (F(real, S), o)
        cases += 1
    RESULTS["doubling_worst_ratio_found"] = {"ratio": float(worst[0]), "n": len(worst[1]),
                                                "instance": list(worst[1]) if len(worst[1]) <= 12 else "long"}

    passed("V9", "serial doubling is at most 7 SPT (Proposition 1)", cases, t0)


# ---------------------------------------------------------------- V10
def v10_worked_examples():
    t0 = time.time()
    ex = {}
    # Example 1: one slot, L = 4, run-to-completion; first successful run at a = 0.
    n, L = 3, 4
    s, M = slot_regime(1, L)
    C, tr = simulate(RunToCompletion, n, s, M, (L,) * n, stop_at_first=True)
    assert len(tr) == 4 and C[0] == 4
    C2, _ = simulate(RunToCompletion, n, s, M, (4, 1, 1))
    assert C2 == [4, 5, 6] and spt((4, 1, 1)) == 9 and opt_exact(n, s, M, (4, 1, 1)) == 9
    ex["example1"] = {"C": C2, "ALG": 15, "OPT": 9}
    # Example 2: one slot, L = 4, doubling round-robin.
    mk = lambda n, s, M: GeometricRR(n, s, M, 2.0)
    C, tr = simulate(mk, n, s, M, (L,) * n, stop_at_first=True)
    assert len(tr) == 13 and C[0] == 13
    u9, m = progress_from_trace(tr, n, 9)
    assert m == [2, 2, 2] and u9 == (0, 0, 2)
    C2, tr2 = simulate(mk, n, s, M, (3, 3, 3))
    assert C2 == [12, 15, 18] and tr2[:10] == tr[:10]
    assert spt((3, 3, 3)) == 18 and opt_exact(n, s, M, (3, 3, 3)) == 18
    assert sum(C2) == 3 * 9 + 18




    ex["example2"] = {"a": 9, "m": m, "C": C2, "ALG": 45, "OPT": 18}
    # Example 3: two slots, T = 4, L = 5, run-to-completion.
    n, k, T = 5, 2, 4
    L = T + 1
    s, M = slot_regime(k, L)
    assert (s, M) == (10, 30)
    C, tr = simulate(RunToCompletion, n, s, M, (L,) * n, horizon=T + 1)
    uT, m = progress_from_trace(tr, n, T)
    assert m == [4, 4, 0, 0, 0] and uT == (4, 4, 0, 0, 0)
    o2 = (5, 5, 1, 1, 1)
    C2, tr2 = simulate(RunToCompletion, n, s, M, o2)
    assert tr2[:T + 1] == tr[:T + 1]
    assert C2 == [5, 5, 6, 6, 7], C2
    assert spt_slots(o2, k) == opt_exact(n, s, M, o2) == 17
    W = F(spt((1, 1, 1)), k)
    assert W == 3 and sum(C2) == 29 >= n * T + W
    ex["example3"] = {"m": m, "C": C2, "ALG": 29, "OPT": 17, "W": 3}
    RESULTS["worked_examples"] = ex
    passed("V10", "worked examples of Appendix A", 3, t0)


# ---------------------------------------------------------------- V11
def v11_algebra():
    t0 = time.time()
    cases = 0
    for n in range(3, 400):
        rho = F(3) - F(2, n + 1)
        assert rho == 1 + F(2 * n, n + 1)
        c = F((n - 1) * (n + 2), 2)
        assert c.denominator == 1 and c == sum(range(1, n)) + (n - 1)
        for T in (1, 7, 1000):
            L = (2 * n - 1) * c * T
            assert F(n * L, c * T + L) == F(2 * n - 1, 2) >= rho
        for eps in (F(1, 2), F(1, 10), F(1, 1000)):
            T = math.ceil(F(2 * n * n) / eps)
            for a in (T, T + 1, 10 * T, 10**9):
                assert 1 + F(2 * n * a, (n + 1) * (n + a)) >= rho - eps
        cases += 1
    for n in range(3, 120):
        for k in range(1, (n - 1) // 2 + 1):
            rho = F(3 * n + 1, n + 4 * k + 1)
            assert 1 <= rho < 3 and rho == 3 - F(12 * k + 2, n + 4 * k + 1)
            for eps in (F(1, 2), F(1, 10), F(1, 100)):
                T = math.ceil(F(2 * n + 12) / eps)
                for TT in (2 * n, 2 * n + 1, 3 * n, T, 2 * T + 1, 1000 * T):
                    assert n * TT >= 2 * (n + k * TT)
                    Wmax = F(n + 1, 2 * k) * (n + k * TT)
                    lo = (n * TT + Wmax) / (Wmax + 2 * n + 2 * k * TT)
                    assert lo >= rho - F(2 * n + 12, TT)
                    assert TT < T or rho - F(2 * n + 12, TT) >= rho - eps
                    for W in (F(0), Wmax / 3, Wmax):
                        assert (n * TT + W) / (W + 2 * n + 2 * k * TT) >= lo
            cases += 1
    for n in range(1, 200):
        for k in (1, 2, 5):
            for q in (F(1, 2), F(1, 10), F(1, 100)):
                f0 = F(2 * (n + 1), n + 4 * k - 1)
                fq = F(n + 1, 2) / (k + F(n - 1) / (2 * (2 - q)))
                assert f0 - fq == (n + 1) * q * (n - 1) / ((n - 1 + 4 * k) * (n - 1 + 4 * k - 2 * k * q))
                assert 0 <= f0 - fq <= q
                assert f0 == 2 - F(8 * k - 4, n + 4 * k - 1)
            cases += 1
    passed("V11", "closed forms and parameter choices of Theorems 1-3", cases, t0)


# ---------------------------------------------------------------- V12
def regime_of(s, M):
    """The slot regime of an arbitrary pair (Remark 2): k = floor(M/(s+1)), L = floor(M/k) - s."""
    k = M // (s + 1)
    return k, M // k - s


def best_randomized_limit(L):




    """sup over q of the n -> infinity limit of Corollary 2(a): 2 - min_q (q + 4 (1-q)^(L-1))."""
    if L < 3:
        return 1.0
    q = 1 - (4 * (L - 1)) ** (-1 / (L - 2))
    return 2 - q - 4 * (1 - q) ** (L - 1)


def best_deterministic(k, L):
    """max over admissible n of Corollary 2(b), exactly; None if no n is admissible."""
    best = None
    for n in range(2 * k + 1, (L - 1) // 2 + 1):
        val = F(3 * n + 1, n + 4 * k + 1) - F(2 * n + 12, L - 1)
        if best is None or val > best[0]:
            best = (val, n)
    return best


def v12_every_pair():
    t0 = time.time()
    cases = 0
    top = 120 if QUICK else 400
    for M in range(1, top + 1):
        for s in range(M):
            k, L = regime_of(s, M)
            assert k >= 1 and L >= 1
            assert (k + 1) * (s + 1) > M >= k * (s + L)
            assert M < k * (s + L + 1)                               # L is maximal
            for k2 in (k - 1, k + 1):                                # k is the only choice
                assert k2 < 1 or not ((k2 + 1) * (s + 1) > M >= k2 * (s + 1))
            cases += 1
    for s, M in [(0, 3), (1, 5), (2, 7), (3, 9), (2, 10), (4, 13), (5, 12), (1, 9), (6, 20), (9, 31)]:
        k, L = regime_of(s, M)
        n = 4 if not QUICK else 3
        for o in itertools.product(range(1, L + 1), repeat=n):
            assert opt_exact(n, s, M, o) == spt_slots(o, k)
            cases += 1
    for L in range(4, 3000):
        q = 2 * math.log(L) / (L - 1)
        assert q < 1 and (L - 1) * math.log1p(-q) <= -2 * math.log(L) + 1e-12
        assert best_randomized_limit(L) >= 2 - q - 4 / L ** 2 - 1e-12
        cases += 1
    table = {}
    for s in (60000, 30000, 10000, 3000, 1000, 300):
        k, L = regime_of(s, 128000)
        det = best_deterministic(k, L)
        table[str(s)] = {"k": k, "L": L, "randomized_limit": best_randomized_limit(L),
                        "deterministic": None if det is None else float(det[0]),
                        "deterministic_n": None if det is None else det[1]}
    assert table["30000"]["k"] == 4 and table["30000"]["L"] == 2000
    RESULTS["regime_table_M128000"] = table
    passed("V12", "every pair (s, M) is in a slot regime; Corollary 2", cases, t0)


if __name__ == "__main__":
    start = time.time()
    for check in (v1_slot_regime_and_optimum, v2_spt_identities, v3_volume_bound, v10_worked_examples,
                v11_algebra, v12_every_pair, v9_doubling_upper_bound, v6, v7, v8_randomized, v5_theorem2,
        v4_theorem1):
        check()
    RESULTS["checks"] = LOG
    RESULTS["total_cases"] = sum(c["cases"] for c in LOG)
    RESULTS["mode"] = "quick" if QUICK else "full"
    with open("results_quick.json" if QUICK else "results.json", "w") as fh:
        json.dump(RESULTS, fh, indent=1)
    print(f"ALL {len(LOG)} CHECKS PASSED: {RESULTS['total_cases']} cases in {time.time() - start:.0f}s")
