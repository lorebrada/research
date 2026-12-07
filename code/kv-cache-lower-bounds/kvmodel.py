"""KV-cache scheduling model of Feng, Yang and Zhang (arXiv:2601.22996, Section 2.1).

A job with prompt length s and progress u occupies s + u + 1 units of memory in a
round in which it is processed. A job that is not in the batch of a round loses
its progress (kill-and-restart). Job i completes at the first time t with
u_{i,t} = o_i, and the objective is the sum of completion times.
"""
import heapq
import itertools
from fractions import Fraction
from functools import lru_cache


def simulate(make_alg, n, s, M, o, horizon=None, stop_at_first=False, max_rounds=10**8):
    """Run a deterministic non-clairvoyant algorithm on the instance (n, s, M, o).

    make_alg(n, s, M) creates the algorithm; it exposes step(t, newly), where
    newly is the tuple of jobs that completed at time t, and returns the batch
    B_t. It never sees o. Returns (C, trace): completion times (None for jobs
    unfinished when the run is cut) and trace[t] = B_t as a sorted tuple.
    """
    alg = make_alg(n, s, M)
    u = [0] * n
    C = [None] * n
    trace, intern = [], {}
    newly = ()
    prev = ()
    t = 0
    left = n
    while left and (horizon is None or t < horizon):
        B = tuple(sorted(alg.step(t, newly)))
        B = intern.setdefault(B, B)
        for i in prev:                       # a job that leaves the batch is killed
            if i not in B and C[i] is None:
                u[i] = 0
        mem = 0
        for i in B:
            assert C[i] is None, "a finished job was scheduled"
            mem += s + u[i] + 1
        assert mem <= M, "memory budget violated"
        trace.append(B)
        done = []
        for i in B:
            u[i] += 1
            if u[i] == o[i]:
                C[i] = t + 1
                done.append(i)
        newly = tuple(done)
        left -= len(done)
        prev = B
        t += 1
        if done and stop_at_first:
            break
        if t > max_rounds:
            raise RuntimeError("algorithm does not terminate")
    return C, trace


def progress_from_trace(trace, n, upto):
    """Progress vectors U[0..upto] obtained by replaying the batches trace[0..upto-1]
    on jobs that never complete, and the record m_j = max_{t <= upto} u_{j,t}."""



    u = [0] * n
    m = [0] * n
    for t in range(upto):
        B = trace[t]
        for i in range(n):
            u[i] = u[i] + 1 if i in B else 0
            if u[i] > m[i]:
                m[i] = u[i]
    return tuple(u), m


def spt(x):
    """SPT(x) = sum_r (n - r + 1) x_(r): cost of the sequential shortest-first order."""
    p = sorted(x)
    n = len(p)
    return sum((n - r) * p[r] for r in range(n))


def spt_slots(x, k):
    """Cost of the round-robin shortest-first schedule on k slots (Lemma 5)."""
    p = sorted(x)
    n = len(p)
    return sum(((n - 1 - r) // k + 1) * p[r] for r in range(n))


def feasible_batches(n, s, M, state):
    """All non-empty memory-feasible batches of unfinished jobs in a progress state."""
    alive = [i for i in range(n) if state[i] >= 0]
    out = []
    for r in range(1, len(alive) + 1):
        for B in itertools.combinations(alive, r):
            if sum(s + state[i] + 1 for i in B) <= M:
                out.append(B)
    return out


@lru_cache(maxsize=None)
def opt_exact(n, s, M, o, start=None):
    """Exact clairvoyant optimum by Dijkstra over progress states.

    Returns the minimum of sum_i (C_i - now) over all feasible continuations from
    the progress vector `start` (default: all zeros at time 0). Finished jobs are
    marked by -1. The cost of a round is the number of unfinished jobs.
    """
    if start is None:
        start = (0,) * n
    goal = (-1,) * n
    dist = {start: 0}
    heap = [(0, start)]
    while heap:
        d, st = heapq.heappop(heap)
        if st == goal:
            return d
        if d > dist[st]:
            continue
        alive = sum(1 for v in st if v >= 0)
        for B in feasible_batches(n, s, M, st):
            nxt = list(st)
            for i in range(n):
                if st[i] < 0:
                    continue
                if i in B:
                    nxt[i] = st[i] + 1
                    if nxt[i] == o[i]:
                        nxt[i] = -1
                else:
                    nxt[i] = 0
            nxt = tuple(nxt)
            nd = d + alive
            if nd < dist.get(nxt, float("inf")):
                dist[nxt] = nd
                heapq.heappush(heap, (nd, nxt))
    raise RuntimeError("goal not reachable")




def slot_regime(k, L):
    """Parameters (s, M) with (k+1)(s+1) > M >= k(s+L): exactly k slots for lengths <= L."""
    s = k * L
    M = k * (k + 1) * L
    assert (k + 1) * (s + 1) > M >= k * (s + L)
    return s, M


def trunc_geom(q, L):
    """Truncated geometric law on {1..L}: P(l) = (1-q)^(l-1) q for l < L, rest at L."""
    q = Fraction(q)
    pmf = {l: (1 - q) ** (l - 1) * q for l in range(1, L)}
    pmf[L] = (1 - q) ** (L - 1)
    assert sum(pmf.values()) == 1
    return pmf


def doubling_rr_cost(o):
    """Completion times of the serial doubling round-robin (Section 6), computed
    directly: in phase p every unfinished job, in index order, is run for 2^p
    rounds or until it completes. A job that is alone is never out of the batch,
    so by the rules of the model it keeps its progress and simply runs on."""
    n = len(o)
    C = [None] * n
    t, p, left = 0, 0, n
    if n == 1:
        return [o[0]]
    while left:
        q = 1 << p
        for i in range(n):
            if C[i] is None:
                if o[i] <= q:
                    t += o[i]
                    C[i] = t
                    left -= 1
                    if left == 1:
                        r = C.index(None)
                        C[r] = t + o[r]
                        return C
                else:
                    t += q
        p += 1
    return C


def doubling_rr_virtual(o):
    """The same schedule with every probe charged from scratch (the quantity
    bounded in the proof of Proposition 1); it dominates doubling_rr_cost."""
    n = len(o)
    C = [None] * n
    t, p, left = 0, 0, n
    while left:
        q = 1 << p
        for i in range(n):
            if C[i] is None:
                if o[i] <= q:
                    t += o[i]
                    C[i] = t
                    left -= 1
                else:
                    t += q
        p += 1
    return C
