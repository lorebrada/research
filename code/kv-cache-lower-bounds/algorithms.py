"""Deterministic non-clairvoyant algorithms used to exercise the adversaries.

Every algorithm sees only (n, s, M), the round index and the completions so far.



All of them are built on one frame: k = floor(M/(s+1)) slots, and a rule that
says which job to start in a free slot and for how many rounds to probe it
before killing it.
"""
import math
import random


class SlotScheduler:
    def __init__(self, n, s, M):
        self.n = n
        self.k = max(1, M // (s + 1))
        self.done = set()
        self.slots = [None] * self.k          # [job, rounds left in this probe]

    def pick(self, t, free):                   # -> (job, probe length) or None
        raise NotImplementedError

    def step(self, t, newly):
        self.done.update(newly)
        for q in range(self.k):
            sl = self.slots[q]
            if sl is not None and (sl[0] in self.done or sl[1] <= 0):
                self.slots[q] = None
        for q in range(self.k):
            if self.slots[q] is None:
                running = {sl[0] for sl in self.slots if sl is not None}
                free = [i for i in range(self.n) if i not in self.done and i not in running]
                if not free:
                    break
                choice = self.pick(t, free)
                if choice is not None:
                    self.slots[q] = [choice[0], choice[1]]
        batch = set()
        for sl in self.slots:
            if sl is not None:
                batch.add(sl[0])
                sl[1] -= 1
        return batch


class RunToCompletion(SlotScheduler):
    """Never kills: lowest-index unfinished jobs, each run until it completes."""
    def pick(self, t, free):
        return free[0], math.inf


class GeometricRR(SlotScheduler):
    """Phase p probes every unfinished job once for ceil(b^p) rounds."""
    def __init__(self, n, s, M, b=2.0):
        super().__init__(n, s, M)
        self.b, self.phase, self.queue = b, -1, []

    def pick(self, t, free):
        self.queue = [j for j in self.queue if j not in self.done]
        if not self.queue:
            self.phase += 1
            self.queue = [j for j in range(self.n) if j not in self.done]
        for j in self.queue:
            if j in free:
                self.queue.remove(j)
                return j, math.ceil(self.b ** self.phase)
        return None


class DelayedCommit(SlotScheduler):
    """Unit probes in cyclic order before time a0, then run to completion."""
    def __init__(self, n, s, M, a0=0):
        super().__init__(n, s, M)
        self.a0, self.ptr = a0, 0

    def pick(self, t, free):
        if t >= self.a0:




            return free[0], math.inf
        for d in range(self.n):
            j = (self.ptr + d) % self.n
            if j in free:
                self.ptr = (j + 1) % self.n
                return j, 1
        return None


class IdleThenRun(SlotScheduler):
    """Idles before time a0, then runs to completion."""
    def __init__(self, n, s, M, a0=0):
        super().__init__(n, s, M)
        self.a0 = a0

    def pick(self, t, free):
        return (free[0], math.inf) if t >= self.a0 else None


class LongLanes(SlotScheduler):
    """Slot 0 probes geometrically; the other slots run jobs to completion."""
    def __init__(self, n, s, M, b=2.0):
        super().__init__(n, s, M)
        self.b, self.best = b, [0] * n

    def step(self, t, newly):
        self._slot = None
        return super().step(t, newly)

    def pick(self, t, free):
        occupied = sum(1 for sl in self.slots if sl is not None)
        if self.slots[0] is None and occupied == self.k - 1 or self.k == 1:
            j = min(free, key=lambda i: (self.best[i], i))
            length = math.ceil(self.b * self.best[j]) + 1
            self.best[j] = length
            return j, length
        return free[-1], math.inf


class PseudoRandom(SlotScheduler):
    """Seeded pseudo-random rule: random job, probe length a random multiple of
    the longest earlier probe of that job. Deterministic for a fixed seed."""
    def __init__(self, n, s, M, seed=0, lo=1.2, hi=3.0, idle=0.0):
        super().__init__(n, s, M)
        self.rng = random.Random(seed)
        self.best = [0] * n
        self.lo, self.hi, self.idle = lo, hi, idle

    def pick(self, t, free):
        if self.rng.random() < self.idle:
            return None
        j = self.rng.choice(free)
        length = math.ceil(self.best[j] * self.rng.uniform(self.lo, self.hi)) + self.rng.randint(0, 2)
        length = max(1, length)
        self.best[j] = max(self.best[j], length)
        return j, length


def zoo(seeds=range(20)):
    """Named algorithm factories."""
    out = {
        "run-to-completion": RunToCompletion,
        "geometric-rr(b=2)": lambda n, s, M: GeometricRR(n, s, M, 2.0),
        "geometric-rr(b=3)": lambda n, s, M: GeometricRR(n, s, M, 3.0),
        "geometric-rr(b=1.5)": lambda n, s, M: GeometricRR(n, s, M, 1.5),
        "long-lanes(b=2)": lambda n, s, M: LongLanes(n, s, M, 2.0),
    }
    for sd in seeds:
        out[f"pseudo-random({sd})"] = (lambda sd: lambda n, s, M: PseudoRandom(n, s, M, sd))(sd)
        out[f"pseudo-random-idle({sd})"] = (lambda sd: lambda n, s, M: PseudoRandom(n, s, M, 1000 + sd,
    idle=0.2))(sd)
    return out
