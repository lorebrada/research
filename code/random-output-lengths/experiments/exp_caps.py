"""Caps: a geometric output law cut at d tokens, and the cap of ServeGen's offline trace d.

For L = min(Geom, d) with mean of the uncapped law mu, the atom at d has mass alpha = q^(d-1).
We compare the necessary condition of the cap proposition, pbar > (alpha d - 1)/(1 - alpha), with
the exact critical mean prompt. For the trace we test three versions of its joint law: as
recorded, without the requests that hit the cap, and with the cap spread uniformly over the last
10% of the range (a random max_tokens). Writes results/caps.json.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from kvstab import theory as Th  # noqa: E402


def capped_geometric(mu: float, d: int) -> dict:
    q = 1 - 1 / mu
    pmf = {l: (1 - q) * q ** (l - 1) for l in range(1, d)}
    pmf[d] = q ** (d - 1)
    return pmf


def main(folder: str | None = None):
    out = {"geometric": [], "trace": []}
    mu = 200.0
    for d in (50, 100, 200, 300, 400, 600, 800, 1200):
        pmf = capped_geometric(mu, d)
        alpha = pmf[d]
        bound = (alpha * d - 1) / (1 - alpha)
        law = Th.OutputLaw(pmf)
        p = Th.critical_prompt_fine(law)["critical_prompt"]
        out["geometric"].append({"mu": mu, "cap": d, "alpha": alpha, "bound": bound, "critical_prompt": p,
                                 "mean_output": law.mean})
        print(f"geometric mean {mu:.0f} capped at {d:5d}: alpha={alpha:.4f} bound={bound:8.2f} p*={p:8.2f}", flush=True)
    if folder and os.path.exists(folder):
        from kvstab import traces as T
        import exp_traces as ET
        P, L = T.load("servegen-offline-d", folder)
        d = int(L.max())
        rng = np.random.default_rng(5)
        spread = L.copy()
        capped = L == d
        spread[capped] = rng.integers(int(0.9 * d), d + 1, size=int(capped.sum()))
        for label, (PP, LL) in {"as recorded": (P, L),
                                "without capped requests": (P[~capped], L[~capped]),
                                "cap spread over the last 10%": (P, spread)}.items():
            z = Th.zeros_in_disk(ET.joint_weights(PP, LL))
            dd = int(LL.max())
            a = float(np.mean(LL == dd))
            ratio = a * (float(PP[LL == dd].mean()) + dd) / (float(PP.mean()) + 1)
            out["trace"].append({"trace": "servegen-offline-d", "version": label, "requests": int(len(LL)),
                                 "mean_prompt": float(PP.mean()), "zeros_in_disk": z["zeros_in_disk"],
                                 "certified": z["certified"], "cap_ratio": ratio})
            print(f"offline-d {label:30s}: zeros of G in the disk = {z['zeros_in_disk']} "
                  f"(certified {z['certified']}), c_(d-1)/c_0 = {ratio:.3f}", flush=True)
    json.dump(out, open(ROOT / "results" / "caps.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data" / "traces"))
