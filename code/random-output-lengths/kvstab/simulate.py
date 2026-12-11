"""Run the C simulator (sim/kvsim.c) of the finite, stochastic admission model."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BINARY = ROOT / "sim" / "kvsim"


def build(force: bool = False) -> Path:
    src = ROOT / "sim" / "kvsim.c"
    if force or not BINARY.exists() or BINARY.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["gcc", "-O3", "-march=native", "-o", str(BINARY), str(src), "-lm"], check=True)
    return BINARY


def write_pairs(prompts: np.ndarray, outputs: np.ndarray, path: str) -> str:
    arr = np.empty(2 * len(prompts), dtype=np.int32)
    arr[0::2] = np.asarray(prompts, dtype=np.int32)
    arr[1::2] = np.asarray(outputs, dtype=np.int32)
    arr.tofile(path)
    return path


def run(prompts, outputs, M: int, iters: int, burnin: int, seed: int = 1, resume: bool = False,
        series_every: int = 0):
    """Simulate; returns the summary dict (and the time series if series_every > 0)."""
    build()
    with tempfile.TemporaryDirectory() as tmp:
        pairs = write_pairs(np.asarray(prompts), np.asarray(outputs), os.path.join(tmp, "pairs.bin"))
        cmd = [str(BINARY), pairs, str(int(M)), str(int(iters)), str(int(burnin)), str(int(seed)),
               "1" if resume else "0"]
        series_path = os.path.join(tmp, "series.bin")
        if series_every:
            cmd += [series_path, str(int(series_every))]
        out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
        res = json.loads(out)
        if series_every:
            res["series"] = np.fromfile(series_path, dtype=np.float32).reshape(-1, 3)
    return res


def fluid_rate(prompts, outputs, M: float) -> float:
    """x* = M / E[g] for the empirical law of the given pairs."""
    p = np.asarray(prompts, dtype=float)
    l = np.asarray(outputs, dtype=float)
    g = l * (p + 1) + l * (l - 1) / 2
    return M / g.mean()
