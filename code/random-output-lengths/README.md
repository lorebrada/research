# Code: Random Output Lengths and the Stability of Greedy KV-Cache Admission

This folder holds everything behind the [paper](../../papers/random-output-lengths.pdf): the stability criterion, the numerical methods, the simulator of the finite system, the scripts that produce every table and figure, and a verification suite.

The model is the one of Ao, Dong, Luo and Simchi-Levi (arXiv:2606.15555): a server admits requests while its KV cache has room and evicts the least-progressed request on overflow. With `c_s = E[(P + 1 + s) 1{L > s}]` for prompt length `P` and output length `L`, the eviction-free equilibrium is stable if and only if `G(w) = sum_s c_s w^s` has no zero in the closed unit disk.

## Checking a workload

```python
import numpy as np
from kvstab import theory as Th

# prompts P and output lengths L of a trace, as integer arrays
d = int(L.max())
a = np.bincount(L, weights=P + 1.0, minlength=d + 1) / len(L)
s_ = np.bincount(L, minlength=d + 1) / len(L)
A, S = np.cumsum(a[::-1])[::-1], np.cumsum(s_[::-1])[::-1]
c = A[1:d + 1] + np.arange(d) * S[1:d + 1]          # c_s for s = 0..d-1
print(Th.zeros_in_disk(c))                           # zeros_in_disk == 0 and certified: stable

# prompts independent of the output length: the critical mean prompt of an output-length pmf
law = Th.OutputLaw({l: q for l, q in pmf.items()})
print(Th.critical_prompt_fine(law)["critical_prompt"])
```

`experiments/exp_traces.py` does this for nine public traces, which it downloads from their GitHub repositories on first use.

## Files

| Path | What it is |
|---|---|
| `kvstab/core.py` | laws of `(P, L)`, the weights `c_s`, exact Schur-Cohn test in rational arithmetic, the nonlinear fluid map with LPF eviction |
| `kvstab/theory.py` | the boundary curve `R(e^{i theta})`, the critical mean prompt, the certified zero counter, discretized length families |
| `kvstab/traces.py` | download and parse the Azure 2023, BurstGPT, Mooncake and ServeGen traces |
| `kvstab/simulate.py`, `sim/kvsim.c` | the simulator of the finite stochastic system (C, built on first use with `gcc -O3`) |
| `experiments/exp_*.py` | one script per table or figure; each writes a JSON file in `results/` |
| `paper/` | the LaTeX source, and `make_tables.py` and `make_figures.py`, which build every table, number and figure of the paper from `results/` |
| `post/` | the long-form post, built from the same numbers by `build_post.py` |
| `verify.py` | the verification suite |

## Reproducing

```
pip install numpy scipy mpmath matplotlib
python verify.py                       # quick checks, a few minutes
python verify.py --full                # the sample sizes quoted in the paper, writes results/verify.json
python experiments/exp_traces.py       # Table 4 and Figure 2; downloads the traces into data/traces
python experiments/exp_families.py     # Table 3 and Figure 1
python experiments/exp_jitter.py       # Table 2
python experiments/exp_caps.py         # Tables 1 and 5 (Table 5 needs the traces)
python experiments/exp_bench.py        # Table 6
python experiments/exp_sim.py adls     # the cycle of Ao et al. in simulation
python experiments/exp_sim.py sweep    # Figure 3, about 20 minutes on two cores
python experiments/exp_sim.py traces   # Table 7, first block
python experiments/exp_sim.py traces40       # Table 7, second block: ten times the memory
python experiments/exp_sim.py replicate40    # trace d and its spread-cap control again, another seed
cd paper && python make_tables.py && python make_figures.py && latexmk -pdf main.tex
cd ../post && python build_post.py     # the post, as one HTML file with its charts embedded
```

`verify.py` prints one `PASS` or `FAIL` line per check and exits with status 1 if any check fails. It checks the exact criterion against the nonlinear fluid map, the Schur-Cohn test against polynomial roots, the theorem on completely monotone laws on random geometric mixtures (zeros located in double precision, and again in 60-digit arithmetic when near the circle) and on power-law tails, the theorem on even lengths exactly, the cap condition against exact tests, the jitter thresholds in rational arithmetic, the crossing rule and the absence of stable islands at every integer prompt, the examples of Ao et al., and the certified zero counter against polynomial roots.

## Where this could be wrong

The theorems are local stability results in the saturated fluid model; nobody has refereed the proofs. Two statements are only numerical: that the stable prompts form a half-line, and the continuum limit behind the rule of thumb. The trace verdicts treat each empirical law as the workload's law; the smoothing used to separate sampling noise from real features is a heuristic. The simulator counts iterations, not time. In the simulations of trace d, whose prompts are short and whose outputs are long and variable, evictions caused by the noise of released memory hide the instability at four admissions per iteration; it shows only at forty, and two control laws and two seeds are thin evidence for its size. The benchmark thresholds assume output lengths uniform on the integers from floor((1-r)l) to floor((1+r)l); one token more or less at an end can flip a verdict near a threshold.
