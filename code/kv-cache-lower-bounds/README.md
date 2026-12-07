# Verification suite: Lower Bounds for Non-Clairvoyant KV-Cache Scheduling

These are the three files printed in Appendix C of the [paper](../../papers/kv-cache-lower-bounds.pdf):

- `kvmodel.py`: the model of Feng, Yang and Zhang, the exact clairvoyant optimum and the closed forms;
- `algorithms.py`: the deterministic policies that the adversaries are run against;
- `verify.py`: the twelve checks listed in Table 3 of Appendix B.

They need Python 3 and nothing else. Every check uses exact integer or rational arithmetic.

```
python verify.py            # the full suite, about half a minute
python verify.py --quick    # reduced parameters
```

Each check prints a `PASS` line with the number of cases it covered, and the full run ends with

```
ALL 12 CHECKS PASSED: 655195 cases
```

It also writes `results.json` with the numbers quoted in the paper, such as the smallest ratio each adversary forces and the worst ratio found for serial doubling. The full suite runs on every push.

The scripts that produce the experiments and figures of the paper (`bench.py`, `charts.py`) are not printed in it and are not included here.
