# Code: Closing the Mixed-Size RSW Gap in the RISC-V Memory Model

This folder holds everything behind the [paper](../../papers/rvwmo-mixed-size-rsw.pdf): an executable byte-granular model of the RVWMO axioms, a reimplementation of the operational model of the RISC-V manual (rmem's Flat model, in its 2018 and 2021 versions), the hand-written tests, the test generators, the raw results of every run, the scripts that build the paper's tables, numbers and figures, and a verification suite. Python 3.8 or later, standard library only (matplotlib for the figures).

The RISC-V manual's section *Known Issues* lists three mixed-size litmus tests that the axioms allow and the operational model forbids, and suggests a new rule of preserved program order. The paper shows that the rule misses NEW-1 and that its transitive version misses NEW-2, proposes a closure rule (a store follows in the global memory order every memory operation that reaches it through steps of preserved program order and between overlapping loads), proves the rule conservative for programs whose overlapping accesses have equal footprints, and checks it against the operational model on 13,800 generated tests.

## Running a test

```
python3 keytests.py tests/NEW-1.litmus      # verdict of every model on a test
python3 driver.py tests/NEW-1.litmus Pstar  # final states of the axioms with the closure rule
```

`keytests.py` prints `A` (the `exists` condition is reachable) or `F` for each model:

| Key | Model |
|---|---|
| `ax` | RVWMO axioms |
| `axL`, `axLfix` | with the manual's suggested rule, once and iterated to a fixpoint |
| `axP`, `axPfix` | with the rule over paths of preserved program order, and also over chains of overlapping loads |
| `axS` | with the closure rule (`Pstar` in the code, rule C in the paper) |
| `opM` | operational model, Flat-2018: the semantics that the manual describes |
| `opR` | operational model, Flat-2021: rmem after commits 9ffc32f and 32ee498 |

## Files

| Path | What it is |
|---|---|
| `litmus.py` | parser for RISC-V litmus tests in herd's format |
| `semantics.py` | ALU, byte and AMO helpers shared by both models |
| `axiomatic.py` | the RVWMO axioms, byte by byte, with the optional rules |
| `flat.py` | the operational model, transcribed from rmem's Lem source, with Sail's instruction steps |
| `driver.py`, `keytests.py` | run the models on one test, or the key tests on all models |
| `gen.py` | the generators of family F, family K and the random tests |
| `search.py` | runs every model on generated tests and stores the sets of final states |
| `validate.py`, `logs.py` | compare a model with the results recorded in the official RISC-V litmus suite |
| `analyze.py` | summary of a search run |
| `tests/` | KI-19, KI-20, KI-21 (the manual's tests), NEW-1, NEW-2, AMO-1 |
| `results/` | raw results: `search-*.jsonl.gz` (one record per generated test, with the set of final states of every model) and `validate-*.tsv` (one line per test of the official suite) |
| `paper/` | the LaTeX source, and `make_tables.py` and `make_figures.py`, which build every table, number and figure of the paper from `results/` |
| `post/` | the long-form post, built from the same numbers by `build_post.py` |
| `verify.py` | the verification suite |

## Reproducing

```
python3 verify.py                       # key tests, a sample of the generated tests re-run, the paper's claims checked
python3 verify.py --full                # every generated test re-run, several hours on two cores
python3 search.py family4               # family K, about 5 minutes on two cores
python3 search.py random 3000 7         # the random tests
python3 search.py family                # family F, about an hour
git clone https://github.com/litmus-tests/litmus-tests-riscv /tmp/litmus-tests-riscv
python3 validate.py axiomatic           # against herd's recorded results; RULE=Pstar for the closure rule
SEM=manual TAG=flat-manual python3 validate.py flat
SEM=rmem2021 TAG=flat-rmem2021 python3 validate.py flat
cd paper && python3 make_tables.py && python3 make_figures.py && pdflatex main && pdflatex main
cd ../post && python3 build_post.py     # the post, as one HTML file with its charts embedded
```

`search.py` writes uncompressed `results/search-*.jsonl`; the scripts read either form. `validate.py` expects the litmus suite in `/tmp/litmus-tests-riscv` (set `SUITE` to change it).

## Scope

Naturally aligned accesses only. The operational model is a reimplementation, not rmem itself: it reproduces rmem's recorded results on the non-mixed-size tests of the official suite, but those do not exercise its mixed-size logic, which rests on our reading of rmem's code. The proofs have not been refereed.
