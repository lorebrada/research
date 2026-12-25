# Research

Papers I've written with Lorenzo Tettamanti on the theory of serving LLMs and on the RISC-V memory model. Each one takes an open question, from a recent paper or a specification, and answers it, with proofs and with code that checks the numbers. We wrote them outside any university and nobody has refereed them yet, so please read them as preprints. If you find a mistake, open an issue or write to me at lorenzolollobrada@gmail.com.

[![checks](https://github.com/lorebrada/research/actions/workflows/checks.yml/badge.svg)](https://github.com/lorebrada/research/actions/workflows/checks.yml) &nbsp; The same list as a page: [lorebrada.github.io/research](https://lorebrada.github.io/research/)

---

### [Closing the Mixed-Size RSW Gap in the RISC-V Memory Model](papers/rvwmo-mixed-size-rsw.pdf)

Lorenzo Bradanini and Lorenzo Tettamanti · 25 December 2026 · 16 pages · [PDF](papers/rvwmo-mixed-size-rsw.pdf) · [BibTeX](#citing) · [code](code/rvwmo-mixed-size-rsw)

<a href="papers/rvwmo-mixed-size-rsw.pdf"><img src="assets/fig-rvwmo-mixed-size-rsw.png" alt="Number of generated mixed-size tests on which a version of the RVWMO axioms and the operational model allow different final states: 1,499 for the base axioms, 345 with the rule that the RISC-V manual suggests, 73 with its transitive version and 9 with the closure rule, all nine explained by an unrelated AMO issue."></a>

The RISC-V manual defines its memory model twice, by axioms and by an abstract machine, and admits that the two disagree on three mixed-size litmus tests, in which an 8-byte and a 4-byte load read the same bytes from the same write. It suggests a new rule to close the gap and asks hardware designers to enforce it already. The rule is not enough: one new test slips past it through store-to-load forwarding, and another slips past its transitive version. A closure rule allows exactly what the machine allows on all 13,800 mixed-size tests we generated, apart from nine that exposed an unrelated disagreement about AMOs, and it provably changes nothing for programs without mixed-size overlap. rmem, the tool that implements the machine, changed its mixed-size semantics in 2021 and now allows one of the manual's three tests.

---

### [Random Output Lengths and the Stability of Greedy KV-Cache Admission](papers/random-output-lengths.pdf)

Lorenzo Bradanini and Lorenzo Tettamanti · 11 December 2026 · 21 pages · [PDF](papers/random-output-lengths.pdf) · [BibTeX](#citing) · [code](code/random-output-lengths)

<a href="papers/random-output-lengths.pdf"><img src="assets/fig-random-output-lengths.png" alt="Mean prompt against the critical prompt of the output-length distribution for nine public traces, on log scales: the six interactive traces lie well above the diagonal, the three ServeGen batch traces below it, one of them at an infinite critical prompt."></a>

Ao, Dong, Luo and Simchi-Levi showed that a server that admits LLM requests until its KV cache is full, and evicts the least-progressed one on overflow, is unstable when every request has the same output length: it falls into eviction cycles that can waste up to half of its throughput. They asked what random output lengths do. The equilibrium is stable exactly when one power series built from the expected memory profile has no zero in the closed unit disk. Long tails never hurt, but concentration does: a narrow mode needs prompts of order E[L]³/(2π² Var L), even lengths never stabilize, and an output cap that a few percent of requests reach can make a stable workload unstable. Six public traces of interactive traffic are stable by wide margins; all three offline batch traces of Alibaba's ServeGen are unstable, each for a different one of these reasons.

---

### [The Exact Stability Region of LLM Inference under a Token Budget and a Batch-Size Limit](papers/llm-stability-region.pdf)

Lorenzo Bradanini and Lorenzo Tettamanti · 4 December 2026 · 21 pages · [PDF](papers/llm-stability-region.pdf) · [BibTeX](#citing)

<a href="papers/llm-stability-region.pdf"><img src="assets/fig-llm-stability-region.png" alt="The ratio of the exact capacity to the capacity allowed by the convex hull, as a function of the prompt length, for 4 and 16 output tokens; it reaches 1 only at multiples of 121 tokens."></a>

Dai, Deng, Li and Peng showed that when a server limits both the tokens and the number of requests in a batch, the rates of prefill and decode tokens it can sustain must lie in a convex hull, and asked whether every point of the hull can actually be reached. The answer is no, because stability depends on the whole distribution of prompt lengths and not only on token rates. For every workload the exact limit is λ < 1/T⋆, where T⋆ is the value of a linear program over batch compositions and ways of cutting prompts into chunks. No scheduler beats it, not even one that knows the future, and a gated pipelined scheduler reaches every rate below it. The hull can overstate capacity by a factor close to 2, and on its decode-heavy edge it is reached only when every prompt length is a multiple of b₀ − k + 1.

---

### [Lower Bounds for Non-Clairvoyant KV-Cache Scheduling](papers/kv-cache-lower-bounds.pdf)

Lorenzo Bradanini and Lorenzo Tettamanti · November 2026 · 31 pages · [PDF](papers/kv-cache-lower-bounds.pdf) · [BibTeX](#citing) · [code](code/kv-cache-lower-bounds)

<a href="papers/kv-cache-lower-bounds.pdf"><img src="assets/fig-kv-cache-lower-bounds.png" alt="Proved bounds on the competitive ratio of the best deterministic non-clairvoyant scheduler, by memory regime, on a log scale from 1 to 1,000."></a>

A scheduler that doesn't know how long each response will be has to decide which requests to keep in GPU memory anyway. Feng, Yang and Zhang gave the first such scheduler with a constant competitive ratio, at most 61.92, and noted that no non-trivial lower bound was known. This paper proves that no deterministic scheduler is better than 3-competitive and no randomized one better than 2-competitive when prompts are long compared with responses, and that a simple doubling strategy is 7-competitive when memory holds one request. Every statement is checked by twelve exact tests over 655,195 cases, and the code is in this repository.

---

### [Minimizing Latency under a KV-Cache Budget Is Strongly NP-Hard, Even with Identical Prompts](papers/kv-cache-np-hard.pdf)

Lorenzo Bradanini and Lorenzo Tettamanti · November 2026 · 32 pages · [PDF](papers/kv-cache-np-hard.pdf) · [BibTeX](#citing)

<a href="papers/kv-cache-np-hard.pdf"><img src="assets/fig-kv-cache-np-hard.png" alt="The reduction on a small instance: five lanes of long frame requests in synchronized waves, and short item requests that fit only in the first four rounds of each wave."></a>

Wang, Ye and Zhou proved that choosing when to start each request under a KV-cache budget, so as to minimize total latency, is NP-hard when prompt lengths differ, and asked whether identical prompts make it easy. The answer is no. The problem stays strongly NP-hard when every request has the same prompt, all arrive at once and every output length is known, and deciding whether all requests can meet a deadline is strongly NP-complete, so unless P = NP there is no pseudo-polynomial algorithm and no FPTAS. The reductions come from 3-Partition and Bin Packing, and the deadline construction is checked with an exact solver on 833 small instances.

---

## Citing

```bibtex
@misc{bradanini2026rvwmo,
  author = {Bradanini, Lorenzo and Tettamanti, Lorenzo},
  title  = {Closing the Mixed-Size RSW Gap in the RISC-V Memory Model},
  year   = {2026},
  month  = dec,
  note   = {Preprint, 16 pages},
  url    = {https://github.com/lorebrada/research/blob/main/papers/rvwmo-mixed-size-rsw.pdf}
}

@misc{bradanini2026outputlengths,
  author = {Bradanini, Lorenzo and Tettamanti, Lorenzo},
  title  = {Random Output Lengths and the Stability of Greedy {KV}-Cache Admission},
  year   = {2026},
  month  = dec,
  note   = {Preprint, 21 pages},
  url    = {https://github.com/lorebrada/research/blob/main/papers/random-output-lengths.pdf}
}

@misc{bradanini2026stability,
  author = {Bradanini, Lorenzo and Tettamanti, Lorenzo},
  title  = {The Exact Stability Region of {LLM} Inference under a Token Budget and a Batch-Size Limit},
  year   = {2026},
  month  = dec,
  note   = {Preprint, 21 pages},
  url    = {https://github.com/lorebrada/research/blob/main/papers/llm-stability-region.pdf}
}

@misc{bradanini2026lowerbounds,
  author = {Bradanini, Lorenzo and Tettamanti, Lorenzo},
  title  = {Lower Bounds for Non-Clairvoyant {KV}-Cache Scheduling},
  year   = {2026},
  month  = nov,
  note   = {Preprint, 31 pages},
  url    = {https://github.com/lorebrada/research/blob/main/papers/kv-cache-lower-bounds.pdf}
}

@misc{bradanini2026nphard,
  author = {Bradanini, Lorenzo and Tettamanti, Lorenzo},
  title  = {Minimizing Latency under a {KV}-Cache Budget Is Strongly {NP}-Hard, Even with Identical Prompts},
  year   = {2026},
  month  = nov,
  note   = {Preprint, 32 pages},
  url    = {https://github.com/lorebrada/research/blob/main/papers/kv-cache-np-hard.pdf}
}
```
