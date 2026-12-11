"""Write numbers.tex and every table of the paper from the results in ../results."""

from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"


def load(name):
    return json.load(open(RES / name))


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}\\%"


def fmt(x, digits=2):
    return f"{x:,.{digits}f}".replace(",", "{,}")


def num(x):
    return f"{x:,}".replace(",", "{,}")


macros: dict[str, str] = {}


def M(name, value):
    macros[name] = value


# ----------------------------------------------------------------------------- verification counts
V = load("verify.json")
M("FluidTested", num(V["fluid_map_vs_criterion"]["laws"]))
M("SchurAgree", num(V["schur_cohn_vs_roots"]["agree"]))
M("CMTested", num(V["completely_monotone_mixtures"]["mixtures"]))
M("EvenTested", num(V["even_lengths"]["laws"]))
M("OddTested", num(V["odd_lattices"]["laws"]))
M("CapTested", num(V["cap_condition"]["laws"]))
M("ZeroCounterTested", num(V["certified_zero_counter"]["laws"]))
cr = V["crossing_rule_and_no_islands"]
M("NoIslandLaws", num(cr["agree"] + cr["integer_ties"] + cr["islands"]))
M("CrossAgree", num(cr["agree"]))
M("CrossTies", num(cr["integer_ties"]))
ex = V["examples"]
M("TwoSevenRhoSeventeen", ex["rho_27_l0_17"])
M("TwoSevenRhoEighteen", ex["rho_27_l0_18"])
M("ExFourRho", f"{float(ex['rho_ex4']):.4f}")
M("ExFiveRho", f"{float(ex['rho_ex5']):.4f}")

# ----------------------------------------------------------------------------- jitter
J = load("jitter.json")
rows = J["jitter"]
M("JitterMaxDevHundred", pct(max(abs(r["ratio"] - 1) for r in rows if r["ell"] == 100), 2))
M("JitterMaxDevEightHundred", pct(max(abs(r["ratio"] - 1) for r in rows if r["ell"] == 800), 3))
ells = sorted({r["ell"] for r in rows})
names = list(dict.fromkeys(r["jitter"] for r in rows))
pretty = {"two consecutive {0,1}, p=1/2": r"$\{0,1\}$, equal weights",
          "two consecutive {0,1}, p=1/5": r"$\{0,1\}$, weights $\tfrac15,\tfrac45$",
          "uniform {-1,0,1}": r"uniform on $\{-1,0,1\}$",
          "uniform {-2,...,2}": r"uniform on $\{-2,\dots,2\}$",
          "binomial(4,1/2)-2": r"binomial$(4,\tfrac12)-2$",
          "skewed {0,1,3}": r"$\{0,1,3\}$, weights $\tfrac12,\tfrac3{10},\tfrac15$"}
lines = [r"\begin{table}[tbp]", r"\centering\small",
         r"\caption{Exact critical mean prompt $p^\star$ divided by $m^3/(2\pi^2v)$ for $L=\ell+J$ "
         r"(\cref{thm:jitter}). The ratio tends to one for every jitter law.}", r"\label{tab:jitter}",
         r"\begin{tabular}{lc" + "c" * len(ells) + "}", r"\toprule",
         r"Jitter $J$ & $v$ & " + " & ".join(f"$\\ell={e}$" for e in ells) + r" \\", r"\midrule"]
for n in names:
    rr = {r["ell"]: r for r in rows if r["jitter"] == n}
    v = rr[ells[0]]["v"]
    lines.append(f"{pretty.get(n, n)} & {v:.3g} & " + " & ".join(f"{rr[e]['ratio']:.4f}" for e in ells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(HERE / "table_jitter.tex").write_text("\n".join(lines) + "\n")

# ----------------------------------------------------------------------------- families
F = load("families.json")
tab = F["table"]


def kap(row, m):
    return row[f"m{m}"]["kappa_star"]


small = [abs(kap(r, 250) - kap(r, 1000)) for r in tab if max(kap(r, 250), kap(r, 1000)) < 1]
large = [abs(kap(r, 250) - kap(r, 1000)) / kap(r, 1000) for r in tab if kap(r, 1000) >= 1]
M("FamScaleAbs", f"{max(small):.4f}")
M("FamScaleRel", pct(max(large), 1))


def rule_err(fams, kmin):
    errs = [abs(r["rule"] - kap(r, 1000)) / kap(r, 1000) for r in tab
            if r["family"] in fams and kap(r, 1000) >= kmin]
    return max(errs)


M("RuleErrGL", pct(rule_err(("gamma", "lognormal"), 0.5), 0))
M("RuleErrWU", pct(rule_err(("weibull", "uniform"), 0.5), 0))
M("RuleErrAllFour", pct(rule_err(("gamma", "lognormal", "weibull", "uniform"), 4), 0))
for fam in ("gamma", "lognormal", "weibull"):
    M("CVBroad" + fam.capitalize(), f"{F['cv_broad'][fam]['cv']:.2f}")
param_name = {"gamma": "k", "lognormal": r"\sigma", "weibull": "k", "uniform": "w"}
fam_label = {"gamma": "gamma", "lognormal": "lognormal", "weibull": "Weibull", "uniform": "uniform"}
lines = [r"\begin{table}[tbp]", r"\centering\small",
         r"\caption{Critical ratio $\kappa^\star=p^\star/\E[L]$ for $L=\mathrm{round}(mX)$, with $X$ of mean one, "
         r"at $m=250$ and $m=1000$; rule: $1/(2\pi^2\CV^2)-1/2$; harmonic: $\theta^\star m/(2\pi)$ at $m=1000$. "
         r"Shapes: gamma $k$, lognormal $\sigma$, Weibull $k$, uniform on $[1-w,1+w]$. "
         r"\emph{Stable}: stable with empty prompts; for each family the first such law is shown.}",
         r"\label{tab:families}",
         r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Family & Shape & $\CV$ & $\kappa^\star$ ($m{=}250$) & $\kappa^\star$ ($m{=}1000$) & Rule & Harmonic \\",
         r"\midrule"]
for fam in ("gamma", "lognormal", "weibull", "uniform"):
    rows_f = [r for r in tab if r["family"] == fam]
    rows_f.sort(key=lambda r: r["cv"])
    shown = [r for r in rows_f if kap(r, 1000) > 0]
    stable = [r for r in rows_f if kap(r, 1000) <= 0]
    if stable:
        shown.append(stable[0])
    for i, r in enumerate(shown):
        k250, k1000 = kap(r, 250), kap(r, 1000)
        st = k1000 <= 0
        h = r["m1000"]["harmonic"]
        lines.append(f"{fam_label[fam] if i == 0 else ''} & ${param_name[fam]}={r['param']:g}$ & {r['cv']:.3f} & "
                     + (r"\emph{stable}" if k250 <= 0 else f"{k250:.4f}") + " & "
                     + (r"\emph{stable}" if st else f"{k1000:.4f}")
                     + f" & ${r['rule']:.4f}$ & " + ("n/a" if st else f"{h:.3f}") + r" \\")
    if fam != "uniform":
        lines.append(r"\addlinespace")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(HERE / "table_families.tex").write_text("\n".join(lines) + "\n")

# ----------------------------------------------------------------------------- caps
C = load("caps.json")
lines = [r"\begin{table}[tbp]", r"\centering\small",
         r"\caption{A geometric output law of mean $200$ capped at $d$ tokens: mass $\alpha$ of the atom at $d$, "
         r"the necessary condition of \cref{prop:cap} and the exact critical mean prompt $p^\star$ "
         r"(prompts independent of $L$).}", r"\label{tab:caps}",
         r"\begin{tabular}{rrrr}", r"\toprule",
         r"Cap $d$ & $\alpha$ & $(\alpha d-1)/(1-\alpha)$ & $p^\star$ \\", r"\midrule"]
for r in C["geometric"]:
    lines.append(f"{r['cap']} & {r['alpha']:.4f} & {r['bound']:.1f} & {r['critical_prompt']:.1f}" + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(HERE / "table_caps.tex").write_text("\n".join(lines) + "\n")

lines = [r"\begin{table}[tbp]", r"\centering\small",
         r"\caption{ServeGen offline trace d and two modified versions: the ratio $c_{d-1}/c_0$ of "
         r"\cref{prop:cap} and the number of zeros of $G$ in the unit disk (certified).}",
         r"\label{tab:capcontrols}",
         r"\begin{tabular}{lrrrr}", r"\toprule",
         r"Version & Requests & $\E[P]$ & $c_{d-1}/c_0$ & Zeros in $\D$ \\", r"\midrule"]
for r in C["trace"]:
    lines.append(f"{r['version'].replace('10%', 'tenth')} & {num(r['requests'])} & {r['mean_prompt']:.1f} & {r['cap_ratio']:.3f} & "
                 f"{num(r['zeros_in_disk'])}" + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(HERE / "table_capcontrols.tex").write_text("\n".join(lines) + "\n")

# ----------------------------------------------------------------------------- traces
T = load("traces.json")
tr = {r["name"]: r for r in T["traces"]}
label = {"azure-conv": "Azure 2023 conversation", "azure-code": "Azure 2023 code",
         "burstgpt-chatgpt": "BurstGPT ChatGPT", "burstgpt-gpt4": "BurstGPT GPT-4",
         "mooncake-conversation": "Mooncake conversation", "mooncake-toolagent": "Mooncake tool and agent",
         "servegen-offline-d": "ServeGen offline d", "servegen-offline-e": "ServeGen offline e",
         "servegen-offline-f": "ServeGen offline f"}
interactive = ["azure-conv", "azure-code", "burstgpt-chatgpt", "burstgpt-gpt4", "mooncake-conversation",
               "mooncake-toolagent"]
margins = [tr[n]["mean_prompt"] / max(tr[n]["critical_prompt"], 1e-9) for n in interactive]
M("TrMarginMin", f"{min(margins):.0f}")
M("TrMarginMax", f"{max(margins):,.0f}".replace(",", "{,}"))
M("AzConvPeriod", f"{tr['azure-conv']['critical_period']:.0f}")
M("GptFourPeriod", f"{tr['burstgpt-gpt4']['critical_period']:,.0f}".replace(",", "{,}"))
d, e, f = tr["servegen-offline-d"], tr["servegen-offline-e"], tr["servegen-offline-f"]
M("OffDCapShare", pct(d["cap_share"], 1))
M("OffDPromptAtCap", f"{d['mean_prompt_at_cap']:.0f}")
M("OffDPrompt", f"{d['mean_prompt']:.1f}")
M("OffDCapRatio", f"{d['cap_ratio']:.3f}")
M("OffDZeros", num(d["joint"]["zeros_in_disk"]))
def sci(x):
    e = math.floor(math.log10(abs(x)))
    return f"{x / 10 ** e:.1f}\\times10^{{{e}}}"


M("OffDInnermost", sci(1 - d["innermost_zero_modulus"]))
M("OffDGrowthPerThousand", pct(d["growth_per_iteration"] ** 1000 - 1, 1))
M("OffEPrompt", f"{e['mean_prompt']:.0f}")
M("OffEMaxLoss", pct(1 - e["fixed_cycle_ratio_at_mean_prompt"], 2))
M("OffFCoreShare", pct(f["core"]["share"], 0))
M("OffFCoreMean", f"{f['core']['mean']:.0f}")
M("OffFCoreSd", f"{f['core']['sd']:.0f}")
M("OffFPeriod", f"{f['critical_period']:.0f}")
M("OffFPstar", num(round(f["critical_prompt"])))
M("OffFPrompt", num(round(f["mean_prompt"])))
M("OffFGrowthPerThousand", pct(f["growth_per_iteration"] ** 1000 - 1, 1))
r1 = [r for r in T["marginals"] if r["name"] == "servegen-r1" and r["requests_est"] >= 1000]
M("ROneCritRange", f"{min(r['critical_prompt_smoothed'] for r in r1):.0f} to "
                   f"{max(r['critical_prompt_smoothed'] for r in r1):.0f}")


def pfmt(x):
    if x == math.inf:
        return r"$\infty$"
    if x < 0:
        return r"$<0$"
    return f"{x:,.1f}".replace(",", "{,}")


lines = [r"\begin{table}[tbp]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\caption{Public traces. $p^\star$: critical mean prompt of the empirical output law, with the period "
         r"$2\pi/\theta^\star$ of its resonance in tokens; smoothed: the same after a Gaussian kernel of two tokens. "
         r"Zeros: zeros of $G$ in the unit disk for the joint law of $(P,L)$, certified; zero means stable.}",
         r"\label{tab:traces}",
         r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r"Trace & Requests & $\E[P]$ & $\E[L]$ & $\CV$ & $p^\star$ & Period & Smoothed & Zeros \\", r"\midrule"]
for n in label:
    r = tr[n]
    per = "n/a" if r["critical_period"] is None else fmt(r["critical_period"], 0)
    lines.append(f"{label[n]} & {num(r['requests'])} & {fmt(r['mean_prompt'], 0)} & {fmt(r['mean_output'], 0)} & "
                 f"{r['cv_output']:.2f} & {pfmt(r['critical_prompt'])} & {per} & "
                 f"{pfmt(r['critical_prompt_smoothed'])} & {num(r['joint']['zeros_in_disk'])}" + r" \\")
    if n == "mooncake-toolagent":
        lines.append(r"\addlinespace")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(HERE / "table_traces.tex").write_text("\n".join(lines) + "\n")

# ----------------------------------------------------------------------------- benchmarks
B = load("bench.json")
lines = [r"\begin{table}[tbp]", r"\centering\small",
         r"\caption{Benchmark settings with uniform output lengths. Cycle: throughput of the maximal-eviction cycle "
         r"relative to $x^\star$ when every request has the same lengths ($r=0$). $r^\star$: smallest range ratio at "
         r"which the equilibrium is stable, rounded up to three decimals (stable there and at every larger ratio we "
         r"tested), with the coefficient of variation it gives and the value predicted by the rule~\eqref{eq:rule}.}", r"\label{tab:bench}",
         r"\begin{tabular}{rrrrrrr}", r"\toprule",
         r"Input & Output & $\kappa$ & Cycle ($r=0$) & $r^\star$ & $\CV$ at $r^\star$ & Rule $r$ \\", r"\midrule"]
def range_up(r):
    """The threshold range ratio rounded up to three decimals, and the CV of the integer law it gives."""
    rc = math.ceil(r["smallest_stable_range_ratio"] * 1000) / 1000
    lo, hi = int(r["output"] * (1 - rc)), int(r["output"] * (1 + rc))
    n = hi - lo + 1
    return rc, math.sqrt((n * n - 1) / 12) / ((lo + hi) / 2)


for r in B:
    rc, cv = range_up(r)
    lines.append(f"{r['input']} & {r['output']} & {r['kappa']:g} & {r['fixed_cycle_ratio']:.3f} & "
                 f"{rc:.3f} & {cv:.3f} & {r['rule_range_ratio']:.3f}" + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(HERE / "table_bench.tex").write_text("\n".join(lines) + "\n")
for r in B:      # the rounded-up thresholds printed in the table were checked, with every law 0.06 above them
    assert r["rounded_up_ratio"] == range_up(r)[0] and not r["unstable_from_rounded_up"], r
M("BenchRoundedUpLaws", num(sum(r["laws_checked_from_rounded_up"] for r in B)))
b0 = next(r for r in B if (r["input"], r["output"]) == (1024, 1024))   # the two laws differ by one token
assert sum(abs(a - b) for a, b in zip(b0["law_below_threshold"], b0["law_at_threshold"])) == 1
M("BenchEndsUnstable", f"${b0['law_below_threshold'][0]}$ to ${b0['law_below_threshold'][1]}$")
M("BenchEndsStable", f"${b0['law_at_threshold'][0]}$ to ${b0['law_at_threshold'][1]}$")
M("BenchEndsPUnstable", f"{b0['p_star_below_threshold']:.1f}")
M("BenchEndsPStable", f"{b0['p_star_at_threshold']:.1f}")

# ----------------------------------------------------------------------------- simulations
A = load("sim_adls.json")
a = A["100/400"]
M("SimFixedRestart", f"{a['restart']['throughput_ratio']:.4f}")
M("SimFixedPred", f"{a['predicted_cycle_ratio']:.4f}")
M("SimFixedResume", f"{a['resume']['throughput_ratio']:.4f}")
M("SimFixedRecompute", f"{a['resume']['recompute_per_decoded']:.3f}")
M("SimLines", str(sum(1 for _ in open(HERE.parent / "sim" / "kvsim.c"))))
S = load("sim_sweep.json")
crit = {(r["kappa"], r["x_star_target"]): r["critical_cv"] for r in S["runs"]}
M("SimSweepCaption", "Two independent runs per point; critical CVs " + ", ".join(
    f"{c:.3f} ($\\kappa={k:g}$)" for (k, x), c in sorted(crit.items()) if x == 4) + "; the dashed curve repeats "
    r"$\kappa=1$ with ten times the memory.")
ST = load("sim_traces.json")
st = {(r["name"], r["variant"]): r for r in ST}
inter = [st[(n, None)]["resume"]["recompute_per_decoded"] for n in interactive]
M("SimInteractiveRecompute", f"{100 * min(inter):.0f} to {100 * max(inter):.0f}\\%")
sf, se = st[("servegen-offline-f", None)], st[("servegen-offline-e", None)]
M("SimOffFLoss", pct(1 - sf["restart"]["throughput_ratio"], 1))
M("SimOffFRecompute", pct(sf["resume"]["recompute_per_decoded"], 0))
M("SimOffELoss", pct(1 - se["restart"]["throughput_ratio"], 1))
rows40 = {}
if (RES / "sim_traces40.json").exists():
    rows40 = {(r["name"], r["variant"]): r for r in load("sim_traces40.json")}
lines = [r"\begin{table}[tbp]", r"\centering\small",
         r"\caption{Simulated traces, $2\times10^5$ iterations, memory sized for $x^\star\approx4$ admissions per "
         r"iteration" + (r" (and $40$ for the batch traces, second block)" if rows40 else "") +
         r". Trace d is followed by its two stable controls of \cref{tab:capcontrols}; $\sigma$ is the ratio of "
         r"the memory surplus to the noise of released memory defined in \cref{sec:sim}" +
         r". Throughput relative to $x^\star$ under restart semantics; evictions per iteration under restart "
         r"semantics; recomputed tokens per decoded token under resume semantics.}", r"\label{tab:simtraces}",
         r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Trace & $x^\star$ & $\sigma$ & Throughput & Evictions & Recompute \\", r"\midrule"]


def simrow(r, name):
    return (f"{name} & {r['x_star']:.0f} & {r['slack']:.2f} & {r['restart']['throughput_ratio']:.4f} & "
            f"{r['restart']['evictions_per_iter']:.3f} & {r['resume']['recompute_per_decoded']:.3f}" + r" \\")


def simname(n, var):
    return label[n] + (f", {var}" if var else "")


def ordered(rows_):
    """Each trace in its order, with trace d's controls right after it."""
    out = []
    for (n, var), r in rows_.items():
        if var is None:
            out.append(((n, var), r))
            out += [((m, v), q) for (m, v), q in rows_.items() if m == n and v is not None]
    return out


for (n, var), r in ordered(st):
    lines.append(simrow(r, simname(n, var)))
if rows40:
    lines.append(r"\addlinespace")
    for (n, var), r in ordered(rows40):
        lines.append(simrow(r, simname(n, var)))
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(HERE / "table_simtraces.tex").write_text("\n".join(lines) + "\n")

# trace d against its stable controls, and the ratio of memory surplus to the noise of released memory
# (field 'slack' of the simulation results, see experiments/exp_sim.py)
D, W, SP = "servegen-offline-d", "without capped requests", "cap spread over the last tenth"
for tag, rows_ in (("Four", st), ("Forty", rows40)):
    if not rows_:
        continue
    for key, nm in (((D, None), "SimD"), ((D, SP), "SimDSpread"), ((D, W), "SimDWithout")):
        r = rows_[key]
        M(f"{nm}Evict{tag}", f"{r['restart']['evictions_per_iter']:.1f}")
        M(f"{nm}Rec{tag}", f"{r['resume']['recompute_per_decoded']:.3f}")
        M(f"{nm}Thr{tag}", f"{r['restart']['throughput_ratio']:.4f}")
if rows40:
    se40, sf40 = rows40[("servegen-offline-e", None)], rows40[("servegen-offline-f", None)]
    M("SimOffELossForty", pct(1 - se40["restart"]["throughput_ratio"], 1))
    M("SimOffFLossForty", pct(1 - sf40["restart"]["throughput_ratio"], 1))
    ctrl = [rows40[(D, W)]["restart"]["evictions_per_iter"], rows40[(D, SP)]["restart"]["evictions_per_iter"]]
    M("SimDExtraEvictForty", pct(rows40[(D, None)]["restart"]["evictions_per_iter"] / max(ctrl) - 1, 0) + " to "
      + pct(rows40[(D, None)]["restart"]["evictions_per_iter"] / min(ctrl) - 1, 0))
    rep = RES / "sim_traces40_seed4.json"
    if rep.exists():
        R4 = {(r["name"], r["variant"]): r for r in load(rep.name)}
        M("SimDEvictFortySeedFour", f"{R4[(D, None)]['restart']['evictions_per_iter']:.1f}")
        M("SimDSpreadEvictFortySeedFour", f"{R4[(D, SP)]['restart']['evictions_per_iter']:.1f}")
        M("SimDRecFortySeedFour", f"{R4[(D, None)]['resume']['recompute_per_decoded']:.3f}")
        M("SimDSpreadRecFortySeedFour", f"{R4[(D, SP)]['resume']['recompute_per_decoded']:.3f}")
M("SimDSlackFour", f"{st[(D, None)]['slack']:.2f}")
if rows40:
    M("SimDSlackForty", f"{rows40[(D, None)]['slack']:.2f}")
sl = [st[(n, None)]["slack"] for n in interactive]
M("SimInteractiveSlack", f"{min(sl):.1f} to {max(sl):.1f}")
# the sweep at ten times the memory: evictions on the stable side, throughput on the unstable side
fx = {(r["cv"], r["x_star_target"]): r for r in S["runs"] if r["kappa"] == 1.0}
st40 = [r["restart"]["evictions_per_iter"] for (cv, x), r in fx.items() if x == 40 and cv > r["critical_cv"]]
un = [abs(r["restart"]["throughput_ratio"] - fx[(cv, 4)]["restart"]["throughput_ratio"])
      for (cv, x), r in fx.items() if x == 40 and cv < r["critical_cv"]]
M("SimSweepFortyStableEvictMax", f"{math.ceil(max(st40) * 1000) / 1000:.3f}")
M("SimSweepFortyThrDiffMax", f"{math.ceil(max(un) * 1000) / 1000:.3f}")

# ----------------------------------------------------------------------------- write numbers.tex
out = ["% generated by make_tables.py from ../results; do not edit"]
for k, v in macros.items():
    out.append(f"\\newcommand{{\\{k}}}{{{v}}}")
(HERE / "numbers.tex").write_text("\n".join(out) + "\n")
print(f"{len(macros)} macros, 7 tables")
