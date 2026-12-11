"""Re-derive the numbers quoted in the paper's text from the result files and compare them.

Usage: verify_numbers.py <repository dir>
Every check prints PASS or FAIL with the value found; the script exits with status 1 if any check fails.

The last block ("revision 2026-12") checks the numbers listed in REVISION_POINTS.md, which enter the text as the
revision is written: GUARD-lambda, the within-group diagnostic, the single-package certificate, the semi-synthetic
amplification and the pilot-size table. It needs the outputs of `python -m sim amplify` and of
paper_checks/within_group_info.py, and the two sibling modules guard_lambda_tests.py and pilot_size_table.py.

The block after it ("revision 2026-12-06") checks the numbers of the few-shot personas and of the second testbed
(TODO.md 9.23), from results/fewshot/aasb and results/ces.
"""
import math
import os
import sys

import numpy as np
import pandas as pd

from guard_lambda_tests import paired_tests
from pilot_size_table import needed, radius

root = sys.argv[1]
R = f"{root}/results/aasb"
fails = 0


def check(name, found, expected, tol=0.0006):
    global fails
    ok = abs(found - expected) <= tol if isinstance(expected, float) else found == expected
    fails += 0 if ok else 1
    print(("PASS" if ok else "FAIL"), f"{name}: found {found!r}, paper says {expected!r}")


def between(name, values, lo, hi, decimals=None):
    """The paper quotes a range lo--hi; the extremes of the data must round to exactly these numbers."""
    global fails
    values = [float(v) for v in values]
    if decimals is None:
        decimals = max(len(str(x).split(".")[1]) if "." in str(x) else 0 for x in (lo, hi))
    ok = round(min(values), decimals) == round(lo, decimals) and round(max(values), decimals) == round(hi, decimals)
    fails += 0 if ok else 1
    print(("PASS" if ok else "FAIL"), f"{name}: range [{min(values):.4f}, {max(values):.4f}], paper says {lo}--{hi}")


# ---- testbed
ov = pd.read_csv(f"{R}/describe/overview.csv").iloc[0]
check("organisations", int(ov.n_orgs), 100)
check("stance cells", int(ov.n_cells), 1177)
check("decisions", int(ov.n_decisions), 18)
check("group sizes", [int(ov[f"n[{g}]"]) for g in ["Preparers", "Public+Academic+Civil", "Assurance+Advisory", "Investors"]], [38, 27, 20, 15])
sup = pd.read_csv(f"{R}/describe/support_by_group.csv")
top = sup.sort_values("spread", ascending=False).iloc[0]
check("most contested proposal: preparers", round(float(top.Preparers), 2), 0.85, 0.005)
check("most contested proposal: investors", round(float(top.Investors), 2), 0.22, 0.005)
pk = pd.read_csv(f"{R}/describe/packages.csv").set_index("package")
check("draft utilitarian", float(pk.loc["ED (retain all)", "W_utilitarian"]), 0.628)
check("draft worst-off group", float(pk.loc["ED (retain all)", "W_maxmin"]), 0.549)
check("draft worst-off group is investors", pk.loc["ED (retain all)", "worst_group"], "Investors")
check("utilitarian optimum", float(pk.loc["optimum: utilitarian", "W_utilitarian"]), 0.667)
check("utilitarian optimum revises", int(pk.loc["optimum: utilitarian", "n_revised"]), 3)
check("Nash optimum = utilitarian optimum", pk.loc["optimum: nash", "revised"], pk.loc["optimum: utilitarian", "revised"])
check("max-min optimum", float(pk.loc["optimum: maxmin", "W_maxmin"]), 0.647)
check("max-min optimum revises", int(pk.loc["optimum: maxmin", "n_revised"]), 4)
check("Board package utilitarian", float(pk.loc["Board's decision", "W_utilitarian"]), 0.416)
check("Board package worst-off", float(pk.loc["Board's decision", "W_maxmin"]), 0.301)
check("Board revises", int(pk.loc["Board's decision", "n_revised"]), 15)

# ---- RQ1
t1 = pd.read_csv(f"{R}/rq1/tab1_simulators.csv").set_index("simulator")
personas = ["r1a_llama", "r1b_llama", "r1a_gpt", "r1b_gpt"]
between("persona accuracy", t1.loc[personas, "accuracy"], 0.26, 0.27)
between("persona Brier", t1.loc[personas, "brier"], 0.84, 0.87)
check("marginal accuracy", float(t1.loc["marginal", "accuracy"]), 0.55, 0.005)
check("uniform Brier", float(t1.loc["uniform", "brier"]), 0.83, 0.005)
bg = pd.read_csv(f"{R}/rq1/by_group.csv")
b = bg[bg.simulator.isin(personas)].pivot(index="simulator", columns="group", values="welfare_bias_ed")
between("personas underestimate preparers", -b["Preparers"], 0.12, 0.23)
between("personas overestimate investors", b["Investors"], 0.08, 0.13)
bm = pd.read_csv(f"{R}/rq1/bias_matrix.csv")
tops = []
for s in personas:
    top8 = bm[bm.simulator == s].sort_values("bias", ascending=False).head(8)
    check(f"top-8 overestimated pairs of {s} lie on decisions 8, 16, 20, 21", sorted(top8.decision.unique().tolist()), [8, 16, 20, 21])
    tops += top8.bias.tolist()
between("top-8 overestimates", tops, 0.30, 0.56)
ct = pd.read_csv(f"{R}/rq1/contrasts.csv")
named = ct[ct.contrast.str.startswith("named")]
late = ct[ct.contrast.str.startswith("late")]
check("named vs anonymous: max |diff|", round(float(named["diff"].abs().max()), 3), 0.006)
check("late vs early: max |diff|", round(float(late["diff"].abs().max()), 3), 0.014)
check("min McNemar p", round(float(ct.mcnemar_p.min()), 2), 0.42, 0.005)
ra = pd.read_csv(f"{R}/rq1/rank_agreement.csv")
between("Spearman accuracy vs regret", ra[ra.metric == "accuracy"].rho, -0.73, -0.70)
check("simulators in the rank correlation", int(ra.n.iloc[0]), 8)

# ---- RQ2
ps = pd.read_csv(f"{R}/rq2/plugin_summary.csv")
for s in ["r1a_gpt", "r1b_gpt", "ens_s1"]:
    check(f"{s}: plug-in is the draft under all objectives", ps[ps.simulator == s].n_revised.tolist(), [0, 0, 0])
mm = ps[ps.objective == "maxmin"].set_index("simulator")
between("gpt-6-luna simulated worst-off welfare", mm.loc[["r1a_gpt", "r1b_gpt"], "est_welfare"], 0.61, 0.64)
check("ensemble simulated worst-off welfare", float(mm.loc["ens_s1", "est_welfare"]), 0.58, 0.005)
between("gpt-6-luna illusory fairness", mm.loc[["r1a_gpt", "r1b_gpt"], "illusory_fairness"], 0.064, 0.090)
check("ensemble illusory fairness", float(mm.loc["ens_s1", "illusory_fairness"]), 0.033)
check("gpt-6-luna max-min regret", float(mm.loc["r1a_gpt", "regret"]), 0.098)
check("Llama named max-min plug-in welfare", float(mm.loc["r1a_llama", "true_welfare"]), 0.518)
check("worst-off = most overestimated", int(ps.worst_is_most_overestimated.sum()), 14)
check("combinations", len(ps), 15)
check("in those 14 the worst-off group is investors", ps[ps.worst_is_most_overestimated].true_worst_group.unique().tolist(), ["Investors"])
cs = pd.read_csv(f"{R}/rq2/curve_summary.csv")
check("max normalised drop", round(float(cs.ndh.max()), 2), 0.02, 0.0051)
late = cs[cs.ndh > 0]
check("curves whose plug-in design is not their best point: Llama personas, utilitarian and Nash",
      sorted(zip(late.simulator, late.objective)), [(s, o) for s in ("r1a_llama", "r1b_llama") for o in ("nash", "utilitarian")])
cur = pd.read_csv(f"{R}/paper/fig2_goodhart_curves.csv")
steps = cur.sort_values(["simulator", "objective", "log2_n"]).groupby(["simulator", "objective"]).true_exact.diff()
check("largest dip of true welfare from one budget to the next", round(float(-steps.min()), 3), 0.007)
check("no dip of true welfare exceeds 0.007", bool(-steps.min() <= 0.007), True)
j1 = cur[(cur.objective == "maxmin") & (cur.log2_n == 0)].overestimate_exact
between("max-min overestimate at J = 1", j1, 0.028, 0.032)

# ---- RQ3
t = pd.read_csv(f"{R}/rq3/tab2_methods.csv")


def v(sim, method, rho, col="true_welfare", obj="maxmin"):
    return float(t[(t.simulator == sim) & (t.method == method) & (t.rho == rho) & (t.objective == obj)][col].iloc[0])


llms = ["r1a_llama", "r1a_gpt", "ens_s1"]
between("recovered share at rho 0.2-0.3", [v(s, "guard", r, "recovered_share") for s in llms for r in (0.2, 0.3)], 0.49, 0.62)
check("max |GUARD - pilot only| (LLM simulators)", round(max(abs(v(s, "guard", r) - v(s, "pilot_only", r)) for s in llms for r in (0.2, 0.3, 0.4, 0.5)), 3), 0.004, 0.0006)
check("type prior: max shortfall of GUARD vs pilot only", round(max(v("r0_prior", "pilot_only", r) - v("r0_prior", "guard", r) for r in (0.2, 0.3, 0.4, 0.5)), 3), 0.013)
check("ensemble: Ensemble-LCB", v("ens_s1", "ens_lcb", 0.3), 0.569)
check("ensemble: worst case", v("ens_s1", "ens_wco", 0.3), 0.572)
between("ensemble rules: recovered share", [v("ens_s1", m, 0.3, "recovered_share") for m in ("ens_lcb", "ens_wco")], 0.20, 0.24)
check("ensemble plug-in is the draft", v("ens_s1", "sim_plugin", 0.3, "n_revised"), 0.0)
check("GUARD-cons revisions (max over settings)", float(t[t.method == "guard_cons"].n_revised.max()) < 0.01, True)
check("certificate at rho 0.2", round(v("r1a_gpt", "guard", 0.2, "cert_betting"), 2), 0.13, 0.005)
check("certificate at rho 0.5", round(v("r1a_gpt", "guard", 0.5, "cert_betting"), 2), 0.33, 0.005)
check("sample-ensemble bound at the plug-in package", v("r1a_gpt", "sim_plugin", 0.3, "cert_ens"), 0.637)
check("its coverage", v("r1a_gpt", "sim_plugin", 0.3, "coverage_ens"), 0.0)
check("utilitarian GUARD at rho 0.3 (gpt)", v("r1a_gpt", "guard", 0.3, obj="utilitarian"), 0.648)
uv = pd.read_csv(f"{R}/rq3/uniform_validity.csv")
check("pilots in the uniform-validity check", int(uv.n.sum()), 8000)
check("uniform validity of the three guaranteed bounds", float(uv[["uniform_valid_betting", "uniform_valid_hoeffding_serfling", "uniform_valid_count"]].min().min()), 1.0)
pt = pd.read_csv(f"{R}/rq3/pairwise_tests.csv")
sub = pt[(pt.objective == "maxmin") & pt.simulator.isin(llms)]
strong = sub[sub.method.isin(["sim_plugin", "ens_lcb", "hedgetune", "guard_est", "guard_cons"])]
check("Holm p < 0.001 against simulator-trusting rules (all rho)", bool((strong.p_holm < 0.001).all() and (strong.mean_diff > 0).all()), True)
psp = sub[(sub.method == "pilot_sim_plugin") & (sub.rho <= 0.4)]
check("Holm p < 0.001 against pilot + simulator plug-in (rho <= 0.4)", bool((psp.p_holm < 0.001).all() and (psp.mean_diff > 0).all()), True)

# ---- synthetic
s = pd.read_csv(f"{R}/synthetic/summary.csv")
inv = s[(s.scenario == "structured") & (s.group_name == "Investors") & (s.rho == 0.3) & (s.objective == "maxmin")]


def sv(method, e_s):
    return float(inv[(inv.method == method) & (inv.e_s == e_s)].true_welfare.iloc[0])


for method, e_s, expected in [("sim_plugin", 0.0, 0.637), ("pilot_only", 0.0, 0.608), ("guard", 0.0, 0.632), ("sim_plugin", 0.9, 0.593),
                              ("pilot_sim_plugin", 0.9, 0.602), ("guard", 0.9, 0.628), ("guard_est", 0.0, 0.644), ("guard_est", 0.9, 0.576)]:
    check(f"synthetic {method} at eta = {e_s}", sv(method, e_s), expected)
between("synthetic GUARD-pess over eta", [sv("guard_pess", e) for e in (0.0, 0.3, 0.6, 0.9)], 0.571, 0.572)
iid = s[(s.scenario == "iid") & (s.method == "sim_plugin")]
between("i.i.d. noise: overestimate", iid.overestimate, -0.043, -0.008)
suv = pd.read_csv(f"{R}/synthetic/uniform_validity.csv")
x = suv[(suv.group_name == "Investors") & (suv.e_s >= 0.6)]
between("pooled uniform validity (investors, eta >= 0.6)", x.uniform_valid_pooled, 0.0, 0.54)
check("group-conditional uniform validity (synthetic)", float(suv.uniform_valid_betting.min()), 1.0)
cov = pd.read_csv(f"{R}/synthetic/coverage.csv")
check("pooled coverage at the selected package >= 0.96", bool(cov[cov.certificate == "pooled"].coverage.min() >= 0.96), True)
g = cov[(cov.scenario == "structured") & (cov.method == "guard") & (cov.objective == "maxmin")]
between("synthetic certificate, pooled", g[g.certificate == "pooled"].mean_certificate, 0.48, 0.60)
between("synthetic certificate, group-conditional", g[g.certificate == "betting"].mean_certificate, 0.17, 0.36)
between("synthetic certificate, group-conditional, rho 0.3", g[(g.certificate == "betting") & (g.rho == 0.3)].mean_certificate, 0.17, 0.18)

# ---- sensitivity and S2
se = pd.read_csv(f"{R}/sensitivity/summary.csv")
mmx = se[se.objective == "maxmin"]
between("sensitivity: GUARD regret", mmx[mmx.method == "guard"].regret, 0.025, 0.045)
between("sensitivity: plug-in regret", mmx[mmx.method == "sim_plugin"].regret, 0.115, 0.152)
gw = mmx[mmx.method == "guard"].set_index("variant").true_welfare
check("tilted pilots: max loss of GUARD", round(float(gw["baseline"] - min(gw["pilot_avoids_misread"], gw["pilot_favours_supporters"])), 3), 0.008)
S2 = f"{root}/results/s2/aasb"
c2 = pd.read_csv(f"{S2}/rq1/contrasts.csv")
check("context raises gpt-6-luna accuracy by", round(float(c2[c2.a == "r2_gpt"]["diff"].iloc[0]), 2), 0.08, 0.005)
p2 = pd.read_csv(f"{S2}/rq2/plugin_summary.csv")
r2 = p2[(p2.simulator == "r2_gpt") & (p2.objective == "maxmin")].iloc[0]
check("context persona: preparers", float(r2["delta[Preparers]"]), -0.097)
check("context persona: investors", float(r2["delta[Investors]"]), 0.088)
check("context persona: plug-in is the draft", int(r2.n_revised), 0)
q2 = pd.read_csv(f"{S2}/rq3/pairwise_tests.csv")
q2 = q2[(q2.method == "pilot_only") & (q2.objective == "maxmin") & (q2.rho <= 0.3)]
between("rectified context gpt-6-luna vs pilot only", q2[q2.simulator == "r2_gpt"].mean_diff, 0.004, 0.005)
between("rectified context Llama vs pilot only", -q2[q2.simulator == "r2_llama"].mean_diff, 0.006, 0.007)

# ---- revision 2026-12: the numbers of REVISION_POINTS.md (TODO.md 9.18)
print("\n==== revision 2026-12")


def exact(name, found, quoted, decimals=3):
    """The quoted number must be the value found, rounded to `decimals`."""
    global fails
    ok = round(float(found), decimals) == round(float(quoted), decimals)
    fails += 0 if ok else 1
    print(("PASS" if ok else "FAIL"), f"{name}: found {float(found):.5f}, paper says {quoted}")


def truth(name, cond, detail=""):
    global fails
    fails += 0 if cond else 1
    print(("PASS" if cond else "FAIL"), name, detail)


RHO4 = (0.2, 0.3, 0.4, 0.5)
t2 = pd.read_csv(f"{S2}/rq3/tab2_methods.csv")


def v2(sim, method, rho, col="true_welfare"):
    return float(t2[(t2.simulator == sim) & (t2.method == method) & (t2.rho == rho) & (t2.objective == "maxmin")][col].iloc[0])


# -- where the max-min overestimate comes from (random package against selection)
mmc = cur[cur.objective == "maxmin"]
one = mmc[mmc.log2_n == 0].set_index("simulator").overestimate_exact
plug = mmc[mmc.log2_n == mmc.log2_n.max()].set_index("simulator").overestimate_exact
for sim, (q1, q2_, q3) in {"r1a_gpt": (0.029, 0.090, 0.061), "r1b_gpt": (0.030, 0.064, 0.035), "r1a_llama": (0.029, 0.019, -0.011),
                           "r1b_llama": (0.028, -0.040, -0.068), "ens_s1": (0.032, 0.033, 0.001)}.items():
    exact(f"max-min overestimate of {sim} at a random package (J = 1)", one[sim], q1)
    exact(f"max-min overestimate of {sim} at the plug-in design", plug[sim], q2_)
    exact(f"part of it added by selection ({sim})", plug[sim] - one[sim], q3)

# -- GUARD-lambda (method guard_ppi) against pilot only: eight simulators, S1 and S2, max-min welfare
S1_SIMS, S2_SIMS = ("r1a_gpt", "r1a_llama", "ens_s1", "r0_prior"), ("r2_gpt", "r2_llama", "r3_gbdt", "r3_mf")
gap = {(m, s): [v(s, m, r) - v(s, "pilot_only", r) for r in RHO4] for m in ("guard", "guard_ppi") for s in S1_SIMS}
gap.update({(m, s): [v2(s, m, r) - v2(s, "pilot_only", r) for r in RHO4] for m in ("guard", "guard_ppi") for s in S2_SIMS})
for label, sims, lam_range, guard_range in [
        ("gpt-6-luna named", ["r1a_gpt"], (0.0010, 0.0026), (0.0007, 0.0018)),
        ("Llama named", ["r1a_llama"], (0.0000, 0.0015), (-0.0016, 0.0006)),
        ("ensemble", ["ens_s1"], (0.0008, 0.0020), (0.0012, 0.0035)),
        ("type prior", ["r0_prior"], (-0.0030, -0.0006), (-0.0134, -0.0028)),
        ("context gpt-6-luna", ["r2_gpt"], (0.0015, 0.0065), (0.0020, 0.0052)),
        ("context Llama", ["r2_llama"], (-0.0017, 0.0010), (-0.0070, -0.0032)),
        ("relational models", ["r3_gbdt", "r3_mf"], (-0.0028, 0.0007), (-0.0213, -0.0025))]:
    between(f"GUARD-lambda minus pilot only ({label})", [x for s in sims for x in gap["guard_ppi", s]], *lam_range, decimals=4)
    between(f"GUARD minus pilot only ({label})", [x for s in sims for x in gap["guard", s]], *guard_range, decimals=4)
exact("largest shortfall of GUARD-lambda against pilot only (eight simulators)", -min(min(x) for (m, _), x in gap.items() if m == "guard_ppi"), 0.003)
exact("largest shortfall of GUARD against pilot only (eight simulators)", -min(min(x) for (m, _), x in gap.items() if m == "guard"), 0.021)
between("GUARD-lambda: recovered share at rho 0.2-0.3", [v(s, "guard_ppi", r, "recovered_share") for s in llms for r in (0.2, 0.3)], 0.53, 0.64)
exact("context gpt-6-luna: GUARD-lambda minus pilot only at rho 0.2", gap["guard_ppi", "r2_gpt"][0], 0.0065, 4)
exact("context gpt-6-luna: GUARD-lambda minus pilot only at rho 0.3", gap["guard_ppi", "r2_gpt"][1], 0.0031, 4)
exact("synthetic misreading: GUARD-lambda at eta = 0.9", sv("guard_ppi", 0.9), 0.629)

runs1, runs2 = pd.read_parquet(f"{R}/rq3/runs.parquet"), pd.read_parquet(f"{S2}/rq3/runs.parquet")
tests = pd.concat([paired_tests(runs1[runs1.objective == "maxmin"]), paired_tests(runs2[runs2.objective == "maxmin"])])
tests = tests.drop_duplicates(["simulator", "rho", "method"])          # gpt-6-luna named is in both scenarios
trusting = tests[tests.simulator.isin(llms) & tests.method.isin(["sim_plugin", "ens_lcb", "hedgetune", "guard_est", "guard_cons"])]
truth("GUARD-lambda above every rule that trusts the simulator, Holm p < 0.001 (LLM simulators, all rho)",
      bool((trusting.p_holm < 0.001).all() and (trusting.mean_diff > 0).all()), f"largest p {trusting.p_holm.max():.1e}")
psp = tests[tests.simulator.isin(llms) & (tests.method == "pilot_sim_plugin") & (tests.rho <= 0.4)]
truth("GUARD-lambda above pilot + simulator plug-in, Holm p < 0.001 (LLM simulators, rho <= 0.4)",
      bool((psp.p_holm < 0.001).all() and (psp.mean_diff > 0).all()), f"largest p {psp.p_holm.max():.1e}")
po = tests[tests.method == "pilot_only"].set_index(["simulator", "rho"])
truth("GUARD-lambda above pilot only with the context gpt-6-luna persona at rho 0.2, Holm p < 0.001",
      bool(po.loc[("r2_gpt", 0.2), "p_holm"] < 0.001), f"p = {po.loc[('r2_gpt', 0.2), 'p_holm']:.1e}")
exact("GUARD-lambda against pilot only, gpt-6-luna named at rho 0.3: Holm p", po.loc[("r1a_gpt", 0.3), "p_holm"], 0.001)
weak = po[po.mean_diff < 0]
truth("where GUARD-lambda is below pilot only, the Holm p-value is never below 0.02",
      bool((weak.p_holm >= 0.02).all()), f"smallest p {weak.p_holm.min():.3f}")
vs_guard = tests[(tests.method == "guard") & tests.simulator.isin(["r0_prior", "r2_llama", "r3_gbdt", "r3_mf"])]
truth("GUARD-lambda above GUARD for the type prior, context Llama and the relational models, Holm p < 0.01 (all rho)",
      bool((vs_guard.p_holm < 0.01).all() and (vs_guard.mean_diff > 0).all()), f"largest p {vs_guard.p_holm.max():.1e}")

lam = runs1[(runs1.method == "guard_ppi") & (runs1.objective == "maxmin")].groupby(["simulator", "rho"])[
    [c for c in runs1.columns if c.startswith("ppi_lambda[")]].mean()
between("mean weight lambda, gpt-6-luna named, preparers", lam.loc["r1a_gpt", "ppi_lambda[Preparers]"], 0.96, 1.00)
exact("largest mean weight lambda, Llama named, investors and public sector",
      lam.loc["r1a_llama", ["ppi_lambda[Investors]", "ppi_lambda[Public+Academic+Civil]"]].max().max(), 0.17, 2)

# -- added with the text of the revision (2026-12-04): statements of main.tex and supplementary.tex about GUARD-lambda
neg = po[(po.mean_diff < 0) & (po.p_holm < 0.05)]
check("GUARD-lambda minus pilot only: differences in the table (8 simulators x 4 fractions)", len(po), 32)
check("significantly negative among them: type prior at rho 0.2 and 0.3, boosted trees at rho 0.2",
      sorted(neg.index.tolist()), [("r0_prior", 0.2), ("r0_prior", 0.3), ("r3_gbdt", 0.2)])
between("Holm p of these three differences", neg.p_holm, 0.03, 0.04)
exact("largest gain of GUARD over pilot only (eight simulators)", max(max(x) for (m, _), x in gap.items() if m == "guard"), 0.005)
exact("largest gain of GUARD-lambda over pilot only (eight simulators)", max(max(x) for (m, _), x in gap.items() if m == "guard_ppi"), 0.0065, 4)
tests_g = pd.concat([paired_tests(runs1[runs1.objective == "maxmin"], "guard"), paired_tests(runs2[runs2.objective == "maxmin"], "guard")])
tests_g = tests_g.drop_duplicates(["simulator", "rho", "method"])
lose = tests_g[(tests_g.method == "pilot_only") & tests_g.simulator.isin(["r0_prior", "r2_llama", "r3_gbdt", "r3_mf"])]
truth("GUARD below pilot only, Holm p < 0.05 at every fraction (type prior, context Llama, relational models)",
      bool(len(lose) == 16 and (lose.p_holm < 0.05).all() and (lose.mean_diff < 0).all()), f"largest p {lose.p_holm.max():.1e}")
below_guard = tests[(tests.method == "guard") & (tests.mean_diff < 0) & (tests.p_holm < 0.05)]
check("GUARD-lambda significantly below GUARD: only the ensemble at rho 0.2",
      [(r.simulator, r.rho) for r in below_guard.itertuples()], [("ens_s1", 0.2)])
exact("that difference", -float(below_guard.mean_diff.iloc[0]), 0.0015, 4)
exact("its Holm p", float(below_guard.p_holm.iloc[0]), 0.02, 2)
se_rows = []
for runs_, sims_ in ((runs1, S1_SIMS), (runs2, S2_SIMS)):
    sub_ = runs_[(runs_.objective == "maxmin") & runs_.simulator.isin(sims_)]
    for _, grp_ in sub_.groupby(["simulator", "rho"]):
        wide_ = grp_.pivot_table(index="rep", columns="method", values="true_welfare", aggfunc="first")
        for m_ in ("guard", "guard_ppi"):
            d_ = (wide_[m_] - wide_["pilot_only"]).to_numpy(dtype=float)
            se_rows.append(d_.std(ddof=1) / math.sqrt(len(d_)))
between("standard errors of the differences to pilot only (GUARD and GUARD-lambda, eight simulators)", se_rows, 0.0004, 0.0018, decimals=4)
cf = []
for tab_, sims_ in ((t, S1_SIMS), (t2, S2_SIMS)):
    wide_ = tab_[tab_.simulator.isin(sims_)].pivot_table(index=["simulator", "objective", "rho"], columns="method", values="true_welfare")
    cf.append(wide_["guard_ppi_cf"] - wide_["guard_ppi"])
cf = pd.concat(cf)
check("cross-fitted weight: settings compared (8 simulators x 3 objectives x 4 fractions)", len(cf), 96)
between("cross-fitted GUARD-lambda minus GUARD-lambda, mean true welfare", cf, -0.0026, 0.0005, decimals=4)
fitted = cf[cf.index.get_level_values("simulator").isin(["r0_prior", "r3_mf", "r3_gbdt"])]
truth("the two rules coincide for the three simulators fitted on the pilot", bool((fitted.abs() < 1e-12).all()), f"{len(fitted)} settings")
lam2 = runs2[(runs2.method == "guard_ppi") & (runs2.objective == "maxmin") & (runs2.simulator == "r2_llama")].groupby("rho")[
    [c for c in runs2.columns if c.startswith("ppi_lambda[")]].mean()
between("mean weight lambda, context Llama persona (rho 0.2, 0.3, 0.5)", lam2.loc[[0.2, 0.3, 0.5]].to_numpy().ravel(), 0.02, 0.65)
exact("Brier score of the context Llama persona", pd.read_csv(f"{S2}/rq1/tab1_simulators.csv").set_index("simulator").loc["r2_llama", "brier"], 1.11, 2)
ge = pt[(pt.objective == "maxmin") & (pt.method == "guard_est") & pt.simulator.isin(llms) & (pt.metric == "true_welfare")]
exact("GUARD minus GUARD-est, max-min: smallest difference (LLM simulators)", ge.mean_diff.min(), 0.017)
truth("GUARD above GUARD-est, Holm p < 0.001 (LLM simulators, all rho)", bool((ge.p_holm < 0.001).all() and len(ge) == 12))
syn = inv.pivot_table(index="e_s", columns="method", values="true_welfare")
exact("synthetic misreading: largest |GUARD-lambda minus GUARD|", (syn.guard_ppi - syn.guard).abs().max(), 0.0003, 4)
between("synthetic misreading: GUARD minus GUARD-split", syn.guard - syn.guard_split, 0.005, 0.007)
between("synthetic misreading: GUARD minus pilot only", syn.guard - syn.pilot_only, 0.02, 0.03)

# -- Table 3: standard errors of the cells (500 pilots)
cells3 = runs1[(runs1.objective == "maxmin") & runs1.simulator.isin(["r1a_gpt", "r1a_llama"]) & runs1.rho.isin([0.2, 0.3, 0.5])
               & runs1.method.isin(["sim_plugin", "ens_lcb", "hedgetune", "pilot_sim_plugin", "pilot_only", "guard_pess", "guard", "guard_ppi"])]
se3 = cells3.groupby(["simulator", "method", "rho"]).true_welfare.agg(lambda x: x.std(ddof=1) / np.sqrt(len(x)))
exact("Table 3: largest standard error of a cell", se3.max(), 0.0015, 4)

# -- single-package certificate (GUARD-split) at the scale of the consultation
for sim in ("r1a_gpt", "r1a_llama"):
    for rho, quoted in ((0.2, 0.12), (0.3, 0.17), (0.5, 0.33)):
        exact(f"GUARD-split certificate, {sim}, rho {rho}", v(sim, "guard_split", rho, "cert_split"), quoted, 2)
split = t[t.method == "guard_split"]
truth("GUARD-split: the certificate held in every pilot (all simulators and objectives)", bool((split.coverage_split == 1.0).all()))
between("GUARD minus GUARD-split, max-min (four simulators)", [v(s, "guard", r) - v(s, "guard_split", r) for s in S1_SIMS for r in RHO4], 0.011, 0.020)
between("pilot only minus GUARD-split, max-min (four simulators)", [v(s, "pilot_only", r) - v(s, "guard_split", r) for s in S1_SIMS for r in RHO4], 0.013, 0.033)
ncert = runs1[(runs1.method == "guard_split") & runs1.simulator.isin(["r1a_gpt", "r1a_llama"])][[c for c in runs1.columns if c.startswith("split_n_certify[")]]
check("GUARD-split: certification organisations per group (personas)", [int(ncert.min().min()), int(ncert.max().max())], [1, 9])

# -- within-group information (paper_checks/within_group_info.py)
wg_path = f"{R}/revision/within_group_info.csv"
if not os.path.exists(wg_path):
    truth("within-group diagnostic", False, f"missing {wg_path}: run paper_checks/within_group_info.py")
else:
    wg = pd.read_csv(wg_path)
    for label, sims, lo, hi in [("zero-shot personas", personas, -0.20, 0.18), ("ensemble", ["ens_s1"], -0.23, 0.11),
                                ("context gpt-6-luna", ["r2_gpt"], 0.19, 0.35), ("type prior", ["r0_prior"], -0.63, -0.39),
                                ("accurate synthetic simulator", ["synthetic_iid_e0.1"], 0.95, 0.97)]:
        between(f"within-group stance correlation, {label}", wg[wg.simulator.isin(sims)].cell_corr, lo, hi)
    # added with the text of the revision (2026-12-04)
    between("within-group stance correlation, context Llama", wg[wg.simulator == "r2_llama"].cell_corr, 0.01, 0.27)
    llm_sims = personas + ["ens_s1", "r2_llama", "r2_gpt"]
    best = wg[wg.simulator.isin(llm_sims)].sort_values("cell_corr").groupby("group").tail(1)
    check("the context gpt-6-luna persona has the highest stance correlation of the LLM simulators in every group",
          sorted(best.simulator.tolist()), ["r2_gpt"] * 4)
    between("variance ratio, response pattern only", wg[wg.simulator == "pattern_only"].var_ratio, 0.74, 1.25)
    between("variance ratio, zero-shot personas", wg[wg.simulator.isin(personas)].var_ratio, 0.60, 1.25)
    between("variance ratio, accurate synthetic simulator", wg[wg.simulator == "synthetic_iid_e0.1"].var_ratio, 0.03, 0.08)
    shown = wg[wg.simulator.isin(llm_sims + ["r0_prior", "synthetic_iid_e0.1"])]
    check("questions behind the stance correlation: 17 for investors, 19 for the other groups",
          sorted({(g, int(n)) for g, n in zip(shown.group, shown.n_q_cell_corr)}),
          [("Assurance+Advisory", 19), ("Investors", 17), ("Preparers", 19), ("Public+Academic+Civil", 19)])
    ls = wg[wg.simulator.isin(llm_sims)].lam_star
    check("best fixed weight above one: pairs of a group and an LLM simulator", [int((ls > 1).sum()), len(ls)], [11, 28])
    exact("largest best fixed weight among them", ls.max(), 2.4, 1)

# -- semi-synthetic amplification (python -m sim amplify)
amp_path = f"{R}/amplify/certificate_gap.csv"
if not os.path.exists(amp_path):
    truth("amplification", False, f"missing {amp_path}: run python -m sim amplify")
else:
    amp = pd.read_csv(amp_path)
    truth("amplification: both certificates held in every pilot",
          bool((amp[["coverage_betting_guard", "coverage_hoeffding_serfling_guard", "coverage_split"]] == 1.0).all().all()))
    auv = pd.read_csv(f"{R}/amplify/uniform_validity.csv")
    truth("amplification: the uniform bounds held for all packages in every pilot",
          bool((auv[["uniform_valid_betting", "uniform_valid_hoeffding_serfling"]] == 1.0).all().all()))
    am = amp[amp.objective == "maxmin"].set_index(["simulator", "factor", "rho"])
    check("amplification: group sizes", sorted({(int(a), int(b)) for a, b in zip(amp.N_min, amp.N_max)}), [(15, 38), (60, 152), (240, 608), (960, 2432)])
    quoted = {"r1a_gpt": [(0.43, 0.42), (0.43, 0.24), (0.42, 0.08), (0.42, 0.03)],
              "r1a_llama": [(0.43, 0.42), (0.43, 0.24), (0.44, 0.08), (0.45, 0.03)],
              "accurate_iid": [(0.45, 0.45), (0.25, 0.28), (0.12, 0.08), (0.09, 0.02)],
              "misread_investors": [(0.45, 0.45), (0.36, 0.25), (0.28, 0.07), (0.27, 0.02)]}
    for sim, pairs in quoted.items():
        for k, (uniform, single) in zip((1, 4, 16, 64), pairs):
            exact(f"amplification x{k}, {sim}, rho 0.3: true welfare minus uniform certificate", am.loc[(sim, k, 0.3), "gap_guard_betting"], uniform, 2)
            exact(f"amplification x{k}, {sim}, rho 0.3: true welfare minus single-package certificate", am.loc[(sim, k, 0.3), "gap_split"], single, 2)
    between("amplification x64, rho 0.1: gap of the single-package certificate", [am.loc[(s, 64, 0.1), "gap_split"] for s in quoted], 0.07, 0.08)
    cost = [am.loc[(s, 64, r), "true_guard"] - am.loc[(s, 64, r), "true_guard_split"] for s in ("r1a_gpt", "r1a_llama") for r in (0.1, 0.3)]
    between("amplification x64: welfare of GUARD minus GUARD-split (personas)", cost, 0.005, 0.006)
    # added with the text of the revision (2026-12-04)
    PERS, SYN, KS = ("r1a_gpt", "r1a_llama"), ("accurate_iid", "misread_investors"), (1, 4, 16, 64)
    between("amplification, rho 0.3: gap of the uniform certificate, personas, all k", [am.loc[(s, k, 0.3), "gap_guard_betting"] for s in PERS for k in KS], 0.42, 0.45)
    between("amplification, rho 0.1: gap of the uniform certificate, personas, all k", [am.loc[(s, k, 0.1), "gap_guard_betting"] for s in PERS for k in KS], 0.51, 0.57)
    exact("amplification, rho 0.1: gap of the uniform certificate, accurate simulator, k = 1", am.loc[("accurate_iid", 1, 0.1), "gap_guard_betting"], 0.55, 2)
    exact("amplification, rho 0.1: gap of the uniform certificate, accurate simulator, k = 64", am.loc[("accurate_iid", 64, 0.1), "gap_guard_betting"], 0.14, 2)
    for k, lo, hi in ((1, 0.42, 0.45), (4, 0.24, 0.28), (16, 0.07, 0.08), (64, 0.02, 0.03)):
        between(f"amplification x{k}, rho 0.3: gap of the single-package certificate, four simulators", [am.loc[(s, k, 0.3), "gap_split"] for s in quoted], lo, hi)
    truth("amplification x16, rho 0.3: the single-package certificate is within 0.08 of true welfare for every simulator",
          bool(max(am.loc[(s, 16, 0.3), "gap_split"] for s in quoted) < 0.08))
    between("amplification x1: welfare of GUARD minus GUARD-split (personas)",
            [am.loc[(s, 1, r), "true_guard"] - am.loc[(s, 1, r), "true_guard_split"] for s in PERS for r in (0.1, 0.3)], 0.017, 0.022)
    between("amplification x64: welfare of GUARD minus GUARD-split (synthetic simulators)",
            [am.loc[(s, 64, r), "true_guard"] - am.loc[(s, 64, r), "true_guard_split"] for s in SYN for r in (0.1, 0.3)], 0.001, 0.004)
    for k, quoted_w in ((1, 0.611), (64, 0.645)):
        for s in PERS:
            exact(f"amplification x{k}, rho 0.3: true welfare of GUARD ({s})", am.loc[(s, k, 0.3), "true_guard"], quoted_w)
    ap = pd.read_parquet(f"{R}/amplify/pilots.parquet")
    nk = ap.groupby(["factor", "rho"])[[c for c in ap.columns if c.startswith("n_known[")]].agg(["min", "max"])
    check("amplification: pilot organisations per group at k = 16, rho 0.3", [int(nk.loc[(16, 0.3)].min()), int(nk.loc[(16, 0.3)].max())], [72, 182])
    check("amplification: pilot organisations per group at k = 64, rho 0.1", [int(nk.loc[(64, 0.1)].min()), int(nk.loc[(64, 0.1)].max())], [96, 243])
    check("amplification: pilot organisations per group over all configurations", [int(nk.min().min()), int(nk.max().max())], [2, 730])
    check("amplification: 100 pilots per configuration and simulator", sorted(ap.groupby(["simulator", "factor", "rho"]).size().unique().tolist()), [100])

# -- how large a pilot (Hoeffding-Serfling radius, delta_g = 0.025; pure arithmetic)
check("pilot needed for radius 0.10 at N = 38, 100, 500, 2000, infinity", [needed(N, 0.10) for N in (38, 100, 500, 2000, math.inf)], [33, 66, 136, 169, 185])
check("pilot needed for radius 0.05 at N = 38, 100, 500, 2000, infinity", [needed(N, 0.05) for N in (38, 100, 500, 2000, math.inf)], [None, 89, 299, 540, 738])
check("radius at N = 15 with n = 3, 4, 8", [round(radius(n, 15), 2) for n in (3, 4, 8)], [0.73, 0.61, 0.35])
check("radius at N = 38 with n = 8, 11, 19", [round(radius(n, 38), 2) for n in (8, 11, 19)], [0.43, 0.35, 0.23])
# added with the text of the revision (2026-12-04): 72 pilot investors of 240 at k = 16 and rho 0.3; 36 select, 36 certify
check("radius for 36 certifying organisations among the 204 outside the selection part", round(radius(36, 240 - 36), 2), 0.21)
check("no group of 15, 20, 27 or 38 reaches a radius of 0.05 short of a census", [needed(N, 0.05) for N in (15, 20, 27, 38)], [None] * 4)

# ---- revision 2026-12-06: few-shot personas and the second testbed (TODO.md 9.23)
# Numbers of main.tex (abstract, Sections 1, 5.1-5.4, 5.6, 6, 7) and of supplementary.tex ("Few-shot personas", "Second
# testbed: a national survey", and the paragraphs "Few-shot personas", "Reasoning", "Trusting the simulator", "Second
# testbed" of its additional results). Needs results/fewshot/aasb and results/ces.
print("\n==== revision 2026-12-06: few-shot personas and the second testbed")
import ast   # noqa: E402
import json  # noqa: E402

F, C = f"{root}/results/fewshot/aasb", f"{root}/results/ces"
if not (os.path.exists(f"{F}/rq3/runs.parquet") and os.path.exists(f"{C}/rq3/runs.parquet")):
    truth("few-shot run and second testbed", False, f"missing results in {F} or {C}")
else:
    TRUSTING = ["sim_plugin", "ens_lcb", "ens_wco", "hedgetune", "pilot_sim_plugin", "pilot_ens_lcb"]
    FEW, G4 = ["r4_llama", "r4_gpt"], ["Preparers", "Public+Academic+Civil", "Assurance+Advisory", "Investors"]
    PUB = "Public+Academic+Civil"

    # -- few-shot run: population
    fo = pd.read_csv(f"{F}/describe/overview.csv").iloc[0]
    check("few-shot run: organisations", int(fo.n_orgs), 96)
    check("few-shot run: stance cells", int(fo.n_cells), 1101)
    check("few-shot run: group sizes (preparers, public sector etc., assurance, investors)", [int(fo[f"n[{g}]"]) for g in G4], [37, 26, 19, 14])
    exemplars = ast.literal_eval(fo.exemplars)
    check("few-shot run: the four exemplars", sorted(exemplars), sorted([
        "Australasian Council of Auditors-General (ACAG)", "BDO Australia", "Insurance Council of Australia (ICA)",
        "The Investor Group on Climate Change (IGCC)"]))
    fpk = pd.read_csv(f"{F}/describe/packages.csv").set_index("package")
    opt_f = set(fpk.loc["optimum: maxmin", "revised"].split(","))
    check("few-shot run: the max-min optimum revises four proposals", len(opt_f), 4)

    # -- few-shot run: validity (Table 1 rows (f), Section 5.2, supplementary material)
    ft1 = pd.read_csv(f"{F}/rq1/tab1_simulators.csv").set_index("simulator")
    between("few-shot accuracy", ft1.loc[FEW, "accuracy"], 0.37, 0.39)
    for sim, quoted in (("r1a_gpt", 0.27), ("r4_gpt", 0.39), ("r1a_llama", 0.28), ("r4_llama", 0.37), ("marginal", 0.55), ("r0_prior", 0.60)):
        exact(f"accuracy on the 96 organisations, {sim}", ft1.loc[sim, "accuracy"], quoted, 2)
    for sim, quoted in (("r4_gpt", 0.79), ("r4_llama", 0.83), ("marginal", 0.60), ("r0_prior", 0.55), ("r5_gpt", 0.75)):
        exact(f"Brier score on the 96 organisations, {sim}", ft1.loc[sim, "brier"], quoted, 2)
    truth("few-shot personas remain below the marginal reference in accuracy", bool(ft1.loc[FEW, "accuracy"].max() < ft1.loc["marginal", "accuracy"]))
    fc = pd.read_csv(f"{F}/rq1/contrasts.csv").set_index(["a", "b"])
    for (a_, b_), (d, lo, hi) in {("r4_gpt", "r1a_gpt"): (0.12, 0.08, 0.16), ("r4_llama", "r1a_llama"): (0.09, 0.05, 0.12)}.items():
        row = fc.loc[(a_, b_)]
        check(f"few-shot minus zero-shot accuracy and its interval ({a_})", [round(float(row["diff"]), 2), round(float(row.diff_lo), 2), round(float(row.diff_hi), 2)], [d, lo, hi])
        truth(f"McNemar p < 0.001 ({a_} against {b_})", bool(row.mcnemar_p < 0.001))
    row = fc.loc[("r5_gpt", "r4_gpt")]
    check("reasoning minus no reasoning: accuracy and its interval", [round(float(row["diff"]), 3), round(float(row.diff_lo), 3), round(float(row.diff_hi), 3)], [0.016, -0.006, 0.038])
    exact("its McNemar p", row.mcnemar_p, 0.16, 2)
    fbg = pd.read_csv(f"{F}/rq1/by_group.csv").pivot(index="simulator", columns="group", values="welfare_bias_ed")
    between("zero-shot personas on the 96 organisations: overestimate of investors' welfare", fbg.loc[["r1a_llama", "r1a_gpt"], "Investors"], 0.08, 0.13)
    truth("few-shot personas: overestimate of investors' welfare at most 0.03", bool(0 < fbg.loc[FEW, "Investors"].min() and round(float(fbg.loc[FEW, "Investors"].max()), 2) == 0.03))
    between("zero-shot personas on the 96 organisations: underestimate of preparers' welfare", -fbg.loc[["r1a_llama", "r1a_gpt"], "Preparers"], 0.11, 0.23)
    between("few-shot personas: underestimate of preparers' welfare", -fbg.loc[FEW, "Preparers"], 0.03, 0.09)

    # predicted classes on the 96 organisations (top class of the stored distribution)
    def top_shares(sim):
        df_ = pd.read_parquet(f"{root}/data/simulated/aasb/{sim}.parquet")
        agg_ = df_[(df_.member == -1) & ~df_.org.isin(exemplars)]
        cols_ = [c for c in df_.columns if c.startswith("p_")]
        top_ = agg_[cols_].to_numpy().argmax(1)
        return len(agg_), {c[2:]: float((top_ == j).mean()) for j, c in enumerate(cols_)}

    shares = {sim: top_shares(sim) for sim in ("r1a_gpt", "r4_gpt", "r4_llama")}
    check("cells behind these shares", [n for n, _ in shares.values()], [1101] * 3)
    exact("gpt-6-luna zero-shot predicts 'qualified agree' (96 organisations)", shares["r1a_gpt"][1]["qualified_agree"], 0.75, 2)
    exact("gpt-6-luna few-shot predicts 'qualified agree'", shares["r4_gpt"][1]["qualified_agree"], 0.46, 2)
    between("few-shot personas predict 'disagree'", [shares[s][1]["disagree"] for s in FEW], 0.10, 0.11)
    sd = pd.read_csv(f"{F}/describe/stance_distribution.csv")
    exact("share of real stances that are 'disagree' (96 organisations)", (sd.disagree * sd.n_cells).sum() / sd.n_cells.sum(), 0.28, 2)

    # -- few-shot run: plug-in designs (Section 5.3, supplementary material)
    fps = pd.read_csv(f"{F}/rq2/plugin_summary.csv")
    fmm = fps[fps.objective == "maxmin"].set_index("simulator")
    check("few-shot max-min designs revise four proposals", fmm.loc[FEW, "n_revised"].tolist(), [4, 4])
    check("the two few-shot personas select the same max-min package", fmm.loc["r4_llama", "revised"], fmm.loc["r4_gpt", "revised"])
    check("proposals it shares with the true optimum", len(set(fmm.loc["r4_gpt", "revised"].split(",")) & opt_f), 2)
    check("worst-off group at that package", fmm.loc[FEW, "true_worst_group"].tolist(), [PUB, PUB])
    check("it is the group each persona overestimates most there", fmm.loc[FEW, "most_overestimated_group"].tolist(), [PUB, PUB])
    exact("overestimate of that group, Llama few-shot", fmm.loc["r4_llama", f"delta[{PUB}]"], 0.069)
    exact("overestimate of that group, gpt-6-luna few-shot", fmm.loc["r4_gpt", f"delta[{PUB}]"], 0.080)
    between("that overestimate, two decimals", fmm.loc[FEW, f"delta[{PUB}]"], 0.07, 0.08)
    between("few-shot illusory fairness", fmm.loc[FEW, "illusory_fairness"], 0.050, 0.080)
    exact("largest max-min overestimate with few-shot personas (abstract)", fmm.loc[FEW, "overestimate"].max(), 0.08, 2)
    check("few-shot max-min regret", [round(float(x), 3) for x in fmm.loc[FEW, "regret"]], [0.083, 0.083])
    r5 = fmm.loc["r5_gpt"]
    truth("reasoning: the max-min design revises three proposals, all revised by the optimum",
          bool(int(r5.n_revised) == 3 and set(r5.revised.split(",")) < opt_f and int(r5.hamming_to_oracle) == 1), r5.revised)
    exact("reasoning: max-min regret", r5.regret, 0.025)
    exact("reasoning: max-min overestimate", r5.overestimate, 0.023)

    # -- few-shot run: decision rules (Section 5.4, supplementary material)
    tf = pd.read_csv(f"{F}/rq3/tab2_methods.csv")
    check("few-shot run: pilots per fraction", tf.n.unique().tolist(), [500])
    wf = tf.pivot_table(index=["simulator", "objective", "rho"], columns="method", values="true_welfare")

    def dfm(sim, a_, b_, obj="maxmin"):
        return [float(wf.loc[(sim, obj, r_), a_] - wf.loc[(sim, obj, r_), b_]) for r_ in RHO4]

    exact("few-shot personas: largest |GUARD-lambda minus pilot only|", max(abs(x) for s_ in FEW for x in dfm(s_, "guard_ppi", "pilot_only")), 0.003)
    between("few-shot personas: GUARD and GUARD-lambda minus pilot only",
            [x for s_ in FEW for m_ in ("guard", "guard_ppi") for x in dfm(s_, m_, "pilot_only")], -0.002, 0.003)
    between("few-shot personas: GUARD-lambda minus plug-in", [x for s_ in FEW for x in dfm(s_, "guard_ppi", "sim_plugin")], 0.03, 0.05)
    check("reasoning: plug-in minus pilot only at rho 0.2, 0.3, 0.4, 0.5", [round(x, 3) for x in dfm("r5_gpt", "sim_plugin", "pilot_only")], [0.029, 0.015, 0.009, 0.005])
    between("reasoning: plug-in minus GUARD-lambda", dfm("r5_gpt", "sim_plugin", "guard_ppi"), 0.003, 0.026)
    gap_f = wf[TRUSTING].max(axis=1) - wf["guard_ppi"]          # best rule without rectification minus GUARD-lambda

    def gp(sim, objs=("utilitarian", "nash", "maxmin"), rhos=RHO4):
        return [float(gap_f.loc[(sim, o_, r_)]) for o_ in objs for r_ in rhos]

    truth("zero-shot personas (96 organisations): no simulator-trusting rule is ahead of GUARD-lambda by more than 0.0001",
          bool(max(gp("r1a_llama") + gp("r1a_gpt")) <= 0.00015), f"largest {max(gp('r1a_llama') + gp('r1a_gpt')):.5f}")
    between("few-shot Llama: best simulator-trusting rule minus GUARD-lambda", gp("r4_llama"), -0.006, 0.003)
    between("few-shot gpt-6-luna, max-min: GUARD-lambda ahead by", [-x for x in gp("r4_gpt", ("maxmin",))], 0.002, 0.008)
    check("few-shot gpt-6-luna, utilitarian and Nash at rho 0.2: GUARD-lambda behind by", [round(x, 3) for x in gp("r4_gpt", ("utilitarian", "nash"), (0.2,))], [0.016, 0.016])
    between("few-shot gpt-6-luna, utilitarian and Nash at rho 0.5: GUARD-lambda behind by", gp("r4_gpt", ("utilitarian", "nash"), (0.5,)), 0.002, 0.003)
    exact("few-shot gpt-6-luna: largest lead of a simulator-trusting rule under utilitarian and Nash welfare", max(gp("r4_gpt", ("utilitarian", "nash"))), 0.016)
    check("reasoning: comparisons in which GUARD-lambda is behind", [sum(x > 0 for x in gp("r5_gpt")), len(gp("r5_gpt"))], [11, 12])
    for obj_, quoted in (("maxmin", 0.026), ("nash", 0.017), ("utilitarian", 0.013)):
        exact(f"reasoning: largest lead of a simulator-trusting rule, {obj_}", max(gp("r5_gpt", (obj_,))), quoted)
    exact("largest gain of trusting a simulator over GUARD-lambda (abstract: 0.03)", max(gp("r5_gpt") + gp("r4_gpt") + gp("r4_llama")), 0.03, 2)
    if ("r4_gpt_mean6", "maxmin", 0.2) in gap_f.index and ("r5_gpt_first", "maxmin", 0.2) in gap_f.index:
        exact("the same with the two control simulators included", max(gp("r5_gpt") + gp("r4_gpt") + gp("r4_llama") + gp("r4_gpt_mean6") + gp("r5_gpt_first")), 0.03, 2)
    exact("largest gain of the plug-in over pilot only (Sections 1 and 6: 0.03)", max(dfm("r5_gpt", "sim_plugin", "pilot_only")), 0.03, 2)
    between("few-shot run: certificate of GUARD under max-min welfare (personas)",
            tf[(tf.method == "guard") & (tf.objective == "maxmin") & tf.simulator.isin(FEW + ["r5_gpt"])].cert_betting, 0.13, 0.32)

    # -- GUARD and GUARD-lambda against pilot only on the reduced consultation and on the survey (tables tab:lambda-*)
    runs_f, runs_c = pd.read_parquet(f"{F}/rq3/runs.parquet"), pd.read_parquet(f"{C}/rq3/runs.parquet")
    lam_tests = {}
    for tag, runs_ in (("few-shot run", runs_f), ("survey", runs_c)):
        sub_ = runs_[runs_.objective == "maxmin"]
        lam_tests[tag] = {ref: paired_tests(sub_, ref) for ref in ("guard", "guard_ppi")}
        for ref in ("guard", "guard_ppi"):
            lam_tests[tag][ref] = lam_tests[tag][ref][lam_tests[tag][ref].method == "pilot_only"].set_index(["simulator", "rho"])
    lf, lc = lam_tests["few-shot run"], lam_tests["survey"]
    # Since the run was repeated with the two control simulators (r4_gpt_mean6, r5_gpt_first; TODO.md 9.23 and 9.25) the
    # table has eight rows. FS6 are the six simulators of the first run; their numbers must not have changed.
    FS6 = ["r1a_llama", "r1a_gpt", "r4_llama", "r4_gpt", "r5_gpt", "r0_prior"]
    FS8 = FS6 + ["r4_gpt_mean6", "r5_gpt_first"]
    lf6 = {ref: tab[tab.index.get_level_values(0).isin(FS6)] for ref, tab in lf.items()}
    check("few-shot run: rows of the table (simulators)", sorted(lf["guard_ppi"].index.get_level_values(0).unique()), sorted(FS8))
    between("few-shot run, the six simulators of the first run: GUARD-lambda minus pilot only (unchanged)", lf6["guard_ppi"].mean_diff, -0.0036, 0.0030, decimals=4)
    between("few-shot run: GUARD-lambda minus pilot only", lf["guard_ppi"].mean_diff, -0.0036, 0.0044, decimals=4)
    neg_f = lf["guard_ppi"][(lf["guard_ppi"].mean_diff < 0) & (lf["guard_ppi"].p_holm < 0.05)]
    check("few-shot run: the only significant loss of GUARD-lambda is with the type prior at rho 0.3", neg_f.index.tolist(), [("r0_prior", 0.3)])
    between("few-shot run: standard errors of the differences (caption)", pd.concat([lf["guard"].se_diff, lf["guard_ppi"].se_diff]), 0.0005, 0.0017, decimals=4)
    between("survey: GUARD-lambda minus pilot only", lc["guard_ppi"].mean_diff, -0.0008, 0.0004, decimals=4)
    between("survey: standard errors of the differences (caption)", pd.concat([lc["guard"].se_diff, lc["guard_ppi"].se_diff]), 0.0001, 0.0008, decimals=4)
    worst_lam = max([-min(min(x) for (m, _), x in gap.items() if m == "guard_ppi"), -float(lf["guard_ppi"].mean_diff.min()), -float(lc["guard_ppi"].mean_diff.min())])
    exact("largest shortfall of GUARD-lambda against pilot only over the 19 rows of the three tables (abstract: 0.004)", worst_lam, 0.004)
    check("rows of the three tables", len(S1_SIMS) + len(S2_SIMS) + lf["guard_ppi"].index.get_level_values(0).nunique() + lc["guard_ppi"].index.get_level_values(0).nunique(), 19)
    worst_guard = max([-min(min(x) for (m, _), x in gap.items() if m == "guard"), -float(lf["guard"].mean_diff.min()), -float(lc["guard"].mean_diff.min())])
    exact("largest shortfall of GUARD against pilot only over the same rows", worst_guard, 0.021)

    # -- second testbed: data and design (Section 5.6; supplementary material, "Second testbed: a national survey")
    co = pd.read_csv(f"{C}/describe/overview.csv").iloc[0]
    CG = [c[2:-1] for c in co.index if c.startswith("n[")]
    check("survey: respondents, groups, proposals", [int(co.n_orgs), len(CG), int(co.n_decisions)], [1800, 6, 18])
    check("survey: respondents per group", sorted({int(co[f"n[{g}]"]) for g in CG}), [300])
    check("survey: cells answered, of 1,800 x 18", [int(co.n_cells), 1800 * 18], [32354, 32400])
    cpk = pd.read_csv(f"{C}/describe/packages.csv").set_index("package")
    WR = "Republican, white non-Hispanic"
    check("survey: proposals rejected by the utilitarian, Nash and max-min optimum", [int(cpk.loc[f"optimum: {o_}", "n_revised"]) for o_ in ("utilitarian", "nash", "maxmin")], [3, 3, 5])
    check("survey: worst-off group under the utilitarian optimum and under adopting everything", [cpk.loc["optimum: utilitarian", "worst_group"], cpk.loc["ED (retain all)", "worst_group"]], [WR, WR])
    exact("survey: worst-off group under the utilitarian optimum", cpk.loc["optimum: utilitarian", "W_maxmin"], 0.477)
    exact("survey: max-min optimum", cpk.loc["optimum: maxmin", "W_maxmin"], 0.567)
    exact("survey: worst-off group when every proposal is adopted", cpk.loc["ED (retain all)", "W_maxmin"], 0.483)
    spec_dir = f"{root}/data/raw/ces2024"
    if os.path.exists(f"{spec_dir}/item_ranking.csv") and os.path.exists(f"{spec_dir}/ces2024_prepared.csv"):
        ir = pd.read_csv(f"{spec_dir}/item_ranking.csv")
        check("survey: items, near-unanimous items, selected items", [len(ir), int(ir.consensus.sum()), int(ir.selected.sum())], [36, 3, 18])
        between("survey: range of support across groups of the selected items (full sample)", ir[ir.selected]["range"], 0.48, 0.79)
        truth("survey: every selected item differs more between groups than every other item that is not near-unanimous",
              bool(ir[ir.selected]["range"].min() > ir[~ir.selected & ~ir.consensus]["range"].max()))
        prep = pd.read_csv(f"{spec_dir}/ces2024_prepared.csv", usecols=["group"], dtype=str)
        check("survey: respondents with a party identification of Democrat, Republican or independent; left out of 60,000", [len(prep), 60000 - len(prep)], [55187, 4813])
        check("survey: smallest and largest group in the full sample", [int(prep.group.value_counts().min()), int(prep.group.value_counts().max())], [2826, 13133])
    else:
        print("SKIP survey: counts of the full sample (data/raw/ces2024 is not on this machine)")
    for sim, n_rep, n_fail in (("r1a_llama", 4, 1), ("r1a_gpt", 0, 0)):
        meta = json.load(open(f"{root}/data/simulated/ces/{sim}.parquet.meta.json", encoding="utf-8"))
        check(f"survey, {sim}: cells, sampled replies, repaired replies, replies requested again",
              [meta["n_cells"], meta["n_members"], meta["counts"]["parse_repaired"], meta["counts"]["parse_failed"]], [32354, 0, n_rep, n_fail])
    for sim, lo, hi in (("r4_llama", 0.35, 0.35), ("r4_gpt", 0.002, 0.002), ("r5_gpt", 0.003, 0.003)):
        meta = json.load(open(f"{root}/data/simulated/aasb/{sim}.parquet.meta.json", encoding="utf-8"))
        cnt = meta["counts"]
        n_req = cnt["parse_ok"] + cnt["parse_repaired"] + cnt["parse_failed"]
        check(f"few-shot, {sim}: cells x six replies", meta["n_cells"] * 6, 6606)
        between(f"few-shot, {sim}: share of replies rescaled", [cnt["parse_repaired"] / n_req], lo, hi)
        if sim == "r4_llama":
            exact("few-shot, Llama: share of replies requested again", cnt["parse_failed"] / n_req, 0.004)
        if sim == "r5_gpt":
            check("reasoning: every reply was a draw at the default temperature", [meta["temperature_honoured"], cnt["default_temperature"]], [False, 6606])

    # -- second testbed: validity and plug-in designs
    ct1 = pd.read_csv(f"{C}/rq1/tab1_simulators.csv").set_index("simulator")
    check("survey accuracy in per cent: gpt-6-luna, type prior, Llama (Section 5.6)", [round(100 * float(ct1.loc[s_, "accuracy"])) for s_ in ("r1a_gpt", "r0_prior", "r1a_llama")], [74, 71, 62])
    check("survey accuracy of gpt-6-luna and its interval, per cent", [round(100 * float(ct1.loc["r1a_gpt", c_]), 1) for c_ in ("accuracy", "accuracy_lo", "accuracy_hi")], [74.0, 73.2, 74.9])
    check("survey accuracy of the type prior and of Llama, per cent", [round(100 * float(ct1.loc[s_, "accuracy"]), 1) for s_ in ("r0_prior", "r1a_llama")], [70.5, 62.1])
    for sim, quoted in (("r1a_gpt", 0.35), ("r0_prior", 0.39), ("r1a_llama", 0.54), ("marginal", 0.49)):
        exact(f"survey Brier score, {sim}", ct1.loc[sim, "brier"], quoted, 2)
    exact("survey calibration error of gpt-6-luna", ct1.loc["r1a_gpt", "ece"], 0.02, 2)
    cbg = pd.read_csv(f"{C}/rq1/by_group.csv").pivot(index="simulator", columns="group", values="welfare_bias_ed")
    between("survey: Llama underestimates each group's welfare under adopting everything", -cbg.loc["r1a_llama"], 0.07, 0.18)
    cps = pd.read_csv(f"{C}/rq2/plugin_summary.csv").set_index(["simulator", "objective"])
    ll, gg = cps.loc[("r1a_llama", "maxmin")], cps.loc[("r1a_gpt", "maxmin")]
    check("survey, Llama max-min design: proposals rejected", int(ll.n_revised), 13)
    exact("survey, Llama max-min design: simulated welfare", ll.est_welfare, 0.588)
    exact("survey, Llama max-min design: true welfare", ll.true_welfare, 0.438)
    exact("survey, Llama max-min design: overestimate", ll.overestimate, 0.150)
    exact("largest max-min overestimate on the survey (abstract: 0.15)", ll.overestimate, 0.15, 2)
    exact("survey, Llama max-min design: regret", ll.regret, 0.129)
    truth("survey, Llama: the worst-off group, white Republicans, is the group it overestimates most",
          bool(ll.worst_is_most_overestimated) and ll.true_worst_group == WR and ll.most_overestimated_group == WR)
    exact("survey, Llama: overestimate of that group", ll[f"delta[{WR}]"], 0.154)
    check("survey, Llama: overestimate under utilitarian and Nash welfare", [round(float(cps.loc[("r1a_llama", o_), "overestimate"]), 2) for o_ in ("utilitarian", "nash")], [0.07, 0.09])
    opt_c = set(cpk.loc["optimum: maxmin", "revised"].split(","))
    truth("survey, gpt-6-luna max-min design: rejects four of the five proposals the optimum rejects and no other",
          bool(int(gg.n_revised) == 4 and set(gg.revised.split(",")) < opt_c and int(gg.hamming_to_oracle) == 1), gg.revised)
    exact("survey, gpt-6-luna max-min design: true welfare", gg.true_welfare, 0.543)
    exact("survey, gpt-6-luna max-min design: regret", gg.regret, 0.024)
    exact("survey, gpt-6-luna max-min design: overestimate", gg.overestimate, 0.014)

    # -- second testbed: decision rules and certificates
    tc = pd.read_csv(f"{C}/rq3/tab2_methods.csv")
    RHO_C, PERS_C = (0.1, 0.2, 0.3, 0.5), ("r1a_gpt", "r1a_llama")
    check("survey: pilot fractions and pilots per fraction", [sorted(float(x) for x in tc.rho.unique()), tc.n.unique().tolist()], [list(RHO_C), [200]])
    pc = pd.read_parquet(f"{C}/rq3/pilots.parquet")
    nk_c = pc.groupby("rho")[[c for c in pc.columns if c.startswith("n_known[")]].agg(["min", "max"])
    check("survey: pilot respondents per group at the four fractions", [[int(nk_c.loc[r_].min()), int(nk_c.loc[r_].max())] for r_ in RHO_C], [[30, 30], [60, 60], [90, 90], [150, 150]])
    wc = tc.pivot_table(index=["simulator", "objective", "rho"], columns="method", values="true_welfare")

    def dcm(sim, a_, b_, obj="maxmin"):
        return [float(wc.loc[(sim, obj, r_), a_] - wc.loc[(sim, obj, r_), b_]) for r_ in RHO_C]

    exact("survey: pilot only with 30 respondents per group", wc.loc[("r1a_gpt", "maxmin", 0.1), "pilot_only"], 0.555)
    exact("survey: pilot only with 150 respondents per group", wc.loc[("r1a_gpt", "maxmin", 0.5), "pilot_only"], 0.563)
    exact("survey: oracle", wc.loc[("r1a_gpt", "maxmin", 0.1), "oracle"], 0.567)
    between("survey: regret of pilot only", [float(wc.loc[("r1a_gpt", "maxmin", r_), "oracle"] - wc.loc[("r1a_gpt", "maxmin", r_), "pilot_only"]) for r_ in RHO_C], 0.004, 0.012)
    exact("survey: largest |GUARD or GUARD-lambda minus pilot only| (personas)", max(abs(x) for s_ in PERS_C for m_ in ("guard", "guard_ppi") for x in dcm(s_, m_, "pilot_only")), 0.001)
    exact("survey: largest |GUARD-lambda minus pilot only| (personas)", max(abs(x) for s_ in PERS_C for x in dcm(s_, "guard_ppi", "pilot_only")), 0.0004, 4)
    between("survey: pilot only minus plug-in, gpt-6-luna", dcm("r1a_gpt", "pilot_only", "sim_plugin"), 0.012, 0.020)
    between("survey: pilot only minus plug-in, Llama", dcm("r1a_llama", "pilot_only", "sim_plugin"), 0.117, 0.125)
    check("survey: what trusting Llama costs against pilot only, two decimals (0.12)", sorted({round(x, 2) for x in dcm("r1a_llama", "pilot_only", "sim_plugin")}), [0.12])
    exact("survey: largest loss that GUARD-lambda avoids against the plug-in (abstract: 0.12)", max(dcm("r1a_llama", "guard_ppi", "sim_plugin")), 0.12, 2)
    between("survey: pilot only minus pilot + simulator plug-in, gpt-6-luna", dcm("r1a_gpt", "pilot_only", "pilot_sim_plugin"), 0.001, 0.005)
    between("survey: pilot only minus pilot + simulator plug-in, Llama", dcm("r1a_llama", "pilot_only", "pilot_sim_plugin"), 0.032, 0.114)
    between("survey: pilot only minus GUARD-pess and GUARD-est, gpt-6-luna", [x for m_ in ("guard_pess", "guard_est") for x in dcm("r1a_gpt", "pilot_only", m_)], 0.002, 0.005)
    between("survey: pilot only minus GUARD-pess and GUARD-est, Llama", [x for m_ in ("guard_pess", "guard_est") for x in dcm("r1a_llama", "pilot_only", m_)], 0.06, 0.11)
    avail_c = [m_ for m_ in TRUSTING if m_ in wc.columns]
    gap_c = wc[avail_c].max(axis=1) - wc["guard_ppi"]
    between("survey, gpt-6-luna: GUARD-lambda ahead of every simulator-trusting rule by (all objectives)", [-float(gap_c.loc[("r1a_gpt", o_, r_)]) for o_ in ("utilitarian", "nash", "maxmin") for r_ in RHO_C], 0.001, 0.016)
    between("survey, Llama: GUARD-lambda ahead of every simulator-trusting rule by (all objectives)", [-float(gap_c.loc[("r1a_llama", o_, r_)]) for o_ in ("utilitarian", "nash", "maxmin") for r_ in RHO_C], 0.03, 0.10)
    lam_c = runs_c[(runs_c.method == "guard_ppi") & (runs_c.objective == "maxmin") & (runs_c.simulator == "r1a_gpt")].groupby("rho")[
        [c for c in runs_c.columns if c.startswith("ppi_lambda[")]].mean()
    between("survey: mean weight lambda of the gpt-6-luna persona, by group and fraction", lam_c.to_numpy().ravel(), 0.69, 1.00)
    mc = tc[(tc.objective == "maxmin")].set_index(["simulator", "method", "rho"])
    between("survey: true welfare minus uniform certificate (personas, all fractions)", [mc.loc[(s_, "guard", r_), "slack_betting"] for s_ in PERS_C for r_ in RHO_C], 0.17, 0.50)
    check("survey: that gap at rho 0.1 and 0.5, gpt-6-luna and Llama", [round(float(mc.loc[(s_, "guard", r_), "slack_betting"]), 2) for s_ in PERS_C for r_ in (0.1, 0.5)], [0.40, 0.17, 0.50, 0.28])
    check("survey: true welfare minus single-package certificate, gpt-6-luna", [round(float(mc.loc[("r1a_gpt", "guard_split", r_), "slack_split"]), 2) for r_ in RHO_C], [0.28, 0.15, 0.09, 0.05])
    check("survey: true welfare minus single-package certificate, Llama", [round(float(mc.loc[("r1a_llama", "guard_split", r_), "slack_split"]), 2) for r_ in RHO_C], [0.24, 0.11, 0.07, 0.03])
    between("survey: that gap with 90 pilot respondents per group", [mc.loc[(s_, "guard_split", 0.3), "slack_split"] for s_ in PERS_C], 0.07, 0.09)
    between("survey: that gap with 150 pilot respondents per group", [mc.loc[(s_, "guard_split", 0.5), "slack_split"] for s_ in PERS_C], 0.03, 0.05)
    between("survey: that gap with 90 or 150 pilot respondents per group (abstract: 0.03-0.09)", [mc.loc[(s_, "guard_split", r_), "slack_split"] for s_ in PERS_C for r_ in (0.3, 0.5)], 0.03, 0.09)
    between("survey: GUARD minus GUARD-split, true welfare (personas)", [x for s_ in PERS_C for x in dcm(s_, "guard", "guard_split")], 0.003, 0.007)
    cov_cols = ["coverage_betting", "coverage_hoeffding_serfling", "coverage_split"]
    truth("survey: every certificate held in every pilot (all simulators, rules and objectives)", bool((tc[cov_cols].fillna(1.0) == 1.0).all().all()))
    cuv = pd.read_csv(f"{C}/rq3/uniform_validity.csv")
    truth("survey: the uniform bounds held for all packages in every pilot with the two personas",
          bool((cuv[cuv.simulator.isin(PERS_C)][["uniform_valid_betting", "uniform_valid_hoeffding_serfling"]] == 1.0).all().all()))
    ncert_c = runs_c[(runs_c.method == "guard_split") & runs_c.simulator.isin(PERS_C)].groupby("rho")[[c for c in runs_c.columns if c.startswith("split_n_certify[")]].agg(["min", "max"])
    check("survey: certifying respondents per group at the four fractions (personas)", [[int(ncert_c.loc[r_].min()), int(ncert_c.loc[r_].max())] for r_ in RHO_C], [[15, 15], [30, 30], [45, 45], [75, 75]])

    # ---- second update of 2026-12-06 (TODO.md 9.25): the two control simulators of the few-shot run and the within-group
    # diagnostic on the two new populations. Numbers of supplementary.tex ("Few-shot personas" in both sections,
    # "Reasoning", "Trusting the simulator", "Second testbed", "Within-group diagnostic") and of Section 5.6 of main.tex.
    print("\n==== second update of 2026-12-06: reasoning against averaging; within-group information on the new populations")
    CTRL = ["r4_gpt_mean6", "r5_gpt_first"]
    wgf_path, wgc_path = f"{F}/revision/within_group_info.csv", f"{C}/revision/within_group_info.csv"
    if not (set(CTRL) <= set(ft1.index) and os.path.exists(wgf_path) and os.path.exists(wgc_path)):
        truth("control simulators and within-group files of the new populations", False,
              "missing: rerun the few-shot experiment and paper_checks/within_group_info.py --config (TODO.md 9.23, item 4)")
    else:
        # -- how the two controls are formed (Implementation, "Few-shot personas")
        m4 = json.load(open(f"{root}/data/simulated/aasb/r4_gpt.parquet.meta.json", encoding="utf-8"))
        check("persona without reasoning: one reply at temperature 0 and five at 0.7",
              [m4["spec"]["n_shuffles"], m4["spec"]["temperature"], m4["spec"]["n_samples"], m4["spec"]["sample_temperature"], m4["temperature_honoured"]],
              [1, 0.0, 5, 0.7, True])
        check("the controls are re-aggregations of stored replies", [ft1.loc[s_, "kind"] for s_ in CTRL], ["replies", "replies"])

        # -- accuracy and Brier score (Additional results, "Reasoning")
        def contrast(a_, b_):
            row_ = fc.loc[(a_, b_)]
            return [round(float(row_["diff"]), 3), round(float(row_.diff_lo), 3), round(float(row_.diff_hi), 3)], float(row_.mcnemar_p)

        check("averaging alone: accuracy of six replies minus one reply, without reasoning, and its interval", contrast("r4_gpt_mean6", "r4_gpt")[0], [0.001, -0.016, 0.017])
        check("reasoning with six replies averaged on both sides: accuracy difference and its interval", contrast("r5_gpt", "r4_gpt_mean6")[0], [0.015, -0.004, 0.037])
        exact("its McNemar p", contrast("r5_gpt", "r4_gpt_mean6")[1], 0.15, 2)
        check("reasoning with one reply on both sides: accuracy difference and its interval", contrast("r5_gpt_first", "r4_gpt")[0], [0.008, -0.013, 0.030])
        exact("its McNemar p", contrast("r5_gpt_first", "r4_gpt")[1], 0.52, 2)
        truth("neither difference is significant", bool(min(contrast("r5_gpt", "r4_gpt_mean6")[1], contrast("r5_gpt_first", "r4_gpt")[1]) > 0.05))
        br = ft1.brier
        exact("Brier score: fall from the single reply without reasoning to six replies with reasoning", br["r4_gpt"] - br["r5_gpt"], 0.041)
        check("Brier score: what averaging accounts for, without and with reasoning", [round(float(br["r4_gpt"] - br["r4_gpt_mean6"]), 3), round(float(br["r5_gpt_first"] - br["r5_gpt"]), 3)], [0.025, 0.025])
        between("Brier score: what reasoning accounts for, at equal aggregation", [br["r4_gpt"] - br["r5_gpt_first"], br["r4_gpt_mean6"] - br["r5_gpt"]], 0.015, 0.016)

        # -- plug-in designs of the four variants
        fall = fps.set_index(["simulator", "objective"])
        check("max-min design without reasoning: the same package from one reply and from six", fall.loc[("r4_gpt_mean6", "maxmin"), "revised"], fall.loc[("r4_gpt", "maxmin"), "revised"])
        check("max-min design with reasoning: the same package from the first reply and from six", fall.loc[("r5_gpt_first", "maxmin"), "revised"], fall.loc[("r5_gpt", "maxmin"), "revised"])
        check("their max-min regrets", [round(float(fall.loc[(s_, "maxmin"), "regret"]), 3) for s_ in ("r4_gpt", "r4_gpt_mean6", "r5_gpt", "r5_gpt_first")], [0.083, 0.083, 0.025, 0.025])
        FOUR = ("r4_gpt", "r4_gpt_mean6", "r5_gpt", "r5_gpt_first")
        between("plug-in regret of the four variants under utilitarian and Nash welfare", [fall.loc[(s_, o_), "regret"] for s_ in FOUR for o_ in ("utilitarian", "nash")], 0.006, 0.023)
        ru = {s_: [float(fall.loc[(s_, o_), "regret"]) for o_ in ("utilitarian", "nash")] for s_ in FOUR}
        truth("these regrets follow neither factor (reasoning is not always better, nor is averaging)",
              bool(ru["r5_gpt"][0] > ru["r4_gpt"][0] and ru["r5_gpt_first"][0] < ru["r4_gpt"][0] and ru["r4_gpt_mean6"][0] < ru["r4_gpt"][0] and ru["r5_gpt"][0] > ru["r5_gpt_first"][0]))
        check("utilitarian plug-in regret with reasoning and without; Nash regret of both", [round(ru["r5_gpt"][0], 3), round(ru["r4_gpt"][0], 3), round(ru["r5_gpt"][1], 3), round(ru["r4_gpt"][1], 3)], [0.023, 0.020, 0.009, 0.009])

        # -- decision rules with the controls
        between("GUARD-lambda minus pilot only with reasoning", dfm("r5_gpt", "guard_ppi", "pilot_only"), 0.001, 0.002)
        between("GUARD-lambda minus pilot only without reasoning", dfm("r4_gpt", "guard_ppi", "pilot_only"), 0.001, 0.003)
        exact("six replies averaged, no reasoning: largest change of a difference of the trust table against the single reply",
              max(abs(a_ - b_) for a_, b_ in zip(gp("r4_gpt_mean6"), gp("r4_gpt"))), 0.002)
        check("first reply with reasoning: comparisons in which GUARD-lambda is behind", [sum(x > 0 for x in gp("r5_gpt_first")), len(gp("r5_gpt_first"))], [12, 12])
        exact("first reply with reasoning: largest lead of a simulator-trusting rule", max(gp("r5_gpt_first")), 0.024)

        # -- within-group information on the 96 organisations
        wgf = pd.read_csv(wgf_path)

        def wsel(tab, sims, col):
            return tab[tab.simulator.isin(sims)][col]

        between("few-shot personas: within-group stance correlation", wsel(wgf, FEW, "cell_corr"), -0.18, 0.08)
        between("zero-shot personas on the 96 organisations: within-group stance correlation", wsel(wgf, ["r1a_llama", "r1a_gpt"], "cell_corr"), -0.18, 0.15)
        between("few-shot personas: variance ratio", wsel(wgf, FEW, "var_ratio"), 0.70, 1.32)
        between("response pattern alone on the 96 organisations: variance ratio", wsel(wgf, ["pattern_only"], "var_ratio"), 0.72, 1.32)
        between("reasoning: within-group stance correlation", wsel(wgf, ["r5_gpt"], "cell_corr"), -0.06, 0.14)
        check("questions behind the stance correlation on the 96 organisations (investors, other groups)",
              sorted({int(x) for x in wgf[wgf.simulator.isin(FEW + ["r1a_llama", "r1a_gpt", "r5_gpt"] + CTRL)].n_q_cell_corr}), [17, 19])
        wg100 = pd.read_csv(f"{R}/revision/within_group_info.csv")
        ctx = wg100[wg100.simulator == "r2_gpt"].set_index("group").cell_corr
        best_fs = wgf[wgf.simulator.isin(FEW + ["r1a_llama", "r1a_gpt", "r5_gpt"] + CTRL)].groupby("group").cell_corr.max()
        truth("context gpt-6-luna has the highest stance correlation in every group, the simulators of the few-shot run included (Section 5.5)",
              bool((ctx[best_fs.index] > best_fs).all()), f"few-shot run, best per group: {best_fs.round(3).to_dict()}")
        llm100 = ["r1a_llama", "r1b_llama", "r1a_gpt", "r1b_gpt", "ens_s1", "r2_llama", "r2_gpt"]
        exact("largest stance correlation of an LLM simulator on the consultation", max(wg100[wg100.simulator.isin(llm100)].cell_corr.max(), best_fs.max()), 0.35, 2)

        # -- within-group information on the survey (Section 5.6; Additional results, "Second testbed")
        wgc = pd.read_csv(wgc_path)
        gq = wgc[wgc.simulator == "r1a_gpt"].set_index("group")
        between("survey, gpt-6-luna: within-group stance correlation", gq.cell_corr, 0.16, 0.51)
        between("survey, gpt-6-luna: variance ratio", gq.var_ratio, 0.73, 0.97)
        truth("survey, gpt-6-luna: variance ratio below one in every group", bool((gq.var_ratio < 1).all()))
        between("survey, gpt-6-luna: reduction of the variance, per cent", 100 * (1 - gq.var_ratio), 3, 27, decimals=0)
        between("survey, gpt-6-luna: pooled correlation r_g", gq["corr"], 0.18, 0.52)
        truth("survey: with the best weight the variance ratio is 1 - r_g^2", bool(np.allclose(gq.best_ratio, 1 - gq["corr"] ** 2, atol=1e-9)))
        WI = "Independent, white non-Hispanic"
        check("survey: the largest reduction is among white independents", gq.var_ratio.idxmin(), WI)
        po = runs_c[(runs_c.method == "pilot_only") & (runs_c.objective == "maxmin") & (runs_c.simulator == "r1a_gpt")]
        check("survey: pilots behind the next check; times white independents are worst off at the package of pilot only", [len(po), int((po.true_worst_group == WI).sum())], [800, 0])
        between("survey, gpt-6-luna: reduction of the variance in the other five groups, per cent", 100 * (1 - gq.var_ratio.drop(WI)), 3, 15, decimals=0)
        lq = wgc[wgc.simulator == "r1a_llama"].set_index("group")
        between("survey, Llama: within-group stance correlation", lq.cell_corr, 0.06, 0.32)
        between("survey, Llama: variance ratio", lq.var_ratio, 0.98, 1.50)
        check("survey, Llama: groups in which the full correction adds variance", int((lq.var_ratio > 1).sum()), 5)
        lam_l = runs_c[(runs_c.method == "guard_ppi") & (runs_c.objective == "maxmin") & (runs_c.simulator == "r1a_llama")].groupby("rho")[
            [c for c in runs_c.columns if c.startswith("ppi_lambda[")]].mean()
        between("survey: mean weight lambda of the Llama persona, by group and fraction", lam_l.to_numpy().ravel(), 0.07, 0.53)
        tq = wgc[wgc.simulator == "r0_prior"]
        between("survey, type prior: within-group stance correlation", tq.cell_corr, -0.12, -0.08)
        between("survey, type prior: variance ratio", tq.var_ratio, 1.00, 1.01)
        check("survey, response pattern alone: variance ratio in every group, two decimals", sorted({round(float(x), 2) for x in wgc[wgc.simulator == "pattern_only"].var_ratio}), [1.0])
        check("survey: questions behind the stance correlation, every group and simulator", sorted({int(x) for x in wgc[wgc.simulator.isin(["r1a_gpt", "r1a_llama", "r0_prior"])].n_q_cell_corr}), [18])

print("\nFAILED CHECKS:", fails)
sys.exit(1 if fails else 0)
