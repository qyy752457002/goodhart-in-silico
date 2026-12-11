"""Paired tests of GUARD-lambda (method `guard_ppi`) against every other decision rule. Read-only.

Usage: guard_lambda_tests.py <repository dir> [output csv]

The decision-rule experiment writes pairwise_tests.csv with GUARD as the reference rule only. This script computes
the same tests with GUARD-lambda as the reference, from the stored pilots (results/aasb/rq3/runs.parquet and
results/s2/aasb/rq3/runs.parquet: one row per pilot, objective and rule). It runs no experiment.

Test, as in `sim.experiments.rq3_guard.pairwise_tests`: two-sided paired Wilcoxon signed-rank test on the same
pilots (zero differences dropped), Holm correction within each family (simulator, pilot fraction, objective), the
family being every other rule of the run. Before anything else the script recomputes the tests with GUARD as the
reference and compares them with the stored pairwise_tests.csv; a difference means that this file and the
experiment's code have drifted apart.

`paired_tests` is imported by verify_numbers.py and make_supp_tables.py.
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps

KEYS = ["simulator", "rho", "objective"]
SCENARIOS = {"S1": "results/aasb", "S2": "results/s2/aasb"}


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def paired_tests(runs: pd.DataFrame, reference: str = "guard_ppi", metric: str = "true_welfare") -> pd.DataFrame:
    """One row per (simulator, rho, objective, other rule): mean and standard error of `reference` minus the other
    rule over the pilots, the Wilcoxon p-value and its Holm adjustment within the family."""
    out = []
    for key, grp in runs.groupby(KEYS, sort=False, dropna=False):
        wide = grp.pivot_table(index="rep", columns="method", values=metric, aggfunc="first")
        if reference not in wide.columns:
            continue
        family = []
        for method in wide.columns:
            if method == reference:
                continue
            pair = wide[[reference, method]].dropna()
            d = (pair[reference] - pair[method]).to_numpy(dtype=float)
            n_nonzero = int((d != 0).sum())
            p = 1.0 if n_nonzero == 0 else float(sps.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
            family.append({**dict(zip(KEYS, key)), "reference": reference, "method": method, "n": int(d.size),
                           "n_nonzero": n_nonzero, "mean_diff": float(d.mean()),
                           "se_diff": float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else float("nan"), "p": p})
        for row, adjusted in zip(family, holm([row["p"] for row in family])):
            row["p_holm"] = float(adjusted)
        out.extend(family)
    return pd.DataFrame(out)


def agrees_with_stored(runs: pd.DataFrame, stored: pd.DataFrame, tol: float = 1e-12) -> tuple[bool, str]:
    """Do the tests with GUARD as the reference reproduce the experiment's own pairwise_tests.csv?"""
    idx = KEYS + ["method"]
    mine = paired_tests(runs, "guard").set_index(idx)
    theirs = stored[stored.metric == "true_welfare"].set_index(idx)
    if len(mine) != len(theirs) or not mine.index.sort_values().equals(theirs.index.sort_values()):
        return False, f"different rows: {len(mine)} and {len(theirs)}"
    j = mine.join(theirs[["p", "p_holm", "mean_diff"]], rsuffix="_stored")
    worst = max(float((j[c] - j[c + "_stored"]).abs().max()) for c in ("p", "p_holm", "mean_diff"))
    return worst <= tol, f"{len(mine)} tests, largest difference {worst:.1e}"


def load(root: str, scenario: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = f"{root}/{SCENARIOS[scenario]}/rq3"
    return pd.read_parquet(f"{base}/runs.parquet"), pd.read_csv(f"{base}/pairwise_tests.csv")


if __name__ == "__main__":
    root = sys.argv[1]
    out_csv = sys.argv[2] if len(sys.argv) > 2 else None
    pd.set_option("display.width", 200)
    tables, failed = [], False
    for scenario in SCENARIOS:
        runs, stored = load(root, scenario)
        same, detail = agrees_with_stored(runs, stored)
        failed |= not same
        print(("PASS" if same else "FAIL"), f"{scenario}: reference = guard reproduces pairwise_tests.csv ({detail})")
        t = paired_tests(runs)
        t.insert(0, "scenario", scenario)
        tables.append(t)
    tests = pd.concat(tables, ignore_index=True)
    # gpt-6-luna (named) is run in both scenarios on the same pilots: keep it once
    tests = tests[~((tests.scenario == "S2") & (tests.simulator == "r1a_gpt"))]
    mm = tests[tests.objective == "maxmin"]
    for other in ("pilot_only", "guard"):
        sub = mm[mm.method == other]
        print(f"\n==== GUARD-lambda minus {other}, max-min welfare: mean difference (standard error), Holm-adjusted p")
        for sim, grp in sub.groupby("simulator", sort=False):
            cells = [f"rho {r.rho}: {r.mean_diff:+.4f} ({r.se_diff:.4f}) p={r.p_holm:.3f}" for r in grp.itertuples()]
            print(f"  {sim:10s} " + " | ".join(cells))
    trusting = mm[mm.method.isin(["sim_plugin", "ens_lcb", "hedgetune", "guard_est", "guard_cons"])
                  & mm.simulator.isin(["r1a_gpt", "r1a_llama", "ens_s1"])]
    print("\n==== GUARD-lambda against the rules that trust the simulator (LLM simulators, max-min):",
          f"smallest mean difference {trusting.mean_diff.min():+.4f}, largest Holm-adjusted p {trusting.p_holm.max():.2e}")
    if out_csv:
        tests.to_csv(out_csv, index=False, lineterminator="\n")
        print("written", out_csv)
    sys.exit(1 if failed else 0)
