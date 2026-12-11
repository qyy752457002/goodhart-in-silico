"""How much each simulator knows about differences WITHIN a stakeholder group (TODO.md 9.2 (b)).

Usage: within_group_info.py <repository dir> [output csv] [--config FILE] [--simulators ID ...]

Without --config: the AASB testbed of configs/default.yaml and the simulators below (the run behind the
paper's numbers; unchanged). With --config (e.g. configs/fewshot.yaml, configs/ces.yaml; TODO.md 9.23):
that configuration's testbed and its rq3 simulators, output in <results_dir>/<testbed>/revision/.

For every simulator and group it prints `sim.guard.within_group_information`:
  corr        within-group correlation of true and simulated proposal coefficients (pooled over proposals)
  var_ratio   variance of GUARD's estimate / variance of the pilot alone, averaged over packages.
              GUARD can beat the pilot alone only where this is below 1 (both estimates are unbiased)
  lam_star    the best weight of GUARD-lambda (0 = pilot alone, 1 = GUARD)
  best_ratio  1 - corr^2: variance of that best weight / variance of the pilot alone
  cell_corr   median over questions of the within-group correlation of true and simulated support on the
              cells that answered: stance-level information, without the response pattern
The coefficients also encode which questions an organisation answered, which every simulator is given.
The reference row `pattern_only` isolates that part: it predicts, for every organisation of a group, the
group's true stance frequencies on the question (it reads every true stance, so it is a reference, not a
simulator one could run). A persona whose var_ratio is no lower than pattern_only's adds nothing at the
stance level.

Next to it, from results/aasb/rq3/tab2_methods.csv (if present): the realised max-min welfare of GUARD minus
that of the pilot alone, per pilot fraction, which var_ratio should anticipate.

Simulators: the four zero-shot personas, the ensemble, the S2 context personas (if precomputed), the
type prior (cross-fitted, as in RQ1; in RQ3 it is refitted on half of each pilot), and the synthetic
simulators of the stress test (the first draw of each, from that experiment's own random streams).
Reads only; about a minute. Needs the project's package `sim`.
"""
import argparse
import os

import numpy as np
import pandas as pd

from sim import config, guard, utils
from sim.experiments import common, synthetic_injection
from sim.simulators import registry
from sim.simulators.base import SimulatorOutput

DEFAULT_SIMULATORS = ("r1a_llama", "r1b_llama", "r1a_gpt", "r1b_gpt", "ens_s1", "r2_llama", "r2_gpt", "r0_prior",
                      "uniform")

parser = argparse.ArgumentParser(description="within-group information of each simulator (TODO.md 9.2 (b))")
parser.add_argument("root", help="the repository folder")
parser.add_argument("out_csv", nargs="?", default=None,
                    help="output csv (default: <results_dir>/<testbed>/revision/within_group_info.csv)")
parser.add_argument("--config", "-c", default=None,
                    help="configuration layered on configs/default.yaml, relative to the current folder or to root")
parser.add_argument("--simulators", nargs="+", default=None,
                    help="simulator ids (default: the list above without --config, rq3.simulators with it)")
parser.add_argument("--no-synthetic", action="store_true",
                    help="leave out the synthetic reference simulators (always left out outside AASB)")
args = parser.parse_args()
root = args.root
cfg_path = args.config
if cfg_path and not os.path.isabs(cfg_path) and not os.path.exists(cfg_path):
    cfg_path = os.path.join(root, cfg_path)
cfg = config.load_config(cfg_path, root=root)
results_root = os.path.join(config.resolve_path(cfg, cfg["paths"]["results_dir"]), cfg["testbed"]["name"])
out_csv = args.out_csv or os.path.join(results_root, "revision", "within_group_info.csv")
sim_ids = args.simulators or (list(cfg["rq3"]["simulators"]) if args.config else list(DEFAULT_SIMULATORS))
with_synthetic = not args.no_synthetic and cfg["testbed"]["name"] == "aasb"
tb = common.load_testbed(cfg)
prob = tb.prob
seed = int(cfg["project"]["seed"])
print(f"testbed {tb.name}: {prob.n_org} respondents, {prob.n_cells} cells; simulators {sim_ids}")


def pattern_only(prob):
    K = len(prob.sigma_vec)
    probs = np.zeros((prob.n_cells, K))
    g_cell = prob.g_index[prob.cell_org]
    for g in range(prob.n_groups):
        for q in np.unique(prob.cell_q):
            cells = np.flatnonzero((g_cell == g) & (prob.cell_q == q))
            if len(cells):
                probs[cells] = np.bincount(prob.stance_idx[cells], minlength=K) / len(cells)
    return SimulatorOutput("pattern_only", probs)


sims = []
for sim_id in sim_ids:
    try:
        sims.append((sim_id, registry.resolve(sim_id, cfg["simulators"], prob, common.simulated_dir(cfg), tb.name,
                                              context=tb.context, cv_folds=5, seed=seed)))
    except registry.MissingSimulatorOutput as err:
        print(f"skipped {sim_id}: {err}")
sims.append(("pattern_only", pattern_only(prob)))
# the stress-test simulators, drawn exactly as in `python -m sim synthetic` (first draw, sim_seed = 0)
grid = synthetic_injection.expand_scenarios(cfg["synthetic"]["scenarios"], prob) if with_synthetic else []
for c, params in enumerate(grid):
    if params["mode"] == "iid" or (params["group_name"] == "Investors" and params["e_s"] in (0.0, 0.9)):
        name = (f"synthetic_iid_e{params['e']:g}" if params["mode"] == "iid"
                else f"synthetic_investors_eta{params['e_s']:g}")
        sims.append((name, synthetic_injection.build_simulator(prob, params, utils.rep_rng(seed, 11, c, 0),
                                                               int(cfg["synthetic"]["n_members"]))))

rows = []
for sim_id, sim in sims:
    eng = common.make_engine(cfg, tb, sim)
    for r in guard.within_group_information(eng):
        rows.append({"simulator": sim_id, **r})
table = pd.DataFrame(rows)
os.makedirs(os.path.dirname(out_csv), exist_ok=True)
table.to_csv(out_csv, index=False, encoding="utf-8")

pd.set_option("display.width", 200)
print(table.round(3).to_string(index=False))
print("\n==== per simulator: mean over the four groups, and the largest var_ratio")
agg = table.groupby("simulator", sort=False).agg(corr=("corr", "mean"), var_ratio=("var_ratio", "mean"),
                                                 var_ratio_max=("var_ratio", "max"), lam_star=("lam_star", "mean"),
                                                 cell_corr=("cell_corr", "mean"))
print(agg.round(3).to_string())

tab2 = os.path.join(results_root, "rq3", "tab2_methods.csv")
if os.path.exists(tab2):
    t = pd.read_csv(tab2)
    t = t[t.objective == "maxmin"].pivot_table(index=["simulator", "rho"], columns="method", values="true_welfare")
    cols = [c for c in ("guard", "guard_ppi", "guard_ppi_cf") if c in t.columns]
    diff = t[cols].sub(t["pilot_only"], axis=0).round(4)
    diff.columns = [f"{c} - pilot_only" for c in cols]
    print(f"\n==== realised: true max-min welfare minus that of the pilot alone ({tab2})")
    print(diff.to_string())
print(f"\nwritten: {out_csv}")
