"""Semi-synthetic amplification: how do the certificates behave when the groups are larger?
(Revision plan, TODO.md 9.3 (a) and (b).)

Every organisation is copied k times together with its simulated distributions (`testbeds/amplify.py`),
so each group grows from N_g to k N_g while its welfare at every package stays the same. Pilots of the
same fraction rho are drawn from the amplified groups and the usual decision rules and certificates are
applied, plus GUARD-split with its single-package certificate.

Two kinds of simulator separate the two reasons why the certificate is loose on the consultation data:
  persona     the LLM personas (top-1 accuracy about 0.27): large mis-set mass in every cell;
  synthetic   simulators built from the true stances with known errors, drawn afresh on the
              amplified problem (each copy gets its own noise): small mis-set mass.
If only the group size mattered, both certificates would approach the truth as k grows; if the base
sets matter too, only the accurate simulator's would.

Outputs (results/<testbed>/amplify/):
  runs.parquet, pilots.parquet   raw replications, tagged with `factor`
  summary.csv                    per simulator x factor x rho x objective x method (as Table 2 of rq3)
  coverage.csv                   per certificate, with exact binomial intervals
  certificate_gap.csv            compact: true welfare and certificates of GUARD and GUARD-split
  misset.csv                     certified vs true mis-set mass per target organisation, per group
"""
from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd

from .. import config as config_mod
from .. import utils
from ..optimize import PackageSpace
from ..simulators import registry
from ..testbeds.amplify import amplify_simulator
from . import common, rq3_guard, synthetic_injection

log = logging.getLogger(__name__)


def _simulators(cfg, amp: dict, base_tb, tb, factor_index: int, factor: int) -> list:
    """[(id, kind, SimulatorOutput)] on the amplified problem."""
    seed = int(cfg["project"]["seed"])
    out = []
    for sim_id in amp.get("simulators", []):
        spec = registry.get_spec(cfg["simulators"], sim_id)
        if registry.is_fitted(spec):
            raise ValueError(f"amplify: {sim_id!r} is fitted on the pilot; use precomputed or synthetic simulators")
        base = registry.load_static(sim_id, cfg["simulators"], base_tb.prob, common.simulated_dir(cfg), base_tb.name)
        out.append((sim_id, "persona" if spec.get("kind") == "persona" else spec.get("kind"),
                    amplify_simulator(base, factor)))
    for s_i, sc in enumerate(amp.get("synthetic", [])):
        grid = synthetic_injection.expand_scenarios([sc], tb.prob)
        for j, params in enumerate(grid):
            name = sc["name"] if len(grid) == 1 else f"{sc['name']}_{j}"
            sim = synthetic_injection.build_simulator(tb.prob, params, utils.rep_rng(seed, 19, s_i, j, factor_index), 0)
            out.append((name, "synthetic", sim))
    return out


def certificate_gap(summary: pd.DataFrame) -> pd.DataFrame:
    """One row per simulator x factor x rho x objective: GUARD's true welfare and uniform certificate,
    GUARD-split's true welfare and own certificate, pilot only and GUARD-lambda for reference."""
    keys = ["simulator", "kind", "factor", "N_min", "N_max", "rho", "objective"]
    rows = []
    for key, grp in summary.groupby(keys, sort=False, dropna=False):
        by = grp.set_index("method")
        row = dict(zip(keys, key))

        def get(method, col, by=by):
            return float(by.loc[method, col]) if method in by.index and col in by.columns else np.nan

        for m in ("oracle", "pilot_only", "guard", "guard_ppi", "guard_split"):
            row[f"true_{m}"] = get(m, "true_welfare")
        for kind in ("betting", "hoeffding_serfling"):
            row[f"cert_{kind}_guard"] = get("guard", f"cert_{kind}")
            row[f"coverage_{kind}_guard"] = get("guard", f"coverage_{kind}")
        row["cert_split"] = get("guard_split", "cert_split")
        row["coverage_split"] = get("guard_split", "coverage_split")
        row["gap_guard_betting"] = row["true_guard"] - row["cert_betting_guard"]
        row["gap_split"] = row["true_guard_split"] - row["cert_split"]
        rows.append(row)
    return pd.DataFrame(rows)


def misset_table(pilots: pd.DataFrame, group_names: list, sizes: np.ndarray) -> pd.DataFrame:
    """Mean over pilots of the certified (betting) and true total mis-set mass of the targets, divided
    by the number of targets: what the certificate subtracts per unknown organisation."""
    rows = []
    for key, grp in pilots.groupby(["simulator", "kind", "factor", "rho"], sort=False):
        for g, name in enumerate(group_names):
            n_known = grp[f"n_known[{name}]"].astype(float)
            n_target = grp["factor"].astype(float) * sizes[g] - n_known
            rows.append({"simulator": key[0], "kind": key[1], "factor": key[2], "rho": key[3], "group": name,
                         "N": int(key[2] * sizes[g]), "n_pilot": float(n_known.mean()),
                         "certified_per_target": float((grp[f"tau_betting[{name}]"] / n_target).mean()),
                         "true_per_target": float((grp[f"tau_true[{name}]"] / n_target).mean())})
    return pd.DataFrame(rows)


def run(cfg, out: str = None) -> dict:
    amp = cfg["amplify"]
    base_cfg = config_mod.with_overrides(cfg, {"testbed.amplify_factor": 1})
    base_tb = common.load_testbed(base_cfg)
    sizes = base_tb.prob.group_sizes
    out_dir = utils.results_dir(cfg, "amplify", out)
    space = PackageSpace(base_tb.prob.n_dec)
    rows, pilot_rows = [], []
    with rq3_guard.pilot_pool(cfg) as pool:
        for f_i, factor in enumerate(amp["factors"]):
            factor = int(factor)
            cfg_k = config_mod.with_overrides(cfg, {"testbed.amplify_factor": factor})
            tb = common.load_testbed(cfg_k)
            tags = {"factor": factor, "N_min": int(factor * sizes.min()), "N_max": int(factor * sizes.max())}
            for sim_id, kind, sim in _simulators(cfg, amp, base_tb, tb, f_i, factor):
                timer = utils.Timer()
                # the pilots depend on (factor, rho, rep) only: every simulator sees the same pilots
                r, p = rq3_guard.run_pilots(cfg_k, tb, sim_id, rhos=amp["rhos"], reps=int(amp["reps"]),
                                            methods=amp["methods"], certificates=amp["certificates"],
                                            static_sim=sim, space=space, seed_keys=(17, f_i),
                                            tags={**tags, "kind": kind}, pool=pool)
                rows.extend(r)
                pilot_rows.extend(p)
                log.info("amplify: x%d %s done (%d rows, %.0fs)", factor, sim_id, len(r), timer.seconds())
    runs, pilots = pd.DataFrame(rows), pd.DataFrame(pilot_rows)
    keys = ["simulator", "kind", "factor", "N_min", "N_max", "rho", "objective", "method"]
    seed = int(cfg["project"]["seed"])
    summary = rq3_guard.summarise_methods(runs, keys, n_boot=int(amp.get("n_boot", 200)), seed=seed)
    tables = {
        "summary": summary,
        "coverage": rq3_guard.coverage_table(runs, keys, float(cfg["guard"]["delta"])),
        "certificate_gap": certificate_gap(summary),
        "misset": misset_table(pilots, list(base_tb.prob.group_names), sizes),
        "uniform_validity": rq3_guard.uniform_validity_table(pilots, ["simulator", "factor", "rho"]),
    }
    utils.save_table(runs, os.path.join(out_dir, "runs.parquet"))
    utils.save_table(pilots, os.path.join(out_dir, "pilots.parquet"))
    for name, table in tables.items():
        utils.save_table(table, os.path.join(out_dir, f"{name}.csv"))
    utils.write_manifest(out_dir, cfg, {"experiment": "amplify", "factors": list(amp["factors"])})
    return {"runs": runs, "pilots": pilots, **tables}
