"""Numbers behind three remarks of the supplementary material on the rectified rule and on the certificate.

Usage: rectified_bound.py <repository dir> [simulator id, default r1a_gpt]

The pilots of the decision-rule experiment are re-drawn from the experiment's own random streams. For every pilot:
  1. Regret bound (Proposition 5). D_g = sum_j |mean over the group of e_ij - mean over the pilot of e_ij|, where e_ij is
     the simulator's error on proposal j in organisation i's utility. Checked: the identity
     rectified welfare - true welfare = sum_j (2 a_j - 1) (group mean - pilot mean of e_ij) on all packages; that the
     package it leads to has the true welfare stored for GUARD in results/aasb/rq3/runs.parquet; and the bound
     regret <= 2 max_g D_g.
  2. Pilot-only identity. rectified welfare = pilot's mean true utility + (m_g / N_g) (simulated mean of the targets -
     simulated mean of the pilot). Checked on all packages; reported: how large the second term is and how often GUARD
     and the pilot-only rule select the same package.
  3. Clip. How often the certified mis-set mass tau_g (stored in results/aasb/rq3/pilots.parquet) is at least the
     targets' base-set utility at GUARD's package, so that the certificate reduces to the utility of the pilot.
It also prints the Hoeffding-Serfling radius of a worked example. Reads only; needs the project's package `sim`.
"""
import math
import sys

import numpy as np
import pandas as pd

from sim import bounds, config, utils
from sim.experiments import common
from sim.optimize import PackageSpace
from sim.pilot import draw_pilot
from sim.simulators import registry

root = sys.argv[1]
sim_id = sys.argv[2] if len(sys.argv) > 2 else "r1a_gpt"
cfg = config.load_config(root=root)
tb = common.load_testbed(cfg)
prob = tb.prob
space = PackageSpace(prob.n_dec)
sim = registry.load_static(sim_id, cfg["simulators"], prob, common.simulated_dir(cfg), tb.name)
eng = common.make_engine(cfg, tb, sim, space)
seed = int(cfg["project"]["seed"])
rhos, reps = cfg["rq3"]["rhos"], int(cfg["rq3"]["reps"])
G, Q, gi = prob.n_groups, prob.n_dec, prob.g_index
packages = space.packages.astype(float)

# residual of organisation i: u-hat_i(a) - u_i(a) = sum_j (2 a_j - 1) e_ij, so e_ij is half the coefficient on a_j
resid_c, resid_D = eng.sim_org.c - eng.true_org.c, eng.sim_org.D - eng.true_org.D
e = resid_D / 2.0
print(f"simulator {sim_id}: residual intercept equals -sum_j e_ij up to {np.abs(resid_c + e.sum(1)).max():.1e}")
signs = 2.0 * packages - 1.0                                        # (2^Q, Q), entries 2 a_j - 1
group_mean = np.vstack([e[gi == g].mean(0) for g in range(G)])    # (G, Q)
spread = np.vstack([e[gi == g].max(0) - e[gi == g].min(0) for g in range(G)])   # b_gj
sizes = np.bincount(gi, minlength=G)

stored = pd.read_parquet(f"{root}/results/aasb/rq3/runs.parquet")
stored = stored[stored.simulator == sim_id].set_index(["method", "rho", "rep", "objective"]).true_welfare
taus = pd.read_parquet(f"{root}/results/aasb/rq3/pilots.parquet")
taus = taus[taus.simulator == sim_id].set_index(["rho", "rep"])[[f"tau_betting[{name}]" for name in prob.group_names]]
objectives = ("utilitarian", "nash", "maxmin")
oracle = {o: float(eng.true_values(o)[eng.oracle_index(o)]) for o in objectives}

worst_identity = worst_pilot_identity = 0.0
rows, clip_rows = [], []
for r_i, rho in enumerate(rhos):
    for rep in range(reps):
        pilot = draw_pilot(gi, G, float(rho), utils.rep_rng(seed, 5, r_i, rep))
        members = [((gi == g) & pilot.known, (gi == g) & ~pilot.known) for g in range(G)]
        pilot_mean = np.vstack([e[p].mean(0) for p, _ in members])
        gap = group_mean - pilot_mean                               # (G, Q)
        D = np.abs(gap).sum(1)
        rectified = eng.W_true + signs @ gap.T                      # identity of Proposition 5 (i), all packages
        # pilot-only identity: pilot's mean true utility + (m_g / N_g) (simulated mean of targets - of the pilot)
        pilot_only = np.column_stack([eng.true_org.c[p].mean() + packages @ eng.true_org.D[p].mean(0) for p, _ in members])
        correction = np.column_stack([
            t.sum() / sizes[g] * ((eng.sim_org.c[t].mean() - eng.sim_org.c[p].mean())
                                  + packages @ (eng.sim_org.D[t].mean(0) - eng.sim_org.D[p].mean(0)))
            for g, (p, t) in enumerate(members)])
        worst_pilot_identity = max(worst_pilot_identity, float(np.abs(pilot_only + correction - rectified).max()))
        if rep < 5:                                                 # against the definition, Eq. (3) of the paper
            direct = np.empty_like(rectified)
            for g, (p, t) in enumerate(members):
                c = eng.true_org.c[p].sum() + eng.sim_org.c[t].sum() - t.sum() * resid_c[p].mean()
                d = eng.true_org.D[p].sum(0) + eng.sim_org.D[t].sum(0) - t.sum() * resid_D[p].mean(0)
                direct[:, g] = (c + packages @ d) / sizes[g]
            worst_identity = max(worst_identity, float(np.abs(direct - rectified).max()))
        row = {"rho": float(rho), "rep": rep, "bound": 2.0 * D.max(),
               "sup_error": float(np.abs(rectified - eng.W_true).max()), "sup_correction": float(np.abs(correction).max())}
        for o in objectives:
            k = space.argmax(eng.values(rectified, o))
            k_pilot = space.argmax(eng.values(pilot_only, o))
            row[f"regret_{o}"] = oracle[o] - float(eng.true_values(o)[k])
            row[f"match_{o}"] = abs(float(eng.true_values(o)[k]) - float(stored[("guard", float(rho), rep, o)])) < 1e-12
            row[f"match_pilot_{o}"] = abs(float(eng.true_values(o)[k_pilot])
                                          - float(stored[("pilot_only", float(rho), rep, o)])) < 1e-12
            row[f"same_package_{o}"] = k == k_pilot
            if o == "maxmin":
                tau = taus.loc[(float(rho), rep)].to_numpy()
                for g, (p, t) in enumerate(members):
                    base = float(eng.lam_org.c[t].sum() + packages[k] @ eng.lam_org.D[t].sum(0))
                    clip_rows.append({"rho": float(rho), "rep": rep, "group": prob.group_names[g], "tau": float(tau[g]),
                                      "base_set_utility_of_targets": base, "n_targets": int(t.sum()),
                                      "clipped": base - float(tau[g]) <= 1e-12})
        rows.append(row)
d, clips = pd.DataFrame(rows), pd.DataFrame(clip_rows)

print("\n==== 1. regret bound of the rectified rule")
print(f"identity against the definition of the rectified welfare (5 pilots per fraction, all packages): largest gap {worst_identity:.1e}")
print(f"sup_a max_g |rectified - true| equals max_g D_g: largest gap {np.abs(d.sup_error - d.bound / 2).max():.1e}")
for o in objectives:
    print(f"{o}: pilots in which the recomputed GUARD package has the stored true welfare: {int(d[f'match_{o}'].sum())} of {len(d)}; "
          f"pilots with regret > bound: {int((d[f'regret_{o}'] > d.bound + 1e-12).sum())}")
print("means over the pilots of each fraction:")
print(d.groupby("rho")[["bound", "regret_utilitarian", "regret_maxmin"]].agg(["mean", "min", "max"]).round(4).to_string())
delta = 0.1
print(f"probabilistic form (Hoeffding-Serfling, union over G x Q = {G * Q} pairs, level {delta}): bound on 2 max_g D_g")
for rho in rhos:
    pilot = draw_pilot(gi, G, float(rho), np.random.default_rng(0))
    n = np.array([int(((gi == g) & pilot.known).sum()) for g in range(G)])
    radius = np.sqrt((1 - (n - 1) / sizes) * math.log(2 * G * Q / delta) / (2 * n))
    print(f"  rho = {rho}: {2 * float((spread.sum(1) * radius).max()):.2f}")

print("\n==== 2. rectified welfare = pilot-only welfare + (m_g / N_g) (simulated mean of targets - of the pilot)")
print(f"largest gap of this identity over all pilots, groups and packages: {worst_pilot_identity:.1e}")
for o in objectives:
    print(f"{o}: recomputed pilot-only package has the stored true welfare in {int(d[f'match_pilot_{o}'].sum())} of {len(d)} pilots")
same = d.groupby("rho")[[f"same_package_{o}" for o in objectives]].mean().round(3)
print("share of pilots in which GUARD and pilot only select the same package:")
print(same.to_string())
print("largest absolute value of the second term over groups and packages (mean, max over pilots):")
print(d.groupby("rho").sup_correction.agg(["mean", "max"]).round(4).to_string())

print("\n==== 3. clip of the lower bound at GUARD's max-min package (betting bound)")
print("share of (pilot, group) pairs in which tau_g >= base-set utility of the targets:")
print(clips.groupby("rho").clipped.mean().round(4).to_string())
by_pilot = clips.groupby(["rho", "rep"]).clipped.all().groupby("rho").mean().round(4)
print("share of pilots in which this holds for all four groups (certificate = utility of the pilot):")
print(by_pilot.to_string())
print("means by group at rho = 0.3: tau, base-set utility of the targets, number of targets")
print(clips[clips.rho == 0.3].groupby("group")[["tau", "base_set_utility_of_targets", "n_targets", "clipped"]].mean().round(3).to_string())

print("\n==== worked example: Hoeffding-Serfling radius sqrt((1 - (n - 1) / N) ln(1 / delta_g) / (2 n)), delta_g = 0.025")
for n, N in ((4, 15), (400, 2000)):
    by_hand = math.sqrt((1 - (n - 1) / N) * math.log(1 / 0.025) / (2 * n))
    print(f"  n = {n}, N = {N}: {by_hand:.4f} (project function: {bounds.hoeffding_serfling_halfwidth(n, N, 0.025):.4f}); "
          f"N x radius = {N * by_hand:.2f}")
