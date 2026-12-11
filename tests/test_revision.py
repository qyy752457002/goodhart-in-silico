"""Revision of 2026-12 (TODO.md section 9): GUARD-lambda (PPI++ power tuning), the within-group
information diagnostic, the sample-split certificate (GUARD-split) and semi-synthetic amplification."""
import itertools
import os

import numpy as np
import pandas as pd
import pytest
import yaml
from test_methods import scramble_targets

from sim import baselines, config, guard, methods, welfare
from sim.engine import DesignEngine, EngineSettings
from sim.experiments import amplify as amplify_exp
from sim.pilot import Pilot, draw_pilot
from sim.simulators import synthetic as synth
from sim.simulators.base import SimulatorOutput
from sim.testbeds.amplify import amplify_problem, amplify_simulator


def all_pilots(prob, sizes):
    per_group = [list(itertools.combinations(np.flatnonzero(prob.g_index == g), int(n)))
                 for g, n in enumerate(sizes)]
    for combo in itertools.product(*per_group):
        known = np.zeros(prob.n_org, dtype=bool)
        for idx in combo:
            known[list(idx)] = True
        yield Pilot(known=known, fit=np.zeros(prob.n_org, dtype=bool),
                    calib_order=tuple(np.array(idx) for idx in combo))


def group_constant_simulator(prob):
    """Every organisation of a group gets the same distribution on a question: the group's true
    stance frequencies there. Accurate on average, no information within the group."""
    K = len(prob.sigma_vec)
    probs = np.zeros((prob.n_cells, K))
    g_cell = prob.g_index[prob.cell_org]
    for g in range(prob.n_groups):
        for q in np.unique(prob.cell_q):
            cells = np.flatnonzero((g_cell == g) & (prob.cell_q == q))
            if len(cells):
                probs[cells] = np.bincount(prob.stance_idx[cells], minlength=K) / len(cells)
    return SimulatorOutput("group_constant", probs)


# ------------------------------------------------------------------ GUARD-lambda

def test_utilities_are_centred_at_the_half_package(small_problem, noisy_sim):
    """u_i(1/2, ..., 1/2) = 1/2 for every organisation and every simulator: the identity behind the
    uniform-package criterion and behind c = 1/2 - (1/2) sum_j D_j."""
    e = DesignEngine(small_problem, noisy_sim)
    half = np.full(e.Q, 0.5)
    np.testing.assert_allclose(e.true_org.at(half), 0.5, atol=1e-12)
    np.testing.assert_allclose(e.sim_org.at(half), 0.5, atol=1e-12)


def test_power_tuned_weight_of_a_perfect_simulator_is_one(small_problem):
    prob = small_problem
    pilot = draw_pilot(prob.g_index, prob.n_groups, 0.5, np.random.default_rng(4))
    e = DesignEngine(prob, synth.oracle(prob))
    rect = guard.rectified_system(e, pilot)
    for crossfit in (False, True):
        for scope in ("group", "coordinate"):
            system, lam = guard.power_tuned_system(e, pilot, scope=scope, crossfit=crossfit)
            np.testing.assert_allclose(lam, 1.0)
            np.testing.assert_allclose(system.c, rect.c, atol=1e-12)
            np.testing.assert_allclose(system.D, rect.D, atol=1e-12)


@pytest.mark.parametrize("crossfit", [False, True])
@pytest.mark.parametrize("scope", ["group", "coordinate"])
def test_power_tuned_endpoints(small_problem, noisy_sim, monkeypatch, crossfit, scope):
    """Weight 0 gives the pilot alone, weight 1 gives GUARD."""
    prob = small_problem
    e = DesignEngine(prob, noisy_sim)
    pilot = draw_pilot(prob.g_index, prob.n_groups, 0.5, np.random.default_rng(4))
    po, rect = baselines.pilot_only_system(e, pilot), guard.rectified_system(e, pilot)
    for value, ref in ((0.0, po), (1.0, rect)):
        monkeypatch.setattr(guard, "power_weight",
                            lambda *a, v=value, **k: v if scope == "group" else np.full(e.Q, v))
        system, _ = guard.power_tuned_system(e, pilot, scope=scope, crossfit=crossfit)
        np.testing.assert_allclose(system.c, ref.c, atol=1e-12)
        np.testing.assert_allclose(system.D, ref.D, atol=1e-12)


def test_crossfit_with_a_constant_weight_is_the_blend(small_problem, noisy_sim, monkeypatch):
    """With every leave-one-out weight equal, the cross-fitted estimate is (1 - lam) pilot only + lam GUARD."""
    prob = small_problem
    e = DesignEngine(prob, noisy_sim)
    pilot = draw_pilot(prob.g_index, prob.n_groups, 0.5, np.random.default_rng(5))
    monkeypatch.setattr(guard, "power_weight", lambda *args, **kw: 0.37)
    cf, _ = guard.power_tuned_system(e, pilot, scope="group", crossfit=True)
    po, rect = baselines.pilot_only_system(e, pilot), guard.rectified_system(e, pilot)
    np.testing.assert_allclose(cf.c, 0.63 * po.c + 0.37 * rect.c, atol=1e-12)
    np.testing.assert_allclose(cf.D, 0.63 * po.D + 0.37 * rect.D, atol=1e-12)


def test_variance_ratio_is_exact_over_all_pilots(tiny_problem):
    """Enumerating every stratified pilot: the package-averaged mean squared error of GUARD divided by
    that of the pilot alone equals `var_ratio`, group by group (both estimates are unbiased)."""
    prob = tiny_problem
    sim = synth.iid_noise(prob, 0.4, np.random.default_rng(2))
    e = DesignEngine(prob, sim)
    info = {row["group"]: row for row in guard.within_group_information(e)}
    truth = e.W_true
    se_rect, se_po = np.zeros(e.G), np.zeros(e.G)
    for pilot in all_pilots(prob, (3, 2, 2)):
        se_rect += ((guard.rectified_system(e, pilot).table() - truth) ** 2).mean(0)
        se_po += ((baselines.pilot_only_system(e, pilot).table() - truth) ** 2).mean(0)
    for g, name in enumerate(prob.group_names):
        assert se_rect[g] / se_po[g] == pytest.approx(info[name]["var_ratio"], rel=1e-9)


def test_within_group_information_extremes(small_problem):
    prob = small_problem
    perfect = {r["group"]: r for r in guard.within_group_information(DesignEngine(prob, synth.oracle(prob)))}
    flat = {r["group"]: r for r in guard.within_group_information(DesignEngine(prob, group_constant_simulator(prob)))}
    for name in prob.group_names:
        assert perfect[name]["corr"] == pytest.approx(1.0)
        assert perfect[name]["var_ratio"] == pytest.approx(0.0, abs=1e-12)
        assert perfect[name]["lam_star"] == pytest.approx(1.0)
        assert perfect[name]["cell_corr"] == pytest.approx(1.0)
        # the same stance for the whole group: no stance-level information ...
        assert np.isnan(flat[name]["cell_corr"])
        # ... but the response pattern is known, so rectifying can still beat the pilot alone
        assert flat[name]["var_ratio"] < 1.0


# ------------------------------------------------------------------ GUARD-split

def test_split_pilot_partitions_the_calibration_sample(small_problem):
    prob = small_problem
    pilot = draw_pilot(prob.g_index, prob.n_groups, 0.5, np.random.default_rng(6), fit_fraction=0.5)
    e = DesignEngine(prob, synth.oracle(prob))
    sel, cert = guard.split_pilot(e, pilot)
    for g in range(prob.n_groups):
        calib = np.asarray(pilot.calib_order[g])
        s, c = np.asarray(sel.calib_order[g]), np.asarray(cert[g])
        np.testing.assert_array_equal(np.r_[s, c], calib)            # order kept, nothing lost
        if len(calib) >= 2:
            assert len(s) >= 1 and len(c) >= 1
    assert not (sel.known & ~pilot.known).any()                     # selection sees only the pilot ...
    for c in cert:
        assert not sel.known[np.asarray(c, dtype=int)].any()        # ... and not the certification part


@pytest.mark.parametrize("lam", ["tuned", 0.0, 1.0])
def test_split_certificate_coverage(small_problem, structured_sim, lam):
    """Monte Carlo: the single-package certificate holds for the selected package with probability
    >= 1 - delta (delta = 0.1), and every group bound holds on that event."""
    prob = small_problem
    e = DesignEngine(prob, structured_sim, EngineSettings(split_lambda=lam))
    rng = np.random.default_rng(7)
    misses = 0
    reps = 400
    for _ in range(reps):
        pilot = draw_pilot(prob.g_index, prob.n_groups, 0.5, rng)
        res = guard.split_select_certify(e, pilot, "maxmin")
        true_g = e.W_true[res["index"]]
        misses += bool((res["lower"] > true_g + 1e-12).any())
        assert res["certificate"] <= welfare.power_mean(res["lower"], -np.inf) + 1e-12
    assert misses / reps <= 0.1 + 3 * np.sqrt(0.1 * 0.9 / reps)


def test_split_certificate_tightens_with_an_accurate_simulator_and_large_groups():
    """Amplified 100 times (groups of 600 to 1,000), a perfect simulator certifies all but a few
    hundredths of the true welfare (25 times: about 0.13 below; the bound shrinks like 1 / sqrt(n))."""
    from sim.testbeds.synthetic import make_synthetic_problem
    prob = amplify_problem(make_synthetic_problem(group_sizes=(10, 8, 7, 6), n_dec=5, response_rate=0.8, seed=3), 100)
    e = DesignEngine(prob, synth.oracle(prob))
    pilot = draw_pilot(prob.g_index, prob.n_groups, 0.3, np.random.default_rng(8))
    res = guard.split_select_certify(e, pilot, "maxmin")
    true_val = float(e.true_values("maxmin")[res["index"]])
    assert res["certificate"] <= true_val + 1e-12
    assert res["certificate"] > true_val - 0.05
    np.testing.assert_allclose(res["lam"], 1.0)


def test_new_rules_ignore_unobserved_stances(small_problem, structured_sim):
    prob = small_problem
    pilot = draw_pilot(prob.g_index, prob.n_groups, 0.4, np.random.default_rng(11))
    other = scramble_targets(prob, pilot, 99)
    e1, e2 = DesignEngine(prob, structured_sim), DesignEngine(other, structured_sim)
    c1, c2 = (methods.RepContext(e, pilot, np.random.default_rng(5)) for e in (e1, e2))
    for obj in welfare.OBJECTIVES:
        for m in ("guard_ppi", "guard_ppi_cf", "guard_split"):
            s1, s2 = methods.METHODS[m](c1, obj), methods.METHODS[m](c2, obj)
            assert s1.index == s2.index, (m, obj)
            assert s1.extra == s2.extra, (m, obj)


def test_run_replication_reports_the_split_coverage(small_problem, structured_sim):
    e = DesignEngine(small_problem, structured_sim)
    pilot = draw_pilot(small_problem.g_index, small_problem.n_groups, 0.5, np.random.default_rng(3))
    rows, _ = methods.run_replication(e, pilot, np.random.default_rng(1), ["guard", "guard_split", "guard_ppi"],
                                      ["maxmin"], ("betting",))
    d = pd.DataFrame(rows).set_index("method")
    assert d.loc["guard_split", "covered_split"] == (d.loc["guard_split", "true_welfare"]
                                                    >= d.loc["guard_split", "cert_split"] - 1e-12)
    assert np.isnan(d.loc["guard", "cert_split"])
    assert "ppi_lambda[G1]" in d.columns


# ------------------------------------------------------------------ amplification

def test_amplification_keeps_group_welfare(small_problem, structured_sim):
    prob = small_problem
    big = amplify_problem(prob, 3)
    big.validate()
    np.testing.assert_array_equal(big.group_sizes, 3 * prob.group_sizes)
    assert big.n_cells == 3 * prob.n_cells
    e, e3 = DesignEngine(prob, structured_sim), DesignEngine(big, amplify_simulator(structured_sim, 3))
    np.testing.assert_allclose(e3.true_group.c, e.true_group.c, atol=1e-12)
    np.testing.assert_allclose(e3.true_group.D, e.true_group.D, atol=1e-12)
    np.testing.assert_allclose(e3.sim_group.D, e.sim_group.D, atol=1e-12)
    np.testing.assert_allclose(np.tile(e.s_minus, 3), e3.s_minus)
    assert amplify_problem(prob, 1) is prob


def test_amplify_experiment_end_to_end(tmp_path, root_dir):
    root = tmp_path / "project"
    os.makedirs(root / "configs")
    with open(os.path.join(root_dir, "configs", "default.yaml"), encoding="utf-8") as f:
        (root / "configs" / "default.yaml").write_text(f.read(), encoding="utf-8")
    small = {
        "paths": {"results_dir": "results", "simulated_dir": "simulated", "cache_dir": "cache"},
        "testbed": {"name": "synthetic",
                    "synthetic": {"group_sizes": [8, 7, 6, 5], "n_dec": 5, "response_rate": 0.8, "seed": 3}},
        "simulators": {"noise": {"kind": "synthetic", "mode": "iid", "e": 0.3, "seed": 1}},
        "amplify": {"factors": [1, 3], "rhos": [0.4], "reps": 4, "simulators": ["noise"],
                    "synthetic": [{"name": "accurate", "mode": "iid", "e": 0.05},
                                  {"name": "misread", "mode": "structured", "groups": ["G2"], "k": 2,
                                   "e_s": 0.9, "e_bg": 0.05}],
                    "n_boot": 20},
    }
    (root / "configs" / "small.yaml").write_text(yaml.safe_dump(small), encoding="utf-8")
    cfg = config.load_config(str(root / "configs" / "small.yaml"), root=str(root))
    out = amplify_exp.run(cfg)
    gap = out["certificate_gap"]
    assert set(gap["simulator"]) == {"noise", "accurate", "misread"}
    assert set(gap["factor"]) == {1, 3}
    assert (out["coverage"]["coverage"] >= 0).all()
    # true welfare of the oracle does not depend on the factor
    oracle = (gap[gap.objective == "maxmin"].assign(v=lambda d: d.true_oracle.round(10))
              .groupby("simulator")["v"].nunique())
    assert (oracle == 1).all()
    misset = out["misset"]
    assert {"certified_per_target", "true_per_target"} <= set(misset.columns)
    assert os.path.exists(root / "results" / "synthetic" / "amplify" / "certificate_gap.csv")


# ------------------------------------------------------------------ few-shot personas (9.4 (a))

def test_fewshot_prompt_lists_the_exemplars(small_problem):
    from sim.simulators import prompts
    from sim.testbeds.common import ProblemPromptSource

    class WithExemplars(ProblemPromptSource):
        def exemplars(self, qid):
            return [prompts.ExemplarItem("an institutional investor", "disagreed", "too costly"),
                    prompts.ExemplarItem("a company that prepares reports", "agreed")]

    opts = prompts.stance_options()
    q = int(small_problem.cell_q[0])
    messages = prompts.build_messages(WithExemplars(small_problem), 0, q, "fewshot", opts, identity="anonymous")
    text = messages[1]["content"]
    assert "1. An institutional investor: disagreed. Reasons: too costly" in text
    assert "2. A company that prepares reports: agreed." in text
    assert small_problem.orgs[0] not in text.split("Respondent:")[1].splitlines()[0]   # anonymous persona
    plain = prompts.build_messages(ProblemPromptSource(small_problem), 0, q, "fewshot", opts)[1]["content"]
    assert "No other respondent's answer to this question is available" in plain
    with pytest.raises(ValueError):
        prompts.build_messages(ProblemPromptSource(small_problem), 0, q, "zero_shot", opts)


from conftest import requires_aasb  # noqa: E402


@requires_aasb
def test_fewshot_testbed_removes_and_shows_the_exemplars(root_dir):
    from sim.data import MAIN_DECISIONS
    from sim.experiments import common
    from sim.simulators import prompts

    cfg = config.load_config(os.path.join(root_dir, "configs", "fewshot.yaml"), root=root_dir)
    tb = common.load_testbed(cfg)
    exemplars = tb.meta["exemplars"]
    assert len(exemplars) == 4 and tb.prob.n_org == 96
    assert not set(exemplars) & set(tb.prob.orgs)
    full = common.load_testbed(config.load_config(root=root_dir))
    sizes = dict(zip(full.prob.group_names, full.prob.group_sizes))
    assert dict(zip(tb.prob.group_names, tb.prob.group_sizes + 1)) == sizes     # one per group
    opts = prompts.stance_options()
    shown = 0
    for cell in range(0, tb.prob.n_cells, 5):
        i, q = int(tb.prob.cell_org[cell]), int(tb.prob.cell_q[cell])
        text = prompts.build_messages(tb.source, i, q, "fewshot", opts, identity="named")[1]["content"]
        items = tb.source.exemplars(q)
        shown += len(items)
        assert 1 <= len(items) <= 4
        for org in exemplars:
            assert not prompts.contains_alias(text, org), (org, q)          # exemplars are never named
        assert q in MAIN_DECISIONS
    assert shown > 0
    # zero-shot outputs computed on the full population still align with the reduced one
    sim_dir = common.simulated_dir(cfg)
    if os.path.exists(os.path.join(sim_dir, "aasb", "r1a_gpt.parquet")):
        from sim.simulators import registry
        out = registry.load_static("r1a_gpt", cfg["simulators"], tb.prob, sim_dir, "aasb")
        assert out.n_cells == tb.prob.n_cells
