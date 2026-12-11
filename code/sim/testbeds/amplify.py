"""Semi-synthetic amplification: copy every organisation k times (revision plan 9.3 (a)).

Each copy keeps the organisation's group, response pattern and true stances, and a persona simulator's
distributions are copied with it. Group welfare W_g(a) is unchanged for every package (each group mean
is over k identical copies), so the oracle and every true-welfare number stay comparable across k,
while the groups become k times larger. This isolates how a certificate behaves as N_g grows.

Order: copy-major. Organisation r * n_org + i is copy r of organisation i, and cell r * n_cells + c is
copy r of cell c, so a simulator is amplified with `np.tile`.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..data import Problem
from ..simulators.base import SimulatorOutput
from .common import Testbed


def amplify_problem(prob: Problem, k: int) -> Problem:
    k = int(k)
    if k < 1:
        raise ValueError(f"amplification factor must be >= 1, got {k}")
    if k == 1:
        return prob
    n_org = prob.n_org
    return replace(
        prob,
        orgs=[f"{o}#{r}" for r in range(k) for o in prob.orgs],
        groups=list(prob.groups) * k,
        cell_org=np.concatenate([prob.cell_org + r * n_org for r in range(k)]),
        cell_dec=np.tile(prob.cell_dec, k),
        cell_q=np.tile(prob.cell_q, k),
        cell_stance=np.tile(prob.cell_stance, k),
        sigma=np.tile(prob.sigma, k),
        fine_types=None if prob.fine_types is None else list(prob.fine_types) * k,
        name=f"{prob.name}_x{k}",
    )


def amplify_simulator(sim: SimulatorOutput, k: int) -> SimulatorOutput:
    """The same distributions for every copy of a cell."""
    k = int(k)
    if k == 1:
        return sim
    members = None if sim.members is None else np.tile(sim.members, (1, k, 1))
    return SimulatorOutput(f"{sim.name}_x{k}", np.tile(sim.probs, (k, 1)), members,
                           {**sim.meta, "amplify_factor": k})


def amplify_testbed(tb: Testbed, k: int) -> Testbed:
    """The testbed with every organisation copied k times. No prompt source: an amplified testbed is
    for experiments on precomputed simulators only."""
    k = int(k)
    if k == 1:
        return tb
    context = None if tb.context is None else np.tile(tb.context, (k, 1))
    return Testbed(name=tb.name, prob=amplify_problem(tb.prob, k), source=None, context=context,
                   context_qids=list(tb.context_qids), board=tb.board,
                   meta={**tb.meta, "amplify_factor": k})
