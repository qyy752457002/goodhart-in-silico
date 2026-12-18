# Goodhart in Silico

**Rectify-then-certify policy design with LLM-simulated stakeholders.**

Regulators increasingly pre-test draft proposals on LLM "synthetic respondents". When a draft is
*optimised* against such a simulator, the optimiser picks the options the simulator is most
optimistic about, so the support it actually gets falls short of the support predicted. Under
egalitarian objectives, the group the simulator misreads becomes the real loser while the design
still looks balanced in simulation (*illusory fairness*).

This repository contains:

- **a measurement protocol** for this effect: Goodhart curves under rising optimisation pressure
  and their decomposition by group;
- **GUARD**, which uses a small stratified pilot of real responses twice. First it *rectifies* the
  simulator per stakeholder group and proposal before optimising. Then it *certifies* the selected
  package with a lower bound on true welfare that holds for all packages at once;
- two **variants**: GUARD-λ weights the simulator's correction with a weight tuned on the pilot,
  and GUARD-split selects with half of each group's pilot and certifies the selected package alone
  with the other half;
- **all baselines and ablations** they are compared with;
- **testbeds**: organisations' stances on Australia's climate-disclosure exposure draft (AASB ED
  SR1), respondents of the 2024 Cooperative Election Study (CES), an adapter for OpinionQA survey
  data, and synthetic data.

## Repository layout

```
goodhart-in-silico/
├── code/sim/                 Python package (import name: sim)
│   ├── data.py               stances, support mappings, grouping schemes
│   ├── welfare.py            affine utilities, group welfare, power means
│   ├── optimize.py           package enumeration, max-min MILP, best-of-N law
│   ├── bounds.py             finite-population confidence bounds
│   ├── certify.py            mis-set mass, uniform bounds on group welfare
│   ├── pilot.py              stratified pilot designs
│   ├── engine.py             precomputation and evaluation for one (problem, simulator) pair
│   ├── guard.py              GUARD: rectify, certify, variants (GUARD-λ, GUARD-split)
│   ├── baselines.py          pilot-only, plug-ins, ensemble pessimism, HedgeTune
│   ├── methods.py            registry of decision rules and certificates
│   ├── goodhart.py           Goodhart curves, NDH, functional-form fit
│   ├── metrics.py, stats.py  validity metrics; bootstrap, Wilcoxon + Holm, Clopper-Pearson
│   ├── simulators/           LLM personas (zero-shot, context, few-shot), prompts, parsing, backends, cache, fitted models
│   ├── testbeds/             aasb, opinionqa (survey loader, also used for CES), ces_prepare, amplify, synthetic, toy
│   ├── experiments/          describe, simulate, rq1, rq2, rq3, synthetic, sensitivity, amplify, toy
│   ├── reporting/            paper tables and figures
│   └── cli.py                command-line entry point (python -m sim)
├── configs/                  default (scenario S1), s2, fewshot, ces (with ces2024_spec), smoke test, OpinionQA template
├── data/
│   ├── org_groups.csv        organisation → stakeholder type and group
│   ├── board_decisions.csv   the Board's final decision per proposal (diagnostic only)
│   ├── org_profiles.csv      optional anonymous persona descriptions
│   └── simulated/            precomputed LLM stance distributions (GPT and Llama): aasb/ and ces/
├── results/
│   ├── aasb/paper/           tables and figures, scenario S1
│   ├── aasb/revision/        within-group diagnostic, scenario S1
│   ├── aasb/amplify/         two summary tables of the amplification experiment
│   ├── s2/aasb/paper/        tables and figures, scenario S2
│   ├── fewshot/aasb/         paper/ and revision/ of the run with few-shot personas
│   └── ces/                  summary tables of the second testbed
├── paper_checks/             scripts that connect the result files to the paper (see below)
├── tests/                    unit and end-to-end tests (no LLM needed)
└── docs/IMPLEMENTATION_NOTES.md
```

## Quick start

Requires Python ≥ 3.10.

```bash
pip install -e ".[all]"
python -m pytest                 # no data and no LLM needed
python -m sim fetch-data         # download the public AASB dataset into data/raw/ (no token needed)
python -m sim all                # run all experiments with the committed simulators (CPU only)
```

`data/simulated/` holds the LLM outputs, so once you have the dataset, every experiment can be
reproduced **without calling a model**.

## Data availability

The experiments on the AASB testbed use staff-annotated stances of organisations on AASB ED SR1.
These are hosted as a **public** Hugging Face dataset (`testbed.aasb.hf_repo` in
`configs/default.yaml`) and are not copied into this repository. `python -m sim fetch-data`
downloads them into `data/raw/`; no Hugging Face account or token is needed.

Without the dataset you can still:

- run the test suite (the tests that need the dataset are skipped);
- run the full pipeline on synthetic data (`configs/smoke.yaml`) and the toy example (`python -m sim toy`);
- run the second testbed (below), which does not use it;
- inspect the published tables and figures in `results/`.

The second testbed uses the Common Content of the 2024 Cooperative Election Study (Harvard
Dataverse, doi:10.7910/DVN/X11EP6, CC0), which is not copied into this repository either. Download
`CCES24_Common_OUTPUT_vv_topost_final.csv` into `data/raw/ces2024/` and run

```bash
python -m sim ces-prepare -c configs/ces.yaml
```

It writes the file the testbed reads (`ces2024_prepared.csv`) and the ranking of the survey items
behind the choice of the 18 proposals (`item_ranking.csv`).

This repository contains only material derived from the dataset: the LLM-predicted stance
distributions in `data/simulated/`, the organisation-to-group mapping in `data/org_groups.csv`, and
aggregate results in `results/`. It does not contain the annotated stances themselves. The stance
labels annotate AASB consultation material; check the applicable terms before redistributing the
dataset or files derived from it.

## Pipeline

All commands read `configs/default.yaml`. You can add your own config file with `--config` and
override single values with `--set key.sub=value`. Outputs go to `results/<testbed>/<experiment>/`.

| Command | Output |
|---|---|
| `python -m sim describe` | testbed statistics |
| `python -m sim rq1` | Table 1: simulator validity, bias matrices, leakage contrasts |
| `python -m sim rq2` | Figs. 2–3: Goodhart curves, group decomposition |
| `python -m sim rq3` | Table 2, Fig. 4: GUARD vs baselines, coverage, pilot-size curve |
| `python -m sim synthetic` | Fig. 5: structured misreading, coverage |
| `python -m sim sensitivity` | sensitivity analyses |
| `python -m sim report` | all tables (.csv/.tex) and figures (.pdf/.png) → `results/<testbed>/paper/` |
| `python -m sim all` | all of the above; add `--set project.n_jobs=8` to run in parallel |

Scenario S2 (context personas and relational models):

```bash
python -m sim all -c configs/s2.yaml --steps rq1 rq2 rq3 report
```

Few-shot personas. One exemplar organisation per group is shown in the prompt and leaves the
population, which then has 96 organisations; every simulator of this run is evaluated on them:

```bash
python -m sim all -c configs/fewshot.yaml --steps describe rq1 rq2 rq3 report
```

Second testbed (CES 2024: 1,800 respondents in six groups of 300, 18 proposals; it needs the
prepared survey file, see [Data availability](#data-availability)):

```bash
python -m sim all -c configs/ces.yaml --steps describe rq1 rq2 rq3
```

Semi-synthetic amplification (every organisation is copied k times; not part of `all`):

```bash
python -m sim amplify
```

The decision rules of `rq3` include GUARD-λ (`guard_ppi`; cross-fitted: `guard_ppi_cf`) and
GUARD-split (`guard_split`). Their settings are `guard.ppi_scope` and `guard.split_*` in
`configs/default.yaml`.

### Checking the numbers of the paper

`paper_checks/` holds the scripts that connect the result files to the paper:

| Script | Purpose |
|---|---|
| `verify_numbers.py <repository dir>` | recomputes the numbers quoted in the text of the paper from the result files and compares them |
| `within_group_info.py <repository dir> [--config FILE]` | within-group diagnostic → `results/<...>/revision/within_group_info.csv` |
| `guard_lambda_tests.py <repository dir>` | paired tests with GUARD-λ as the reference rule |
| `rectified_bound.py <repository dir>` | identity and regret bound of the rectified rule on the consultation data |
| `pilot_size_table.py` | pilot sizes needed for a given radius of the finite-population bound |
| `proof_checks.py code/sim` | numerical cross-checks of the derivations on synthetic data |
| `make_tables.py`, `make_supp_tables.py`, `make_figures.py` | LaTeX tables and figures of the paper |

Except for `pilot_size_table.py` and `proof_checks.py`, they read the full outputs of the pipeline,
including the per-pilot files `runs.parquet`, which are not tracked here. Run the experiments first:

```bash
python -m sim all --set project.n_jobs=8
python -m sim all -c configs/s2.yaml --steps rq1 rq2 rq3 report
python -m sim all -c configs/fewshot.yaml --steps describe rq1 rq2 rq3 report
python -m sim all -c configs/ces.yaml --steps describe rq1 rq2 rq3
python -m sim amplify
python paper_checks/within_group_info.py .
python paper_checks/within_group_info.py . --config configs/fewshot.yaml
python paper_checks/within_group_info.py . --config configs/ces.yaml
python paper_checks/verify_numbers.py .
```

### Re-running the LLM simulators (optional)

```bash
cp .env.example .env                              # then fill in OPENAI_API_KEY
python -m sim simulate -m r1a_gpt --dry-run       # print prompts and call counts; nothing is sent
python -m sim simulate -m r1a_gpt -m r1b_gpt -m r1a_llama -m r1b_llama
python -m sim status
```

| Backend | Use |
|---|---|
| `openai_compat` | any OpenAI-compatible endpoint; the key is read from the variable named in `api_key_env` |
| `ollama` | local models, e.g. `llama3.1:8b-instruct-q4_K_M`; sets `num_ctx` so long prompts are not truncated |
| `mock` | tests and dry runs only |

Every reply is cached in `data/cache/`, keyed by a hash of the request, so an interrupted run
resumes where it stopped.

To check the wiring end to end on synthetic data with a mock LLM:

```bash
python -m sim simulate -c configs/smoke.yaml -m mock_named -m mock_anon
python -m sim all -c configs/smoke.yaml
```

## More

- [docs/IMPLEMENTATION_NOTES.md](docs/IMPLEMENTATION_NOTES.md): implementation choices, running
  time and what the tests check.
- The AASB stance dataset is public on the Hugging Face hub; see [Data availability](#data-availability)
  for how to download it and what this repository contains.

## Licence

The code, tests, configuration files and documentation are released under the MIT License; see
[LICENSE](LICENSE). The licence does not cover the files under `data/` and `results/` that are
derived from the AASB stance dataset or the CES 2024 survey; they remain subject to the terms of
those datasets (see [Data availability](#data-availability)).
