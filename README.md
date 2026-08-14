# Active sensing with controllable exponential families

Paper source and experiment code for a catalogue of active-sensing models whose
posterior predictive distribution is available in closed form: exponential family
likelihoods with conjugate priors, in which the sensing action enters the natural
parameter. Members are organised by which coordinate of the conjugate update the action
moves, and each is benchmarked against the acquisition algorithms in use for that case,
scored on held-out predictive loss and wall-clock decision time over 30 environments.

Submitted to *Signal Processing Open*. Author: Wouter M. Kouw, Department of Electrical
Engineering, TU Eindhoven.

## Layout

```
main.tex, references.bib      the paper (elsarticle class); build with pdflatex + bibtex
elsarticle*                   the Elsevier class files, LPPL-licensed, vendored here
methods/cpv/                  the class: one module per member, common interface
methods/baselines/            nested-MC EIG and the competing acquisition criteria
experiments/common.py         the shared two-question protocol every study runs
experiments/exp*/             one directory per member: run.py, visualize.py, data/,
                              results/, figures/
experiments/logs/             console output of the runs that produced the committed results
figures/                      figures from an earlier draft, not referenced by main.tex
```

Each member is a subclass of `cpv.Family` exposing the predictive, the acquisition
criteria and samplers, so the model-agnostic baselines can treat any member as a black
box. `cpv.FAMILIES` maps member names to classes.

## Requirements

Python 3.9 or later with `numpy`, `scipy` and `matplotlib`. Nothing else: the two
external simulators are not imported by this code (see below).

`methods/` is not a package, so it has to be on the import path. From the repository
root:

```bash
export PYTHONPATH=$PWD/methods
```

Every script also puts the repository root on `sys.path` itself, so it can be run
directly from the root without installation.

## Running the experiments

Each experiment writes CSVs to its `results/` and `data/`; figures are produced
separately, from those CSVs, by `visualize.py`:

```bash
python experiments/exp1-unbounded-continuous/run.py
python experiments/exp1-unbounded-continuous/visualize.py
```

Every run starts with a correctness gate that verifies `EIG = H - A` to machine
precision and checks the bias-corrected nested-Monte-Carlo estimator across the action
grid; it aborts rather than produce results if either fails. Seeds are fixed, and every
policy within a study sees the same environments, the same noise stream and the same
held-out evaluation set.

| Directory | Member | Action |
| --- | --- | --- |
| `exp1-unbounded-continuous` | Gaussian / normal-inverse-gamma | location |
| `exp2-bounded-continuous` | gamma / gamma | shape |
| `exp3-unbounded-discrete` | Poisson / gamma | exposure |
| `exp4-bounded-discrete` | binomial / beta | trial count |
| `exp5-matrix-variate` | matrix-normal / matrix-normal-inverse-Wishart | location |
| `exp6-multivariate-discrete` | multinomial / Dirichlet | trial count |
| `exp8-plume-survey` | gamma-Poisson, exposure from OTTO | standoff, dwell |
| `exp9-mimo-pilots` | complex Gaussian, channels from Sionna | beam, pilot energy |
| `exp10-otto-control` | negative control, outside the class | — |

(`exp7-replicated-gaussian` is an empty directory; that study was dropped.)

The two physical studies subclass an existing member and override only the exposure, the
action grid, the measurement cost and the environment; every closed form is inherited
unchanged.

Auxiliary scripts, all run from the repository root:

| Script | What it does |
| --- | --- |
| `experiments/retime.py` | re-measures the acquisition timings one member at a time, so the cost table is not distorted by parallel runs |
| `experiments/matched_accuracy.py` | wall clock nested MC needs to reach a target RMSE, instead of its error at a fixed budget |
| `experiments/matched_accuracy_report.py` | re-derives that summary from the saved `ladder.csv` without re-measuring |
| `experiments/exp9-mimo-pilots/aleatoric_range.py` | range of the aleatoric term over the pilot design grid |

## External simulators

The plume and MIMO studies take their physics from OTTO and Sionna respectively. Neither
is imported by `cpv` or `experiments`: both pin versions of `numpy`, `scipy` and
`tensorflow` incompatible with the rest of this code, and Sionna from 1.0 additionally
pins a ray-tracing stack. Each is instead driven by a script in its own virtual
environment, which writes a table the study then reads:

```bash
<otto-venv>/bin/python experiments/otto_generate.py    --out experiments/exp8-plume-survey/data
<sionna-venv>/bin/python experiments/sionna_generate.py --out experiments/exp9-mimo-pilots/data
```

The negative control of `exp10` runs in the OTTO environment too. It scores both criteria
of the paper inside the source-tracking simulator, where the belief is a grid over source
position and no analytic marginal exists, and writes the cost, scaling, agreement and
episode tables that `exp10/run.py` then reads:

```bash
<otto-venv>/bin/python experiments/otto_criteria.py --out experiments/exp10-otto-control/data
```

The resulting tables are committed, so the studies run without either simulator
installed. Each is checked against an independent quantity when loaded — the plume
attenuation against the analytic two-dimensional kernel, the spatial covariance against
the channel ensemble it summarises — so a stale file cannot pass silently.

## License

MIT, see [LICENSE](LICENSE). The vendored Elsevier class files (`elsarticle.dtx`,
`elsarticle.ins`, `elsarticle-num.bst`) are covered by the LaTeX Project Public License
instead, and the paper text and figures are not part of the MIT grant.
