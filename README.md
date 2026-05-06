# Bridging Constraints and Stochasticity

This repository is the companion code release for the paper
**"Bridging Constraints and Stochasticity: A Fully First-Order Method for
Stochastic Bilevel Optimization."** It contains the synthetic experiments used
to study a fully first-order stochastic penalty hypergradient method for
linearly constrained lower-level bilevel problems.

The repository states the scientific scope, identifies the exact scripts used
for the reported synthetic experiments, documents the method-to-code mapping,
and separates reproducibility instructions from exploratory or legacy files.

## Release Status

- **Primary claim supported by this code:** F2CSA can be evaluated against SSIGD
  and DS-BLO on the released synthetic linearly constrained bilevel family, with
  convergence traces and per-iteration timing summaries computed from fixed
  seeds.
- **Primary supported setting:** strongly convex lower-level quadratic programs
  with linear box constraints, stochastic perturbations, and an unconstrained
  upper-level variable.
- **Not a general library:** the code is an experiment release for the paper's
  synthetic protocol, not a production bilevel optimization package.
- **Review scope:** documentation, experiment protocol, algorithm behavior, and
  output files should be reviewed as separate changes where possible.

## Paper Problem Class

The paper considers stochastic bilevel optimization with smooth objectives and
a linearly constrained lower-level problem:

```text
min_x F(x) = f(x, y*(x))
y*(x) in argmin_y g(x, y) subject to h(x, y) <= 0,
h(x, y) = A x - B y - b.
```

The released synthetic benchmark instantiates this class with strongly convex
quadratic lower-level problems and box constraints:

```text
-1 <= y_i <= 1 for i = 1, ..., d.
```

These box constraints are linear inequalities, so the effective number of
lower-level scalar constraints is always `2 * dim`. Some scripts retain a
legacy `--constraints` argument for compatibility, but it does not change the
effective box-constraint count in the current benchmark family.

## Method Summary

The proposed F2CSA-style method uses a stochastic penalty hypergradient oracle
inside a clipped outer loop.

1. Solve or approximate the lower-level constrained problem at the current
   upper-level point.
2. Build a penalty Lagrangian with paper weights
   `alpha_1 = alpha^-2` and `alpha_2 = alpha^-4`.
3. Use smooth activation gates for near-active constraints and recovered dual
   variables.
4. Minimize the penalty Lagrangian in the lower-level variable using first-order
   projected steps.
5. Differentiate the penalty Lagrangian with respect to the upper-level
   variable to form the stochastic hypergradient estimate.
6. Apply the clipped outer update used in the paper's Goldstein-style
   stationarity analysis.

The comparison baselines are:

- **SSIGD:** a smoothed implicit-gradient baseline for linearly constrained
  bilevel problems.
- **DS-BLO:** a doubly stochastic implicit-gradient baseline with perturbations
  and momentum.

## Paper-to-Code Map

| Paper component | Code path | Notes |
| --- | --- | --- |
| Synthetic lower-level problem family | `time/problem.py` | Strongly convex quadratic lower-level objective with box constraints. |
| F2CSA stochastic penalty oracle | `time/algorithm1.py` | Builds and differentiates the penalty Lagrangian. |
| Clipped F2CSA outer method | `time/algorithm2.py` | Samples interpolation points, queries the oracle, and clips the direction. |
| SSIGD baseline | `ssigd.py`, `time/ssigd.py` | Main and timing-directory copies of the implicit-gradient baseline. |
| DS-BLO baseline | `dsblo.py`, `time/dsblo.py` | Main and timing-directory copies of the DS-BLO Option II baseline. |
| Multi-seed convergence audit | `multiseed_convergence_audit.py` | Runs the three algorithms on shared seeded synthetic instances. |
| Per-dimension timing audit | `time/timing_analysis.py` | Measures per-iteration wall-clock time for one dimension. |
| Scaling plot driver | `time/run_scaling_benchmark.py` | Sweeps dimensions and writes summary CSV/plot files. |
| Environment/run notes | `REPRODUCIBILITY.md` | Records local versions, commands, and archived result roots. |

## Repository Layout

```text
.
|-- README.md
|-- REPRODUCIBILITY.md
|-- multiseed_convergence_audit.py
|-- ssigd.py
|-- dsblo.py
|-- CIFAR-f2csa.py
|-- time/
|   |-- algorithm1.py
|   |-- algorithm2.py
|   |-- problem.py
|   |-- ssigd.py
|   |-- dsblo.py
|   |-- timing_analysis.py
|   |-- run_scaling_benchmark.py
|   `-- plot_scaling_results.py
`-- logs/
```

The `logs/` directory is the primary experiment-output area. It can be large
and may contain local audit material beyond the minimal reproduction path.

## Environment

The recorded local environment is summarized in `REPRODUCIBILITY.md`. The
core runtime used for the current release includes Python 3.12, PyTorch,
NumPy, SciPy, CVXPY/SCS, Matplotlib, and pandas.

Install the core dependencies in your preferred environment before running the
experiments:

```bash
python -m pip install numpy scipy torch cvxpy scs matplotlib pandas
```

Large timing runs are CPU-sensitive. Wall-clock values should be interpreted as
machine-dependent unless the hardware and software environment match the
recorded manifest.

## Reproducing the Convergence Audit

From the repository root:

```bash
python multiseed_convergence_audit.py --T 80 --sample-every 20 \
  --out-dir logs/multiseed_convergence_audit_tuned80 \
  --f2csa-D 0.2 --f2csa-eta 5e-4 --f2csa-Ng 1 --f2csa-warm-ll
```

Expected outputs include:

- `logs/multiseed_convergence_audit_tuned80/protocol_manifest.json`
- `logs/multiseed_convergence_audit_tuned80/per_seed_summary.csv`
- `logs/multiseed_convergence_audit_tuned80/algorithm_summary.csv`
- `logs/multiseed_convergence_audit_tuned80/trajectory_summary.csv`
- per-seed metric CSV files under `logs/multiseed_convergence_audit_tuned80/seed_*`

The command is a compact audit run. Longer archived runs and historical
parameter sweeps are described in `REPRODUCIBILITY.md`.

## Reproducing the Timing Audit

Run the timing script from the `time/` directory because it imports the local
timing copies of the algorithm modules:

```bash
cd time
python timing_analysis.py --dim 100 --T 1 --seeds 1234 \
  --output-dir timing_analysis_output
```

Expected outputs include:

- `time/timing_analysis_output/timing_per_seed_dim100.csv`
- `time/timing_analysis_output/timing_summary_dim100.csv`

To sweep the dimensions used by the scaling helper:

```bash
cd time
python run_scaling_benchmark.py
```

The scaling driver writes aggregate CSV and plot files under
`time/timing_analysis_output/`.

## Result Interpretation

The convergence audit reports upper-level losses and hypergradient norms for
F2CSA, SSIGD, and DS-BLO on shared random seeds. The timing audit reports
average per-iteration wall-clock time. These are synthetic-problem diagnostics
for the paper narrative.

The manuscript reports that F2CSA has stable descent on the representative
synthetic problem and that its per-iteration time becomes favorable at larger
dimensions relative to the implicit-gradient baselines. Because timing is
hardware-dependent, use the written CSV summaries and recorded environment
metadata when comparing runs.

## Limitations

- The released experiments are synthetic and do not establish broad empirical
  dominance across real-world bilevel benchmarks.
- The current lower-level constraints are box constraints, a special case of
  linear inequalities.
- Some files retain legacy names or compatibility arguments from earlier
  iterations of the code release.
- Output logs and local audit files may be present in a working checkout and
  should not be treated as a minimal source distribution.

## Citation

If this code supports your research, cite the accompanying paper:

```bibtex
@inproceedings{anonymous2026bridging,
  title = {Bridging Constraints and Stochasticity: A Fully First-Order Method for Stochastic Bilevel Optimization},
  author = {Anonymous},
  booktitle = {Proceedings of the International Conference on Machine Learning},
  year = {2026}
}
```

## Review And Contribution Guidance

Keep changes small enough for review:

- documentation-only changes should not alter algorithm behavior;
- experiment-protocol changes should state the affected command and output
  files;
- algorithm changes should include a focused explanation of the changed update,
  oracle, solver, or estimator;
- output files should be separated from source changes when practical.

Docstrings are expected for public modules, classes, and functions, with
argument and return descriptions on experiment drivers and algorithm entry
points.
