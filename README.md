# SyNOF: Symbolic regression for Density Matrix Functional Theory (`synof`)

Symbolic regression for natural orbital functionals (SyNOF) from FCI 2-RDM data.

The code does three things:
1. Generates and runs PySCF jobs across a geometry grid.
2. Fits symbolic models (PySR) for 2-RDM elements.
3. Reconstructs energies and generates analysis/plot outputs.

## Install (editable)

```bash
pip install -e .
```

## Configure

Configuration for each run can be modified in `config.py`. This needs to be present, alongside `main.py` on the running folder.

Main parameters:
- `POINTS`, `R_MIN`, `R_MAX`, `BASIS`
- `MOLECULE`
- `H4_RECT_ASPECT`, `H2O_ANGLE_DEG`, `NH3_ANGLE_DEG`
- `RDM2_SYM_TOL`, `RDM2_SDP_TOL`
- `CUSTOM_OPERATORS`, `TIMEOUT_HOURS`, `PROCS`

Symbolic-regression preprocessing options:
- `PASS_INTEGRALS`
  When `PASS_INTEGRALS=True`, the calculation template also saves one- and
  two-electron integrals in the same tracked natural-orbital basis as the
  occupations and 2-RDM. Regression then adds symmetry-unique inputs named
  `h_i_j` and `g_p_q_r_s`; plot titles and plot-side equation files display
  them in physicist notation as `⟨i|h|j⟩` and `⟨ik|jl⟩`, where
  `g_i_j_k_l` is stored internally in chemist ordering `(ij|kl)`.
- `PREFER_OCCUPATIONS`
  When `PREFER_OCCUPATIONS=True`, PySR receives variable complexities that make
  occupation variables cheap, constants intermediate through
  `COMPLEXITY_OF_CONSTANTS`, and integral variables expensive. This biases the
  search toward terms such as `sqrt(n_i*n_j)` and
  `sqrt(hole(n_i)*hole(n_j))` over constants or bare integral variables. If no
  extra complexity is added, the algorithm finds expressions depending mostly
  on `h_i_j` and `g_p_q_r_s`.
  The `hole` operator is configured independently through `CUSTOM_OPERATORS`, for example
  `hole(x)=1-x`.
- `CLEAN_SMALL`, `SMALL_THRESHOLD`
  When `CLEAN_SMALL=True`, any 2-RDM element with `abs(value) < SMALL_THRESHOLD`
  is set to `0` before symbolic regression.
- `PRUNE_ALL_R`, `ALL_R_THRESHOLD`
  When `PRUNE_ALL_R=True`, any symmetry-reduced output whose absolute value is
  below `ALL_R_THRESHOLD` for every geometry in the grid is removed from the
  symbolic regression fit and set directly to prediction `0` with equation `0`.

Supported molecules in `synof/template.py`:
- `H2`, `LiH`, `He2`, `Be2`, `H4_linear`, `H6_linear`, `H8_linear`, `H4_rect`, `H8_cube`, `H20_cube`, `H2O`, `NH3`

## Generate results

```bash
python main.py
```

This generrates the data for the requested molecule, performs the symbolic regression analysis and generates plots relevants for the analysis.

## Threshold check

`element_threshold_check.py` analyzes the saved FullCI 2-RDMs by zeroing small
elements and recomputing the PES from the pruned tensors.

It assumes the FullCI calculations are already present under
`<molecule>_calculations/` and does not generate new FCI data by itself.

Examples:

```bash
python element_threshold_check.py 1e-6
python element_threshold_check.py 1e-6 --all-r
```

Arguments:
- positional `threshold`: zero any 2-RDM element with `abs(value) < threshold`
- `--all-r`: only zero an element if it stays below the threshold for all
  geometries in the `R` grid

## Outputs

For molecule name `X`, results are stored under `X_calculations/`.

Per-geometry folders contain saved arrays such as:
- `*_rdm2_no.npy`, `*_rdm1_no.npy`, `*_C_no.npy`, `*_occ_spin_summed.npy`
- `*_energies.npy` (`[E_rhf, E_fci]`)

Main outputs include:
- `Yhat_tensor.npy`
- `eq_tensor.npy`
- `best_equations.log`
- plots under `X_calculations/plots/`

## Note

PySR settings are configured via `config.py`:
- `CUSTOM_OPERATORS` -> `unary_operators`
- `TIMEOUT_HOURS` -> `timeout_in_seconds`
- `PROCS` -> Julia worker processes

To install and run on compute canada clusters:
- chmod -R u+rw /home/user/envs/SR/julia_env/
- rm -f /home/user/envs/SR/julia_env/lock.pid
- export JULIA_DEPOT_PATH="/scratch/user/.julia"
- export PYTHON_JULIAPKG_PROJECT="/scratch/user/julia_env"
- Run on terminal to compile Julia.
- Submit your bash script.

To check if a run on compute canada is close to converging, you can verify the top 10 elements with the maximum minimum loss across all files using the check_loss_and_equations.sh script. The number of elements to check needs to be modified independently.

## Block regression

Set `REGRESSION_MODE` in `config.py`:

- `"element"`: the existing element regression, including optional integral inputs.
- `"jkl"`: shared intra/inter J/K/L cumulant laws, using per-spin occupations.
- `"jkl_nonjkl"`: also fit all remaining symmetry-unique entries. With
  `NONJKL_REGRESSION_MODE="shared"`, entries share a law for each index pattern;
  `"element"` gives each symmetry-unique non-JKL entry its own law.

`JKL_JOINT_LOSS=True` searches the expressions together. `False` fits them
independently in parallel. `PROCS` is the total CPU budget, capped by available
CPUs. With `RANDOM_STATE=None`, this budget is divided across concurrent fits:
eight laws and `PROCS=192` on 192 allocated CPUs gives 24 Julia workers per fit.
A fixed seed keeps each fit serial for reproducibility while the fits run
concurrently. Each fit keeps its own PySR output directory. `PROCS=1` runs the
fits one at a time. Each Julia process uses one compute thread.
`JKL_JOINT_INTER=True/False/"auto"` selects inter-subspace fits;
`JKL_ZERO_INTER=True` forces their cumulants to zero. The `"auto"` setting uses
exchange integrals at three geometries as a heuristic.

`BLOCK_JOINT_LOSS_TYPE="Standard"` uses `ELEMENTWISE_LOSS` and optional
`JKL_BLOCK_SCALE_NORM` weighting. `"Trace_penalties"` requires a joint fit and uses
plain MSE on the fitted cumulant targets, plus the geometry-averaged penalties

```text
BLOCK_TRACE_ALPHA * [sum_pq Gamma[p,p,q,q] - N*(N-1)]**2
+ BLOCK_PSD_BETA * max(0, -minimum_eigenvalue)
```

Both coefficients default to 1. The eigenvalue is computed from the spin-summed
matrix `P[(p,r),(q,s)] = Gamma[p,q,r,s]`, including the baseline, L signs, diagonal,
and all fitted non-JKL entries. This mode evaluates complete geometries and
turns off minibatching and block scaling. The penalties encourage physical
constraints; they do not guarantee exact satisfaction or full N-representability.

Block modes use occupation inputs regardless of `PASS_INTEGRALS` and require
`DENOISE=False` and `SELECT_K_FEATURES=None`. They generate orbital mutual
information in the final tracked NO basis.
They retain the source branch's reference-derived subspaces and L signs.
`JKL_RECONSTRUCTION="pnof"` sets unfitted non-JKL entries to zero and uses
`Gamma[p,p,p,p]=N_p`; `"hybrid"` retains reference values outside fitted slots.
The prescribed PNOF diagonal is an approximation for general many-electron FCI.
Shared occupation-only laws may not describe every non-JKL sign or orbital dependence.

Run `python main.py` as usual. Raw/clean laws, tensors, PySR runs, and diagnostic
plots are saved under `<molecule>_calculations/block_discovery/`, separated by
regression mode, non-JKL strategy, joint-loss type, inter-block setting, and
reconstruction. For joint elementwise non-JKL fits, the total complexity budget
is `MAXSIZE * number_of_laws` to accommodate the additional expression trees.
`RANDOM_STATE=0` makes each block search deterministic. Independent fits run
concurrently in separate processes even with this seed; joint fits remain serial.
For joint fits, `RANDOM_STATE=None` requests Julia multiprocessing. For independent
fits, it also enables Julia multiprocessing within each fit when the CPU budget
exceeds the number of laws.

The main prediction and plots use the raw selected expression; constant rounding
in the clean expression can change constraint violations. `plot_jkl_diagnosis`
and `plot_block_regression` live in `synof/plotting_blocks.py`.

If independent fits finish but postprocessing fails, use
`run_block_regression(load_saved=True)` in place of `run_block_regression()` in
`main.py`, then run it from the original calculation directory with the original
config and input data. This loads the saved `pysr_runs/<block>/` checkpoints (or
hall-of-fame CSVs), skips the symbolic searches, and regenerates the block
results. An explicit `output_dir` selects a different saved block directory.
Missing fits raise an error; they are not retrained. This recovery option requires
`JKL_JOINT_LOSS=False`. Restore the original call before starting a new search.

`BLOCK_CONVERGENCE=True` saves retained candidates during each block search to
`<block output directory>/convergence/<fit>.csv`, then generates
`plots/convergence_<fit>.png` and `.svg`. The x-axis is completed population
iterations divided by the number of populations (the same budget as
`NITERATIONS`); it is not a mutation count. `BLOCK_CONVERGENCE_INTERVAL` controls
the snapshot interval; the first and final observed states are also saved.
The logarithmic y-axis is the full-dataset search loss, including any block
weights or trace/PSD penalties, not an energy error or held-out validation loss.
Gray points show retained candidates; shading follows the best recorded loss,
and the red circle marks its first recorded occurrence. This can differ from
the expression selected by `MODEL_SELECTION`. Independent fits have separate
histories and plots. Set `BLOCK_CONVERGENCE=False` to disable this recording.

Replot saved histories without rerunning PySR (also useful after interruption):

```bash
python -m synof.convergence <block-output-directory>
```

Existing Pareto logs cannot recover the search history of previous runs.
