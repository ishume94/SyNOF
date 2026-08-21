# SyNOF: Symbolic regression for Density Matrix Functional Theory (`synof`)

Symbolic regression for natural orbital functionals (SyNOF) from reference
1- and 2-RDM data.

The code does three things:
1. Generates Quantum Package (CIPSI) or historical PySCF-FCI data across a
   geometry grid.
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
- `CUMULANT` (`True` runs QP generation followed by the 22-feature full-index
  cumulant regression with global MSE)
- `DATA_BACKEND` (`"quantum_package"` by default, or `"pyscf_fci"`)
- `H4_RECT_ASPECT`, `H2O_ANGLE_DEG`, `NH3_ANGLE_DEG`
- `RDM2_SYM_TOL`, `RDM2_SDP_TOL`
- `CUSTOM_OPERATORS`, `TIMEOUT_HOURS`, `PROCS`

Symbolic-regression preprocessing options:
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
# The default QP checkout is ~/Projects/qp2.  If yours is elsewhere, run:
# source /path/to/quantum-package/quantum_package.rc
conda activate synof
python main.py
```

With `CUMULANT=True`, this generates/validates the Quantum Package dataset and
fits one full-index cumulant expression using the 22 inputs
`(n_i..n_l,s_i..s_l,d_ij..d_kl,h_i..h_l,c_i..c_l)`. The objective is uniform
global MSE (`L2DistLoss()` with no row weights). Compact postprocessing retains
the reconstructed tensors, energy, trace, contraction, symmetry, and SDP
diagnostics without producing tens of thousands of individual element plots.
With `CUMULANT=False`, `main.py` retains the historical elementwise workflow.
The main entrypoint checks for `pysr` and `natsort` before starting the QP scan,
so a missing regression environment fails immediately rather than after the
electronic-structure calculation.

### Quantum Package reference data

The dedicated generator is the recommended way to create a QP dataset:

```bash
# Quantum Package's setup script exports QP_ROOT for this machine/user.
source /path/to/quantum-package/quantum_package.rc
python -B generate_quantum_package_data.py \
  --molecule H2 \
  --basis cc-pVDZ \
  --points 100 \
  --r-min 0.5 \
  --r-max 5.0 \
  --n-det-max 1000000 \
  --pt2-max 1e-8 \
  --qp-nic lo0
```

The same setup is used by `python main.py`.  SyNOF uses the portable default
`~/Projects/qp2`, not a username-specific absolute path.  An explicit
`--qp-root` takes precedence, followed by runtime `QP_ROOT` (or
`QUANTUM_PACKAGE_ROOT`). Without an explicit setting, cluster installations
are discovered at `$SCRATCH/qp2` or `/scratch/$USER/qp2` before falling back
to `~/Projects/qp2`.

On module-based clusters, load the same compiler and BLAS runtime used to
build QP in every new login shell or batch job *before* sourcing QP.  For
example, on the tested Compute Canada environment:

```bash
module load gcc/14.3
module load flexiblas
source "$SCRATCH/qp2/quantum_package.rc"
python main.py
```

Before the first geometry that actually needs a solver launch, SyNOF checks
the required QP helpers, the `scf`, `fci`, `molden`, and `export_trexio`
executables, their registry entries, and missing dynamic libraries. This turns
the otherwise opaque shell status 127 into an immediate named installation or
runtime-library error.

By default, `QP_RETAIN_RAW_WORKFILES=False` keeps each completed geometry in
canonical compact form. Quantum Package still creates `mol.ezfio/` and
`mol.h5/` while solving; SyNOF removes exactly those two raw work directories
only after the RDM, symmetry, contraction, orbital, and energy validations
have passed. The canonical arrays, NO integrals, `geometry_result.json`, exact
XYZ, Molden orbitals, and SCF/CIPSI logs remain, so `main.py` can validate and
reuse the compact dataset. Use either
`QP_RETAIN_RAW_WORKFILES=True` in `config.py` or
`generate_quantum_package_data.py --retain-raw-workfiles` when the EZFIO
determinant database must remain available for QP-level continuation or
re-export. Deleted raw work directories cannot be reconstructed from the
canonical tensors without rerunning QP.

This bridge was validated with QP git SHA
`4580e75fb505c4a794794fac15ae3aecbb8a0bc2` and its native TREXIO RDM
export. QP's program named `fci` is normally a selected-CI/CIPSI calculation,
not automatically exact FCI. Consequently:

- `*_energies.npy` stores `[E_SCF, E_CIPSI_variational]`. The exported RDM
  belongs to the variational energy, not to `E+PT2`.
- determinant count, PT2, convergence information, tensor conventions, and
  validation residuals are saved in each `geometry_result.json`.
- only `n_states=1` is supported because QP's native exported 2-RDM is
  state-averaged.
- finite selected-CI runs are not promised to be bitwise reproducible from the
  PySR seed; the QP build and runtime are separate provenance.
- mutual information is not exported yet. Full-index and delta-based workflows
  work; MI-paired block workflows require that missing capability.

The adapter converts QP's physicist-order spin-traced tensor to SyNOF order as
`Gamma_synof[p,q,r,s] = Gamma_QP[p,r,q,s]`, retaining trace `N(N-1)`. Every
geometry must pass symmetry, trace, contraction, MO-orthogonality, and RDM
energy checks before the completion marker is written. Resume/conversion also
checks the exact nuclei and coordinates, basis, electron counts, state count,
determinant cap, and PT2 threshold before accepting existing QP output; the
consistent QP git SHA is recorded in the dataset manifest.
The manifest also records the commit and a fingerprint of tracked QP source
changes, so a partial scan cannot silently continue with another patched
solver. A fully complete transferred dataset is a different case: all
canonical tensors and logs are validated and may be reused read-only even when
the current machine has a different QP source patch. Its original producer
fingerprint is preserved; QP is not launched and the manifest is not rewritten.

For the compact H2 PNOF5-style baseline, fit one joint delta-routed
`J/K/|L|` expression with uniform global MSE:

```bash
conda run -n synof python -B discover_jkl_delta_cumulant.py \
  --molecule H2 \
  --basis cc-pVDZ \
  --backend quantum_package \
  --weighting global_mse \
  --model-selection accuracy \
  --early-stop-loss 1e-9
```

This regression sees only `(n_p,n_q,h_p,h_q)` and the six primitive
Kronecker deltas. J and K retain their signed cumulant targets; L is fitted as
`|L|`, so this magnitude experiment deliberately does not report a signed
energy functional.

## Threshold check

`element_threshold_check.py` analyzes the saved FullCI 2-RDMs by zeroing small
elements and recomputing the PES from the pruned tensors.

It assumes the FullCI calculations are already present in the calculation
dataset selected by `MOLECULE` and `BASIS`; it does not generate new FCI data.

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

Calculation folders are basis- and manifest-aware. Existing PySCF/FCI folders
are not deleted or reused by QP. The new QP hierarchy is:

```text
H2_calculations/
└── H2_basis_ccpvdz_calculations/
```

The inner manifest records `backend: quantum_package`; no backend suffix is
needed in the name. Historical flat PySCF folders and earlier
`*_quantum_package_calculations` folders are left untouched. Nested dataset
boundaries are excluded from recursive legacy scans so their tensors cannot be
mixed.

Per-geometry folders contain saved arrays such as:
- `*_rdm2_no.npy`, `*_rdm1_no.npy`, `*_C_no.npy`, `*_occ_spin_summed.npy`
- `*_energies.npy` (`[E_RHF,E_FCI]` for PySCF or
  `[E_SCF,E_CIPSI_variational]` for QP)
- QP datasets additionally save `*_integrals_no.npz` and
  `geometry_result.json`

Main outputs include:
- `Yhat_tensor.npy`
- `eq_tensor.npy`
- `best_equations.log`
- plots under the selected calculation dataset's `plots/` folder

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

To check if a run on compute canada is close toconverging, you can verify the top 10 elements with the maximum minimum loss across all files using the check_loss_and_equations.sh script. The number of elements to check needs to be modified independently.
