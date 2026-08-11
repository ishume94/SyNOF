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

Calculation folders are basis-aware. Change only `BASIS` in `config.py`; data
generation, regression, index discovery, postprocessing, and plots all select
the same folder automatically. A legacy `X_calculations/` folder is reused only
when its generated jobs record the requested basis. Other bases use a separate
folder, for example:

```text
BASIS = "6-31G"       -> H2_calculations/                 # existing legacy data
BASIS = "aug-cc-pVDZ" -> H2__basis_augccpvdz_calculations/
```

The resolver does not delete, rename, or mix earlier calculation folders.

Per-geometry folders contain saved arrays such as:
- `*_rdm2_no.npy`, `*_rdm1_no.npy`, `*_C_no.npy`, `*_occ_spin_summed.npy`
- `*_energies.npy` (`[E_rhf, E_fci]`)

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
