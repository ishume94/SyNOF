"""Quantum Package (CIPSI) backend for SyNOF reference-RDM datasets.

Quantum Package exports a real, spin-summed MO-basis 2-RDM through TREXIO in
physicist index order.  This module converts it to SyNOF/PySCF order,

    Gamma_synof[p,q,r,s] = Gamma_qp[p,r,q,s],

rotates the 1- and 2-RDMs to tracked natural orbitals, validates normalization,
contraction, symmetry and energy, and writes the same ``*.npy`` contract as the
historical PySCF-FCI generator.

The QP executable named ``fci`` is a selected-CI/CIPSI calculation.  The RDM is
the variational RDM of the stored determinant expansion, so the matching
variational energy is saved as the reference energy; E+PT2 is provenance only.
"""

from __future__ import annotations

import json
import gzip
import hashlib
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyscf import gto
from pyscf.lib import param
from pyscf.tools import mo_mapping, molden

from synof import config as cfg
from synof.template import TEMPLATE, generate_atom_geometry
from synof.utils import (
    ensure_calculation_manifest,
    get_calculation_directory,
    get_calculation_name,
    normalize_basis_name,
    walk_calculation_dataset,
)


BACKEND = "quantum_package"
TREXIO_2RDM_ORDER = "qp_physicist"
SYNOF_2RDM_ORDER = "Gamma[p,q,r,s]=<a_p^+ a_r^+ a_s a_q>"
QP_RAW_WORK_DIRECTORIES = ("mol.ezfio", "mol.h5")


class QuantumPackageError(RuntimeError):
    """Raised when a QP run or convention check fails."""


def _resolve_quantum_package_root(qp_root=None):
    """Resolve a portable QP checkout with explicit-over-automatic priority."""
    explicit_sources = (
        ("explicit --qp-root", qp_root),
        ("QP_ROOT", os.environ.get("QP_ROOT")),
        ("QUANTUM_PACKAGE_ROOT", os.environ.get("QUANTUM_PACKAGE_ROOT")),
    )
    for source, value in explicit_sources:
        if value is None or not str(value).strip():
            continue
        resolved = Path(value).expanduser().resolve()
        if not (resolved / "quantum_package.rc").is_file():
            raise FileNotFoundError(
                f"Quantum Package root from {source}, {resolved}, does not "
                "contain quantum_package.rc. Source the correct "
                "quantum_package.rc or update that setting."
            )
        return resolved

    automatic_candidates = []
    scratch = os.environ.get("SCRATCH")
    if scratch and str(scratch).strip():
        automatic_candidates.append(Path(scratch).expanduser() / "qp2")
    user = os.environ.get("USER")
    if user and str(user).strip():
        automatic_candidates.append(Path("/scratch") / str(user) / "qp2")
    configured = getattr(cfg, "QUANTUM_PACKAGE_ROOT", None)
    if configured is not None and str(configured).strip():
        automatic_candidates.append(Path(configured).expanduser())
    automatic_candidates.append(Path.home() / "Projects" / "qp2")

    checked = []
    for candidate in automatic_candidates:
        resolved = candidate.resolve()
        if resolved in checked:
            continue
        checked.append(resolved)
        if (resolved / "quantum_package.rc").is_file():
            return resolved

    checked_text = ", ".join(os.fspath(path) for path in checked)
    raise FileNotFoundError(
        "Quantum Package environment not found. Source "
        "'/path/to/quantum-package/quantum_package.rc', set QP_ROOT, or "
        "pass --qp-root explicitly. Automatic locations checked: "
        f"{checked_text or '<none>'}."
    )


def _quantum_package_checkout_provenance(qp_root):
    """Describe the checkout used to launch QP without claiming cleanliness."""
    qp_root = Path(qp_root)
    try:
        sha = subprocess.run(
            ["git", "-C", os.fspath(qp_root), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", os.fspath(qp_root), "status", "--porcelain"],
            check=True, capture_output=True, text=True,
        ).stdout
        tracked_diff = subprocess.run(
            [
                "git", "-C", os.fspath(qp_root), "diff", "--binary",
                "--no-ext-diff", "--no-textconv", "--no-renames",
                "--submodule=diff", "--ignore-submodules=untracked",
                "HEAD", "--", ".",
            ],
            check=True, capture_output=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {
            "git_sha": None,
            "worktree_dirty": None,
            "git_status_sha256": None,
            "git_diff_sha256": None,
            "tracked_worktree_dirty": None,
        }
    return {
        "git_sha": sha,
        "worktree_dirty": bool(status.strip()),
        "git_status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest(),
        # Unlike ``git status``, this excludes untracked build/output files
        # while still identifying modifications to tracked QP source files.
        "git_diff_sha256": hashlib.sha256(tracked_diff).hexdigest(),
        "tracked_worktree_dirty": bool(tracked_diff),
    }


def _quantum_package_runtime_preflight(qp_root):
    """Check the QP runtime used by the generated driver without modifying it.

    Configuration alone does not guarantee that the OCaml helpers and QP
    programs were built, registered, or can find the compiler/BLAS libraries
    which were loaded at build time.  Run these checks in the same Bash process
    that sources ``quantum_package.rc`` so its PATH and library paths apply.
    """
    qp_root = Path(qp_root).resolve()
    script = r'''
selected_root=$1
source "${selected_root}/quantum_package.rc" >/dev/null 2>&1 || {
  printf 'environment: failed to source %s/quantum_package.rc\n' \
    "${selected_root}" >&2
  exit 1
}
if [[ "$(cd "${QP_ROOT}" 2>/dev/null && pwd -P)" != \
      "$(cd "${selected_root}" 2>/dev/null && pwd -P)" ]]; then
  printf 'environment: quantum_package.rc selected QP_ROOT=%s, expected %s\n' \
    "${QP_ROOT:-<unset>}" "${selected_root}" >&2
  exit 1
fi

failed=0
for command_name in qp ezfio qp_create_ezfio qp_run qp_set_mo_class qp_edit \
    qp_stop; do
  if ! command -v "${command_name}" >/dev/null 2>&1; then
    printf 'missing command: %s\n' "${command_name}" >&2
    failed=1
  fi
done

registry="${selected_root}/data/executables"
if [[ ! -f "${registry}" ]]; then
  printf 'missing QP executable registry: %s\n' "${registry}" >&2
  failed=1
fi

binaries=()
for specification in \
    'scf:src/hartree_fock/scf' \
    'fci:src/fci/fci' \
    'molden:src/tools/molden' \
    'export_trexio:src/trexio/export_trexio'; do
  program=${specification%%:*}
  relative_path=${specification#*:}
  program_path="${selected_root}/${relative_path}"
  if [[ ! -x "${program_path}" ]]; then
    printf 'missing executable: %s (%s)\n' "${program}" "${program_path}" >&2
    failed=1
    continue
  fi
  binaries+=("${program_path}")
  if [[ -f "${registry}" ]] && \
      ! awk -v name="${program}" '$1 == name { found=1 } END { exit !found }' \
        "${registry}"; then
    printf 'unregistered QP executable: %s in %s\n' \
      "${program}" "${registry}" >&2
    failed=1
  fi
done

for helper in qp_create_ezfio qp_run qp_set_mo_class qp_edit qp_stop; do
  helper_path=$(command -v "${helper}" 2>/dev/null || true)
  if [[ -n "${helper_path}" && -f "${helper_path}" ]]; then
    if [[ ! -x "${helper_path}" ]]; then
      printf 'helper is not executable: %s (%s)\n' \
        "${helper}" "${helper_path}" >&2
      failed=1
    else
      binaries+=("${helper_path}")
      if [[ "${helper}" != qp_stop ]]; then
        "${helper_path}" --help >/dev/null 2>&1
        helper_status=$?
        if [[ ${helper_status} -eq 126 || ${helper_status} -eq 127 ]]; then
          printf 'helper cannot be launched: %s (%s), status %s\n' \
            "${helper}" "${helper_path}" "${helper_status}" >&2
          failed=1
        fi
      fi
    fi
  fi
done

if command -v ldd >/dev/null 2>&1; then
  for binary in "${binaries[@]}"; do
    linker_output=$(ldd "${binary}" 2>&1 || true)
    missing_libraries=$(printf '%s\n' "${linker_output}" | \
      awk '/=> not found/ { print $1 }')
    if [[ -n "${missing_libraries}" ]]; then
      printf 'runtime linker failure: %s is missing: %s\n' \
        "${binary}" "$(printf '%s' "${missing_libraries}" | tr '\n' ' ')" >&2
      failed=1
    fi
  done
fi
exit "${failed}"
'''
    completed = subprocess.run(
        ["bash", "-c", script, "synof-qp-preflight", os.fspath(qp_root)],
        text=True, capture_output=True,
    )
    if completed.returncode:
        details = "\n".join(
            part.strip() for part in (completed.stdout, completed.stderr)
            if part.strip()
        )
        raise QuantumPackageError(
            "Quantum Package runtime preflight failed before launching any "
            "geometry. " + (details or "No diagnostic output was produced.")
            + " Load the same compiler/BLAS modules used to build QP, source "
            "quantum_package.rc, and finish building the listed helpers and "
            "programs."
        )


@dataclass
class NaturalOrbitalState:
    """Minimum previous-geometry state needed for overlap tracking."""

    mol: object
    C_no: np.ndarray


def qp_physicist_to_synof(rdm2_qp, symmetry_tolerance=1e-8):
    """Convert QP's ``<i+ j+ l k>`` tensor to SyNOF/PySCF ordering.

    Current QP writes its native real tensor indices directly to TREXIO.  The
    strict TREXIO permutation and the native-QP inner-index swap agree when the
    required pair-exchange symmetry holds; checking both prevents a plausible
    but wrong tensor from passing on shape alone.
    """
    rdm2_qp = np.asarray(rdm2_qp)
    if rdm2_qp.ndim != 4 or len(set(rdm2_qp.shape)) != 1:
        raise ValueError("QP 2-RDM must be a rank-4 square tensor")
    native_map = rdm2_qp.transpose(0, 2, 1, 3)
    trexio_map = rdm2_qp.transpose(2, 0, 3, 1)
    disagreement = float(np.max(np.abs(native_map - trexio_map)))
    if disagreement > symmetry_tolerance:
        raise QuantumPackageError(
            "QP/TREXIO 2-RDM does not have the real pair-exchange symmetry "
            f"required by this adapter (max disagreement {disagreement:.3e})"
        )
    return native_map


def _read_dimension(path, field):
    text = Path(path).read_text(encoding="utf-8")
    match = re.search(rf"^dims_{re.escape(field)}\s+0\s+(\d+)\s*$", text,
                      flags=re.MULTILINE)
    if match is None:
        raise QuantumPackageError(f"missing dims_{field} in '{path}'")
    return int(match.group(1))


def read_trexio_text_rdms(
        trexio_directory, expected_norb=None, return_metadata=False):
    """Read QP's text-backend TREXIO 1- and 2-RDMs without Python TREXIO.

    QP is configured to use TREXIO's text backend so the conversion job remains
    usable in the normal SyNOF environment. Sparse ``rdm_2e`` indices are
    zero-based, as specified by the TREXIO Python/API convention.
    """
    trexio_directory = Path(trexio_directory)
    mo_path = trexio_directory / "mo.txt"
    rdm_path = trexio_directory / "rdm.txt"
    rdm2_path = trexio_directory / "rdm_2e.txt"
    if not rdm2_path.is_file():
        raise FileNotFoundError(f"missing Quantum Package TREXIO file '{rdm2_path}'")
    if expected_norb is not None:
        norb = int(expected_norb)
    elif mo_path.is_file():
        norb = _read_dimension(mo_path, "mo_coefficient")
    elif rdm_path.is_file() and rdm_path.stat().st_size:
        norb = _read_dimension(rdm_path, "rdm_1e")
    else:
        sparse_indices = []
        for line in rdm2_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 5:
                sparse_indices.extend(int(value) for value in parts[:4])
        if not sparse_indices:
            raise QuantumPackageError(
                f"cannot infer the 2-RDM dimension from '{rdm2_path}'"
            )
        norb = max(sparse_indices) + 1

    rdm2_qp = np.zeros((norb, norb, norb, norb), dtype=float)
    seen = set()
    with rdm2_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                index = tuple(int(value) for value in parts[:4])
                value = float(parts[4])
            except ValueError as exc:
                raise QuantumPackageError(
                    f"invalid sparse RDM record at {rdm2_path}:{line_number}"
                ) from exc
            if any(i < 0 or i >= norb for i in index):
                raise QuantumPackageError(
                    f"out-of-range zero-based RDM index {index} at "
                    f"{rdm2_path}:{line_number}"
                )
            if index in seen:
                raise QuantumPackageError(
                    f"duplicate sparse RDM index {index} in '{rdm2_path}'"
                )
            seen.add(index)
            rdm2_qp[index] = value
    if not seen:
        raise QuantumPackageError(f"no sparse 2-RDM records in '{rdm2_path}'")

    rdm1_source = "trexio_export"
    values = []
    if rdm_path.is_file() and rdm_path.stat().st_size:
        lines = rdm_path.read_text(encoding="utf-8").splitlines()
        if "rdm_1e" in lines:
            start = lines.index("rdm_1e") + 1
            for line in lines[start:]:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    values.append(float(stripped))
                except ValueError:
                    break
                if len(values) == norb * norb:
                    break
    if len(values) == norb * norb:
        rdm1_mo = np.asarray(values, dtype=float).reshape(norb, norb)
    else:
        # QP development builds have been observed to terminate after writing
        # the complete 2-RDM but before the 1-RDM text block. The 1-RDM is not
        # additional information: for N>1 it follows exactly from contraction.
        rdm2_synof = qp_physicist_to_synof(rdm2_qp)
        pair_trace = float(np.einsum("pprr->", rdm2_synof).real)
        electron_number = int(round((1.0 + np.sqrt(1.0 + 4.0*pair_trace)) / 2.0))
        if electron_number <= 1 or abs(
                pair_trace - electron_number*(electron_number-1)) > 1e-7:
            raise QuantumPackageError(
                "cannot derive the missing TREXIO 1-RDM from the 2-RDM: "
                f"pair trace is {pair_trace:.16g}"
            )
        contraction = np.einsum("pqrr->pq", rdm2_synof)
        rdm1_mo = contraction.T / (electron_number - 1)
        rdm1_source = "derived_from_2rdm_contraction"
    metadata = {"rdm1_source": rdm1_source, "norb": norb}
    if return_metadata:
        return rdm1_mo, rdm2_qp, metadata
    return rdm1_mo, rdm2_qp


def _read_trexio_nuclear_coordinates(trexio_directory, ezfio_directory=None):
    """Return exact TREXIO nuclear coordinates in Bohr.

    QP's Molden exporter writes Angstrom coordinates with fewer digits than
    the underlying EZFIO/TREXIO geometry.  Restoring the TREXIO coordinates
    removes a small but visible artificial RDM-energy discrepancy.
    """
    path = Path(trexio_directory) / "nucleus.txt"
    if not path.is_file():
        if ezfio_directory is None:
            raise FileNotFoundError(
                f"missing Quantum Package TREXIO file '{path}'"
            )
        ezfio_directory = Path(ezfio_directory)
        number_path = ezfio_directory / "nuclei" / "nucl_num"
        coordinate_path = ezfio_directory / "nuclei" / "nucl_coord.gz"
        if not number_path.is_file() or not coordinate_path.is_file():
            raise FileNotFoundError(
                "missing both TREXIO and EZFIO nuclear coordinates"
            )
        nucleus_num = int(number_path.read_text(encoding="utf-8").strip())
        with gzip.open(coordinate_path, "rt", encoding="utf-8") as handle:
            ezfio_lines = handle.read().splitlines()
        values = [float(line.strip()) for line in ezfio_lines[2:] if line.strip()]
        if len(values) != 3 * nucleus_num:
            raise QuantumPackageError(
                f"EZFIO nucl_coord contains {len(values)} values; expected "
                f"{3*nucleus_num}"
            )
        return np.asarray(values, dtype=float).reshape(nucleus_num, 3)
    lines = path.read_text(encoding="utf-8").splitlines()
    nucleus_num = None
    for index, line in enumerate(lines):
        match = re.match(r"^\s*nucleus_num\s+(\d+)\s*$", line)
        if match:
            nucleus_num = int(match.group(1))
            break
        if line.strip() == "nucleus_num" and index + 1 < len(lines):
            nucleus_num = int(lines[index + 1].strip())
            break
    if nucleus_num is None:
        raise QuantumPackageError(f"missing nucleus_num block in '{path}'")
    try:
        start = next(
            index for index, line in enumerate(lines)
            if line.strip() == "nucleus_coord"
        ) + 1
    except StopIteration as exc:
        raise QuantumPackageError(
            f"missing nucleus_coord block in '{path}'"
        ) from exc
    values = []
    for line in lines[start:]:
        try:
            values.append(float(line.strip()))
        except ValueError:
            break
        if len(values) == 3 * nucleus_num:
            break
    if len(values) != 3 * nucleus_num:
        raise QuantumPackageError(
            f"nucleus_coord contains {len(values)} values; expected "
            f"{3*nucleus_num}"
        )
    return np.asarray(values, dtype=float).reshape(nucleus_num, 3)


def _read_ezfio_scalar(ezfio_directory, relative_path, converter):
    path = Path(ezfio_directory) / relative_path
    if not path.is_file():
        raise FileNotFoundError(
            f"missing Quantum Package identity field '{path}'"
        )
    try:
        return converter(path.read_text(encoding="utf-8").strip())
    except (TypeError, ValueError) as exc:
        raise QuantumPackageError(
            f"invalid Quantum Package identity field '{path}'"
        ) from exc


def _expected_atom_identity(atom_spec):
    symbols = []
    coordinates_angstrom = []
    for line in str(atom_spec).splitlines():
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 4:
            raise ValueError(
                "generated atom specifications must contain symbol,x,y,z"
            )
        symbols.append(fields[0])
        coordinates_angstrom.append([float(value) for value in fields[1:]])
    if not symbols:
        raise ValueError("generated atom specification is empty")
    charges = np.asarray([gto.charge(symbol) for symbol in symbols], dtype=int)
    coordinates_bohr = np.asarray(coordinates_angstrom) / float(param.BOHR)
    return charges, coordinates_bohr


def _read_xyz_atom_identity(path):
    """Read the exact, human-readable geometry retained by compact mode."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise QuantumPackageError(f"invalid XYZ geometry file '{path}'")
    try:
        atom_count = int(lines[0].strip())
    except ValueError as exc:
        raise QuantumPackageError(
            f"invalid atom count in XYZ geometry file '{path}'"
        ) from exc
    atom_lines = [line for line in lines[2:] if line.strip()]
    if len(atom_lines) != atom_count:
        raise QuantumPackageError(
            f"XYZ geometry '{path}' contains {len(atom_lines)} atoms; "
            f"expected {atom_count}"
        )
    return _expected_atom_identity("\n".join(atom_lines))


def _validate_retained_xyz_identity(
        geometry_directory, expected_atom_spec, coordinate_tolerance=1e-7):
    expected_charges, expected_coordinates = _expected_atom_identity(
        expected_atom_spec
    )
    xyz_charges, xyz_coordinates = _read_xyz_atom_identity(
        Path(geometry_directory) / "geometry.xyz"
    )
    if (not np.array_equal(xyz_charges, expected_charges) or
            xyz_coordinates.shape != expected_coordinates.shape):
        raise QuantumPackageError(
            "retained XYZ nuclei do not match the requested geometry"
        )
    coordinate_error = float(np.max(np.abs(
        xyz_coordinates - expected_coordinates
    )))
    if coordinate_error > float(coordinate_tolerance):
        raise QuantumPackageError(
            "retained XYZ coordinates do not match the requested geometry: "
            f"max error {coordinate_error:.3e} Bohr"
        )
    return expected_charges, expected_coordinates


def _set_molecule_geometry_bohr(mol, coordinates_bohr):
    """Replace coordinates already expressed in Bohr without unit warnings."""
    # PySCF stores molecular coordinates internally in Bohr.  Molden loading
    # leaves the input-unit label as Angstrom, so changing that metadata before
    # an explicit-Bohr replacement suppresses a misleading conversion warning.
    mol.unit = "Bohr"
    return mol.set_geom_(coordinates_bohr, unit="Bohr", inplace=False)


def _validate_recorded_source_identity(
        geometry_directory, mol, payload, expected_atom_spec, expected_basis,
        charge, multiplicity, n_states, n_det_max, pt2_max,
        coordinate_tolerance=1e-7):
    """Validate a compact geometry after its raw QP database was removed.

    The source identity was written only after the live EZFIO/TREXIO data had
    passed the stricter validation in
    :func:`_validate_quantum_package_source_identity`.  Compact resume checks
    that immutable record, the retained exact XYZ input, and the Molden atom
    identities against the requested calculation.
    """
    geometry_directory = Path(geometry_directory)
    source_identity = payload.get("source_identity")
    if not isinstance(source_identity, dict):
        raise QuantumPackageError(
            "compact Quantum Package result has no validated source identity"
        )

    expected_charges, expected_coordinates = _validate_retained_xyz_identity(
        geometry_directory, expected_atom_spec, coordinate_tolerance
    )

    actual_charges = np.asarray(mol.atom_charges(), dtype=int)
    if not np.array_equal(actual_charges, expected_charges):
        raise QuantumPackageError(
            "retained Molden nuclei do not match the requested geometry"
        )

    expected_basis_key = normalize_basis_name(
        Path(expected_basis).stem
        if os.path.isfile(os.fspath(expected_basis)) else str(expected_basis)
    )
    electron_number = int(np.sum(expected_charges)) - int(charge)
    spin = int(multiplicity) - 1
    if electron_number < 0 or spin < 0 or (electron_number + spin) % 2:
        raise ValueError(
            "charge/multiplicity are incompatible with the requested nuclei"
        )
    expected_alpha = (electron_number + spin) // 2
    expected_beta = electron_number - expected_alpha
    expected = {
        "basis_normalized": expected_basis_key,
        "charge": int(charge),
        "multiplicity": int(multiplicity),
        "electron_alpha": expected_alpha,
        "electron_beta": expected_beta,
        "n_states": int(n_states),
        "n_det_max": int(n_det_max),
        "nuclear_charges": expected_charges.tolist(),
    }
    mismatches = {
        name: {"recorded": source_identity.get(name), "requested": value}
        for name, value in expected.items()
        if source_identity.get(name) != value
    }
    recorded_pt2 = source_identity.get("pt2_max_hartree")
    if recorded_pt2 is None or not np.isclose(
            float(recorded_pt2), float(pt2_max), rtol=1e-12, atol=0.0):
        mismatches["pt2_max_hartree"] = {
            "recorded": recorded_pt2,
            "requested": float(pt2_max),
        }
    recorded_coordinate_error = source_identity.get(
        "coordinate_max_abs_error_bohr"
    )
    if (recorded_coordinate_error is None or
            float(recorded_coordinate_error) > float(coordinate_tolerance)):
        mismatches["coordinate_max_abs_error_bohr"] = {
            "recorded": recorded_coordinate_error,
            "maximum_allowed": float(coordinate_tolerance),
        }
    if mismatches:
        raise QuantumPackageError(
            "compact Quantum Package source identity does not match the "
            f"requested run: {mismatches}"
        )

    # Molden coordinates are deliberately lower precision than the QP input.
    # Restore the exact retained XYZ coordinates before AO-overlap checks and
    # before this geometry becomes the previous state for NO tracking.
    mol = _set_molecule_geometry_bohr(mol, expected_coordinates)
    return mol, dict(source_identity)


def _validate_quantum_package_source_identity(
        geometry_directory, mol, coordinates_bohr, expected_atom_spec,
        expected_basis, charge, multiplicity, n_states, n_det_max, pt2_max,
        coordinate_tolerance=1e-7):
    """Reject stale/copied EZFIO data before attaching SyNOF metadata.

    The directory name and requested ``R`` are not evidence that the solver
    output came from that Hamiltonian.  Validate the exact exported nuclei and
    the immutable EZFIO controls which identify the requested calculation.
    """
    geometry_directory = Path(geometry_directory)
    ezfio_directory = geometry_directory / "mol.ezfio"
    expected_charges, expected_coordinates = _expected_atom_identity(
        expected_atom_spec
    )
    actual_charges = np.asarray(mol.atom_charges(), dtype=int)
    coordinates_bohr = np.asarray(coordinates_bohr, dtype=float)
    if not np.array_equal(actual_charges, expected_charges):
        raise QuantumPackageError(
            "Quantum Package nuclei do not match the requested geometry: "
            f"actual charges={actual_charges.tolist()}, "
            f"expected={expected_charges.tolist()}"
        )
    if coordinates_bohr.shape != expected_coordinates.shape:
        raise QuantumPackageError(
            "Quantum Package coordinates do not match the requested geometry "
            f"shape {expected_coordinates.shape}"
        )
    coordinate_error = float(np.max(np.abs(
        coordinates_bohr - expected_coordinates
    )))
    if coordinate_error > float(coordinate_tolerance):
        raise QuantumPackageError(
            "Quantum Package coordinates do not match the requested geometry: "
            f"max error {coordinate_error:.3e} Bohr"
        )

    actual_basis = _read_ezfio_scalar(
        ezfio_directory, "ao_basis/ao_basis", str
    )
    expected_basis_key = normalize_basis_name(
        Path(expected_basis).stem
        if os.path.isfile(os.fspath(expected_basis)) else str(expected_basis)
    )
    if normalize_basis_name(actual_basis) != expected_basis_key:
        raise QuantumPackageError(
            f"Quantum Package basis {actual_basis!r} does not match requested "
            f"basis {expected_basis!r}"
        )

    electron_number = int(np.sum(expected_charges)) - int(charge)
    spin = int(multiplicity) - 1
    if electron_number < 0 or spin < 0 or (electron_number + spin) % 2:
        raise ValueError(
            "charge/multiplicity are incompatible with the requested nuclei"
        )
    expected_alpha = (electron_number + spin) // 2
    expected_beta = electron_number - expected_alpha
    actual_alpha = _read_ezfio_scalar(
        ezfio_directory, "electrons/elec_alpha_num", int
    )
    actual_beta = _read_ezfio_scalar(
        ezfio_directory, "electrons/elec_beta_num", int
    )
    actual_n_states = _read_ezfio_scalar(
        ezfio_directory, "determinants/n_states", int
    )
    actual_n_det_max = _read_ezfio_scalar(
        ezfio_directory, "determinants/n_det_max", int
    )
    actual_pt2_max = _read_ezfio_scalar(
        ezfio_directory, "perturbation/pt2_max", float
    )
    expected_values = (
        expected_alpha, expected_beta, int(n_states), int(n_det_max)
    )
    actual_values = (
        actual_alpha, actual_beta, actual_n_states, actual_n_det_max
    )
    if actual_values != expected_values or not np.isclose(
            actual_pt2_max, float(pt2_max), rtol=1e-12, atol=0.0):
        raise QuantumPackageError(
            "Quantum Package EZFIO controls do not match the requested run: "
            f"actual alpha/beta/states/n_det_max/pt2_max="
            f"{actual_values + (actual_pt2_max,)}, expected="
            f"{expected_values + (float(pt2_max),)}"
        )
    return {
        "basis": actual_basis,
        "basis_normalized": normalize_basis_name(actual_basis),
        "charge": int(charge),
        "multiplicity": int(multiplicity),
        "electron_alpha": actual_alpha,
        "electron_beta": actual_beta,
        "n_states": actual_n_states,
        "n_det_max": actual_n_det_max,
        "pt2_max_hartree": actual_pt2_max,
        "nuclear_charges": actual_charges.tolist(),
        "coordinate_max_abs_error_bohr": coordinate_error,
    }


def _float_pattern():
    return r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"


def parse_quantum_package_energies(scf_output, fci_output, n_det_max=None):
    """Return energies/provenance from standard QP SCF and FCI logs."""
    scf_text = Path(scf_output).read_text(encoding="utf-8", errors="replace")
    fci_text = Path(fci_output).read_text(encoding="utf-8", errors="replace")
    number = _float_pattern()
    scf_matches = re.findall(rf"\*\s*SCF energy\s+({number})", scf_text)
    state_matches = re.findall(
        rf"\*\s*Energy of state\s+1\s+({number})", fci_text
    )
    determinant_matches = re.findall(
        r"\*\s*Saved determinants\s+(\d+)", fci_text
    )
    git_sha_matches = re.findall(
        r"^Git SHA1\s*:\s*([0-9a-fA-F]+)\s*$",
        fci_text, flags=re.MULTILINE,
    )
    if not scf_matches or not state_matches or not determinant_matches:
        raise QuantumPackageError(
            "could not parse SCF energy, final state energy, and determinant "
            "count from Quantum Package logs"
        )
    scf_energy = float(scf_matches[-1].replace("D", "E").replace("d", "e"))
    variational_energy = float(
        state_matches[-1].replace("D", "E").replace("d", "e")
    )
    n_det = int(determinant_matches[-1])

    summaries = re.findall(
        rf"Summary at N_det\s*=\s*(\d+).*?"
        rf"^\s*PT2\s*=\s*({number})",
        fci_text,
        flags=re.MULTILINE | re.DOTALL,
    )
    pt2 = None
    summary_n_det = None
    if summaries:
        summary_n_det = int(summaries[-1][0])
        pt2 = float(
            summaries[-1][1].replace("D", "E").replace("d", "e")
        )
    reached_determinant_cap = (
        n_det_max is not None and n_det >= int(n_det_max)
    )
    zero_residual_pt2 = pt2 is not None and abs(pt2) <= 1e-15
    # A last diagonalization after the final PT2 summary is not, by itself,
    # proof of determinant-space exhaustion: the same sequence occurs when a
    # selected-CI run stops at its PT2 threshold.  Retain the observation only
    # as a conservative inference when that reported PT2 is numerically zero;
    # never promote the method label from CIPSI variational to exact FCI.
    last_diagonalization_after_pt2 = (
        summary_n_det is not None and summary_n_det < n_det and
        not reached_determinant_cap
    )
    determinant_space_exhausted_inferred = (
        last_diagonalization_after_pt2 and zero_residual_pt2
    )
    if zero_residual_pt2:
        method_label = "CIPSI variational (zero PT2)"
    else:
        method_label = "CIPSI variational"
    return {
        "scf_energy_hartree": scf_energy,
        "variational_energy_hartree": variational_energy,
        "quantum_package_git_sha": (
            git_sha_matches[-1] if git_sha_matches else None
        ),
        "pt2_hartree": pt2,
        "pt2_evaluated_at_n_det": summary_n_det,
        "n_det": n_det,
        "last_pt2_summary_n_det": summary_n_det,
        "reached_n_det_max": reached_determinant_cap,
        "determinant_space_exhausted": False,
        "determinant_space_exhausted_inferred": (
            determinant_space_exhausted_inferred
        ),
        "last_diagonalization_after_pt2_summary": (
            last_diagonalization_after_pt2
        ),
        "zero_residual_pt2": zero_residual_pt2,
        "method_label": method_label,
    }


def _rdm2_stats(rdm1, rdm2):
    electron_number = int(round(float(np.trace(rdm1).real)))
    trace_target = electron_number * (electron_number - 1)
    trace_value = float(np.einsum("pprr->", rdm2).real)
    contraction = np.einsum("pqrr->pq", rdm2)
    contraction_error = float(np.max(np.abs(
        contraction - (electron_number - 1) * rdm1.T
    )))
    pair_swap = float(np.max(np.abs(
        rdm2 - rdm2.transpose(1, 0, 3, 2)
    )))
    pair_exchange = float(np.max(np.abs(
        rdm2 - rdm2.transpose(2, 3, 0, 1)
    )))
    return {
        "electron_number": electron_number,
        "rdm1_trace_error": float(abs(np.trace(rdm1) - electron_number)),
        "rdm2_trace": trace_value,
        "rdm2_trace_target": float(trace_target),
        "rdm2_trace_error": float(abs(trace_value - trace_target)),
        "contraction_max_abs_error": contraction_error,
        "pair_swap_max_abs_error": pair_swap,
        "pair_exchange_max_abs_error": pair_exchange,
    }


def _load_molden_orbitals(path):
    loaded = molden.load(os.fspath(path))
    if len(loaded) < 3:
        raise QuantumPackageError(f"unexpected PySCF Molden result for '{path}'")
    mol, mo_coeff = loaded[0], np.asarray(loaded[2])
    if np.max(np.abs(np.imag(mo_coeff))) > 1e-12:
        raise QuantumPackageError("complex Quantum Package MOs are not supported")
    return mol, np.asarray(np.real(mo_coeff), dtype=float)


def _rotate_to_tracked_natural_orbitals(
        mol, C_mo, rdm1_mo, rdm2_mo, previous=None, zero_tolerance=1e-10):
    rdm1_mo = 0.5 * (rdm1_mo + rdm1_mo.T)
    occupations_diag, U_diag = np.linalg.eigh(rdm1_mo)
    rdm1_no_diag = U_diag.T @ rdm1_mo @ U_diag
    rdm2_no_diag = np.einsum(
        "pi,qj,rk,sl,pqrs->ijkl",
        U_diag, U_diag, U_diag, U_diag, rdm2_mo,
        optimize=True,
    )
    rdm2_no_diag[np.abs(rdm2_no_diag) < zero_tolerance] = 0.0
    C_no_diag = C_mo @ U_diag

    if previous is None:
        permutation = np.arange(len(occupations_diag), dtype=int)
        phases = np.ones(len(occupations_diag))
    else:
        S_ao = gto.intor_cross("int1e_ovlp", previous.mol, mol)
        S_no = previous.C_no.T @ S_ao @ C_no_diag
        permutation = np.asarray(mo_mapping.mo_1to1map(S_no), dtype=int)
        diagonal_overlap = np.real(
            S_no[np.arange(len(permutation)), permutation]
        )
        phases = np.sign(diagonal_overlap)
        phases[phases == 0] = 1.0

    occupations = occupations_diag[permutation]
    rdm1_tmp = rdm1_no_diag[np.ix_(permutation, permutation)]
    rdm1_no = phases[:, None] * rdm1_tmp * phases[None, :]
    rdm2_tmp = rdm2_no_diag[
        np.ix_(permutation, permutation, permutation, permutation)
    ]
    rdm2_no = (
        phases[:, None, None, None]
        * phases[None, :, None, None]
        * phases[None, None, :, None]
        * phases[None, None, None, :]
        * rdm2_tmp
    )
    C_no = C_no_diag[:, permutation] * phases
    U_mo2no = U_diag[:, permutation] * phases
    return {
        "occupations_diag": occupations_diag,
        "U_diag": U_diag,
        "C_no_diag": C_no_diag,
        "rdm1_no_diag": rdm1_no_diag,
        "rdm2_no_diag": rdm2_no_diag,
        "occupations": occupations,
        "U_mo2no": U_mo2no,
        "C_no": C_no,
        "rdm1_no": rdm1_no,
        "rdm2_no": rdm2_no,
        "permutation": permutation,
        "phases": phases,
    }


def _integrals_in_natural_orbitals(mol, C_no):
    h_core_ao = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    eri_ao = mol.intor("int2e")
    h1_no = C_no.T @ h_core_ao @ C_no
    eri_no = np.einsum(
        "pi,qj,rk,sl,pqrs->ijkl",
        C_no, C_no, C_no, C_no, eri_ao,
        optimize=True,
    )
    return float(mol.energy_nuc()), h1_no, eri_no


def _energy_from_rdms(E_nuc, h1_no, eri_no, rdm1_no, rdm2_no):
    return float(
        E_nuc
        + np.einsum("pq,pq->", h1_no, rdm1_no)
        + 0.5 * np.einsum("pqrs,pqrs->", eri_no, rdm2_no)
    )


def _atomic_save(path, array):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, array)
    os.replace(temporary, path)


def _atomic_savez(path, **arrays):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def _atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def _raw_work_directory_state(geometry_directory):
    geometry_directory = Path(geometry_directory)
    return {
        name: (geometry_directory / name).exists()
        for name in QP_RAW_WORK_DIRECTORIES
    }


def _apply_quantum_package_storage_policy(
        geometry_directory, payload, retain_raw_workfiles):
    """Keep or remove only the explicitly named raw QP work directories.

    The completion marker and every canonical artifact already exist when this
    function is called.  A ``pending`` marker makes an interrupted cleanup
    distinguishable from an unrelated partial QP calculation.
    """
    geometry_directory = Path(geometry_directory).resolve()
    result_path = geometry_directory / "geometry_result.json"
    updated = dict(payload)
    if retain_raw_workfiles:
        if _compact_storage_was_requested(payload):
            # A completed compact geometry cannot regrow the discarded QP
            # databases.  Finish any interrupted prior cleanup and keep its
            # truthful compact marker; retain mode still applies to newly
            # calculated geometries.
            return _apply_quantum_package_storage_policy(
                geometry_directory, payload, False
            )
        raw_state = _raw_work_directory_state(geometry_directory)
        if not all(raw_state.values()):
            missing = [name for name, exists in raw_state.items() if not exists]
            raise QuantumPackageError(
                "raw QP workfiles were already compacted and cannot be "
                f"recreated from the canonical tensors: {missing}"
            )
        updated["storage_policy"] = {
            "mode": "full_qp_workfiles",
            "cleanup_status": "not_requested",
            "raw_work_directories": list(QP_RAW_WORK_DIRECTORIES),
            "raw_work_directories_retained": True,
        }
        _atomic_json(result_path, updated)
        return updated

    required_resume_files = (
        "geometry.xyz", "mol.ezfio.mol", "scf.out", "fci.out",
    )
    for name in required_resume_files:
        path = geometry_directory / name
        if (path.is_symlink() or not path.is_file() or
                path.stat().st_size == 0):
            raise QuantumPackageError(
                "cannot compact QP output because the retained resume "
                f"artifact is missing, empty, or linked: '{path}'"
            )
    _read_xyz_atom_identity(geometry_directory / "geometry.xyz")

    previous_policy = payload.get("storage_policy", {})
    previously_removed = (
        list(previous_policy.get("removed_work_directories", []))
        if isinstance(previous_policy, dict) else []
    )
    for name in QP_RAW_WORK_DIRECTORIES:
        target = geometry_directory / name
        if target.is_symlink():
            raise QuantumPackageError(
                f"refusing to remove linked QP work directory '{target}'"
            )
        if target.exists() and (
                not target.is_dir()
                or target.parent.resolve() != geometry_directory):
            raise QuantumPackageError(
                f"unexpected QP work path; refusing cleanup of '{target}'"
            )

    updated["storage_policy"] = {
        "mode": "canonical_compact",
        "cleanup_status": "pending",
        "raw_work_directories": list(QP_RAW_WORK_DIRECTORIES),
        "raw_work_directories_retained": False,
    }
    _atomic_json(result_path, updated)

    removed = []
    for name in QP_RAW_WORK_DIRECTORIES:
        target = geometry_directory / name
        if not target.exists():
            continue
        shutil.rmtree(target)
        if name not in removed:
            removed.append(name)

    updated["storage_policy"] = {
        **updated["storage_policy"],
        "cleanup_status": "complete",
        "removed_work_directories": list(dict.fromkeys(
            previously_removed + removed
        )),
    }
    _atomic_json(result_path, updated)
    return updated


def _compact_storage_was_requested(payload):
    policy = payload.get("storage_policy", {})
    return (
        isinstance(policy, dict)
        and policy.get("mode") == "canonical_compact"
        and policy.get("cleanup_status") in {"pending", "complete"}
    )


def _consistent_quantum_package_sha(current_sha, payload):
    observed = payload.get("energies", {}).get("quantum_package_git_sha")
    if observed is None:
        return current_sha
    if current_sha is not None and observed != current_sha:
        raise QuantumPackageError(
            "one dataset contains Quantum Package outputs from different "
            f"commits: {current_sha} and {observed}"
        )
    return observed


def _record_dataset_solver_build(output_directory, quantum_package_git_sha):
    if quantum_package_git_sha is None:
        return
    path = Path(output_directory) / "calculation_dataset.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    recorded = payload.get("quantum_package_git_sha")
    if recorded not in (None, quantum_package_git_sha):
        raise QuantumPackageError(
            "calculation manifest records Quantum Package commit "
            f"{recorded}, but the geometry logs record "
            f"{quantum_package_git_sha}"
        )
    if recorded is None:
        payload["quantum_package_git_sha"] = quantum_package_git_sha
        _atomic_json(path, payload)


def _validate_completed_quantum_package_geometry(
        geometry_directory, dataset_name, R, payload, expected_atom_spec,
        expected_basis, charge, multiplicity, n_states, n_det_max, pt2_max,
        rdm_tolerance, energy_tolerance, *, write_refreshed_payload=True):
    """Revalidate a completion marker instead of trusting filenames alone."""
    geometry_directory = Path(geometry_directory)
    trexio_directory = geometry_directory / "mol.h5"
    ezfio_directory = geometry_directory / "mol.ezfio"
    molden_path = geometry_directory / "mol.ezfio.mol"
    mol, C_mo = _load_molden_orbitals(molden_path)
    raw_state = _raw_work_directory_state(geometry_directory)
    compact_storage = _compact_storage_was_requested(payload)
    recorded_orthonormality_error = None
    if compact_storage:
        # A killed cleanup can leave both directory names present while one
        # database is already incomplete.  Once a validated compact intent is
        # recorded, the canonical artifacts are authoritative for resume.
        recorded_orthonormality_error = payload.get(
            "mo_orthonormality_max_abs_error"
        )
        if (recorded_orthonormality_error is None or
                not np.isfinite(recorded_orthonormality_error) or
                float(recorded_orthonormality_error) < 0.0 or
                float(recorded_orthonormality_error) > float(rdm_tolerance)):
            raise QuantumPackageError(
                "compact QP data lack a strict pre-cleanup natural-orbital "
                "orthonormality validation"
            )
        mol, source_identity = _validate_recorded_source_identity(
            geometry_directory, mol, payload, expected_atom_spec,
            expected_basis, charge, multiplicity, n_states, n_det_max,
            pt2_max,
        )
    elif all(raw_state.values()):
        coordinates_bohr = _read_trexio_nuclear_coordinates(
            trexio_directory, ezfio_directory
        )
        if coordinates_bohr.shape != (mol.natm, 3):
            raise QuantumPackageError(
                f"TREXIO geometry has shape {coordinates_bohr.shape}; "
                f"expected ({mol.natm}, 3) from the Molden basis"
            )
        mol = _set_molecule_geometry_bohr(mol, coordinates_bohr)
        source_identity = _validate_quantum_package_source_identity(
            geometry_directory, mol, coordinates_bohr, expected_atom_spec,
            expected_basis, charge, multiplicity, n_states, n_det_max,
            pt2_max,
        )
        _validate_retained_xyz_identity(
            geometry_directory, expected_atom_spec
        )
    else:
        missing = [name for name, exists in raw_state.items() if not exists]
        raise QuantumPackageError(
            "completed Quantum Package geometry is missing raw solver data "
            f"without a compact-storage marker: {missing}"
        )

    prefix = geometry_directory / dataset_name
    paths = {
        "occupations": Path(str(prefix) + "_occ_spin_summed.npy"),
        "rdm1": Path(str(prefix) + "_rdm1_no.npy"),
        "rdm2": Path(str(prefix) + "_rdm2_no.npy"),
        "C_no": Path(str(prefix) + "_C_no.npy"),
        "energies": Path(str(prefix) + "_energies.npy"),
        "integrals": Path(str(prefix) + "_integrals_no.npz"),
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise QuantumPackageError(
            f"completion marker has missing canonical artifacts: {missing}"
        )
    occupations = np.load(paths["occupations"])
    rdm1_no = np.load(paths["rdm1"])
    rdm2_no = np.load(paths["rdm2"])
    C_no = np.load(paths["C_no"])
    saved_energies = np.load(paths["energies"])
    norb = C_no.shape[1] if C_no.ndim == 2 else -1
    expected_shapes = {
        "occupations": (norb,),
        "rdm1": (norb, norb),
        "rdm2": (norb, norb, norb, norb),
        "C_no": (mol.nao_nr(), norb),
        "energies": (2,),
    }
    arrays = {
        "occupations": occupations,
        "rdm1": rdm1_no,
        "rdm2": rdm2_no,
        "C_no": C_no,
        "energies": saved_energies,
    }
    for name, array in arrays.items():
        if array.shape != expected_shapes[name] or not np.all(np.isfinite(array)):
            raise QuantumPackageError(
                f"invalid completed {name} array: shape={array.shape}, "
                f"expected={expected_shapes[name]}"
            )
    if C_mo.shape[1] != norb:
        raise QuantumPackageError(
            f"completed NO dimension {norb} != Molden MO count {C_mo.shape[1]}"
        )
    occupation_error = float(np.max(np.abs(
        np.diag(rdm1_no) - occupations
    )))
    rdm1_off_diagonal = float(np.max(np.abs(
        rdm1_no - np.diag(np.diag(rdm1_no))
    )))
    if max(occupation_error, rdm1_off_diagonal) > float(rdm_tolerance):
        raise QuantumPackageError(
            "completed natural-orbital 1-RDM is inconsistent with saved "
            f"occupations (diag/offdiag={occupation_error:.3e}/"
            f"{rdm1_off_diagonal:.3e})"
        )
    no_stats = _rdm2_stats(rdm1_no, rdm2_no)
    for key in (
            "rdm1_trace_error", "rdm2_trace_error",
            "contraction_max_abs_error", "pair_swap_max_abs_error",
            "pair_exchange_max_abs_error"):
        if no_stats[key] > float(rdm_tolerance):
            raise QuantumPackageError(
                f"completed NO-basis validation failed: {key}="
                f"{no_stats[key]:.3e} > {float(rdm_tolerance):.3e}"
            )
    overlap = mol.intor_symmetric("int1e_ovlp")
    orthonormality_error = float(np.max(np.abs(
        C_no.T @ overlap @ C_no - np.eye(norb)
    )))
    # Compact datasets reconstruct the AO metric from rounded Molden/XYZ text
    # after the exact TREXIO coordinates have been removed.  The strict value
    # measured before cleanup remains mandatory above; 1e-7 only bounds this
    # text round-trip and does not relax any RDM validation.
    orthonormality_tolerance = (
        max(float(rdm_tolerance), 1e-7)
        if compact_storage else float(rdm_tolerance)
    )
    if orthonormality_error > orthonormality_tolerance:
        raise QuantumPackageError(
            "completed natural orbitals are not orthonormal: "
            f"{orthonormality_error:.3e} > "
            f"{orthonormality_tolerance:.3e}"
        )
    with np.load(paths["integrals"]) as integrals:
        required = {"E_nuc", "h1_no", "eri_no"}
        if not required.issubset(integrals.files):
            raise QuantumPackageError(
                f"completed integral artifact is missing {required-set(integrals.files)}"
            )
        reconstructed_energy = _energy_from_rdms(
            float(np.asarray(integrals["E_nuc"])),
            np.asarray(integrals["h1_no"]),
            np.asarray(integrals["eri_no"]),
            rdm1_no, rdm2_no,
        )
    parsed_energies = parse_quantum_package_energies(
        geometry_directory / "scf.out", geometry_directory / "fci.out",
        n_det_max=n_det_max,
    )
    expected_energy_vector = np.array([
        parsed_energies["scf_energy_hartree"],
        parsed_energies["variational_energy_hartree"],
    ])
    if np.max(np.abs(saved_energies - expected_energy_vector)) > 1e-10:
        raise QuantumPackageError(
            "completed energy array does not match the Quantum Package logs"
        )
    energy_error = abs(
        reconstructed_energy - parsed_energies["variational_energy_hartree"]
    )
    if energy_error > float(energy_tolerance):
        raise QuantumPackageError(
            "completed QP RDM energy reconstruction failed: "
            f"{energy_error:.3e} > {float(energy_tolerance):.3e}"
        )

    refreshed_payload = dict(payload)
    refreshed_fields = {
        "energies": parsed_energies,
        "source_identity": source_identity,
        "natural_orbital_validation": no_stats,
        "rdm_reconstructed_energy_hartree": reconstructed_energy,
        "rdm_energy_max_abs_error_hartree": energy_error,
    }
    if compact_storage:
        refreshed_fields.update({
            "mo_orthonormality_max_abs_error": float(
                recorded_orthonormality_error
            ),
            "compact_roundtrip_mo_orthonormality_max_abs_error": (
                orthonormality_error
            ),
        })
    else:
        refreshed_fields["mo_orthonormality_max_abs_error"] = (
            orthonormality_error
        )
    refreshed_payload.update(refreshed_fields)
    if write_refreshed_payload and refreshed_payload != payload:
        _atomic_json(geometry_directory / "geometry_result.json", refreshed_payload)
    return NaturalOrbitalState(mol=mol, C_no=C_no), refreshed_payload


def _validate_complete_quantum_package_dataset_for_reuse(
        output_directory, dataset_name, molecule, basis, points, r_min,
        r_max, charge, multiplicity, n_states, n_det_max, pt2_max,
        rdm_tolerance, energy_tolerance):
    """Validate a complete foreign-checkout dataset without changing it.

    The current QP checkout is execution provenance.  It is irrelevant when
    every requested geometry already has validated canonical tensors, but a
    partial scan must never be continued with a different patched solver.
    """
    output_directory = Path(output_directory)
    manifest_path = output_directory / "calculation_dataset.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checkout = manifest.get("quantum_package_checkout")
    checkout_sha = (
        checkout.get("git_sha") if isinstance(checkout, dict) else None
    )
    dataset_sha = manifest.get("quantum_package_git_sha")
    if not checkout_sha or not dataset_sha or checkout_sha != dataset_sha:
        raise QuantumPackageError(
            "a read-only QP dataset reuse requires matching nonempty producer "
            "commit identifiers in quantum_package_checkout and "
            "quantum_package_git_sha"
        )

    expected_directories = []
    seen_labels = set()
    for R in np.linspace(r_min, r_max, points):
        label = f"{dataset_name}_{R:.4f}".replace(".", "_")
        if label in seen_labels:
            raise QuantumPackageError(
                "the requested geometry grid is not unique at the four-"
                f"decimal folder precision: duplicate {label}"
            )
        seen_labels.add(label)
        geometry_directory = output_directory / label
        expected_directories.append(geometry_directory.resolve())
        result_path = geometry_directory / "geometry_result.json"
        if not result_path.is_file():
            raise QuantumPackageError(
                f"read-only reuse is unavailable: missing '{result_path}'"
            )
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        if (payload.get("status") != "complete" or
                payload.get("backend") != BACKEND or
                not np.isclose(payload.get("R_angstrom", np.nan), R,
                               rtol=0.0, atol=1e-12)):
            raise QuantumPackageError(
                f"read-only reuse found an invalid completion marker in "
                f"'{geometry_directory}'"
            )
        atom_spec = generate_atom_geometry(float(R), molecule=molecule)
        _, validated = _validate_completed_quantum_package_geometry(
            geometry_directory, dataset_name, float(R), payload, atom_spec,
            basis, charge, multiplicity, n_states, n_det_max, pt2_max,
            rdm_tolerance, energy_tolerance,
            write_refreshed_payload=False,
        )
        geometry_sha = validated.get("energies", {}).get(
            "quantum_package_git_sha"
        )
        if not geometry_sha or geometry_sha != dataset_sha:
            raise QuantumPackageError(
                f"read-only reuse found QP commit {geometry_sha!r} in "
                f"'{geometry_directory}', expected {dataset_sha!r}"
            )

    expected_set = set(expected_directories)
    canonical_suffixes = (
        "_occ_spin_summed.npy", "_rdm1_no.npy", "_rdm2_no.npy",
        "_C_no.npy", "_energies.npy", "_integrals_no.npz",
    )
    discovered = {suffix: [] for suffix in canonical_suffixes}
    for root, _, files in walk_calculation_dataset(output_directory):
        root_path = Path(root).resolve()
        for filename in files:
            for suffix in canonical_suffixes:
                if filename.endswith(suffix):
                    discovered[suffix].append(root_path)
                    break
    for suffix, directories in discovered.items():
        if len(directories) != points or set(directories) != expected_set:
            raise QuantumPackageError(
                "read-only reuse refuses an incomplete or mixed canonical "
                f"dataset for {dataset_name}{suffix}: expected exactly "
                f"{points} requested geometry directories, found "
                f"{len(directories)}"
            )
    return manifest


def convert_quantum_package_geometry(
        geometry_directory, dataset_name, R, previous=None,
        rdm_tolerance=1e-8, energy_tolerance=1e-6, n_det_max=None,
        pt2_max=None, expected_atom_spec=None, expected_basis=None,
        charge=0, multiplicity=1, n_states=1):
    """Convert one completed QP/TREXIO geometry into SyNOF arrays."""
    geometry_directory = Path(geometry_directory)
    trexio_directory = geometry_directory / "mol.h5"
    molden_path = geometry_directory / "mol.ezfio.mol"
    scf_output = geometry_directory / "scf.out"
    fci_output = geometry_directory / "fci.out"

    mol, C_mo = _load_molden_orbitals(molden_path)
    coordinates_bohr = _read_trexio_nuclear_coordinates(
        trexio_directory, geometry_directory / "mol.ezfio"
    )
    if coordinates_bohr.shape != (mol.natm, 3):
        raise QuantumPackageError(
            f"TREXIO geometry has shape {coordinates_bohr.shape}; expected "
            f"({mol.natm}, 3) from the Molden basis"
        )
    mol = _set_molecule_geometry_bohr(mol, coordinates_bohr)
    if expected_atom_spec is None or expected_basis is None:
        raise ValueError(
            "expected_atom_spec and expected_basis are required to validate "
            "Quantum Package source identity"
        )
    source_identity = _validate_quantum_package_source_identity(
        geometry_directory, mol, coordinates_bohr, expected_atom_spec,
        expected_basis, charge, multiplicity, n_states, n_det_max, pt2_max,
    )
    rdm1_mo, rdm2_qp, rdm_transport = read_trexio_text_rdms(
        trexio_directory, expected_norb=C_mo.shape[1],
        return_metadata=True,
    )
    rdm2_mo = qp_physicist_to_synof(
        rdm2_qp, symmetry_tolerance=rdm_tolerance
    )
    mo_stats = _rdm2_stats(rdm1_mo, rdm2_mo)
    for key in (
            "rdm1_trace_error", "rdm2_trace_error",
            "contraction_max_abs_error", "pair_swap_max_abs_error",
            "pair_exchange_max_abs_error"):
        if mo_stats[key] > rdm_tolerance:
            raise QuantumPackageError(
                f"QP MO-basis validation failed: {key}={mo_stats[key]:.3e} "
                f"> {rdm_tolerance:.3e}"
            )
    if C_mo.shape[1] != rdm1_mo.shape[0]:
        raise QuantumPackageError(
            f"Molden MO count {C_mo.shape[1]} != RDM dimension "
            f"{rdm1_mo.shape[0]}"
        )
    mo_orthonormality_error = float(np.max(np.abs(
        C_mo.T @ mol.intor("int1e_ovlp") @ C_mo
        - np.eye(C_mo.shape[1])
    )))
    if mo_orthonormality_error > rdm_tolerance:
        raise QuantumPackageError(
            "QP Molden orbitals are not orthonormal in the exported AO basis: "
            f"max |C^T S C-I|={mo_orthonormality_error:.3e} > "
            f"{rdm_tolerance:.3e}"
        )
    no = _rotate_to_tracked_natural_orbitals(
        mol, C_mo, rdm1_mo, rdm2_mo, previous=previous
    )
    no_stats = _rdm2_stats(no["rdm1_no"], no["rdm2_no"])
    for key in (
            "rdm1_trace_error", "rdm2_trace_error",
            "contraction_max_abs_error", "pair_swap_max_abs_error",
            "pair_exchange_max_abs_error"):
        if no_stats[key] > rdm_tolerance:
            raise QuantumPackageError(
                f"QP NO-basis validation failed: {key}={no_stats[key]:.3e} "
                f"> {rdm_tolerance:.3e}"
            )

    energies = parse_quantum_package_energies(
        scf_output, fci_output, n_det_max=n_det_max
    )
    E_nuc, h1_no, eri_no = _integrals_in_natural_orbitals(mol, no["C_no"])
    reconstructed_energy = _energy_from_rdms(
        E_nuc, h1_no, eri_no, no["rdm1_no"], no["rdm2_no"]
    )
    energy_error = abs(
        reconstructed_energy - energies["variational_energy_hartree"]
    )
    if energy_error > energy_tolerance:
        raise QuantumPackageError(
            "QP RDM energy reconstruction failed: "
            f"|E_RDM-E_variational|={energy_error:.3e} > "
            f"{energy_tolerance:.3e}. This usually indicates an AO or index "
            "convention mismatch."
        )

    prefix = geometry_directory / dataset_name
    arrays = {
        "_C_mo.npy": C_mo,
        "_C_no.npy": no["C_no"],
        "_U_mo2no.npy": no["U_mo2no"],
        "_occ_spin_summed.npy": no["occupations"],
        "_occ_per_spin.npy": no["occupations"] / 2.0,
        "_rdm1_no.npy": no["rdm1_no"],
        "_rdm2_no.npy": no["rdm2_no"],
        "_C_no_diag.npy": no["C_no_diag"],
        "_U_mo2no_diag.npy": no["U_diag"],
        "_occ_spin_summed_diag.npy": no["occupations_diag"],
        "_occ_per_spin_diag.npy": no["occupations_diag"] / 2.0,
        "_rdm1_no_diag.npy": no["rdm1_no_diag"],
        "_rdm2_no_diag.npy": no["rdm2_no_diag"],
        "_rdm1_mo.npy": rdm1_mo,
        "_rdm2_mo.npy": rdm2_mo,
        "_energies.npy": np.array([
            energies["scf_energy_hartree"],
            energies["variational_energy_hartree"],
        ]),
    }
    for suffix, value in arrays.items():
        _atomic_save(str(prefix) + suffix, value)
    _atomic_savez(
        str(prefix) + "_integrals_no.npz",
        E_nuc=np.array(E_nuc), h1_no=h1_no, eri_no=eri_no,
    )

    payload = {
        "schema_version": 1,
        "status": "complete",
        "backend": BACKEND,
        "driver": "fci",
        "wavefunction": "CIPSI variational determinant expansion",
        "single_state_only": True,
        "R_angstrom": float(R),
        "source_identity": source_identity,
        "rdm2_source_order": TREXIO_2RDM_ORDER,
        "rdm1_source": rdm_transport["rdm1_source"],
        "rdm2_saved_order": SYNOF_2RDM_ORDER,
        "rdm2_normalization": "N(N-1)",
        "energy_convention": (
            "E_nuc + sum(h*gamma) + 0.5*sum(eri_chemist*Gamma)"
        ),
        "energies": energies,
        "pt2_stop_threshold_hartree": (
            None if pt2_max is None else float(pt2_max)
        ),
        "mo_validation": mo_stats,
        "mo_orthonormality_max_abs_error": mo_orthonormality_error,
        "natural_orbital_validation": no_stats,
        "rdm_reconstructed_energy_hartree": reconstructed_energy,
        "rdm_energy_max_abs_error_hartree": energy_error,
        "natural_orbital_tracking": (
            "maximum AO-overlap permutation and phase"
            if previous is not None else "first-geometry eigensystem"
        ),
        "capabilities": {
            "spin_summed_rdm1": True,
            "spin_summed_rdm2": True,
            "natural_orbitals": True,
            "mutual_information": False,
            "spin_resolved_rdm2": False,
        },
    }
    _atomic_json(geometry_directory / "geometry_result.json", payload)
    return NaturalOrbitalState(mol=mol, C_no=no["C_no"]), payload


def _write_xyz(path, atom_spec, label, R):
    atoms = [line for line in atom_spec.splitlines() if line.strip()]
    content = [str(len(atoms)), f"{label} R={R:.16g} Angstrom", *atoms]
    Path(path).write_text("\n".join(content) + "\n", encoding="utf-8")


def _qp_script(
        qp_root, qp_nic, xyz_path, ezfio_path, trexio_path, basis, charge,
        multiplicity, n_states, n_det_max, pt2_max):
    basis_value = str(basis)
    if os.path.isfile(basis_value):
        basis_value = os.path.abspath(basis_value)
    else:
        basis_value = basis_value.casefold()
    values = {
        "qp_root": shlex.quote(os.fspath(qp_root)),
        "qp_nic": shlex.quote(str(qp_nic)),
        "xyz": shlex.quote(os.fspath(xyz_path)),
        "ezfio": shlex.quote(os.fspath(ezfio_path)),
        "trexio": shlex.quote(os.fspath(trexio_path)),
        "basis": shlex.quote(basis_value),
        "charge": int(charge),
        "multiplicity": int(multiplicity),
        "n_states": int(n_states),
        "n_det_max": int(n_det_max),
        "pt2_max": float(pt2_max),
    }
    return """#!/usr/bin/env bash
set -eo pipefail
source {qp_root}/quantum_package.rc
export QP_NIC={qp_nic}
ulimit -c 0

run_qp() {{
  local output=$1 program=$2 attempt
  for attempt in 1 2 3; do
    if qp run "$program" > "$output" 2>&1; then
      return 0
    fi
    if ! grep -qi "unable to bind" "$output"; then
      return 1
    fi
    sleep 2
  done
  return 1
}}

mark_stage() {{
  printf '%s\n' "$1" > quantum_package_stage.status
}}

mark_stage create_ezfio
qp create_ezfio -b {basis} -c {charge} -m {multiplicity} \
  {xyz} -o {ezfio} > create.out 2>&1
mark_stage ezfio_setup
qp set_file {ezfio}
# Some development QP builds do not materialize this documented EZFIO
# default during ``create_ezfio``.  Setting it explicitly is harmless on
# release builds and avoids an otherwise opaque SCF startup failure.
qp set scf_utils mo_guess_type Huckel
mark_stage scf
run_qp scf.out scf
mark_stage mo_class
NMO=$(qp get mo_basis mo_num)
qp set_mo_class --act="[1-${{NMO}}]"
qp set determinants n_states {n_states}
qp set determinants n_det_max {n_det_max}
qp set perturbation pt2_max {pt2_max:.17g}
mark_stage fci
run_qp fci.out fci

mark_stage trexio_setup
qp set trexio backend 1
qp set trexio trexio_file {trexio}
qp set trexio export_basis True
qp set trexio export_mos True
qp set trexio export_cartesian True
qp set trexio export_rdm True
mark_stage molden
run_qp molden.out molden
mark_stage export_trexio
set +e
qp run export_trexio > export_trexio.out 2>&1
TREXIO_STATUS=$?
set -e
printf '%s\n' "${{TREXIO_STATUS}}" > export_trexio.status
# Some development QP builds terminate after successfully writing the RDM text
# group. The Python validator, not a zero exit status alone, is authoritative.
if [[ ! -s {trexio}/rdm_2e.txt ]]; then
  exit "${{TREXIO_STATUS}}"
fi
mark_stage complete
""".format(**values)


def _quantum_package_failure_diagnostic(geometry_directory):
    """Return the failed driver stage and a bounded relevant log excerpt."""
    geometry_directory = Path(geometry_directory)
    stage_path = geometry_directory / "quantum_package_stage.status"
    stage = (
        stage_path.read_text(encoding="utf-8").strip()
        if stage_path.is_file() else "environment_or_unknown"
    )
    stage_logs = {
        "create_ezfio": "create.out",
        "scf": "scf.out",
        "fci": "fci.out",
        "molden": "molden.out",
        "export_trexio": "export_trexio.out",
    }
    log_name = stage_logs.get(stage, "quantum_package_driver.out")
    log_path = geometry_directory / log_name
    excerpt = ""
    if log_path.is_file():
        text = log_path.read_text(encoding="utf-8", errors="replace")
        excerpt = text[-4000:].strip()
    result = f"failed stage: {stage}; diagnostic log: '{log_path}'"
    if excerpt:
        result += f"\n--- {log_name} tail ---\n{excerpt}"
    return result


def run_quantum_package_scan(
        molecule=None, basis=None, points=None, r_min=None, r_max=None,
        qp_root=None, n_det_max=None, pt2_max=None, charge=None,
        multiplicity=None, n_states=None, qp_nic=None, execute=True,
        parent=None, retain_raw_workfiles=None):
    """Generate or prepare a manifest-identified Quantum Package scan."""
    molecule = cfg.MOLECULE if molecule is None else str(molecule)
    basis = cfg.BASIS if basis is None else str(basis)
    points = cfg.POINTS if points is None else int(points)
    r_min = cfg.R_MIN if r_min is None else float(r_min)
    r_max = cfg.R_MAX if r_max is None else float(r_max)
    n_det_max = (
        getattr(cfg, "QP_N_DET_MAX", 1_000_000)
        if n_det_max is None else int(n_det_max)
    )
    pt2_max = (
        getattr(cfg, "QP_PT2_MAX", 1e-8)
        if pt2_max is None else float(pt2_max)
    )
    charge = getattr(cfg, "QP_CHARGE", 0) if charge is None else int(charge)
    multiplicity = (
        getattr(cfg, "QP_MULTIPLICITY", 1)
        if multiplicity is None else int(multiplicity)
    )
    n_states = (
        getattr(cfg, "QP_N_STATES", 1)
        if n_states is None else int(n_states)
    )
    default_qp_nic = "lo" if sys.platform.startswith("linux") else "lo0"
    qp_nic = (
        getattr(cfg, "QP_NIC", default_qp_nic)
        if qp_nic is None else qp_nic
    )
    rdm_tolerance = float(getattr(cfg, "QP_RDM_TOL", 1e-8))
    energy_tolerance = float(getattr(cfg, "QP_ENERGY_TOL", 1e-6))
    retain_raw_workfiles = (
        bool(getattr(cfg, "QP_RETAIN_RAW_WORKFILES", False))
        if retain_raw_workfiles is None else bool(retain_raw_workfiles)
    )

    if n_states != 1:
        raise ValueError(
            "Quantum Package's native TREXIO 2-RDM is state-averaged; SyNOF "
            "currently requires QP_N_STATES=1"
        )
    if points < 1 or n_det_max < 1 or pt2_max < 0:
        raise ValueError("points/n_det_max must be positive and pt2_max >= 0")
    qp_root = _resolve_quantum_package_root(qp_root)
    qp_checkout = _quantum_package_checkout_provenance(qp_root)

    dataset_name = get_calculation_name(TEMPLATE, molecule=molecule)
    output_directory = Path(get_calculation_directory(
        TEMPLATE, molecule=molecule, basis=basis, backend=BACKEND,
        parent=parent, for_write=True,
    ))
    manifest_extra = {
        "points": points,
        "r_min_angstrom": r_min,
        "r_max_angstrom": r_max,
        "solver": "Quantum Package",
        "solver_driver": "fci (CIPSI selected CI)",
        "quantum_package_checkout": qp_checkout,
        "n_states": n_states,
        "n_det_max": n_det_max,
        "pt2_max_hartree": pt2_max,
        "charge": charge,
        "multiplicity": multiplicity,
        "rdm_transport": "TREXIO text backend",
    }
    try:
        manifest_path = ensure_calculation_manifest(
            output_directory, TEMPLATE, molecule=molecule, basis=basis,
            backend=BACKEND, extra=manifest_extra,
        )
    except ValueError as strict_manifest_error:
        # A complete transferred dataset remains valid reference data even if
        # the machine doing regression has another QP source patch.  Validate
        # every non-checkout setting and every canonical artifact before
        # bypassing the executor-only checkout comparison.  Any partial scan
        # still raises the original error and cannot mix solver builds.
        reuse_extra = {
            key: value for key, value in manifest_extra.items()
            if key != "quantum_package_checkout"
        }
        try:
            manifest_path = ensure_calculation_manifest(
                output_directory, TEMPLATE, molecule=molecule, basis=basis,
                backend=BACKEND, extra=reuse_extra,
            )
            recorded_manifest = (
                _validate_complete_quantum_package_dataset_for_reuse(
                    output_directory, dataset_name, molecule, basis, points,
                    r_min, r_max, charge, multiplicity, n_states, n_det_max,
                    pt2_max, rdm_tolerance, energy_tolerance,
                )
            )
        except Exception as reuse_error:
            raise strict_manifest_error from reuse_error
        recorded_checkout = recorded_manifest.get(
            "quantum_package_checkout", {}
        )
        print("Quantum Package reference-data scan")
        print(f"  output: {output_directory}")
        print(
            "  read-only reuse: all canonical geometries were fully "
            "validated; no QP execution, conversion, manifest rewrite, or "
            "storage cleanup was performed"
        )
        print(
            "  producer checkout retained: "
            f"{recorded_checkout.get('git_sha')} / "
            f"{recorded_checkout.get('git_diff_sha256')}"
        )
        print(
            "  current executor checkout differs: "
            f"{qp_checkout.get('git_sha')} / "
            f"{qp_checkout.get('git_diff_sha256')}"
        )
        return os.fspath(output_directory)

    print("Quantum Package reference-data scan")
    print(f"  molecule: {molecule}")
    print(f"  basis: {basis}")
    print(f"  geometries: {points} ({r_min} to {r_max} Angstrom)")
    print(f"  QP root: {qp_root}")
    print(f"  variational controls: n_det_max={n_det_max}, pt2_max={pt2_max}")
    print(
        "  storage: "
        + ("retain raw EZFIO/TREXIO work directories"
           if retain_raw_workfiles
           else "compact canonical artifacts after validation")
    )
    print(f"  output: {output_directory}")

    previous = None
    manifest_payload = json.loads(
        Path(manifest_path).read_text(encoding="utf-8")
    )
    dataset_solver_sha = manifest_payload.get("quantum_package_git_sha")
    runtime_preflight_complete = False
    prepared = 0
    completed = 0
    for geometry_index, R in enumerate(np.linspace(r_min, r_max, points), 1):
        label = f"{dataset_name}_{R:.4f}".replace(".", "_")
        geometry_directory = output_directory / label
        geometry_directory.mkdir(parents=True, exist_ok=True)
        xyz_path = geometry_directory / "geometry.xyz"
        script_path = geometry_directory / "run_quantum_package.sh"
        ezfio_path = geometry_directory / "mol.ezfio"
        trexio_path = geometry_directory / "mol.h5"
        result_path = geometry_directory / "geometry_result.json"
        molden_path = geometry_directory / "mol.ezfio.mol"
        atom_spec = generate_atom_geometry(float(R), molecule=molecule)

        if result_path.is_file():
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            if (payload.get("status") != "complete" or
                    payload.get("backend") != BACKEND or
                    not np.isclose(payload.get("R_angstrom", np.nan), R,
                                   rtol=0.0, atol=1e-12) or
                    not molden_path.is_file()):
                raise QuantumPackageError(
                    f"invalid completion marker in '{geometry_directory}'"
                )
            previous, payload = _validate_completed_quantum_package_geometry(
                geometry_directory, dataset_name, float(R), payload,
                atom_spec, basis, charge, multiplicity, n_states, n_det_max,
                pt2_max, rdm_tolerance, energy_tolerance,
            )
            dataset_solver_sha = _consistent_quantum_package_sha(
                dataset_solver_sha, payload
            )
            if execute:
                payload = _apply_quantum_package_storage_policy(
                    geometry_directory, payload, retain_raw_workfiles
                )
            print(f"[{geometry_index}/{points}] existing validated geometry: R={R:.6f}")
            completed += 1
            continue

        _write_xyz(xyz_path, atom_spec, label, float(R))
        script_path.write_text(
            _qp_script(
                qp_root, qp_nic, xyz_path, ezfio_path, trexio_path, basis,
                charge, multiplicity, n_states, n_det_max, pt2_max,
            ),
            encoding="utf-8",
        )
        script_path.chmod(0o755)
        prepared += 1

        if not execute:
            print(f"[{geometry_index}/{points}] prepared: {script_path}")
            continue
        if ezfio_path.exists() or trexio_path.exists():
            required = (
                molden_path,
                geometry_directory / "scf.out",
                geometry_directory / "fci.out",
                trexio_path / "rdm_2e.txt",
            )
            if not all(path.is_file() and path.stat().st_size for path in required):
                raise QuantumPackageError(
                    f"partial Quantum Package output exists in "
                    f"'{geometry_directory}'. It was not deleted. Complete the "
                    "prepared job or inspect/move the partial output."
                )
            print(
                f"[{geometry_index}/{points}] converting existing QP output "
                f"at R={R:.6f} ..."
            )
            previous, payload = convert_quantum_package_geometry(
                geometry_directory, dataset_name, float(R), previous=previous,
                rdm_tolerance=rdm_tolerance,
                energy_tolerance=energy_tolerance,
                n_det_max=n_det_max,
                pt2_max=pt2_max,
                expected_atom_spec=atom_spec,
                expected_basis=basis,
                charge=charge,
                multiplicity=multiplicity,
                n_states=n_states,
            )
            dataset_solver_sha = _consistent_quantum_package_sha(
                dataset_solver_sha, payload
            )
            payload = _apply_quantum_package_storage_policy(
                geometry_directory, payload, retain_raw_workfiles
            )
            print(
                f"  saved {payload['energies']['method_label']}: "
                f"E={payload['energies']['variational_energy_hartree']:.12f}, "
                f"n_det={payload['energies']['n_det']}"
            )
            completed += 1
            continue

        print(f"[{geometry_index}/{points}] running QP at R={R:.6f} ...")
        if not runtime_preflight_complete:
            _quantum_package_runtime_preflight(qp_root)
            runtime_preflight_complete = True
        completed_process = subprocess.run(
            ["bash", os.fspath(script_path)],
            cwd=geometry_directory,
            text=True,
            capture_output=True,
        )
        (geometry_directory / "quantum_package_driver.out").write_text(
            completed_process.stdout
            + ("\n--- STDERR ---\n" + completed_process.stderr
               if completed_process.stderr else ""),
            encoding="utf-8",
        )
        if completed_process.returncode != 0:
            diagnostic = _quantum_package_failure_diagnostic(
                geometry_directory
            )
            raise QuantumPackageError(
                f"Quantum Package failed at R={R:.6f} with return code "
                f"{completed_process.returncode}; {diagnostic}"
            )
        previous, payload = convert_quantum_package_geometry(
            geometry_directory, dataset_name, float(R), previous=previous,
            rdm_tolerance=rdm_tolerance,
            energy_tolerance=energy_tolerance,
            n_det_max=n_det_max,
            pt2_max=pt2_max,
            expected_atom_spec=atom_spec,
            expected_basis=basis,
            charge=charge,
            multiplicity=multiplicity,
            n_states=n_states,
        )
        dataset_solver_sha = _consistent_quantum_package_sha(
            dataset_solver_sha, payload
        )
        payload = _apply_quantum_package_storage_policy(
            geometry_directory, payload, retain_raw_workfiles
        )
        print(
            f"  saved {payload['energies']['method_label']}: "
            f"E={payload['energies']['variational_energy_hartree']:.12f}, "
            f"n_det={payload['energies']['n_det']}"
        )
        completed += 1

    if execute:
        _record_dataset_solver_build(output_directory, dataset_solver_sha)
        print(f"Completed {completed}/{points} Quantum Package geometries")
    else:
        print(f"Prepared {prepared} Quantum Package job scripts; no jobs executed")
    return os.fspath(output_directory)
