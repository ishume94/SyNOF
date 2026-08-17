"""FCI-only symmetry, energy, and P-matrix positivity diagnostics."""

import json
import os
import re
from pathlib import Path

import numpy as np

from synof import config as cfg
from synof.template import TEMPLATE
from synof.utils import get_calculation_directory, get_calculation_name


_R_ASSIGNMENT = re.compile(
    r"^\s*R\s*=\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
    re.MULTILINE,
)


def rdm2_symmetry_diagnostics(gamma, tolerance):
    gamma = np.asarray(gamma)
    if gamma.ndim != 4 or len(set(gamma.shape)) != 1:
        raise ValueError("Gamma must have shape (norb,norb,norb,norb).")
    if not np.all(np.isfinite(gamma)):
        raise ValueError("Gamma contains non-finite values.")
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("symmetry tolerance must be finite and nonnegative.")

    pair_swap = float(np.max(np.abs(
        gamma - gamma.transpose(1, 0, 3, 2)
    )))
    pair_exchange = float(np.max(np.abs(
        gamma - gamma.transpose(2, 3, 0, 1).conj()
    )))
    return {
        "pair_swap_max_abs": pair_swap,
        "pair_exchange_max_abs": pair_exchange,
        "passed": bool(
            pair_swap <= tolerance and pair_exchange <= tolerance
        ),
    }


def p_matrix_diagnostics(gamma, tolerance):
    gamma = np.asarray(gamma)
    if gamma.ndim != 4 or len(set(gamma.shape)) != 1:
        raise ValueError("Gamma must have shape (norb,norb,norb,norb).")
    if not np.all(np.isfinite(gamma)):
        raise ValueError("Gamma contains non-finite values.")
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("SDP tolerance must be finite and nonnegative.")

    norb = gamma.shape[0]
    matrix = gamma.transpose(0, 2, 1, 3).reshape(
        norb * norb, norb * norb
    )
    antihermiticity = float(np.max(np.abs(matrix - matrix.conj().T)))
    hermitian = 0.5 * (matrix + matrix.conj().T)
    eigenvalues = np.linalg.eigvalsh(hermitian)
    return {
        "eigenvalues": np.asarray(eigenvalues, dtype=float),
        "minimum_eigenvalue": float(eigenvalues[0]),
        "maximum_eigenvalue": float(eigenvalues[-1]),
        "maximum_antihermiticity": antihermiticity,
        "strict_negative_count": int(np.count_nonzero(eigenvalues < 0.0)),
        "below_tolerance_count": int(np.count_nonzero(
            eigenvalues < -tolerance
        )),
        "passed": bool(
            antihermiticity <= tolerance
            and eigenvalues[0] >= -tolerance
        ),
    }


def _folder_R(folder_name, dataset_name):
    prefix = dataset_name + "_"
    if not folder_name.startswith(prefix):
        raise ValueError(
            f"cannot parse R from geometry folder {folder_name!r}"
        )
    suffix = folder_name[len(prefix):]
    head, separator, tail = suffix.partition("_")
    return float(head + ("." + tail if separator else ""))


def _exact_R_from_job(folder):
    folder = Path(folder)
    preferred = folder / (folder.name + ".py")
    candidates = [preferred] if preferred.is_file() else sorted(folder.glob("*.py"))
    for path in candidates:
        match = _R_ASSIGNMENT.search(path.read_text(
            encoding="utf-8", errors="ignore"
        ))
        if match:
            return float(match.group(1)), str(path)
    raise FileNotFoundError(
        f"no generated geometry job with an R assignment found in {folder}"
    )


def _one_file(folder, suffix, required=True):
    matches = sorted(
        path for path in Path(folder).iterdir()
        if path.is_file() and path.name.endswith(suffix)
    )
    if len(matches) == 1:
        return matches[0]
    if not matches and not required:
        return None
    raise ValueError(
        f"expected exactly one '*{suffix}' in {folder}; found {len(matches)}"
    )


def _unthresholded_tracked_gamma(folder):
    rdm2_mo = np.load(_one_file(folder, "_rdm2_mo.npy"))
    U = np.load(_one_file(folder, "_U_mo2no.npy"))
    return np.einsum(
        "pi,qj,rk,sl,pqrs->ijkl",
        U.conj(), U, U.conj(), U, rdm2_mo,
        optimize=True,
    )


def _load_fci_records(calculation_dir, dataset_name):
    records = []
    for folder in sorted(Path(calculation_dir).iterdir()):
        if not folder.is_dir():
            continue
        rdm2_path = _one_file(folder, "_rdm2_no.npy", required=False)
        energy_path = _one_file(folder, "_energies.npy", required=False)
        if rdm2_path is None and energy_path is None:
            continue
        if rdm2_path is None or energy_path is None:
            raise ValueError(
                f"incomplete FCI record in {folder}: both tracked NO 2-RDM "
                "and energy files are required"
            )
        exact_R, job_path = _exact_R_from_job(folder)
        energies = np.asarray(np.load(energy_path), dtype=float).reshape(-1)
        if energies.size < 2:
            raise ValueError(f"energy file {energy_path} has fewer than 2 values")
        records.append({
            "folder": str(folder),
            "job_path": job_path,
            "R_exact": exact_R,
            "R_folder": _folder_R(folder.name, dataset_name),
            "energy_fci": float(energies[1]),
            "gamma_saved": np.load(rdm2_path),
            "gamma_unthresholded": _unthresholded_tracked_gamma(folder),
            "rdm1": np.load(_one_file(folder, "_rdm1_no.npy")),
            "C_no": np.load(_one_file(folder, "_C_no.npy")),
        })
    if not records:
        raise FileNotFoundError(
            f"no complete FCI geometry records found in {calculation_dir}"
        )
    records.sort(key=lambda record: record["R_exact"])
    shapes = {tuple(np.asarray(record["gamma_saved"]).shape) for record in records}
    if len(shapes) != 1:
        raise ValueError(f"FCI 2-RDM shapes vary across geometries: {sorted(shapes)}")
    return records


def _variant_diagnostics(tensors, symmetry_tolerance, sdp_tolerance):
    symmetry = [
        rdm2_symmetry_diagnostics(tensor, symmetry_tolerance)
        for tensor in tensors
    ]
    p_data = [p_matrix_diagnostics(tensor, sdp_tolerance) for tensor in tensors]
    return {
        "pair_swap": np.array([
            value["pair_swap_max_abs"] for value in symmetry
        ]),
        "pair_exchange": np.array([
            value["pair_exchange_max_abs"] for value in symmetry
        ]),
        "symmetry_ok": np.array([
            value["passed"] for value in symmetry
        ], dtype=bool),
        "p_eigenvalues": np.stack([
            value["eigenvalues"] for value in p_data
        ]),
        "p_minimum_eigenvalue": np.array([
            value["minimum_eigenvalue"] for value in p_data
        ]),
        "p_maximum_eigenvalue": np.array([
            value["maximum_eigenvalue"] for value in p_data
        ]),
        "p_maximum_antihermiticity": np.array([
            value["maximum_antihermiticity"] for value in p_data
        ]),
        "p_strict_negative_count": np.array([
            value["strict_negative_count"] for value in p_data
        ], dtype=int),
        "p_below_tolerance_count": np.array([
            value["below_tolerance_count"] for value in p_data
        ], dtype=int),
        "p_sdp_ok": np.array([
            value["passed"] for value in p_data
        ], dtype=bool),
    }


def _reconstructed_energies(records, molecule, basis, dataset_name):
    from synof.calculations import _build_integrals_no

    saved = []
    unthresholded = []
    for record in records:
        E_nuc, h1_no, eri_no = _build_integrals_no(
            record["R_exact"], record["C_no"], dataset_name, basis,
            molecule=molecule,
        )
        one_electron = np.einsum("pq,pq->", h1_no, record["rdm1"])
        for key, output in (
            ("gamma_saved", saved),
            ("gamma_unthresholded", unthresholded),
        ):
            two_electron = 0.5 * np.einsum(
                "pqrs,pqrs->", eri_no, record[key]
            )
            value = np.real_if_close(E_nuc + one_electron + two_electron)
            output.append(float(value))
    return np.asarray(saved), np.asarray(unthresholded)


def _atomic_json(path, payload):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_table(path, data):
    columns = [
        "geometry_index", "R_angstrom", "R_folder_angstrom", "E_FCI_saved",
        "E_from_saved_Gamma", "E_from_unthresholded_Gamma",
        "saved_pair_swap_max_abs", "saved_pair_exchange_max_abs",
        "saved_P_max_antihermiticity", "saved_P_min_eigenvalue",
        "saved_P_strict_negative_count", "saved_P_below_minus_tolerance_count",
        "saved_symmetry_ok", "saved_P_SDP_ok",
        "unthresholded_pair_swap_max_abs",
        "unthresholded_pair_exchange_max_abs",
        "unthresholded_P_max_antihermiticity",
        "unthresholded_P_min_eigenvalue",
        "unthresholded_P_strict_negative_count",
        "unthresholded_P_below_minus_tolerance_count",
        "unthresholded_symmetry_ok", "unthresholded_P_SDP_ok",
    ]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\t".join(columns) + "\n")
        for index in range(len(data["R_exact"])):
            row = [
                index,
                data["R_exact"][index],
                data["R_folder"][index],
                data["energy_fci"][index],
                data["energy_saved_gamma"][index],
                data["energy_unthresholded_gamma"][index],
                data["saved"]["pair_swap"][index],
                data["saved"]["pair_exchange"][index],
                data["saved"]["p_maximum_antihermiticity"][index],
                data["saved"]["p_minimum_eigenvalue"][index],
                data["saved"]["p_strict_negative_count"][index],
                data["saved"]["p_below_tolerance_count"][index],
                int(data["saved"]["symmetry_ok"][index]),
                int(data["saved"]["p_sdp_ok"][index]),
                data["unthresholded"]["pair_swap"][index],
                data["unthresholded"]["pair_exchange"][index],
                data["unthresholded"]["p_maximum_antihermiticity"][index],
                data["unthresholded"]["p_minimum_eigenvalue"][index],
                data["unthresholded"]["p_strict_negative_count"][index],
                data["unthresholded"]["p_below_tolerance_count"][index],
                int(data["unthresholded"]["symmetry_ok"][index]),
                int(data["unthresholded"]["p_sdp_ok"][index]),
            ]
            handle.write("\t".join(str(value) for value in row) + "\n")


def _save_plots(output_dir, data, molecule, basis, symmetry_tolerance,
                sdp_tolerance):
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    R = data["R_exact"]
    energy = data["energy_fci"]
    passed = data["saved"]["p_sdp_ok"]

    fig, axis = plt.subplots(figsize=(8, 5.5))
    axis.plot(R, energy, color="black", linewidth=1.5, alpha=0.7)
    axis.scatter(R[passed], energy[passed], color="green", s=26,
                 label="P-SDP")
    axis.scatter(R[~passed], energy[~passed], color="red", s=26,
                 label="Not P-SDP")
    axis.set_xlabel(r"$R$ ($\AA$)")
    axis.set_ylabel("FCI energy (Hartree)")
    axis.set_title(f"{molecule} FCI energy — P-matrix PSD status ({basis})")
    axis.legend()
    axis.grid(alpha=0.2)
    fig.tight_layout()
    energy_path = output_dir / "fci_energy_sdp.png"
    fig.savefig(energy_path, dpi=300)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5.5))
    axis.plot(R, data["saved"]["p_minimum_eigenvalue"],
              label="saved tracked NO tensor", linewidth=2)
    axis.plot(R, data["unthresholded"]["p_minimum_eigenvalue"],
              label="unthresholded tracked NO tensor", linewidth=2)
    axis.axhline(0.0, color="black", linewidth=1)
    axis.axhline(-float(sdp_tolerance), color="red", linestyle="--",
                 linewidth=1, label=rf"$-\epsilon_{{SDP}}$={sdp_tolerance:.1e}")
    axis.set_yscale("symlog", linthresh=1e-15)
    axis.set_xlabel(r"$R$ ($\AA$)")
    axis.set_ylabel(r"minimum eigenvalue of $P[\Gamma]$")
    axis.set_title("FCI two-particle P-matrix minimum eigenvalue")
    axis.legend()
    axis.grid(alpha=0.2)
    fig.tight_layout()
    eigenvalue_path = output_dir / "fci_p_minimum_eigenvalue.png"
    fig.savefig(eigenvalue_path, dpi=300)
    plt.close(fig)

    positive_symmetry_errors = np.concatenate((
        data["saved"]["pair_swap"][data["saved"]["pair_swap"] > 0.0],
        data["saved"]["pair_exchange"][
            data["saved"]["pair_exchange"] > 0.0
        ],
    ))
    symmetry_floor = (
        0.1 * float(np.min(positive_symmetry_errors))
        if positive_symmetry_errors.size
        else 0.1 * float(symmetry_tolerance)
    )
    fig, axis = plt.subplots(figsize=(8, 5.5))
    axis.plot(R, np.maximum(data["saved"]["pair_swap"], symmetry_floor),
              label="pair swap", linewidth=2)
    axis.plot(R, np.maximum(data["saved"]["pair_exchange"], symmetry_floor),
              label="pair exchange", linewidth=2)
    axis.axhline(float(symmetry_tolerance), color="red", linestyle="--",
                 linewidth=1,
                 label=rf"$\epsilon_{{sym}}$={symmetry_tolerance:.1e}")
    axis.set_yscale("log")
    axis.set_xlabel(r"$R$ ($\AA$)")
    axis.set_ylabel("maximum absolute symmetry residual")
    axis.set_title("Saved FCI 2-RDM symmetry residuals")
    axis.legend()
    axis.grid(alpha=0.2)
    fig.tight_layout()
    symmetry_path = output_dir / "fci_rdm2_symmetry.png"
    fig.savefig(symmetry_path, dpi=300)
    plt.close(fig)

    return {
        "energy_sdp": str(energy_path),
        "minimum_eigenvalue": str(eigenvalue_path),
        "symmetry": str(symmetry_path),
    }


def _variant_summary(data):
    return {
        "symmetry_pass_count": int(np.count_nonzero(data["symmetry_ok"])),
        "symmetry_failure_count": int(np.count_nonzero(~data["symmetry_ok"])),
        "worst_pair_swap_max_abs": float(np.max(data["pair_swap"])),
        "worst_pair_exchange_max_abs": float(np.max(data["pair_exchange"])),
        "P_SDP_pass_count": int(np.count_nonzero(data["p_sdp_ok"])),
        "P_SDP_failure_count": int(np.count_nonzero(~data["p_sdp_ok"])),
        "worst_P_max_antihermiticity": float(np.max(
            data["p_maximum_antihermiticity"]
        )),
        "worst_P_minimum_eigenvalue": float(np.min(
            data["p_minimum_eigenvalue"]
        )),
        "largest_P_minimum_eigenvalue": float(np.max(
            data["p_minimum_eigenvalue"]
        )),
        "total_strict_negative_eigenvalues": int(np.sum(
            data["p_strict_negative_count"]
        )),
        "total_eigenvalues_below_minus_tolerance": int(np.sum(
            data["p_below_tolerance_count"]
        )),
    }


def run_fci_rdm2_diagnostics(
        molecule=None, basis=None, symmetry_tolerance=None,
        sdp_tolerance=None):
    molecule = cfg.MOLECULE if molecule is None else str(molecule)
    basis = cfg.BASIS if basis is None else str(basis)
    symmetry_tolerance = (
        cfg.RDM2_SYM_TOL if symmetry_tolerance is None
        else float(symmetry_tolerance)
    )
    sdp_tolerance = (
        cfg.RDM2_SDP_TOL if sdp_tolerance is None
        else float(sdp_tolerance)
    )
    dataset_name = get_calculation_name(TEMPLATE, molecule=molecule)
    calculation_dir = get_calculation_directory(
        TEMPLATE, molecule=molecule, basis=basis
    )
    records = _load_fci_records(calculation_dir, dataset_name)

    saved_tensors = np.stack([record["gamma_saved"] for record in records])
    unthresholded_tensors = np.stack([
        record["gamma_unthresholded"] for record in records
    ])
    data = {
        "R_exact": np.array([record["R_exact"] for record in records]),
        "R_folder": np.array([record["R_folder"] for record in records]),
        "energy_fci": np.array([record["energy_fci"] for record in records]),
        "saved": _variant_diagnostics(
            saved_tensors, symmetry_tolerance, sdp_tolerance
        ),
        "unthresholded": _variant_diagnostics(
            unthresholded_tensors, symmetry_tolerance, sdp_tolerance
        ),
    }
    (
        data["energy_saved_gamma"],
        data["energy_unthresholded_gamma"],
    ) = _reconstructed_energies(records, molecule, basis, dataset_name)

    output_dir = Path(calculation_dir) / "fci_rdm2_diagnostics"
    output_dir.mkdir(parents=True, exist_ok=True)
    table_path = output_dir / "fci_rdm2_diagnostics.tsv"
    spectrum_path = output_dir / "fci_p_eigenvalues.npz"
    summary_path = output_dir / "fci_rdm2_summary.json"
    _write_table(table_path, data)

    temporary_spectrum = output_dir / "fci_p_eigenvalues.tmp.npz"
    np.savez_compressed(
        temporary_spectrum,
        R_angstrom=data["R_exact"],
        R_folder_angstrom=data["R_folder"],
        E_fci_saved=data["energy_fci"],
        E_from_saved_Gamma=data["energy_saved_gamma"],
        E_from_unthresholded_Gamma=data["energy_unthresholded_gamma"],
        saved_P_eigenvalues=data["saved"]["p_eigenvalues"],
        unthresholded_P_eigenvalues=data["unthresholded"]["p_eigenvalues"],
        saved_P_SDP_ok=data["saved"]["p_sdp_ok"],
        unthresholded_P_SDP_ok=data["unthresholded"]["p_sdp_ok"],
        saved_pair_swap_max_abs=data["saved"]["pair_swap"],
        saved_pair_exchange_max_abs=data["saved"]["pair_exchange"],
        unthresholded_pair_swap_max_abs=data["unthresholded"]["pair_swap"],
        unthresholded_pair_exchange_max_abs=data["unthresholded"]["pair_exchange"],
    )
    os.replace(temporary_spectrum, spectrum_path)

    plots = _save_plots(
        output_dir, data, molecule, basis, symmetry_tolerance, sdp_tolerance
    )
    summary = {
        "schema_version": 1,
        "status": "complete",
        "molecule": molecule,
        "dataset": dataset_name,
        "basis": basis,
        "calculation_directory": str(calculation_dir),
        "n_geometries": len(records),
        "n_orbitals": int(saved_tensors.shape[1]),
        "Gamma_normalization": "spin-summed; trace Gamma=N(N-1)",
        "P_matrix_definition": "P[(p,r),(q,s)] = Gamma[p,q,r,s]",
        "SDP_scope": (
            "P-matrix positive semidefiniteness plus Hermiticity only; "
            "this is not a complete P/Q/G N-representability test"
        ),
        "symmetries": [
            "Gamma[p,q,r,s] = Gamma[q,p,s,r]",
            "Gamma[p,q,r,s] = conjugate(Gamma[r,s,p,q])",
        ],
        "symmetry_tolerance": float(symmetry_tolerance),
        "SDP_tolerance": float(sdp_tolerance),
        "primary_plot_tensor": "saved tracked-NO Gamma used by regression",
        "saved_tensor_note": (
            "the generator zeros tracked-NO Gamma elements with absolute "
            "value below 1e-10"
        ),
        "variants": {
            "saved_tracked_NO_Gamma": _variant_summary(data["saved"]),
            "unthresholded_tracked_NO_Gamma": _variant_summary(
                data["unthresholded"]
            ),
        },
        "energy_reconstruction": {
            "geometry_source": "exact R assignment in each generated job",
            "saved_Gamma_max_abs_error_hartree": float(np.max(np.abs(
                data["energy_saved_gamma"] - data["energy_fci"]
            ))),
            "unthresholded_Gamma_max_abs_error_hartree": float(np.max(np.abs(
                data["energy_unthresholded_gamma"] - data["energy_fci"]
            ))),
        },
        "artifacts": {
            "table": str(table_path),
            "full_P_eigenvalue_spectra": str(spectrum_path),
            "plots": plots,
        },
    }
    summary["artifacts"]["summary"] = str(summary_path)
    _atomic_json(summary_path, summary)
    return summary
