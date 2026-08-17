"""Label-free, full-index symbolic discovery of molecular cumulants.

The experiment deliberately gives one ordinary scalar PySR tree local
occupation values, individual holes, individual signed natural amplitudes,
individual orbital phase roles, and the six primitive Kronecker equalities of
``(i,j,k,l)``.  It does not provide J/K/L selectors, block masks, ``same_pair``,
pair products, or preassembled occupation products.

Every ordered ``(i,j,k,l)`` orientation is fitted so one scalar expression must
learn the exact spin-summed spatial 2-RDM symmetries. Symmetry representatives
are still used as a final reconstruction safeguard: each representative is
evaluated and copied back to its verified orbit. The all-equal ``i=j=k=l``
cumulants remain learned targets; no FCI elements are retained in the
reconstructed tensor.
"""

from datetime import datetime, timezone
from itertools import islice, permutations
from contextlib import contextmanager
import hashlib
import json
import math
import os
import signal
import shutil
import time

import numpy as np
import sympy as sp

from synof import config as cfg
from synof.index_discovery import (
    _index_tuples,
    _kronecker_features,
    evaluate_index_expression,
)
from synof.regression import (
    _fit_symbolic_regression,
    _get_pysr_settings,
    _recover_best_equation,
    _snap_equation,
    build_unique_targets,
    check_rdm2_symmetry,
    expand_unique_predictions,
    hf_rdm2,
    load_regression_data,
    rdm2_symmetry_groups,
)
from synof.template import TEMPLATE
from synof.utils import (
    CALCULATION_MANIFEST,
    get_calculation_directory,
    get_calculation_name,
    normalize_basis_name,
    normalize_data_backend,
)


FULL_INDEX_FEATURE_NAMES = (
    "n_i", "n_j", "n_k", "n_l",
    "s_i", "s_j", "s_k", "s_l",
    "d_ij", "d_ik", "d_il", "d_jk", "d_jl", "d_kl",
    "h_i", "h_j", "h_k", "h_l",
    "c_i", "c_j", "c_k", "c_l",
)
FULL_INDEX_OCCUPATION_COLUMNS = slice(0, 4)
FULL_INDEX_ROLE_COLUMNS = slice(4, 8)
FULL_INDEX_DELTA_COLUMNS = slice(8, 14)
FULL_INDEX_HOLE_COLUMNS = slice(14, 18)
FULL_INDEX_AMPLITUDE_COLUMNS = slice(18, 22)
FULL_INDEX_WEIGHT_CONTEXT_NAMES = (
    "d_ij", "d_ik", "d_il", "d_jk", "d_jl", "d_kl",
    "s_i", "s_j", "s_k", "s_l",
)
FULL_INDEX_WEIGHT_CONTEXT_COLUMNS = (
    8, 9, 10, 11, 12, 13,
    4, 5, 6, 7,
)

# These two-electron references are used only after a learned expression has
# been frozen.  Neither expression is supplied to PySR, the weights, or model
# selection.  The H2 names remain as compatibility aliases below.
TWO_ELECTRON_FULL_REFERENCE = (
    "-2*n_i*n_k*d_ij*d_kl + n_i*n_j*d_il*d_jk "
    "+ s_i*s_j*sqrt(n_i*n_j)*d_ik*d_jl"
)
TWO_ELECTRON_SIGNED_AMPLITUDE_REFERENCE = (
    "-2*n_i*n_k*d_ij*d_kl + n_i*n_j*d_il*d_jk "
    "+ c_i*c_j*d_ik*d_jl"
)
TWO_ELECTRON_OFFDIAGONAL_GUARDED_REFERENCE = (
    "-2*n_i*n_k*d_ij*d_kl*(1-d_ik) "
    "+ n_i*n_j*d_il*d_jk*(1-d_ij) "
    "+ s_i*s_j*sqrt(n_i*n_j)*d_ik*d_jl*(1-d_ij)"
)
TWO_ELECTRON_EXPLICIT_FULL_REFERENCE = (
    f"({TWO_ELECTRON_OFFDIAGONAL_GUARDED_REFERENCE}) "
    "+ d_ij*d_ik*d_il*n_i*(1-n_i)"
)
# Compatibility aliases for scripts written before the all-equal signature was
# added.  The unguarded law is exact on the complete two-electron tensor: at
# i=j=k=l it reduces to n_i*(1-n_i).
TWO_ELECTRON_OFFDIAGONAL_REFERENCE = TWO_ELECTRON_FULL_REFERENCE
TWO_ELECTRON_GUARDED_REFERENCE = TWO_ELECTRON_OFFDIAGONAL_GUARDED_REFERENCE
H2_OFFDIAGONAL_REFERENCE = TWO_ELECTRON_FULL_REFERENCE
H2_GUARDED_REFERENCE = TWO_ELECTRON_OFFDIAGONAL_GUARDED_REFERENCE
POSTFIT_TOPOLOGY_INTERPRETATION = {
    "0000": "shared all-equal diagonal: (i,i,i,i)",
    "0011": "J: (i,i,k,k)",
    "0110": "K: (i,j,j,i)",
    "0101": "L: (i,j,i,j)",
}


def _full_index_output_subdirectory(value=None):
    """Return one safe calculation-local directory name."""
    if value is None:
        value = getattr(
            cfg, "FULL_INDEX_OUTPUT_SUBDIR", "full_index_cumulant"
        )
    value = str(value).strip()
    if (
        not value
        or value in {".", ".."}
        or os.path.isabs(value)
        or os.path.basename(value) != value
    ):
        raise ValueError(
            "FULL_INDEX_OUTPUT_SUBDIR must be one non-empty directory name"
        )
    return value


class _SearchTerminated(KeyboardInterrupt):
    """Raised when a scheduler sends SIGTERM during the PySR search."""


@contextmanager
def _capture_search_sigterm():
    """Convert catchable scheduler termination into a savable interruption."""
    def raise_interruption(signum, frame):
        del signum, frame
        raise _SearchTerminated("PySR search received SIGTERM")

    try:
        previous = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, raise_interruption)
    except (AttributeError, ValueError):
        # Signal handlers can only be installed in the main Python thread.
        yield
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _data_fingerprint(n_data, rdm2_no_data):
    """Hash ordered regression inputs so saved splits cannot be replayed wrong."""
    digest = hashlib.sha256()
    for value in (n_data, rdm2_no_data):
        array = np.ascontiguousarray(value)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _json_number(value):
    """Represent non-finite PySR diagnostics as explicit JSON strings."""
    number = float(value)
    if np.isfinite(number):
        return number
    if np.isnan(number):
        return "NaN"
    return "Infinity" if number > 0.0 else "-Infinity"


def equality_signature(indices):
    """Restricted-growth label for an index tuple, independent of its values."""
    mapping = {}
    labels = []
    for value in map(int, indices):
        if value not in mapping:
            mapping[value] = len(mapping)
        labels.append(str(mapping[value]))
    return "".join(labels)


def infer_constant_electron_count(n_data, tolerance=1e-6):
    """Infer the electron count of a closed-shell occupation scan."""
    n_data = np.asarray(n_data, dtype=float)
    if n_data.ndim != 2 or not len(n_data):
        raise ValueError(
            "n_data must have shape (n_geometries,norb) with at least one row"
        )
    if not np.all(np.isfinite(n_data)):
        raise ValueError("occupations must be finite")
    electron_counts = n_data.sum(axis=1)
    reference = int(np.rint(np.mean(electron_counts)))
    maximum_error = float(np.max(np.abs(electron_counts - reference)))
    if reference <= 0 or maximum_error > float(tolerance):
        raise ValueError(
            "The full-index dataset must have one positive integer electron "
            f"count; sums range from {electron_counts.min():.8f} to "
            f"{electron_counts.max():.8f}."
        )
    if reference > 2 * n_data.shape[1]:
        raise ValueError(
            f"electron count {reference} exceeds the spatial-orbital capacity "
            f"{2 * n_data.shape[1]}"
        )
    if reference % 2:
        raise ValueError(
            "Full-index cumulant discovery currently uses a spin-restricted "
            f"closed-shell reference and therefore requires even N; found "
            f"N={reference}."
        )
    return reference, electron_counts


def derive_orbital_roles(n_data, training_geometries, threshold=1.0):
    """Derive individual strong/weak phase roles from training occupations.

    ``s_a=+1`` marks orbitals whose training-mean spin-summed occupation is at
    least ``threshold`` and ``-1`` marks the remaining orbitals.  No number of
    strong orbitals is imposed, so the descriptor is usable for any electron
    count.  Returning individual roles, rather than their pair product, leaves
    PySR to discover any required sign multiplication.
    """
    n_data = np.asarray(n_data, dtype=float)
    if n_data.ndim != 2:
        raise ValueError("n_data must have shape (n_geometries,norb)")
    train = np.asarray(training_geometries, dtype=int)
    if train.ndim != 1 or not len(train):
        raise ValueError("training_geometries must be a non-empty 1-D array")
    if np.min(train) < 0 or np.max(train) >= len(n_data):
        raise ValueError("training geometry index lies outside n_data")
    if not np.isfinite(threshold):
        raise ValueError("role threshold must be finite")

    infer_constant_electron_count(n_data)
    mean_occupations = n_data[train].mean(axis=0)
    roles = np.where(mean_occupations >= float(threshold), 1.0, -1.0)
    return roles, mean_occupations


def derive_h2_orbital_roles(n_data, training_geometries, threshold=1.0):
    """Backward-compatible alias for :func:`derive_orbital_roles`."""
    return derive_orbital_roles(
        n_data, training_geometries, threshold=threshold
    )


def _expected_equality_signature_count(norb):
    """Number of four-index equality partitions realizable by ``norb``."""
    if int(norb) == 2:
        return 8
    if int(norb) == 3:
        return 14
    return 15


def _full_index_table(norb):
    """Return the exhaustive ordered index table used for audits and weights."""
    if not isinstance(norb, (int, np.integer)) or int(norb) < 2:
        raise ValueError(
            "Full-index discovery requires at least two spatial orbitals."
        )
    indices = _index_tuples(int(norb))
    expected_signatures = _expected_equality_signature_count(norb)
    observed_signatures = len({
        equality_signature(index) for index in indices
    })
    if observed_signatures != expected_signatures:
        raise RuntimeError(
            "full-index enumeration produced "
            f"{observed_signatures} equality patterns for norb={norb}; "
            f"expected {expected_signatures}"
        )
    return indices


def _symmetry_reduced_index_table(norb):
    """Return canonical indices and complete fourfold 2-RDM symmetry orbits."""
    if not isinstance(norb, (int, np.integer)) or int(norb) < 2:
        raise ValueError(
            "Full-index discovery requires at least two spatial orbitals."
        )
    norb = int(norb)
    unique, groups = rdm2_symmetry_groups(norb)
    indices = np.asarray(unique, dtype=int)
    groups = tuple(tuple(tuple(map(int, row)) for row in group)
                   for group in groups)
    expected = (norb ** 4 + 3 * norb ** 2) // 4
    if len(indices) != expected or len(groups) != expected:
        raise RuntimeError(
            "2-RDM symmetry reduction produced "
            f"{len(indices)} representatives for norb={norb}; expected "
            f"{expected}"
        )
    flattened = [row for group in groups for row in group]
    if len(flattened) != norb ** 4 or len(set(flattened)) != norb ** 4:
        raise RuntimeError(
            "2-RDM symmetry groups do not partition every ordered tensor slot"
        )
    if any(tuple(indices[index]) != min(group)
           for index, group in enumerate(groups)):
        raise RuntimeError(
            "2-RDM symmetry representatives are not lexicographic minima"
        )
    return indices, groups


def _symmetry_equality_signature(group):
    """Return an equality-pattern label invariant inside a symmetry orbit."""
    return min(equality_signature(row) for row in group)


def _symmetry_orbit_size_distribution(groups):
    sizes, counts = np.unique(
        np.asarray([len(group) for group in groups], dtype=int),
        return_counts=True,
    )
    return {str(int(size)): int(count)
            for size, count in zip(sizes, counts)}


def build_full_index_features(n_per_spin, orbital_roles, indices):
    """Build local one-orbital and primitive-delta rows geometry-major."""
    n_per_spin = np.asarray(n_per_spin, dtype=float)
    orbital_roles = np.asarray(orbital_roles, dtype=float)
    indices = np.asarray(indices, dtype=int)
    if n_per_spin.ndim != 2:
        raise ValueError("n_per_spin must have shape (n_geometries,norb)")
    if not np.all(np.isfinite(n_per_spin)):
        raise ValueError("n_per_spin must be finite")
    if np.min(n_per_spin) < -1e-10 or np.max(n_per_spin) > 1.0 + 1e-10:
        raise ValueError("n_per_spin must lie in [0,1]")
    # Numerical NO occupations can overshoot a boundary by roundoff.  Use one
    # clipped value consistently for n, h, and c so c_a**2=n_a remains exact.
    n_per_spin = np.clip(n_per_spin, 0.0, 1.0)
    n_geometry, norb = n_per_spin.shape
    if orbital_roles.shape != (norb,):
        raise ValueError(
            f"orbital_roles has shape {orbital_roles.shape}; expected {(norb,)}"
        )
    if not np.all(np.isin(orbital_roles, (-1.0, 1.0))):
        raise ValueError("orbital_roles must contain only -1 and +1")
    if indices.ndim != 2 or indices.shape[1] != 4:
        raise ValueError("indices must have shape (n_index_rows,4)")
    if np.min(indices) < 0 or np.max(indices) >= norb:
        raise ValueError("tensor index lies outside the orbital space")

    n_index = len(indices)
    occupations = n_per_spin[:, indices]
    roles = np.broadcast_to(
        orbital_roles[indices][None, :, :], (n_geometry, n_index, 4)
    )
    deltas = _kronecker_features(indices)
    delta_rows = np.broadcast_to(
        deltas[None, :, :], (n_geometry, n_index, 6)
    )
    holes = 1.0 - occupations
    amplitudes = roles * np.sqrt(occupations)
    return np.concatenate(
        (occupations, roles, delta_rows, holes, amplitudes), axis=2
    ).reshape(
        n_geometry * n_index, len(FULL_INDEX_FEATURE_NAMES)
    )


def build_full_index_cumulant_dataset(
        n_data, rdm2_no_data, orbital_roles, symmetry_reduced=True):
    """Pool either symmetry representatives or all ordered cumulant elements.

    ``symmetry_reduced=False`` supplies every ``(i,j,k,l)`` orientation used by
    the current PySR fit. The reduced form remains useful for exact-symmetry
    reconstruction, diagnostics, and old-artifact replay.
    """
    n_data = np.asarray(n_data, dtype=float)
    rdm2_no_data = np.asarray(rdm2_no_data, dtype=float)
    if n_data.ndim != 2:
        raise ValueError("n_data must have shape (n_geometries,norb)")
    n_geometry, norb = n_data.shape
    expected = (n_geometry, norb, norb, norb, norb)
    if rdm2_no_data.shape != expected:
        raise ValueError(
            f"rdm2_no_data has shape {rdm2_no_data.shape}; expected {expected}"
        )
    if not np.all(np.isfinite(n_data)) or not np.all(np.isfinite(rdm2_no_data)):
        raise ValueError("occupations and 2-RDM targets must be finite")
    infer_constant_electron_count(n_data)

    n = 0.5 * n_data
    if np.min(n) < -1e-10 or np.max(n) > 1.0 + 1e-10:
        raise ValueError("per-spin occupations must lie in [0,1]")
    ordered_indices = _full_index_table(norb)
    symmetry_ok, symmetry = check_rdm2_symmetry(rdm2_no_data)
    if symmetry_reduced and not symmetry_ok:
        raise ValueError(
            "cannot average full-index targets because the loaded 2-RDM "
            f"violates tensor symmetry: {symmetry}"
        )
    if symmetry_reduced:
        indices, groups = _symmetry_reduced_index_table(norb)
    else:
        indices = ordered_indices
        groups = None
    X = build_full_index_features(n, orbital_roles, indices)
    delta_tensor = 0.5 * (rdm2_no_data - hf_rdm2(n_data))
    if symmetry_reduced:
        target_by_geometry = build_unique_targets(delta_tensor, groups)
        signatures_by_index = np.asarray([
            _symmetry_equality_signature(group) for group in groups
        ], dtype="<U4")
        representative_signatures = np.asarray([
            equality_signature(index) for index in indices
        ], dtype="<U4")
        orbit_sizes = np.asarray([len(group) for group in groups], dtype=int)
    else:
        target_by_geometry = delta_tensor[
            :, indices[:, 0], indices[:, 1], indices[:, 2], indices[:, 3]
        ]
        signatures_by_index = np.asarray(
            [equality_signature(row) for row in indices], dtype="<U4"
        )
        representative_signatures = signatures_by_index.copy()
        orbit_sizes = np.ones(len(indices), dtype=int)
    y = target_by_geometry.reshape(-1)

    ordered_signatures = np.asarray(
        [equality_signature(row) for row in ordered_indices], dtype="<U4"
    )
    metadata = {
        "geometry_index": np.repeat(np.arange(n_geometry), len(indices)),
        "tensor_index": np.tile(indices, (n_geometry, 1)),
        "equality_signature": np.tile(signatures_by_index, n_geometry),
        "index_table": indices,
        "index_deltas": _kronecker_features(indices),
        "signature_by_index": signatures_by_index,
        "representative_signature_by_index": representative_signatures,
        "symmetry_reduced": bool(symmetry_reduced),
        "symmetry_groups": groups,
        "symmetry_group_index": np.tile(
            np.arange(len(indices), dtype=int), n_geometry
        ),
        "symmetry_orbit_size": np.tile(orbit_sizes, n_geometry),
        "orbit_size_by_index": orbit_sizes,
        "ordered_index_table": ordered_indices,
        "ordered_signature_by_index": ordered_signatures,
        "source_tensor_symmetry": symmetry,
    }
    return X, y, list(FULL_INDEX_FEATURE_NAMES), metadata


def build_full_index_h2_cumulant_dataset(
        n_data, rdm2_no_data, orbital_roles, symmetry_reduced=True):
    """Backward-compatible alias for the generic full-index dataset builder."""
    return build_full_index_cumulant_dataset(
        n_data, rdm2_no_data, orbital_roles,
        symmetry_reduced=symmetry_reduced,
    )


def topology_balanced_weights(signatures):
    """Give every observed equality partition equal total loss weight."""
    signatures = np.asarray(signatures, dtype=str)
    if signatures.ndim != 1 or not len(signatures):
        raise ValueError("signatures must be a non-empty 1-D array")
    labels, inverse, counts = np.unique(
        signatures, return_inverse=True, return_counts=True
    )
    weights = len(signatures) / (len(labels) * counts[inverse].astype(float))
    return weights


def _full_index_context_statistics(
        X, y, zero_rms_relative, rms_floor_relative,
        global_scale_mode="row"):
    """Validate full-index rows and summarize their discrete contexts."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(FULL_INDEX_FEATURE_NAMES):
        raise ValueError(
            "X must have shape "
            f"(n_rows,{len(FULL_INDEX_FEATURE_NAMES)}) in the full-index "
            "feature schema"
        )
    if y.ndim != 1 or len(y) != len(X) or not len(y):
        raise ValueError("y must be a non-empty 1-D array matching X")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("weighting inputs must be finite")
    for name, value in {
        "zero_rms_relative": zero_rms_relative,
        "rms_floor_relative": rms_floor_relative,
    }.items():
        if (
            isinstance(value, (bool, np.bool_))
            or not np.isfinite(value)
            or float(value) <= 0.0
        ):
            raise ValueError(f"{name} must be finite and > 0")
    if global_scale_mode not in {"row", "context"}:
        raise ValueError("global_scale_mode must be 'row' or 'context'")

    roles = X[:, FULL_INDEX_ROLE_COLUMNS]
    deltas = X[:, FULL_INDEX_DELTA_COLUMNS]
    if not np.all(np.isin(roles, (-1.0, 1.0))):
        raise ValueError("context role columns must contain only -1 and +1")
    if not np.all(np.isin(deltas, (0.0, 1.0))):
        raise ValueError("context delta columns must contain only 0 and 1")
    context = X[:, FULL_INDEX_WEIGHT_CONTEXT_COLUMNS]
    unique_contexts, inverse, counts = np.unique(
        context, axis=0, return_inverse=True, return_counts=True
    )
    target_scale = float(np.max(np.abs(y)))
    if target_scale == 0.0:
        scaled_y = np.zeros_like(y)
    else:
        scaled_y = y / target_scale
    class_mean_square_scaled = np.bincount(
        inverse, weights=scaled_y * scaled_y, minlength=len(counts)
    ) / counts.astype(float)
    class_rms_scaled = np.sqrt(class_mean_square_scaled)
    if global_scale_mode == "row":
        global_rms_scaled = float(np.sqrt(np.mean(scaled_y * scaled_y)))
    else:
        global_rms_scaled = float(np.sqrt(np.mean(
            class_mean_square_scaled
        )))
    class_rms = class_rms_scaled * target_scale
    global_rms = global_rms_scaled * target_scale
    if global_rms_scaled == 0.0:
        class_relative_rms = np.zeros_like(class_rms_scaled)
    else:
        class_relative_rms = class_rms_scaled / global_rms_scaled
    absolute_floor = float(rms_floor_relative) * global_rms
    zero_threshold = float(zero_rms_relative) * global_rms
    active = class_relative_rms > float(zero_rms_relative)
    return {
        "X": X,
        "y": y,
        "inverse": inverse,
        "counts": counts,
        "unique_contexts": unique_contexts,
        "class_rms": class_rms,
        "class_relative_rms": class_relative_rms,
        "global_rms": global_rms,
        "global_scale_mode": global_scale_mode,
        "absolute_floor": absolute_floor,
        "zero_threshold": zero_threshold,
        "active": active,
        "zero": ~active,
    }


def context_support_balanced_weights(
        X, y, zero_context_mass=0.40, active_boost_mix=0.50,
        zero_rms_relative=1e-8, rms_floor_relative=0.02,
        max_boost=10.0):
    """Balance discrete input contexts without letting zeros dominate.

    Contexts use only the six primitive Kronecker deltas and four individual
    orbital roles already supplied to PySR.  Training-target RMS values split
    contexts into numerically zero and active groups.  A fixed loss budget is
    assigned to each group.  Within the active group, uniform context balance
    is mixed with a bounded inverse-RMS emphasis so weak nonzero sectors remain
    visible without monopolizing the search.  No J/K/L label, assembled mask,
    pair sign, test target, or analytical expression enters the weights.
    """
    if (
        isinstance(zero_context_mass, (bool, np.bool_))
        or not np.isfinite(zero_context_mass)
        or not 0.0 < float(zero_context_mass) < 1.0
    ):
        raise ValueError("zero_context_mass must be finite and lie in (0,1)")
    for name, value in {"active_boost_mix": active_boost_mix}.items():
        if (
            isinstance(value, (bool, np.bool_))
            or not np.isfinite(value)
            or not 0.0 <= float(value) <= 1.0
        ):
            raise ValueError(f"{name} must be finite and lie in [0,1]")
    if (
        isinstance(max_boost, (bool, np.bool_))
        or not np.isfinite(max_boost)
        or float(max_boost) < 1.0
    ):
        raise ValueError("max_boost must be finite and >= 1")

    statistics = _full_index_context_statistics(
        X, y, zero_rms_relative=zero_rms_relative,
        rms_floor_relative=rms_floor_relative, global_scale_mode="row",
    )
    X = statistics["X"]
    y = statistics["y"]
    inverse = statistics["inverse"]
    counts = statistics["counts"]
    unique_contexts = statistics["unique_contexts"]
    class_rms = statistics["class_rms"]
    class_relative_rms = statistics["class_relative_rms"]
    global_rms = statistics["global_rms"]
    absolute_floor = statistics["absolute_floor"]
    zero_threshold = statistics["zero_threshold"]
    active = statistics["active"]
    zero = statistics["zero"]
    class_mass = np.zeros(len(counts), dtype=float)
    class_boost = np.ones(len(counts), dtype=float)
    weak_active = np.zeros(len(counts), dtype=bool)

    if not np.any(active):
        # A genuinely all-zero target has no active/zero budget distinction.
        class_mass[:] = 1.0 / len(counts)
    else:
        active_budget = 1.0
        if np.any(zero):
            class_mass[zero] = float(zero_context_mass) / np.count_nonzero(zero)
            active_budget -= float(zero_context_mass)

        active_rms = class_rms[active]
        relative_scale = np.maximum(
            class_relative_rms[active], float(rms_floor_relative)
        )
        active_boost = np.clip(
            1.0 / relative_scale, 1.0, float(max_boost)
        )
        class_boost[active] = active_boost
        weak_active[active] = active_rms < absolute_floor
        uniform_allocation = np.full(
            len(active_boost), 1.0 / len(active_boost)
        )
        boosted_allocation = active_boost / np.sum(active_boost)
        active_allocation = (
            (1.0 - float(active_boost_mix)) * uniform_allocation
            + float(active_boost_mix) * boosted_allocation
        )
        class_mass[active] = active_budget * active_allocation

    raw_weights = class_mass[inverse] / counts[inverse].astype(float)
    weights = raw_weights / float(np.mean(raw_weights))
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("context weighting produced invalid row weights")
    effective_rows = float(
        np.sum(weights) ** 2 / np.sum(weights * weights)
    )
    positive_rms = class_rms[class_rms > 0.0]
    summary = {
        "mode": "context_support_balanced",
        "source": (
            "training rows only; contexts use primitive deltas and individual "
            "orbital roles; training-target RMS separates numerical-zero and "
            "active contexts and supplies a bounded active-only boost"
        ),
        "context_feature_names": list(FULL_INDEX_WEIGHT_CONTEXT_NAMES),
        "formula": (
            "fixed zero/active group budgets; active class mass mixes uniform "
            "context balance with clip(global_RMS/max(class_RMS,floor),"
            "1,max_boost); row weight=class_mass/N_c"
        ),
        "contexts": int(len(counts)),
        "zero_contexts": int(np.count_nonzero(zero)),
        "active_contexts": int(np.count_nonzero(active)),
        "weak_active_contexts": int(np.count_nonzero(weak_active)),
        "boosted_active_contexts": int(np.count_nonzero(
            active & (class_boost > 1.0)
        )),
        "global_target_rms": global_rms,
        "class_rms_min": float(np.min(class_rms)),
        "class_rms_min_positive": (
            float(np.min(positive_rms)) if len(positive_rms) else None
        ),
        "class_rms_max": float(np.max(class_rms)),
        "zero_context_mass_requested": float(zero_context_mass),
        "zero_context_mass_observed": float(np.sum(class_mass[zero])),
        "active_context_mass_observed": float(np.sum(class_mass[active])),
        "weak_active_context_mass_observed": float(np.sum(
            class_mass[weak_active]
        )),
        "active_boost_mix": float(active_boost_mix),
        "zero_rms_relative": float(zero_rms_relative),
        "zero_rms_absolute": zero_threshold,
        "rms_floor_relative": float(rms_floor_relative),
        "rms_floor_absolute": absolute_floor,
        "max_boost": float(max_boost),
        "observed_max_boost": float(np.max(class_boost)),
        "training_weight_min": float(np.min(weights)),
        "training_weight_max": float(np.max(weights)),
        "training_weight_mean": float(np.mean(weights)),
        "effective_training_rows": effective_rows,
        "zero_prediction_weighted_mse": float(np.average(
            y * y, weights=weights
        )),
    }
    return weights, summary


def context_relative_l2_weights(
        X, y, zero_context_loss_mix=0.40, zero_rms_relative=1e-8,
        rms_floor_relative=0.02):
    """Minimize context-relative L2 error without supplying block labels.

    Discrete contexts are formed only from the six primitive Kronecker deltas
    and four individual orbital roles already supplied to PySR.  The objective
    is a mixture of dimensionless group losses.  Numerically active context
    ``c`` contributes ``MSE_c / max(RMS_c, floor)**2``.  Numerical-zero
    contexts contribute ``MSE_c / context_RMS**2`` and share a separate
    mixture coefficient, preventing spurious support without dividing by zero.

    Only training targets define the context RMS scales.  No J/K/L label,
    assembled mask, pair sign, test target, or analytical expression is used.
    """
    if (
        isinstance(zero_context_loss_mix, (bool, np.bool_))
        or not np.isfinite(zero_context_loss_mix)
        or not 0.0 < float(zero_context_loss_mix) < 1.0
    ):
        raise ValueError(
            "zero_context_loss_mix must be finite and lie in (0,1)"
        )
    statistics = _full_index_context_statistics(
        X, y, zero_rms_relative=zero_rms_relative,
        rms_floor_relative=rms_floor_relative, global_scale_mode="context",
    )
    y = statistics["y"]
    inverse = statistics["inverse"]
    counts = statistics["counts"]
    unique_contexts = statistics["unique_contexts"]
    class_rms = statistics["class_rms"]
    class_relative_rms = statistics["class_relative_rms"]
    global_rms = statistics["global_rms"]
    absolute_floor = statistics["absolute_floor"]
    zero_threshold = statistics["zero_threshold"]
    active = statistics["active"]
    zero = statistics["zero"]

    class_coefficient = np.zeros(len(counts), dtype=float)
    weak_active = np.zeros(len(counts), dtype=bool)
    inverse_relative_variance = np.zeros(len(counts), dtype=float)
    if not np.any(active):
        # A genuinely all-zero target has no active/zero budget distinction.
        class_coefficient[:] = 1.0 / len(counts)
    else:
        active_mix = 1.0
        if np.any(zero):
            class_coefficient[zero] = (
                float(zero_context_loss_mix) / np.count_nonzero(zero)
            )
            active_mix -= float(zero_context_loss_mix)

        active_rms = class_rms[active]
        active_scale = np.maximum(
            class_relative_rms[active], float(rms_floor_relative)
        )
        relative_variance = active_scale * active_scale
        inverse_relative_variance[active] = 1.0 / relative_variance
        weak_active[active] = active_rms < absolute_floor
        class_coefficient[active] = (
            active_mix
            / (np.count_nonzero(active) * relative_variance)
        )

    raw_weights = (
        class_coefficient[inverse] / counts[inverse].astype(float)
    )
    weights = raw_weights / float(np.mean(raw_weights))
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("context-relative weighting produced invalid weights")
    effective_rows = float(
        np.sum(weights) ** 2 / np.sum(weights * weights)
    )
    positive_rms = class_rms[class_rms > 0.0]
    active_inverse_variance = inverse_relative_variance[active]
    coefficient_total = float(np.sum(class_coefficient))
    context_weight_sum = np.bincount(
        inverse, weights=weights, minlength=len(counts)
    )
    zero_candidate_loss_contribution = np.bincount(
        inverse, weights=weights * y * y, minlength=len(counts)
    ) / float(np.sum(weights))
    context_records = []
    for index, context_values in enumerate(unique_contexts):
        context_records.append({
            "context_index": int(index),
            "values": {
                name: int(value)
                for name, value in zip(
                    FULL_INDEX_WEIGHT_CONTEXT_NAMES, context_values
                )
            },
            "rows": int(counts[index]),
            "target_rms": float(class_rms[index]),
            "relative_target_rms": float(class_relative_rms[index]),
            "active": bool(active[index]),
            "numerical_zero": bool(zero[index]),
            "floor_capped": bool(weak_active[index]),
            "class_coefficient_before_row_normalization": float(
                class_coefficient[index]
            ),
            "normalized_row_weight": float(
                context_weight_sum[index] / counts[index]
            ),
            "normalized_row_weight_fraction": float(
                context_weight_sum[index] / np.sum(weights)
            ),
            "zero_candidate_weighted_mse_contribution": float(
                zero_candidate_loss_contribution[index]
            ),
        })
    summary = {
        "mode": "context_relative_l2",
        "source": (
            "training rows only; contexts use primitive deltas and individual "
            "orbital roles; training-target context RMS supplies relative L2 "
            "scales"
        ),
        "context_feature_names": list(FULL_INDEX_WEIGHT_CONTEXT_NAMES),
        "formula": (
            "dimensionless loss mixture: zero contexts use "
            "MSE/equal-context_RMS^2; "
            "active contexts use MSE/max(class_RMS,floor)^2; each group is "
            "averaged uniformly over its contexts"
        ),
        "contexts": int(len(counts)),
        "zero_contexts": int(np.count_nonzero(zero)),
        "active_contexts": int(np.count_nonzero(active)),
        "weak_active_contexts": int(np.count_nonzero(weak_active)),
        "global_target_rms": global_rms,
        "global_target_rms_averaging": "equal discrete contexts",
        "class_rms_min": float(np.min(class_rms)),
        "class_rms_min_positive": (
            float(np.min(positive_rms)) if len(positive_rms) else None
        ),
        "class_rms_max": float(np.max(class_rms)),
        "zero_context_loss_mix_requested": float(zero_context_loss_mix),
        "zero_context_coefficient_sum": float(np.sum(
            class_coefficient[zero]
        )),
        "active_context_coefficient_sum": float(np.sum(
            class_coefficient[active]
        )),
        "weak_active_context_coefficient_sum": float(np.sum(
            class_coefficient[weak_active]
        )),
        "zero_row_weight_fraction": (
            float(np.sum(class_coefficient[zero]) / coefficient_total)
            if coefficient_total else 0.0
        ),
        "active_row_weight_fraction": (
            float(np.sum(class_coefficient[active]) / coefficient_total)
            if coefficient_total else 0.0
        ),
        "zero_rms_relative": float(zero_rms_relative),
        "zero_rms_absolute": zero_threshold,
        "rms_floor_relative": float(rms_floor_relative),
        "rms_floor_absolute": absolute_floor,
        "active_inverse_relative_variance_min": (
            float(np.min(active_inverse_variance))
            if len(active_inverse_variance) else None
        ),
        "active_inverse_relative_variance_max": (
            float(np.max(active_inverse_variance))
            if len(active_inverse_variance) else None
        ),
        "training_weight_min": float(np.min(weights)),
        "training_weight_max": float(np.max(weights)),
        "training_weight_mean": float(np.mean(weights)),
        "effective_training_rows": effective_rows,
        "zero_prediction_weighted_mse": float(np.average(
            y * y, weights=weights
        )),
        "context_records": context_records,
    }
    return weights, summary


def aggregate_ordered_weights_by_symmetry(
        ordered_weights, metadata, n_geometry):
    """Sum ordered-row weights over each fitted symmetry representative."""
    ordered_weights = np.asarray(ordered_weights, dtype=float)
    groups = metadata.get("symmetry_groups")
    if not metadata.get("symmetry_reduced", False) or groups is None:
        if ordered_weights.ndim != 1:
            raise ValueError("ordered_weights must be one-dimensional")
        return ordered_weights / float(np.mean(ordered_weights))
    if not isinstance(n_geometry, (int, np.integer)) or int(n_geometry) <= 0:
        raise ValueError("n_geometry must be a positive integer")
    n_geometry = int(n_geometry)
    ordered_indices = np.asarray(metadata["ordered_index_table"], dtype=int)
    representatives = np.asarray(metadata["index_table"], dtype=int)
    norb = int(np.max(ordered_indices)) + 1
    expected = n_geometry * len(ordered_indices)
    if ordered_weights.shape != (expected,):
        raise ValueError(
            f"ordered_weights has shape {ordered_weights.shape}; expected "
            f"{(expected,)}"
        )
    if len(groups) != len(representatives):
        raise ValueError("symmetry group count does not match representatives")

    ordered = ordered_weights.reshape(n_geometry, len(ordered_indices))
    reduced = np.empty((n_geometry, len(groups)), dtype=float)
    shape = (norb, norb, norb, norb)
    for group_index, group in enumerate(groups):
        positions = np.ravel_multi_index(
            np.asarray(group, dtype=int).T, shape
        )
        reduced[:, group_index] = np.sum(ordered[:, positions], axis=1)
    reduced = reduced.reshape(-1)
    if not np.all(np.isfinite(reduced)) or np.any(reduced <= 0.0):
        raise ValueError("aggregated symmetry weights must be finite and > 0")
    return reduced / float(np.mean(reduced))


def _array_metrics(prediction, target, weights=None):
    prediction = np.asarray(prediction, dtype=float)
    target = np.asarray(target, dtype=float)
    if prediction.shape != target.shape or prediction.ndim != 1:
        raise ValueError("prediction and target must be equal-length 1-D arrays")
    if weights is None:
        weights = np.ones(len(target), dtype=float)
    else:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != target.shape or np.any(weights < 0.0):
            raise ValueError("weights must be nonnegative and match target")
    norm = float(np.sum(weights))
    if norm <= 0.0:
        raise ValueError("metric weights must have positive total mass")
    error = prediction - target
    mae = float(np.sum(weights * np.abs(error)) / norm)
    rmse = float(np.sqrt(np.sum(weights * error * error) / norm))
    target_rms = float(np.sqrt(np.sum(weights * target * target) / norm))
    return {
        "mae": mae,
        "rmse": rmse,
        "max_abs_error": float(np.max(np.abs(error))),
        "target_rms": target_rms,
        "normalized_rmse": rmse / max(target_rms, 1e-15),
    }


def _metric_bundle(prediction, target, signatures, rows):
    rows = np.asarray(rows, dtype=int)
    selected_signatures = np.asarray(signatures)[rows]
    weights = topology_balanced_weights(selected_signatures)
    result = {
        "unweighted": _array_metrics(prediction[rows], target[rows]),
        "topology_balanced": _array_metrics(
            prediction[rows], target[rows], weights=weights
        ),
        "by_equality_signature": {},
    }
    for signature in sorted(set(selected_signatures)):
        local = rows[selected_signatures == signature]
        result["by_equality_signature"][signature] = _array_metrics(
            prediction[local], target[local]
        )
    return result


def _topology_support_audit(
        prediction, target, signatures, rows, tolerance=1e-8):
    rows = np.asarray(rows, dtype=int)
    signatures = np.asarray(signatures, dtype=str)
    records = {}
    target_active = []
    predicted_active = []
    for signature in sorted(set(signatures[rows])):
        selected = rows[signatures[rows] == signature]
        target_max = float(np.max(np.abs(target[selected])))
        prediction_max = float(np.max(np.abs(prediction[selected])))
        is_target_active = target_max > tolerance
        is_predicted_active = prediction_max > tolerance
        target_active.append(is_target_active)
        predicted_active.append(is_predicted_active)
        records[signature] = {
            "rows": int(len(selected)),
            "target_rms": float(np.sqrt(np.mean(target[selected] ** 2))),
            "target_max_abs": target_max,
            "prediction_rms": float(
                np.sqrt(np.mean(prediction[selected] ** 2))
            ),
            "prediction_max_abs": prediction_max,
            "target_active": bool(is_target_active),
            "predicted_active": bool(is_predicted_active),
            "metrics": _array_metrics(prediction[selected], target[selected]),
        }
    truth = np.asarray(target_active, dtype=bool)
    found = np.asarray(predicted_active, dtype=bool)
    true_positive = int(np.count_nonzero(truth & found))
    false_positive = int(np.count_nonzero(~truth & found))
    false_negative = int(np.count_nonzero(truth & ~found))
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    return {
        "tolerance": float(tolerance),
        "patterns": records,
        "support": {
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(
                2.0 * precision * recall / max(precision + recall, 1e-15)
            ),
        },
    }


def scatter_full_index_predictions(
        prediction, metadata, n_geometry, norb, fill_value=0.0):
    """Expand representative predictions or scatter legacy ordered rows."""
    prediction = np.asarray(prediction, dtype=float)
    geometry = np.asarray(metadata["geometry_index"], dtype=int)
    tensor_index = np.asarray(metadata["tensor_index"], dtype=int)
    if prediction.shape != (len(geometry),):
        raise ValueError("prediction length does not match row metadata")
    groups = metadata.get("symmetry_groups")
    if metadata.get("symmetry_reduced", False) and groups is not None:
        group_index = np.asarray(metadata["symmetry_group_index"], dtype=int)
        if group_index.shape != geometry.shape:
            raise ValueError("symmetry group metadata does not match row count")
        unique = np.full(
            (int(n_geometry), len(groups)), float(fill_value), dtype=float
        )
        unique[geometry, group_index] = prediction
        return expand_unique_predictions(unique, int(norb), groups)

    tensor = np.full(
        (n_geometry, norb, norb, norb, norb), float(fill_value), dtype=float
    )
    tensor[
        geometry,
        tensor_index[:, 0], tensor_index[:, 1],
        tensor_index[:, 2], tensor_index[:, 3],
    ] = prediction
    return tensor


def expand_full_index_row_values(values, metadata, n_geometry, norb):
    """Return geometry-major values for every ordered tensor tuple."""
    return scatter_full_index_predictions(
        values, metadata, n_geometry, norb, fill_value=np.nan
    ).reshape(-1)


def ordered_full_index_row_metadata(n_geometry, norb):
    """Return geometry and equality labels matching a flattened full tensor."""
    indices = _full_index_table(norb)
    signatures = np.asarray(
        [equality_signature(index) for index in indices], dtype="<U4"
    )
    return {
        "geometry_index": np.repeat(np.arange(int(n_geometry)), len(indices)),
        "equality_signature": np.tile(signatures, int(n_geometry)),
        "index_table": indices,
    }


def reconstruct_full_gamma(prediction, metadata, n_data):
    """Reconstruct Gamma entirely from predicted full-index cumulant rows."""
    n_data = np.asarray(n_data, dtype=float)
    n_geometry, norb = n_data.shape
    delta_prediction = scatter_full_index_predictions(
        prediction, metadata, n_geometry, norb, fill_value=np.nan
    )
    if not np.all(np.isfinite(delta_prediction)):
        raise ValueError(
            "full-index predictions must cover every tensor slot with a "
            "finite value"
        )
    gamma_prediction = hf_rdm2(n_data) + 2.0 * delta_prediction
    if gamma_prediction.shape != (n_geometry, norb, norb, norb, norb):
        raise AssertionError("full-index reconstruction produced the wrong shape")
    return delta_prediction, gamma_prediction


def _p_matrix_diagnostics(D, tolerance):
    """Return per-geometry positivity diagnostics for pair-normalized D."""
    D = np.asarray(D, dtype=float)
    if D.ndim != 5 or len(set(D.shape[1:])) != 1:
        raise ValueError(
            "D must have shape (n_geometry,norb,norb,norb,norb)"
        )
    n_geometry, norb = D.shape[:2]
    matrices = D.transpose(0, 1, 3, 2, 4).reshape(
        n_geometry, norb * norb, norb * norb
    )
    antihermiticity = np.max(
        np.abs(matrices - matrices.swapaxes(1, 2)), axis=(1, 2)
    )
    hermitian = 0.5 * (matrices + matrices.swapaxes(1, 2))
    minimum_eigenvalue = np.linalg.eigvalsh(hermitian)[:, 0]
    return {
        "minimum_eigenvalue": minimum_eigenvalue,
        "maximum_antihermiticity": antihermiticity,
        "positive": (
            (minimum_eigenvalue >= -float(tolerance))
            & (antihermiticity <= float(tolerance))
        ),
    }


def _tensor_diagnostic_series(
        gamma_prediction, gamma_target, n_data, positivity_tolerance):
    """Compute the per-geometry arrays used by every tensor diagnostic plot."""
    gamma_prediction = np.asarray(gamma_prediction, dtype=float)
    gamma_target = np.asarray(gamma_target, dtype=float)
    n_data = np.asarray(n_data, dtype=float)
    if gamma_prediction.shape != gamma_target.shape:
        raise ValueError("predicted and target Gamma tensors must have equal shape")
    if gamma_prediction.ndim != 5 or len(set(gamma_prediction.shape[1:])) != 1:
        raise ValueError(
            "Gamma tensors must have shape "
            "(n_geometry,norb,norb,norb,norb)"
        )
    if n_data.shape != gamma_prediction.shape[:2]:
        raise ValueError(
            "occupations must have shape (n_geometry,norb) matching Gamma"
        )

    D = 0.5 * gamma_prediction
    D_target = 0.5 * gamma_target
    electron_counts = np.asarray(n_data, dtype=float).sum(axis=1)
    trace_target = 0.5 * electron_counts * (electron_counts - 1.0)
    trace = np.einsum("giijj->g", D)
    target_trace = np.einsum("giijj->g", D_target)
    contraction = np.einsum("gpqrr->gpq", D)
    target_contraction = np.einsum("gpqrr->gpq", D_target)
    n = 0.5 * n_data
    contraction_target = (
        (electron_counts[:, None, None] - 1.0)
        * n[:, :, None]
        * np.eye(n.shape[1])[None, :, :]
    )
    hf = hf_rdm2(n_data)
    delta_prediction = 0.5 * (gamma_prediction - hf)
    delta_target = 0.5 * (gamma_target - hf)

    pair_swap_error = np.max(np.abs(
        gamma_prediction - gamma_prediction.transpose(0, 2, 1, 4, 3)
    ), axis=(1, 2, 3, 4))
    pair_exchange_error = np.max(np.abs(
        gamma_prediction - gamma_prediction.transpose(0, 3, 4, 1, 2)
    ), axis=(1, 2, 3, 4))

    from synof.block_diagnostics import block_positivity_diagnostics

    return {
        "electron_count": electron_counts,
        "trace": {
            "target": trace_target,
            "prediction": trace,
            "fci": target_trace,
            "prediction_abs_error": np.abs(trace - trace_target),
            "fci_abs_error": np.abs(target_trace - trace_target),
        },
        "contraction": {
            "prediction_max_abs_error": np.max(
                np.abs(contraction - contraction_target), axis=(1, 2)
            ),
            "fci_max_abs_error": np.max(
                np.abs(target_contraction - contraction_target), axis=(1, 2)
            ),
        },
        "frobenius": {
            "gamma": np.sqrt(np.sum(
                (gamma_prediction - gamma_target) ** 2,
                axis=(1, 2, 3, 4),
            )),
            "delta": np.sqrt(np.sum(
                (delta_prediction - delta_target) ** 2,
                axis=(1, 2, 3, 4),
            )),
        },
        "symmetry": {
            "pair_swap_max_abs": pair_swap_error,
            "pair_exchange_max_abs": pair_exchange_error,
        },
        "p_positivity": {
            "prediction": _p_matrix_diagnostics(D, positivity_tolerance),
            "fci": _p_matrix_diagnostics(D_target, positivity_tolerance),
        },
        "block_positivity": {
            "prediction": block_positivity_diagnostics(
                D, positivity_tolerance
            ),
            "fci": block_positivity_diagnostics(
                D_target, positivity_tolerance
            ),
        },
        "delta_prediction": delta_prediction,
        "delta_target": delta_target,
    }


def _block_positivity_summary(diagnostics):
    return {
        "J_entrywise_failures": int(np.count_nonzero(
            ~diagnostics["J_entrywise_positive"]
        )),
        "J_worst_element": float(np.min(diagnostics["J_min_element"])),
        "JK_sector_failures": int(np.count_nonzero(
            ~diagnostics["JK_sector_positive"]
        )),
        "JK_worst_min_eigenvalue": float(np.min(
            diagnostics["JK_sector_min_eig"]
        )),
        "L_failures": int(np.count_nonzero(
            ~diagnostics["L_positive"]
        )),
        "L_worst_min_eigenvalue": float(np.min(
            diagnostics["L_min_eig"]
        )),
        "all_physical_block_failures": int(np.count_nonzero(
            ~diagnostics["physical_blocks_positive"]
        )),
        "standalone_J_worst_min_eigenvalue_diagnostic_only": float(np.min(
            diagnostics["standalone_J_min_eig"]
        )),
        "standalone_K_worst_min_eigenvalue_diagnostic_only": float(np.min(
            diagnostics["standalone_K_min_eig"]
        )),
    }


def _tensor_diagnostic_summary(
        series, constraint_tolerance, positivity_tolerance):
    trace_error = series["trace"]["prediction_abs_error"]
    contraction_error = series["contraction"][
        "prediction_max_abs_error"
    ]
    p_prediction = series["p_positivity"]["prediction"]
    p_fci = series["p_positivity"]["fci"]
    gamma_frobenius = series["frobenius"]["gamma"]
    delta_frobenius = series["frobenius"]["delta"]
    return {
        "pair_normalized_trace": {
            "normalization": "N(N-1)/2",
            "max_abs_error": float(np.max(trace_error)),
            "mean_abs_error": float(np.mean(trace_error)),
            "failures": int(np.count_nonzero(
                trace_error > float(constraint_tolerance)
            )),
        },
        "pair_normalized_contraction": {
            "max_abs_error": float(np.max(contraction_error)),
            "failures": int(np.count_nonzero(
                contraction_error > float(constraint_tolerance)
            )),
        },
        "tensor_symmetry": {
            "passed": bool(
                np.max(series["symmetry"]["pair_swap_max_abs"])
                <= float(constraint_tolerance)
                and np.max(series["symmetry"]["pair_exchange_max_abs"])
                <= float(constraint_tolerance)
            ),
            "pair_swap_max_abs": float(np.max(
                series["symmetry"]["pair_swap_max_abs"]
            )),
            "pair_exchange_max_abs": float(np.max(
                series["symmetry"]["pair_exchange_max_abs"]
            )),
        },
        "gamma_frobenius": {
            "mean": float(np.mean(gamma_frobenius)),
            "max": float(np.max(gamma_frobenius)),
        },
        "delta_frobenius": {
            "mean": float(np.mean(delta_frobenius)),
            "max": float(np.max(delta_frobenius)),
        },
        "target_pair_normalized_trace_max_abs_error": float(np.max(
            series["trace"]["fci_abs_error"]
        )),
        "target_pair_normalized_contraction_max_abs_error": float(np.max(
            series["contraction"]["fci_max_abs_error"]
        )),
        "P_positivity": {
            "tolerance": float(positivity_tolerance),
            "prediction": {
                "failures": int(np.count_nonzero(~p_prediction["positive"])),
                "worst_min_eigenvalue": float(np.min(
                    p_prediction["minimum_eigenvalue"]
                )),
                "worst_antihermiticity": float(np.max(
                    p_prediction["maximum_antihermiticity"]
                )),
            },
            "fci": {
                "failures": int(np.count_nonzero(~p_fci["positive"])),
                "worst_min_eigenvalue": float(np.min(
                    p_fci["minimum_eigenvalue"]
                )),
                "worst_antihermiticity": float(np.max(
                    p_fci["maximum_antihermiticity"]
                )),
            },
        },
        "physical_JKL_block_positivity": {
            "tolerance": float(positivity_tolerance),
            "prediction": _block_positivity_summary(
                series["block_positivity"]["prediction"]
            ),
            "fci": _block_positivity_summary(
                series["block_positivity"]["fci"]
            ),
        },
    }


def _tensor_diagnostics(
        gamma_prediction, gamma_target, n_data, tolerance,
        positivity_tolerance=None):
    if positivity_tolerance is None:
        positivity_tolerance = tolerance
    series = _tensor_diagnostic_series(
        gamma_prediction, gamma_target, n_data, positivity_tolerance
    )
    return _tensor_diagnostic_summary(
        series, tolerance, positivity_tolerance
    )


def _prediction_symmetry_audit(prediction, metadata, n_geometry, norb):
    tensor = scatter_full_index_predictions(
        prediction, metadata, n_geometry, norb, fill_value=0.0
    )
    enforced = bool(metadata.get("symmetry_reduced", False))
    return {
        "simultaneous_pair_swap_max_abs": float(np.max(np.abs(
            tensor - tensor.transpose(0, 2, 1, 4, 3)
        ))),
        "pair_exchange_max_abs": float(np.max(np.abs(
            tensor - tensor.transpose(0, 3, 4, 1, 2)
        ))),
        "policy": (
            "one learned representative was copied to every exact 2-RDM "
            "symmetry-equivalent slot"
            if enforced else
            "legacy ordered rows were predicted independently"
        ),
        "enforced_by_reconstruction": enforced,
    }


def _raw_expression_symmetry_audit(
        expression, n_data, orbital_roles):
    """Test whether the scalar expression itself learned tensor symmetry."""
    n_data = np.asarray(n_data, dtype=float)
    roles = np.asarray(orbital_roles, dtype=float)
    n_geometry, norb = n_data.shape
    indices = _full_index_table(norb)
    X = build_full_index_features(0.5 * n_data, roles, indices)
    tensor = evaluate_index_expression(
        expression, X, FULL_INDEX_FEATURE_NAMES
    ).reshape(n_geometry, norb, norb, norb, norb)
    return {
        "simultaneous_pair_swap_max_abs": float(np.max(np.abs(
            tensor - tensor.transpose(0, 2, 1, 4, 3)
        ))),
        "pair_exchange_max_abs": float(np.max(np.abs(
            tensor - tensor.transpose(0, 3, 4, 1, 2)
        ))),
        "policy": (
            "the frozen expression was evaluated independently on every "
            "ordered tuple before symmetry copying"
        ),
    }


def _permutation_equivariance_audit(
        expression, n_data, orbital_roles, metadata, geometry_indices):
    n_data = np.asarray(n_data, dtype=float)
    roles = np.asarray(orbital_roles, dtype=float)
    selected_geometries = np.asarray(geometry_indices, dtype=int)
    indices = np.asarray(metadata["index_table"], dtype=int)
    norb = n_data.shape[1]
    max_permutations = math.factorial(norb) if norb <= 6 else 120
    permutation_rows = list(islice(permutations(range(norb)), max_permutations))

    original_X = build_full_index_features(0.5 * n_data, roles, indices)
    original = evaluate_index_expression(
        expression, original_X, FULL_INDEX_FEATURE_NAMES
    )
    original_tensor = scatter_full_index_predictions(
        original, metadata, len(n_data), norb, fill_value=0.0
    )
    maximum = 0.0
    for permutation in permutation_rows:
        order = np.asarray(permutation, dtype=int)
        permuted_X = build_full_index_features(
            0.5 * n_data[selected_geometries][:, order], roles[order], indices
        )
        permuted_prediction = evaluate_index_expression(
            expression, permuted_X, FULL_INDEX_FEATURE_NAMES
        )
        local_metadata = dict(metadata)
        local_metadata["geometry_index"] = np.repeat(
            np.arange(len(selected_geometries), dtype=int), len(indices)
        )
        local_metadata["tensor_index"] = np.tile(
            indices, (len(selected_geometries), 1)
        )
        local_metadata["symmetry_group_index"] = np.tile(
            np.arange(len(indices), dtype=int), len(selected_geometries)
        )
        permuted_tensor = scatter_full_index_predictions(
            permuted_prediction, local_metadata, len(selected_geometries), norb,
            fill_value=np.nan,
        )
        expected = original_tensor[selected_geometries]
        for axis in range(1, 5):
            expected = np.take(expected, order, axis=axis)
        maximum = max(
            maximum,
            float(np.max(np.abs(permuted_tensor - expected))),
        )
    return {
        "permutations_tested": int(len(permutation_rows)),
        "exhaustive": bool(norb <= 6),
        "max_abs_error": float(maximum),
    }


def _symbolic_difference(expression, reference):
    symbols = {name: sp.Symbol(name) for name in FULL_INDEX_FEATURE_NAMES}
    try:
        difference = sp.simplify(
            sp.sympify(str(expression), locals=symbols)
            - sp.sympify(str(reference), locals=symbols)
        )
        text = str(difference)
        return {
            "unconstrained_symbolic_equal": bool(difference == 0),
            "simplified_difference": text[:4000],
            "truncated": len(text) > 4000,
        }
    except Exception as exc:
        return {
            "unconstrained_symbolic_equal": False,
            "simplification_error": f"{type(exc).__name__}: {exc}",
        }


def _postfit_reference_certification(
        expression, X, y, metadata, rows, orbital_roles, seed):
    """Consult the known two-electron law after ``expression`` is frozen."""
    reference = evaluate_index_expression(
        TWO_ELECTRON_FULL_REFERENCE, X, FULL_INDEX_FEATURE_NAMES
    )
    signed_amplitude_reference = evaluate_index_expression(
        TWO_ELECTRON_SIGNED_AMPLITUDE_REFERENCE,
        X, FULL_INDEX_FEATURE_NAMES,
    )
    learned = evaluate_index_expression(
        expression, X, FULL_INDEX_FEATURE_NAMES
    )
    norb = len(orbital_roles)
    rng = np.random.default_rng(int(seed) + 104729)
    synthetic_n = rng.uniform(0.02, 0.98, size=(128, norb))
    # Test every ordered tuple here.  Restricting this stress test to canonical
    # representatives could hide an orientation-dependent learned expression.
    indices = _full_index_table(norb)
    synthetic_X = build_full_index_features(
        synthetic_n, orbital_roles, indices
    )
    synthetic_reference = evaluate_index_expression(
        TWO_ELECTRON_FULL_REFERENCE, synthetic_X,
        FULL_INDEX_FEATURE_NAMES
    )
    synthetic_learned = evaluate_index_expression(
        expression, synthetic_X, FULL_INDEX_FEATURE_NAMES
    )
    return {
        "timing_policy": (
            "the analytical law was evaluated only after the PySR expression "
            "was selected and frozen"
        ),
        "applicable": True,
        "reference_expression": TWO_ELECTRON_FULL_REFERENCE,
        "signed_amplitude_reference_expression": (
            TWO_ELECTRON_SIGNED_AMPLITUDE_REFERENCE
        ),
        "reference_reparameterization_max_abs_error": float(np.max(np.abs(
            reference - signed_amplitude_reference
        ))),
        "equivalent_explicit_diagonal_expression": (
            TWO_ELECTRON_EXPLICIT_FULL_REFERENCE
        ),
        "physical_target_vs_reference": _metric_bundle(
            reference, y, metadata["equality_signature"], rows["full"]
        ),
        "learned_vs_reference": {
            split_name: _array_metrics(
                learned[split_rows], reference[split_rows]
            )
            for split_name, split_rows in rows.items()
        },
        "synthetic_independent_occupations": {
            "physical": False,
            "purpose": (
                "post-fit algebraic stress test away from the H2 sum(n)=1 "
                "manifold; it is not training data or a physical RDM set"
            ),
            "samples": int(len(synthetic_n)),
            "metrics": _array_metrics(
                synthetic_learned, synthetic_reference
            ),
        },
        "symbolic_comparison": _symbolic_difference(
            expression, TWO_ELECTRON_FULL_REFERENCE
        ),
        "topology_interpretation_added_postfit": (
            POSTFIT_TOPOLOGY_INTERPRETATION
        ),
    }


def _conditional_postfit_reference_certification(
        expression, X, y, metadata, rows, orbital_roles, seed, n_data):
    """Apply the analytical benchmark only to its two-electron domain."""
    electron_count, _ = infer_constant_electron_count(n_data)
    if electron_count != 2:
        return {
            "applicable": False,
            "reason": (
                "the available analytical benchmark is a two-electron law; "
                f"the loaded dataset has N={electron_count}"
            ),
        }
    return _postfit_reference_certification(
        expression, X, y, metadata, rows, orbital_roles, seed
    )


def _sqrt_delta_dependency_audit(expression):
    """Report any square root whose argument depends on a delta feature."""
    symbols = {name: sp.Symbol(name) for name in FULL_INDEX_FEATURE_NAMES}
    delta_symbols = {
        symbols[name] for name in FULL_INDEX_FEATURE_NAMES[
            FULL_INDEX_DELTA_COLUMNS
        ]
    }
    try:
        parsed = sp.sympify(str(expression), locals=symbols)
    except Exception as exc:
        return {
            "passed": False,
            "violations": [],
            "parse_error": f"{type(exc).__name__}: {exc}",
        }
    violations = []
    for node in sp.preorder_traversal(parsed):
        if not isinstance(node, sp.Pow):
            continue
        exponent = node.exp
        is_square_root = bool(
            exponent == sp.Rational(1, 2)
            or (
                getattr(exponent, "is_Float", False)
                and abs(float(exponent) - 0.5) <= 1e-14
            )
        )
        if is_square_root and node.base.free_symbols.intersection(delta_symbols):
            violations.append(str(node))
    return {
        "passed": not violations,
        "violations": sorted(set(violations)),
    }


def _effective_pysr_settings():
    settings = _get_pysr_settings()
    overrides = {
        "model_selection": str(getattr(
            cfg, "FULL_INDEX_MODEL_SELECTION", "accuracy"
        )),
        "elementwise_loss": str(getattr(
            cfg, "FULL_INDEX_ELEMENTWISE_LOSS", "L2DistLoss()"
        )),
        "early_stop_condition": getattr(
            cfg, "FULL_INDEX_EARLY_STOP_CONDITION", None
        ),
        "warmup_maxsize_by": float(getattr(
            cfg, "FULL_INDEX_WARMUP_MAXSIZE_BY",
            settings["warmup_maxsize_by"],
        )),
        "complexity_of_constants": getattr(
            cfg, "FULL_INDEX_COMPLEXITY_OF_CONSTANTS",
            settings.get("complexity_of_constants"),
        ),
        "random_state": getattr(
            cfg, "FULL_INDEX_RANDOM_STATE", settings["random_state"]
        ),
        "batching": getattr(
            cfg, "FULL_INDEX_BATCHING", settings["batching"]
        ),
        "batch_size": getattr(
            cfg, "FULL_INDEX_BATCH_SIZE", settings["batch_size"]
        ),
    }
    settings.update(overrides)
    settings["maxsize"] = int(getattr(cfg, "FULL_INDEX_MAXSIZE", 40))
    settings["binary_operators"] = list(getattr(
        cfg, "FULL_INDEX_BINARY_OPERATORS", ["+", "-", "*"]
    ))
    settings["unary_operators"] = list(getattr(
        cfg, "FULL_INDEX_UNARY_OPERATORS", ["sqrt"]
    ))
    if settings["maxsize"] < 1:
        raise ValueError(
            "FULL_INDEX_MAXSIZE must be a positive integer"
        )
    if not 0.0 <= settings["warmup_maxsize_by"] <= 1.0:
        raise ValueError(
            "FULL_INDEX_WARMUP_MAXSIZE_BY must lie in [0,1]"
        )
    constant_complexity = settings.get("complexity_of_constants")
    if constant_complexity is not None and (
        isinstance(constant_complexity, (bool, np.bool_))
        or not isinstance(
            constant_complexity,
            (int, float, np.integer, np.floating),
        )
        or not np.isfinite(constant_complexity)
        or constant_complexity <= 0
    ):
        raise ValueError(
            "FULL_INDEX_COMPLEXITY_OF_CONSTANTS must be None or a finite "
            "number > 0"
        )
    if constant_complexity is not None:
        settings["complexity_of_constants"] = float(constant_complexity)
        overrides["complexity_of_constants"] = float(constant_complexity)
    random_state = settings.get("random_state")
    if random_state is not None:
        if (
            isinstance(random_state, (bool, np.bool_))
            or not isinstance(random_state, (int, np.integer))
        ):
            raise TypeError(
                "FULL_INDEX_RANDOM_STATE must be None or an integer"
            )
        settings["random_state"] = int(random_state)
        overrides["random_state"] = int(random_state)
    if not isinstance(settings["batching"], (bool, np.bool_)):
        raise TypeError("FULL_INDEX_BATCHING must be a boolean")
    settings["batching"] = bool(settings["batching"])
    overrides["batching"] = bool(settings["batching"])
    if (
        isinstance(settings["batch_size"], (bool, np.bool_))
        or not isinstance(settings["batch_size"], (int, np.integer))
        or int(settings["batch_size"]) <= 0
    ):
        raise ValueError("FULL_INDEX_BATCH_SIZE must be a positive integer")
    settings["batch_size"] = int(settings["batch_size"])
    overrides["batch_size"] = int(settings["batch_size"])
    if settings["select_k_features"] is not None:
        raise ValueError(
            "SELECT_K_FEATURES must be None for full rediscovery; automatic "
            "feature removal could discard a required primitive input."
        )
    if "sqrt" not in settings["unary_operators"]:
        raise ValueError("FULL_INDEX_UNARY_OPERATORS must include 'sqrt'")
    required_binary = {"+", "-", "*"}
    if not required_binary.issubset(settings["binary_operators"]):
        raise ValueError(
            "FULL_INDEX_BINARY_OPERATORS must include '+', '-', and '*'"
        )
    return settings, overrides


def _write_results(outdir, payload):
    os.makedirs(outdir, exist_ok=True)
    json_path = os.path.join(outdir, "full_index_cumulant_results.json")
    temporary = f"{json_path}.tmp"
    with open(temporary, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
    os.replace(temporary, json_path)

    equation_path = os.path.join(outdir, "full_index_cumulant_equation.log")
    with open(equation_path, "w") as handle:
        handle.write(f"status = {payload['status']}\n")
        handle.write(
            "PySR_settings_source = "
            f"{payload.get('pysr_settings_source', 'config.py + FULL_INDEX_*')}\n"
        )
        if payload.get("feature_names"):
            handle.write(
                "PySR_features = "
                f"{','.join(payload['feature_names'])}\n"
            )
        weighting = payload.get("weighting", {})
        if weighting:
            handle.write(
                f"training_objective = {weighting.get('mode')}\n"
                "PySR_fit_weights_supplied = "
                f"{weighting.get('pysr_fit_weights_supplied')}\n"
            )
        for key, value in payload.get("pysr_settings", {}).items():
            handle.write(f"PySR[{key}] = {value}\n")
        sqrt_delta_policy = payload.get("sqrt_delta_search_policy")
        if sqrt_delta_policy is not None:
            handle.write(
                "sqrt_delta_search_policy = "
                f"{sqrt_delta_policy.get('policy')}\n"
            )
        result = payload.get("expression")
        if result is not None:
            handle.write(
                f"Delta_full_index_raw = {result['raw']['expression']}\n"
            )
            handle.write(
                f"Delta_full_index_clean = {result['clean']['expression']}\n"
            )
            symmetry = payload.get("symmetry_reduction", {})
            if symmetry.get("enabled", False):
                handle.write(
                    "Delta_reconstruction = evaluate one lexicographic "
                    "symmetry representative and copy to "
                    "(i,j,k,l),(j,i,l,k),(k,l,i,j),(l,k,j,i)\n"
                )
            for variant in ("raw", "clean"):
                metric_scope = (
                    "test" if "test" in result[variant] else "full"
                )
                metrics = result[variant][metric_scope]["unweighted"]
                handle.write(
                    f"{variant}_{metric_scope}_mae = {metrics['mae']}\n"
                    f"{variant}_{metric_scope}_normalized_rmse = "
                    f"{metrics['normalized_rmse']}\n"
                    f"{variant}_{metric_scope}_max_abs_error = "
                    f"{metrics['max_abs_error']}\n"
                )
                independent = result[variant].get(
                    "independent_expression_metrics", {}
                ).get(metric_scope, {}).get("unweighted")
                if independent is not None:
                    handle.write(
                        f"{variant}_independent_ordered_{metric_scope}_mae = "
                        f"{independent['mae']}\n"
                        f"{variant}_independent_ordered_{metric_scope}_"
                        "max_abs_error = "
                        f"{independent['max_abs_error']}\n"
                    )
                copied = result[variant].get(
                    "copied_reconstruction_metrics", {}
                ).get(metric_scope, {}).get("unweighted")
                if copied is not None:
                    handle.write(
                        f"{variant}_copied_reconstruction_{metric_scope}_mae = "
                        f"{copied['mae']}\n"
                        f"{variant}_copied_reconstruction_{metric_scope}_"
                        "max_abs_error = "
                        f"{copied['max_abs_error']}\n"
                    )
                diagonal_metrics = result[variant][metric_scope][
                    "by_equality_signature"
                ].get("0000")
                if diagonal_metrics is not None:
                    handle.write(
                        f"{variant}_{metric_scope}_all_equal_mae = "
                        f"{diagonal_metrics['mae']}\n"
                        f"{variant}_{metric_scope}_all_equal_normalized_rmse = "
                        f"{diagonal_metrics['normalized_rmse']}\n"
                        f"{variant}_{metric_scope}_all_equal_max_abs_error = "
                        f"{diagonal_metrics['max_abs_error']}\n"
                    )
                postprocessing = payload.get("postprocessing") or {}
                energy = postprocessing.get(variant, {}).get("energy", {})
                if "mean_absolute_error_hartree" in energy:
                    handle.write(
                        f"{variant}_mean_energy_abs_error_hartree = "
                        f"{energy['mean_absolute_error_hartree']}\n"
                        f"{variant}_max_energy_abs_error_hartree = "
                        f"{energy['max_absolute_error_hartree']}\n"
                    )
                plots = postprocessing.get(variant, {}).get("plots", {})
                for plot_name, plot_path in plots.items():
                    handle.write(
                        f"{variant}_{plot_name}_plot = {plot_path}\n"
                    )
                directories = postprocessing.get(variant, {}).get(
                    "plot_directories", {}
                )
                for directory_name, record in directories.items():
                    handle.write(
                        f"{variant}_{directory_name}_directory = "
                        f"{record['path']}\n"
                        f"{variant}_{directory_name}_plot_count = "
                        f"{record['plots']}\n"
                    )
                diagnostic_files = postprocessing.get(variant, {}).get(
                    "diagnostic_files", {}
                )
                for diagnostic_name, diagnostic_path in (
                        diagnostic_files.items()):
                    handle.write(
                        f"{variant}_{diagnostic_name}_file = "
                        f"{diagnostic_path}\n"
                    )
        partial = payload.get("partial_expression")
        if partial is not None:
            handle.write(f"Delta_full_index_partial = {partial}\n")

    timing_path = os.path.join(outdir, "full_index_cumulant_timing.log")
    with open(timing_path, "w") as handle:
        handle.write(f"status = {payload['status']}\n")
        handle.write(f"started_at_utc = {payload.get('started_at_utc')}\n")
        handle.write(f"finished_at_utc = {payload.get('finished_at_utc')}\n")
        handle.write(f"elapsed_seconds = {payload.get('elapsed_seconds')}\n")
    return json_path, equation_path, timing_path


def _save_pareto_front(model, outdir, run_directory):
    pareto_path = os.path.join(outdir, "pysr_pareto.csv")
    records = []
    try:
        equations = model.equations_
        if isinstance(equations, list):
            equations = equations[0]
        equations.to_csv(pareto_path, index=False)
        for _, row in equations.iterrows():
            record = {}
            for key in (
                "complexity", "loss", "score", "equation", "sympy_format"
            ):
                if key in row:
                    value = row[key]
                    if key in {"complexity"}:
                        value = int(value)
                    elif key in {"loss", "score"}:
                        value = _json_number(value)
                    else:
                        value = str(value)
                    record[key] = value
            records.append(record)
    except Exception:
        pareto_path = None

    hall_path = os.path.join(outdir, "pysr_hall_of_fame.csv")
    source = (
        os.path.join(run_directory, "hall_of_fame.csv")
        if run_directory is not None else None
    )
    if source is not None and not os.path.isfile(source):
        backup = f"{source}.bak"
        source = backup if os.path.isfile(backup) else None
    if source is not None:
        shutil.copy2(source, hall_path)
    else:
        hall_path = None
    return pareto_path, hall_path, records


def _model_run_directory(model):
    if model is None:
        return None
    output_directory = getattr(model, "output_directory_", None)
    run_id = getattr(model, "run_id_", None)
    if output_directory is None or run_id is None:
        return None
    return os.path.join(str(output_directory), str(run_id))


def _best_model_record(model):
    row = model.get_best()
    raw = str(row["sympy_format"] if "sympy_format" in row else row["equation"])
    record = {
        "raw": raw,
        "backend_equation": str(row["equation"]),
    }
    for key in ("complexity", "loss", "score"):
        if key in row:
            record[key] = (
                int(row[key]) if key == "complexity"
                else _json_number(row[key])
            )
    return record


def _plot_topology_predictions(
        prediction, target, signatures, rows, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = np.asarray(rows, dtype=int)
    signatures = np.asarray(signatures, dtype=str)
    labels = sorted(set(signatures[rows]))
    fig, axes = plt.subplots(4, 4, figsize=(13, 12))
    for axis in axes.flat:
        axis.set_visible(False)
    for axis, signature in zip(axes.flat, labels):
        axis.set_visible(True)
        selected = rows[signatures[rows] == signature]
        axis.scatter(target[selected], prediction[selected], s=7, alpha=0.55)
        values = np.concatenate((target[selected], prediction[selected]))
        lo, hi = float(values.min()), float(values.max())
        if hi == lo:
            lo, hi = lo - 1e-12, hi + 1e-12
        axis.plot([lo, hi], [lo, hi], "k--", linewidth=0.7)
        interpretation = POSTFIT_TOPOLOGY_INTERPRETATION.get(signature)
        label = (
            signature if interpretation is None
            else f"{signature} ({interpretation.split(':', 1)[0]})"
        )
        axis.set_title(label)
        axis.set_xlabel("target Delta")
        axis.set_ylabel("predicted Delta")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def _plot_energy(
        R, E_reference, E_prediction, path, variant, molecule):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort(R)
    R = np.asarray(R)[order]
    E_reference = np.asarray(E_reference)[order]
    E_prediction = np.asarray(E_prediction)[order]
    fig, axes = plt.subplots(
        2, 1, figsize=(7.2, 7.0), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
    )
    axes[0].plot(R, E_reference, "k-", label="FCI")
    axes[0].plot(R, E_prediction, "C0--", label=f"full-index {variant}")
    axes[0].set_ylabel("Energy (Hartree)")
    axes[0].legend()
    axes[0].set_title(f"{molecule} fully learned 2-RDM energy")
    axes[1].plot(R, 1000.0 * (E_prediction - E_reference), "C3-")
    axes[1].axhline(0.0, color="k", linewidth=0.7)
    axes[1].set_xlabel("R (Angstrom)")
    axes[1].set_ylabel("error (mHa)")
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def _plotting_pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _diagnostic_floor(tolerance):
    return max(10.0 * np.finfo(float).eps, float(tolerance) * 1e-6)


def _plot_trace(R, series, path, tolerance, variant):
    plt = _plotting_pyplot()
    order = np.argsort(R)
    trace = series["trace"]
    floor = _diagnostic_floor(tolerance)
    fig, axes = plt.subplots(
        2, 1, sharex=True, figsize=(7.2, 6.8),
        gridspec_kw={"height_ratios": [2.0, 1.0]},
    )
    axes[0].plot(R[order], trace["target"][order], "k-", lw=2.5,
                 label=r"$N(N-1)/2$")
    axes[0].plot(R[order], trace["fci"][order], "C1:", lw=2,
                 label="FCI D")
    axes[0].plot(R[order], trace["prediction"][order], "C0--", lw=2,
                 label=f"full-index {variant}")
    axes[0].set_ylabel(r"$\sum_{ij}D_{iijj}$")
    axes[0].legend()
    axes[0].set_title("Pair-normalized 2-RDM trace")
    axes[0].ticklabel_format(axis="y", style="plain", useOffset=False)
    trace_values = np.concatenate((
        trace["target"], trace["fci"], trace["prediction"]
    ))
    trace_span = float(np.ptp(trace_values))
    trace_center = float(np.mean(trace["target"]))
    if trace_span < max(1e-10, 1e-8 * max(abs(trace_center), 1.0)):
        padding = max(1e-8, 1e-6 * max(abs(trace_center), 1.0))
        axes[0].set_ylim(trace_center - padding, trace_center + padding)
    axes[1].plot(
        R[order], np.maximum(trace["prediction_abs_error"][order], floor),
        "C0-", label="prediction",
    )
    axes[1].plot(
        R[order], np.maximum(trace["fci_abs_error"][order], floor),
        "C1:", label="FCI",
    )
    axes[1].axhline(tolerance, color="k", ls="--", lw=0.8,
                    label="tolerance")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("R (Angstrom)")
    axes[1].set_ylabel("absolute error")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def _plot_contraction(R, series, path, tolerance, variant):
    plt = _plotting_pyplot()
    order = np.argsort(R)
    contraction = series["contraction"]
    floor = _diagnostic_floor(tolerance)
    fig, axis = plt.subplots(figsize=(7.2, 4.8))
    axis.plot(
        R[order], np.maximum(
            contraction["prediction_max_abs_error"][order], floor
        ),
        "C0-", lw=2, label=f"full-index {variant}",
    )
    axis.plot(
        R[order], np.maximum(
            contraction["fci_max_abs_error"][order], floor
        ),
        "C1:", lw=2, label="FCI",
    )
    axis.axhline(tolerance, color="k", ls="--", lw=0.8,
                 label="tolerance")
    axis.set_yscale("log")
    axis.set_xlabel("R (Angstrom)")
    axis.set_ylabel("maximum contraction error")
    axis.set_title(r"$\sum_rD_{pqrr}=(N-1)n_p\delta_{pq}$")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def _plot_constraints(R, series, path, tolerance):
    plt = _plotting_pyplot()
    order = np.argsort(R)
    floor = _diagnostic_floor(tolerance)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7.0, 6.2))
    for axis, predicted, fci, label in (
        (
            axes[0], series["trace"]["prediction_abs_error"],
            series["trace"]["fci_abs_error"], "trace error",
        ),
        (
            axes[1],
            series["contraction"]["prediction_max_abs_error"],
            series["contraction"]["fci_max_abs_error"],
            "maximum contraction error",
        ),
    ):
        axis.plot(R[order], np.maximum(predicted[order], floor),
                  "C0-", label="prediction")
        axis.plot(R[order], np.maximum(fci[order], floor),
                  "C1:", label="FCI")
        axis.axhline(tolerance, color="k", ls="--", lw=0.8,
                     label="tolerance")
        axis.set_yscale("log")
        axis.set_ylabel(label)
        axis.legend()
    axes[-1].set_xlabel("R (Angstrom)")
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def _plot_frobenius(R, series, path):
    plt = _plotting_pyplot()
    order = np.argsort(R)
    fig, axis = plt.subplots(figsize=(7.2, 4.8))
    axis.plot(R[order], series["frobenius"]["gamma"][order],
              lw=2, label=r"$\|\Gamma_{FCI}-\Gamma_{pred}\|_F$")
    axis.plot(R[order], series["frobenius"]["delta"][order],
              "--", lw=2, label=r"$\|\Delta_{FCI}-\Delta_{pred}\|_F$")
    axis.set_xlabel("R (Angstrom)")
    axis.set_ylabel("Frobenius error")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def _plot_symmetry(R, series, path, tolerance):
    plt = _plotting_pyplot()
    order = np.argsort(R)
    floor = _diagnostic_floor(tolerance)
    fig, axis = plt.subplots(figsize=(7.2, 4.8))
    axis.plot(
        R[order], np.maximum(
            series["symmetry"]["pair_swap_max_abs"][order], floor
        ), label="simultaneous pair swap",
    )
    axis.plot(
        R[order], np.maximum(
            series["symmetry"]["pair_exchange_max_abs"][order], floor
        ), "--", label="pair exchange",
    )
    axis.axhline(tolerance, color="k", ls=":", lw=0.8,
                 label="tolerance")
    axis.set_yscale("log")
    axis.set_xlabel("R (Angstrom)")
    axis.set_ylabel("maximum symmetry error")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def _plot_p_positivity(R, series, path, tolerance):
    plt = _plotting_pyplot()
    order = np.argsort(R)
    pred = series["p_positivity"]["prediction"]
    fci = series["p_positivity"]["fci"]
    floor = _diagnostic_floor(tolerance)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7.2, 6.3))
    axes[0].axhline(0.0, color="k", lw=0.8)
    axes[0].axhline(-tolerance, color="0.5", ls=":", lw=0.8,
                    label="-tolerance")
    axes[0].plot(R[order], fci["minimum_eigenvalue"][order],
                 "C1:", lw=2, label="FCI")
    axes[0].plot(R[order], pred["minimum_eigenvalue"][order],
                 "C0-", lw=2, label="prediction")
    axes[0].set_ylabel(r"$\lambda_{min}(P)$")
    axes[0].legend()
    axes[1].plot(
        R[order], np.maximum(
            fci["maximum_antihermiticity"][order], floor
        ), "C1:", lw=2, label="FCI",
    )
    axes[1].plot(
        R[order], np.maximum(
            pred["maximum_antihermiticity"][order], floor
        ), "C0-", lw=2, label="prediction",
    )
    axes[1].axhline(tolerance, color="k", ls="--", lw=0.8,
                    label="tolerance")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("anti-Hermiticity")
    axes[1].set_xlabel("R (Angstrom)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def _plot_energy_p_positivity(
        R, E_prediction, series, path, molecule, variant):
    plt = _plotting_pyplot()
    positive = series["p_positivity"]["prediction"]["positive"]
    fig, axis = plt.subplots(figsize=(7.2, 4.8))
    axis.scatter(R[positive], E_prediction[positive], c="C2", s=24,
                 label="P positive")
    axis.scatter(R[~positive], E_prediction[~positive], c="C3", s=24,
                 marker="x", label="fails P positivity")
    axis.set_xlabel("R (Angstrom)")
    axis.set_ylabel("Energy (Hartree)")
    axis.set_title(f"{molecule} full-index {variant}: P positivity")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def _plot_block_positivity(R, series, path, tolerance):
    plt = _plotting_pyplot()
    order = np.argsort(R)
    pred = series["block_positivity"]["prediction"]
    fci = series["block_positivity"]["fci"]
    rows = (
        ("J_min_element", r"$\min J_{pq}$"),
        ("JK_sector_min_eig", r"$\lambda_{min}(JK\ sector)$"),
        ("L_min_eig", r"$\lambda_{min}(L)$"),
    )
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7.2, 8.0))
    for axis, (key, label) in zip(axes, rows):
        axis.axhline(0.0, color="k", lw=0.8)
        axis.axhline(-tolerance, color="0.5", ls=":", lw=0.8,
                     label="-tolerance")
        axis.plot(R[order], fci[key][order], "C1:", lw=2, label="FCI")
        axis.plot(R[order], pred[key][order], "C0-", lw=2,
                  label="prediction")
        axis.set_ylabel(label)
        axis.legend()
    axes[-1].set_xlabel("R (Angstrom)")
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def _plot_energy_sanity(R, E_fci, E_from_fci_rdm, path):
    plt = _plotting_pyplot()
    order = np.argsort(R)
    fig, axes = plt.subplots(
        2, 1, sharex=True, figsize=(7.2, 6.5),
        gridspec_kw={"height_ratios": [2.0, 1.0]},
    )
    axes[0].plot(R[order], E_fci[order], "k-", lw=2.5,
                 label="FCI energy")
    axes[0].plot(R[order], E_from_fci_rdm[order], "C1--", lw=2,
                 label="energy from FCI RDMs")
    axes[0].set_ylabel("Energy (Hartree)")
    axes[0].legend()
    error = np.abs(E_from_fci_rdm - E_fci)
    axes[1].plot(
        R[order], np.maximum(error[order], 10.0 * np.finfo(float).eps),
        "C1-",
    )
    axes[1].set_yscale("log")
    axes[1].set_xlabel("R (Angstrom)")
    axes[1].set_ylabel("absolute error (Ha)")
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def _plot_energy_errors(
        R, E_fci, E_from_fci_rdm, E_prediction, path):
    plt = _plotting_pyplot()
    order = np.argsort(R)
    floor = 10.0 * np.finfo(float).eps
    fig, axis = plt.subplots(figsize=(7.2, 4.8))
    axis.plot(
        R[order], np.maximum(
            np.abs(E_prediction - E_fci)[order], floor
        ), label=r"$|E_{pred}-E_{FCI}|$",
    )
    axis.plot(
        R[order], np.maximum(
            np.abs(E_from_fci_rdm - E_fci)[order], floor
        ), "--", label=r"$|E[\Gamma_{FCI}]-E_{FCI}|$",
    )
    axis.plot(
        R[order], np.maximum(
            np.abs(E_prediction - E_from_fci_rdm)[order], floor
        ), ":", label=r"$|E_{pred}-E[\Gamma_{FCI}]|$",
    )
    axis.set_yscale("log")
    axis.set_xlabel("R (Angstrom)")
    axis.set_ylabel("absolute energy error (Hartree)")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def _plot_tensor_elements(
        R, prediction, target, elements_dir, symbol, variant):
    """Plot every tensor element and return a machine-readable error table."""
    plt = _plotting_pyplot()
    prediction = np.asarray(prediction, dtype=float)
    target = np.asarray(target, dtype=float)
    if prediction.shape != target.shape or prediction.ndim != 5:
        raise ValueError("element plots require equal rank-5 tensor batches")
    if len(R) != len(prediction):
        raise ValueError("R grid does not match tensor batch")
    os.makedirs(elements_dir, exist_ok=True)
    order = np.argsort(R)
    prefix = str(symbol).lstrip("\\")
    if prefix not in {"Gamma", "Delta"}:
        raise ValueError("element plot symbol must be Gamma or Delta")
    display_symbol = "\\" + prefix
    summary_path = os.path.join(elements_dir, "element_errors.tsv")
    records = []
    for indices in np.ndindex(prediction.shape[1:]):
        predicted_values = prediction[(slice(None),) + indices]
        target_values = target[(slice(None),) + indices]
        error = predicted_values - target_values
        source = "learned full-index expression"
        fig, axes = plt.subplots(
            2, 1, sharex=True, figsize=(7.0, 5.8),
            gridspec_kw={"height_ratios": [2.2, 1.0]},
        )
        axes[0].plot(R[order], target_values[order], "k-", lw=2.5,
                     label="FCI")
        axes[0].plot(R[order], predicted_values[order], "C0--", lw=2,
                     label=f"full-index {variant}")
        label = "".join(map(str, indices))
        axes[0].set_ylabel(fr"${display_symbol}_{{{label}}}$")
        axes[0].set_title(f"{prefix}[{','.join(map(str, indices))}] — {source}")
        axes[0].legend()
        plotted_values = np.concatenate((target_values, predicted_values))
        if np.max(np.abs(plotted_values)) < 1e-12:
            axes[0].set_ylim(-1e-12, 1e-12)
        axes[1].axhline(0.0, color="k", lw=0.7)
        axes[1].plot(R[order], error[order], "C3-")
        axes[1].set_xlabel("R (Angstrom)")
        axes[1].set_ylabel("prediction - FCI")
        fig.tight_layout()
        filename = _tensor_element_plot_filename(prefix, indices)
        fig.savefig(os.path.join(elements_dir, filename), dpi=160)
        plt.close(fig)
        records.append((
            indices,
            float(np.mean(np.abs(error))),
            float(np.max(np.abs(error))),
            source,
        ))
    with open(summary_path, "w") as handle:
        handle.write("i\tj\tk\tl\tmean_abs_error\tmax_abs_error\tsource\n")
        for indices, mean_error, max_error, source in records:
            handle.write(
                "\t".join(map(str, indices))
                + f"\t{mean_error:.12e}\t{max_error:.12e}\t{source}\n"
            )
    return len(records), summary_path


def _tensor_element_plot_filename(prefix, indices):
    """Return the stable filename used by every tensor-element plot."""
    prefix = str(prefix).lstrip("\\")
    if prefix not in {"Gamma", "Delta"}:
        raise ValueError("element plot prefix must be Gamma or Delta")
    indices = tuple(int(index) for index in indices)
    if len(indices) != 4:
        raise ValueError("tensor-element plot filenames require four indices")
    return f"{prefix}_{'_'.join(map(str, indices))}.png"


def _copy_diagonal_element_plots(source_dir, destination_dir, norb, prefix):
    os.makedirs(destination_dir, exist_ok=True)
    paths = []
    for p in range(norb):
        filename = _tensor_element_plot_filename(prefix, (p, p, p, p))
        source = os.path.join(source_dir, filename)
        destination = os.path.join(destination_dir, filename)
        shutil.copy2(source, destination)
        paths.append(destination)
    return paths


def _copy_jkl_element_plots(source_dir, norb, prefix):
    """Organize symmetry-unique J, K, and L tensor-element plots.

    For a rank-four tensor ``T``, the three physical slices are
    ``J[p,q]=T[p,p,q,q]``, ``K[p,q]=T[p,q,q,p]``, and
    ``L[p,q]=T[p,q,p,q]``.  Only ``p <= q`` is copied because the exact
    real spin-summed 2-RDM symmetry enforced by reconstruction supplies the
    reverse element.  The shared all-equal element is intentionally present
    in all three folders.
    """
    if (
        isinstance(norb, (bool, np.bool_))
        or not isinstance(norb, (int, np.integer))
        or int(norb) < 1
    ):
        raise ValueError("norb must be a positive integer")
    norb = int(norb)
    index_builders = {
        "J": lambda p, q: (p, p, q, q),
        "K": lambda p, q: (p, q, q, p),
        "L": lambda p, q: (p, q, p, q),
    }
    records = {}
    for block, index_builder in index_builders.items():
        destination_dir = os.path.join(source_dir, block)
        os.makedirs(destination_dir, exist_ok=True)
        paths = []
        for p in range(norb):
            for q in range(p, norb):
                filename = _tensor_element_plot_filename(
                    prefix, index_builder(p, q)
                )
                source = os.path.join(source_dir, filename)
                destination = os.path.join(destination_dir, filename)
                shutil.copy2(source, destination)
                paths.append(destination)
        records[block] = {
            "path": destination_dir,
            "plots": len(paths),
        }
    return records


def _write_tensor_diagnostics_log(
        path, R, series, E_fci, E_from_fci_rdm, E_prediction):
    order = np.argsort(R)
    trace = series["trace"]
    contraction = series["contraction"]
    symmetry = series["symmetry"]
    p = series["p_positivity"]["prediction"]
    blocks = series["block_positivity"]["prediction"]
    with open(path, "w") as handle:
        handle.write(
            "# Pair-normalized D=Gamma/2; trace target N(N-1)/2.\n"
        )
        handle.write(
            "R\tN\ttrace_target\ttrace_pred\ttrace_fci\t"
            "trace_abs_error\ttrace_fci_abs_error\t"
            "contraction_max_error\tcontraction_fci_max_error\t"
            "pair_swap_error\tpair_exchange_error\t"
            "P_min_eigenvalue\tP_max_antihermiticity\tP_positive\t"
            "J_min_element\tJK_sector_min_eigenvalue\tL_min_eigenvalue\t"
            "physical_JKL_positive\tgamma_frobenius\tdelta_frobenius\t"
            "energy_abs_error\tfci_rdm_energy_abs_error\t"
            "pred_vs_fci_rdm_energy_abs_error\n"
        )
        for index in order:
            values = (
                R[index], series["electron_count"][index],
                trace["target"][index], trace["prediction"][index],
                trace["fci"][index], trace["prediction_abs_error"][index],
                trace["fci_abs_error"][index],
                contraction["prediction_max_abs_error"][index],
                contraction["fci_max_abs_error"][index],
                symmetry["pair_swap_max_abs"][index],
                symmetry["pair_exchange_max_abs"][index],
                p["minimum_eigenvalue"][index],
                p["maximum_antihermiticity"][index],
                int(p["positive"][index]),
                blocks["J_min_element"][index],
                blocks["JK_sector_min_eig"][index],
                blocks["L_min_eig"][index],
                int(blocks["physical_blocks_positive"][index]),
                series["frobenius"]["gamma"][index],
                series["frobenius"]["delta"][index],
                abs(E_prediction[index] - E_fci[index]),
                abs(E_from_fci_rdm[index] - E_fci[index]),
                abs(E_prediction[index] - E_from_fci_rdm[index]),
            )
            handle.write("\t".join(f"{value:.12e}" for value in values) + "\n")


def _generate_full_tensor_plot_suite(
        R, E_fci, E_from_fci_rdm, E_prediction, gamma_prediction,
        gamma_target, series, variant, molecule, outdir, constraint_tolerance,
        positivity_tolerance, plot_all_elements, plot_cumulant_elements):
    """Create the original diagnostics plus full-index cumulant diagnostics."""
    variant_dir = os.path.join(outdir, "plots", variant)
    os.makedirs(variant_dir, exist_ok=True)
    plots = {}
    plot_specs = (
        ("trace", _plot_trace, (R, series),
         (constraint_tolerance, variant)),
        ("contraction", _plot_contraction, (R, series),
         (constraint_tolerance, variant)),
        ("constraints", _plot_constraints, (R, series),
         (constraint_tolerance,)),
        ("frobenius", _plot_frobenius, (R, series), ()),
        ("symmetry", _plot_symmetry, (R, series),
         (constraint_tolerance,)),
        ("P_positivity", _plot_p_positivity, (R, series),
         (positivity_tolerance,)),
        ("JKL_block_positivity", _plot_block_positivity, (R, series),
         (positivity_tolerance,)),
    )
    for name, plotter, leading, trailing in plot_specs:
        path = os.path.join(variant_dir, f"{name}.png")
        plotter(*leading, path, *trailing)
        plots[name] = path

    energy_sanity_path = os.path.join(variant_dir, "energy_sanity.png")
    _plot_energy_sanity(
        R, E_fci, E_from_fci_rdm, energy_sanity_path
    )
    plots["energy_sanity"] = energy_sanity_path
    energy_errors_path = os.path.join(variant_dir, "energy_errors.png")
    _plot_energy_errors(
        R, E_fci, E_from_fci_rdm, E_prediction, energy_errors_path
    )
    plots["energy_errors"] = energy_errors_path
    energy_positivity_path = os.path.join(
        variant_dir, "energy_P_positivity.png"
    )
    _plot_energy_p_positivity(
        R, E_prediction, series, energy_positivity_path,
        molecule, variant,
    )
    plots["energy_P_positivity"] = energy_positivity_path

    diagnostic_path = os.path.join(variant_dir, "tensor_diagnostics.tsv")
    _write_tensor_diagnostics_log(
        diagnostic_path, R, series, E_fci, E_from_fci_rdm, E_prediction
    )
    diagnostic_files = {"tensor_diagnostics": diagnostic_path}
    plot_directories = {}

    if plot_all_elements:
        gamma_dir = os.path.join(variant_dir, "rdm_elements")
        gamma_count, gamma_errors = _plot_tensor_elements(
            R, gamma_prediction, gamma_target, gamma_dir,
            "\\Gamma", variant,
        )
        gamma_diagonal_dir = os.path.join(
            variant_dir, "rdm_diagonal_elements"
        )
        _copy_diagonal_element_plots(
            gamma_dir, gamma_diagonal_dir, gamma_prediction.shape[1], "Gamma"
        )
        gamma_jkl = _copy_jkl_element_plots(
            gamma_dir, gamma_prediction.shape[1], "Gamma"
        )
        plot_directories["rdm_elements"] = {
            "path": gamma_dir,
            "plots": gamma_count,
        }
        plot_directories["rdm_diagonal_elements"] = {
            "path": gamma_diagonal_dir,
            "plots": int(gamma_prediction.shape[1]),
        }
        for block, record in gamma_jkl.items():
            plot_directories[f"rdm_{block}_elements"] = record
        diagnostic_files["rdm_element_errors"] = gamma_errors

    if plot_cumulant_elements:
        delta_dir = os.path.join(variant_dir, "cumulant_elements")
        delta_count, delta_errors = _plot_tensor_elements(
            R, series["delta_prediction"], series["delta_target"],
            delta_dir, "\\Delta", variant,
        )
        plot_directories["cumulant_elements"] = {
            "path": delta_dir,
            "plots": delta_count,
        }
        delta_jkl = _copy_jkl_element_plots(
            delta_dir, gamma_prediction.shape[1], "Delta"
        )
        for block, record in delta_jkl.items():
            plot_directories[f"cumulant_{block}_elements"] = record
        diagnostic_files["cumulant_element_errors"] = delta_errors

    return plots, plot_directories, diagnostic_files


def _postprocess_variant(
        variant, expression, X, y, metadata, rows, n_data, rdm2_no_data,
        orbital_roles, molecule, basis, outdir, seed, tolerance,
        positivity_tolerance, plot_all_elements, plot_cumulant_elements,
        backend=None):
    prediction = evaluate_index_expression(
        expression, X, FULL_INDEX_FEATURE_NAMES
    )
    n_geometry, norb = n_data.shape
    delta_prediction, gamma_prediction = reconstruct_full_gamma(
        prediction, metadata, n_data
    )
    ordered_prediction = delta_prediction.reshape(-1)
    ordered_target = 0.5 * (
        rdm2_no_data - hf_rdm2(n_data)
    ).reshape(-1)
    ordered_metadata = ordered_full_index_row_metadata(n_geometry, norb)
    ordered_X = build_full_index_features(
        0.5 * n_data, orbital_roles, ordered_metadata["index_table"]
    )
    independent_expression_prediction = evaluate_index_expression(
        expression, ordered_X, FULL_INDEX_FEATURE_NAMES
    )
    geometries_by_scope = {
        scope: np.unique(metadata["geometry_index"][selected_rows])
        for scope, selected_rows in rows.items()
    }
    ordered_rows = {
        scope: np.flatnonzero(np.isin(
            ordered_metadata["geometry_index"], selected_geometries
        ))
        for scope, selected_geometries in geometries_by_scope.items()
    }
    evaluation_scope = "test" if "test" in rows else "full"
    diagnostic_series = _tensor_diagnostic_series(
        gamma_prediction, rdm2_no_data, n_data, positivity_tolerance
    )
    delta_path = os.path.join(outdir, f"Delta_pred_{variant}.npy")
    gamma_path = os.path.join(outdir, f"Gamma_pred_{variant}.npy")
    np.save(delta_path, delta_prediction)
    np.save(gamma_path, gamma_prediction)

    plots_dir = os.path.join(outdir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    topology_plot = os.path.join(
        plots_dir, f"topology_predictions_{variant}.png"
    )
    _plot_topology_predictions(
        ordered_prediction, ordered_target,
        ordered_metadata["equality_signature"],
        ordered_rows[evaluation_scope], topology_plot,
        (
            f"Held-out equality-topology predictions ({variant})"
            if evaluation_scope == "test" else
            f"Full-dataset equality-topology predictions ({variant})"
        ),
    )

    reconstructed_symmetry = _prediction_symmetry_audit(
        prediction, metadata, n_geometry, norb
    )
    raw_expression_symmetry = _raw_expression_symmetry_audit(
        expression, n_data, orbital_roles
    )
    raw_expression_symmetry["within_support_tolerance"] = bool(max(
        raw_expression_symmetry["simultaneous_pair_swap_max_abs"],
        raw_expression_symmetry["pair_exchange_max_abs"],
    ) <= tolerance)

    copied_metrics = {
        split_name: _metric_bundle(
            ordered_prediction, ordered_target,
            ordered_metadata["equality_signature"], split_rows
        )
        for split_name, split_rows in ordered_rows.items()
    }
    independent_metrics = {
        split_name: _metric_bundle(
            independent_expression_prediction, ordered_target,
            ordered_metadata["equality_signature"], split_rows
        )
        for split_name, split_rows in ordered_rows.items()
    }

    result = {
        "expression": str(expression),
        "prediction_files": {
            "delta": delta_path,
            "gamma": gamma_path,
        },
        # ``metrics`` describes the physical copy-symmetrized reconstruction;
        # the enclosing search payload reports direct ordered-expression error.
        "metrics": copied_metrics,
        "copied_reconstruction_metrics": copied_metrics,
        "independent_expression_metrics": independent_metrics,
        "representative_metrics": {
            split_name: _metric_bundle(
                prediction, y, metadata["equality_signature"], split_rows
            )
            for split_name, split_rows in rows.items()
        },
        f"{evaluation_scope}_topology_support": _topology_support_audit(
            ordered_prediction, ordered_target,
            ordered_metadata["equality_signature"],
            ordered_rows[evaluation_scope],
            tolerance=tolerance,
        ),
        "reconstructed_tensor_symmetry": reconstructed_symmetry,
        "raw_expression_orbit_consistency": raw_expression_symmetry,
        "orbital_relabeling_equivariance": _permutation_equivariance_audit(
            expression, n_data, orbital_roles, metadata,
            geometries_by_scope[evaluation_scope],
        ),
        "postfit_reference": _conditional_postfit_reference_certification(
            expression, X, y, metadata, rows, orbital_roles, seed, n_data
        ),
        "tensor_diagnostics": _tensor_diagnostic_summary(
            diagnostic_series, tolerance, positivity_tolerance
        ),
        "plots": {"topology_predictions": topology_plot},
    }

    from synof.analysis import (
        compute_energy_from_fci_2rdm,
        compute_energy_from_predicted_2rdm,
    )
    R, E_fci, E_from_fci_rdm = compute_energy_from_fci_2rdm(
        basis=basis, molecule=molecule, backend=backend
    )
    R_prediction, E_prediction = compute_energy_from_predicted_2rdm(
        gamma_prediction, basis=basis, molecule=molecule, backend=backend
    )
    if not np.allclose(R, R_prediction):
        raise ValueError("predicted and FCI energy grids do not align")
    if not (
        np.all(np.isfinite(E_fci))
        and np.all(np.isfinite(E_from_fci_rdm))
        and np.all(np.isfinite(E_prediction))
    ):
        raise ValueError("energy reconstruction produced non-finite values")
    energy_error = E_prediction - E_fci
    energy_path = os.path.join(plots_dir, f"energy_{variant}.png")
    _plot_energy(
        R, E_fci, E_prediction, energy_path, variant, molecule
    )
    result["plots"]["energy"] = energy_path
    additional_plots, plot_directories, diagnostic_files = (
        _generate_full_tensor_plot_suite(
            R, E_fci, E_from_fci_rdm, E_prediction, gamma_prediction,
            rdm2_no_data, diagnostic_series, variant, molecule, outdir,
            tolerance, positivity_tolerance, plot_all_elements,
            plot_cumulant_elements,
        )
    )
    result["plots"].update(additional_plots)
    result["plot_directories"] = plot_directories
    result["diagnostic_files"] = diagnostic_files
    result["energy"] = {
        "reconstruction": (
            "symmetry-reduced-expression-expanded-to-full-tensor"
            if metadata.get("symmetry_reduced", False)
            else "legacy-fully-learned-full-index"
        ),
        "mean_absolute_error_hartree": float(np.mean(np.abs(energy_error))),
        "max_absolute_error_hartree": float(np.max(np.abs(energy_error))),
        "mean_absolute_error_millihartree": float(
            1000.0 * np.mean(np.abs(energy_error))
        ),
        "max_absolute_error_millihartree": float(
            1000.0 * np.max(np.abs(energy_error))
        ),
        "fci_rdm_energy_sanity_max_abs_hartree": float(np.max(np.abs(
            E_from_fci_rdm - E_fci
        ))),
        "predicted_vs_fci_rdm_mean_abs_hartree": float(np.mean(np.abs(
            E_prediction - E_from_fci_rdm
        ))),
        "predicted_vs_fci_rdm_max_abs_hartree": float(np.max(np.abs(
            E_prediction - E_from_fci_rdm
        ))),
    }
    return prediction, result


def postprocess_full_index_cumulant_payload(
        payload, n_data, rdm2_no_data, X, y, metadata, outdir):
    """Evaluate, certify, reconstruct, and plot a completed search result."""
    result = payload.get("expression")
    if result is None:
        raise ValueError("payload has no frozen full-index expression")
    geometry = np.asarray(metadata["geometry_index"], dtype=int)
    if "training" in payload:
        rows = {"full": np.arange(len(y), dtype=int)}
        training = payload["training"]
        saved_geometries = np.asarray(
            training.get("geometries", []), dtype=int
        )
        expected_geometries = np.arange(len(n_data), dtype=int)
        if (
            training.get("policy") != "all_geometries"
            or not np.array_equal(saved_geometries, expected_geometries)
            or int(training.get("geometry_count", -1)) != len(n_data)
            or int(training.get("rows", -1)) != len(rows["full"])
        ):
            raise ValueError(
                "saved all-geometry training metadata does not match the dataset"
            )
    else:
        train_geometries = np.asarray(
            payload["split"]["train_geometries"], dtype=int
        )
        test_geometries = np.asarray(
            payload["split"]["test_geometries"], dtype=int
        )
        rows = {
            "train": np.flatnonzero(np.isin(geometry, train_geometries)),
            "test": np.flatnonzero(np.isin(geometry, test_geometries)),
            "full": np.arange(len(y), dtype=int),
        }
        if (
            len(rows["train"]) != int(payload["split"]["train_rows"])
            or len(rows["test"]) != int(payload["split"]["test_rows"])
        ):
            raise ValueError(
                "saved geometry split does not reproduce its recorded row counts"
            )
    roles = np.asarray(payload["orbital_roles"]["values"], dtype=float)
    tolerance = float(payload.get("support_tolerance", 1e-8))
    positivity_tolerance = float(payload.get(
        "positivity_tolerance", getattr(cfg, "RDM2_SDP_TOL", 1e-8)
    ))
    plot_settings = payload.setdefault("plot_settings", {
        "all_2rdm_elements": bool(getattr(
            cfg, "FULL_INDEX_PLOT_ALL_ELEMENTS", True
        )),
        "all_cumulant_elements": bool(getattr(
            cfg, "FULL_INDEX_PLOT_CUMULANT_ELEMENTS", True
        )),
    })
    plot_all_elements = bool(plot_settings.get("all_2rdm_elements", True))
    plot_cumulant_elements = bool(
        plot_settings.get("all_cumulant_elements", True)
    )
    payload["positivity_tolerance"] = positivity_tolerance
    postprocessing = {}
    for variant in ("raw", "clean"):
        prediction, variant_result = _postprocess_variant(
            variant, result[variant]["expression"], X, y, metadata, rows,
            n_data, rdm2_no_data, roles, payload["geometry_mode"],
            payload["basis"], outdir,
            int(payload.get("audit_seed", payload.get("split_seed", 0))),
            tolerance,
            positivity_tolerance, plot_all_elements,
            plot_cumulant_elements,
            backend=payload.get("data_backend"),
        )
        postprocessing[variant] = variant_result
        independent_metrics = variant_result["independent_expression_metrics"]
        for scope, metrics in independent_metrics.items():
            result[variant][scope] = metrics
        result[variant]["representative_metrics"] = (
            variant_result["representative_metrics"]
        )
        result[variant]["independent_expression_metrics"] = (
            independent_metrics
        )
        result[variant]["copied_reconstruction_metrics"] = (
            variant_result["copied_reconstruction_metrics"]
        )
    payload["postprocessing"] = postprocessing
    return payload


def run_full_index_cumulant_discovery(
        molecule=None, run_postprocessing=True, basis=None, weighting=None,
        output_subdirectory=None, model_selection=None, early_stop_loss=None,
        disable_early_stop=False, batch_size=None,
        compact_postprocessing=False, backend=None):
    """Fit one PySR tree to a closed-shell molecular cumulant dataset."""
    if molecule is None:
        molecule = cfg.MOLECULE
    if basis is None:
        basis = cfg.BASIS
    basis = str(basis).strip()
    if not basis:
        raise ValueError("basis must be a non-empty string")
    selected_backend = normalize_data_backend(backend)

    explicit_weighting = weighting is not None
    weighting_mode = str(
        getattr(cfg, "FULL_INDEX_WEIGHTING", "topology_balanced")
        if weighting is None else weighting
    ).strip().lower()
    valid_weightings = {
        "global_mse", "context_relative_l2",
        "context_support_balanced", "topology_balanced",
    }
    if weighting_mode not in valid_weightings:
        raise ValueError(
            "weighting must be 'global_mse', 'context_relative_l2', "
            "'context_support_balanced', or 'topology_balanced'"
        )
    output_subdirectory = _full_index_output_subdirectory(
        output_subdirectory
    )
    calculation_dir = get_calculation_directory(
        TEMPLATE, molecule=molecule, basis=basis, backend=selected_backend
    )
    outdir_parts = [
        calculation_dir, "index_discovery", output_subdirectory,
    ]
    if explicit_weighting:
        outdir_parts.append(_full_index_output_subdirectory(weighting_mode))
    outdir = os.path.join(*outdir_parts)
    if explicit_weighting and os.path.exists(outdir):
        raise FileExistsError(
            f"The loss-specific output directory already exists: "
            f"'{outdir}'. Choose another --output-subdir; existing "
            "artifacts and partial runs are never overwritten automatically."
        )
    if compact_postprocessing and not run_postprocessing:
        raise ValueError(
            "compact_postprocessing and run_postprocessing=False are mutually "
            "exclusive"
        )
    if early_stop_loss is not None and disable_early_stop:
        raise ValueError(
            "early_stop_loss and disable_early_stop are mutually exclusive"
        )
    if model_selection is not None:
        model_selection = str(model_selection).strip().lower()
        if model_selection not in {"accuracy", "best", "score"}:
            raise ValueError(
                "model_selection must be 'accuracy', 'best', or 'score'"
            )
    if early_stop_loss is not None and (
        isinstance(early_stop_loss, (bool, np.bool_))
        or not np.isfinite(early_stop_loss)
        or float(early_stop_loss) <= 0.0
    ):
        raise ValueError("early_stop_loss must be finite and > 0")
    if batch_size is not None and (
        isinstance(batch_size, (bool, np.bool_))
        or not isinstance(batch_size, (int, np.integer))
        or int(batch_size) <= 0
    ):
        raise ValueError("batch_size must be a positive integer")

    n_data, rdm2_no_data, norb = load_regression_data(
        molecule=molecule, basis=basis, backend=selected_backend
    )
    all_geometries = np.arange(len(n_data), dtype=int)
    role_threshold = float(getattr(cfg, "FULL_INDEX_ROLE_THRESHOLD", 1.0))
    electron_count, electron_counts = infer_constant_electron_count(n_data)
    roles, training_mean = derive_orbital_roles(
        n_data, all_geometries, threshold=role_threshold
    )
    X, y, names, metadata = build_full_index_cumulant_dataset(
        n_data, rdm2_no_data, roles
    )
    ordered_X, ordered_y, ordered_names, ordered_metadata = (
        build_full_index_cumulant_dataset(
            n_data, rdm2_no_data, roles, symmetry_reduced=False
        )
    )
    if names != list(FULL_INDEX_FEATURE_NAMES):
        raise AssertionError("full-index feature names changed unexpectedly")
    if ordered_names != names:
        raise AssertionError("ordered and reduced feature schemas differ")
    if batch_size is not None and int(batch_size) > len(ordered_y):
        raise ValueError(
            f"batch_size={int(batch_size)} exceeds the {len(ordered_y)} "
            "ordered fit rows"
        )
    full_rows = np.arange(len(y), dtype=int)
    ordered_full_rows = np.arange(len(ordered_y), dtype=int)
    signatures = metadata["equality_signature"]
    ordered_signatures = ordered_metadata["equality_signature"]
    if weighting_mode == "global_mse":
        ordered_training_weights = np.ones(len(ordered_y), dtype=float)
        fit_weights = None
        weighting_summary = {
            "mode": "global_mse",
            "source": (
                "uniform row-wise errors; contexts and target values are not "
                "used to construct weights"
            ),
            "formula": "mean((prediction-target)**2)",
            "pysr_fit_weights_supplied": False,
        }
    elif weighting_mode == "context_relative_l2":
        ordered_training_weights, weighting_summary = context_relative_l2_weights(
            ordered_X, ordered_y,
            zero_context_loss_mix=float(getattr(
                cfg, "FULL_INDEX_RELATIVE_ZERO_LOSS_MIX", 0.40
            )),
            zero_rms_relative=float(getattr(
                cfg, "FULL_INDEX_WEIGHT_ZERO_RMS_RELATIVE", 1e-8
            )),
            rms_floor_relative=float(getattr(
                cfg, "FULL_INDEX_WEIGHT_RMS_FLOOR_RELATIVE", 0.02
            )),
        )
    elif weighting_mode == "context_support_balanced":
        ordered_training_weights, weighting_summary = context_support_balanced_weights(
            ordered_X, ordered_y,
            zero_context_mass=float(getattr(
                cfg, "FULL_INDEX_WEIGHT_ZERO_CONTEXT_MASS", 0.40
            )),
            active_boost_mix=float(getattr(
                cfg, "FULL_INDEX_WEIGHT_ACTIVE_BOOST_MIX", 0.50
            )),
            zero_rms_relative=float(getattr(
                cfg, "FULL_INDEX_WEIGHT_ZERO_RMS_RELATIVE", 1e-8
            )),
            rms_floor_relative=float(getattr(
                cfg, "FULL_INDEX_WEIGHT_RMS_FLOOR_RELATIVE", 0.02
            )),
            max_boost=float(getattr(
                cfg, "FULL_INDEX_WEIGHT_MAX_BOOST", 10.0
            )),
        )
    elif weighting_mode == "topology_balanced":
        ordered_training_weights = topology_balanced_weights(
            ordered_signatures
        )
        weighting_summary = {
            "mode": "topology_balanced",
            "source": (
                "equality topology only; target values are not inspected"
            ),
            "formula": "N_rows/(N_patterns*N_rows_in_pattern)",
            "patterns": int(len(np.unique(
                ordered_signatures
            ))),
            "training_weight_min": float(np.min(ordered_training_weights)),
            "training_weight_max": float(np.max(ordered_training_weights)),
            "training_weight_mean": float(np.mean(ordered_training_weights)),
        }
    if weighting_mode != "global_mse":
        fit_weights = ordered_training_weights
        weighting_summary["pysr_fit_weights_supplied"] = True
    ordered_weight_statistics = {
        "minimum": float(np.min(ordered_training_weights)),
        "maximum": float(np.max(ordered_training_weights)),
        "mean": float(np.mean(ordered_training_weights)),
        "rows": int(len(ordered_training_weights)),
    }
    weighting_summary["symmetry_aggregation"] = {
        "enabled": False,
        "reason": (
            "all ordered tensor orientations are supplied directly to PySR"
        ),
        "ordered": ordered_weight_statistics,
    }
    weighting_summary["training_weight_min"] = float(np.min(
        ordered_training_weights
    ))
    weighting_summary["training_weight_max"] = float(np.max(
        ordered_training_weights
    ))
    weighting_summary["training_weight_mean"] = float(np.mean(
        ordered_training_weights
    ))
    weighting_summary["effective_training_rows"] = float(
        np.sum(ordered_training_weights) ** 2
        / np.sum(ordered_training_weights * ordered_training_weights)
    )
    weighting_summary["zero_prediction_weighted_mse"] = float(np.average(
        ordered_y * ordered_y,
        weights=ordered_training_weights,
    ))
    unique_signatures, signature_counts = np.unique(
        ordered_metadata["signature_by_index"], return_counts=True
    )
    reduced_signatures, reduced_signature_counts = np.unique(
        metadata["signature_by_index"], return_counts=True
    )
    expected_signature_count = _expected_equality_signature_count(norb)
    symmetry_ok, symmetry = check_rdm2_symmetry(rdm2_no_data)
    if not symmetry_ok:
        raise ValueError(
            f"loaded {molecule} 2-RDM violates tensor symmetry: {symmetry}"
        )

    dataset = get_calculation_name(TEMPLATE, molecule=molecule)
    pysr_root = os.path.join(outdir, "pysr_runs")
    started_at = datetime.now(timezone.utc)
    run_id = started_at.strftime("full_index_%Y%m%d_%H%M%S_%f")
    planned_run_directory = os.path.join(pysr_root, run_id)
    pysr_settings, settings_overrides = _effective_pysr_settings()
    if model_selection is not None:
        pysr_settings["model_selection"] = model_selection
        settings_overrides["model_selection"] = model_selection
    if disable_early_stop:
        pysr_settings["early_stop_condition"] = None
        settings_overrides["early_stop_condition"] = None
    elif early_stop_loss is not None:
        early_stop_condition = (
            "f(loss, complexity) = (loss < "
            f"{float(early_stop_loss):.17g})"
        )
        pysr_settings["early_stop_condition"] = early_stop_condition
        settings_overrides["early_stop_condition"] = early_stop_condition
    if batch_size is not None:
        if not pysr_settings["batching"]:
            raise ValueError(
                "batch_size cannot be overridden while PySR batching is disabled"
            )
        pysr_settings["batch_size"] = int(batch_size)
        settings_overrides["batch_size"] = int(batch_size)
    if (
        weighting_mode == "global_mse"
        and str(pysr_settings["elementwise_loss"]).replace(" ", "")
        != "L2DistLoss()"
    ):
        raise ValueError(
            "FULL_INDEX_WEIGHTING='global_mse' requires "
            "FULL_INDEX_ELEMENTWISE_LOSS='L2DistLoss()'"
        )
    audit_seed = (
        0 if pysr_settings["random_state"] is None
        else int(pysr_settings["random_state"])
    )
    sqrt_delta_policy = {
        "policy": "unrestricted",
        "search_constraint_enabled": False,
        "reason": (
            "delta-dependent roots are allowed as evolutionary building "
            "blocks; any Boolean-delta normalization is deferred to an "
            "explicit post-processing step"
        ),
    }
    support_tolerance = max(
        1e-10, float(getattr(cfg, "RDM2_SYM_TOL", 1e-8))
    )
    role_by_geometry = np.where(n_data >= role_threshold, 1.0, -1.0)
    if explicit_weighting:
        try:
            os.makedirs(outdir, exist_ok=False)
        except FileExistsError as exc:
            raise FileExistsError(
                f"The loss-specific output directory already exists: "
                f"'{outdir}'. Choose another --output-subdir; existing "
                "artifacts and partial runs are never overwritten "
                "automatically."
            ) from exc
    manifest_path = os.path.join(calculation_dir, CALCULATION_MANIFEST)
    calculation_manifest_snapshot = None
    if os.path.isfile(manifest_path):
        with open(manifest_path, encoding="utf-8") as handle:
            calculation_manifest_snapshot = json.load(handle)
    payload = {
        "schema_version": 7,
        "experiment": "full_index_cumulant_with_holes_and_amplitudes",
        "dataset": dataset,
        "data_backend": selected_backend,
        "calculation_manifest_snapshot": calculation_manifest_snapshot,
        "creation_calculation_directory": calculation_dir,
        "output_subdirectory": output_subdirectory,
        "objective_subdirectory": (
            weighting_mode if explicit_weighting else None
        ),
        "creation_output_directory": outdir,
        "output_directory_relative_to_calculation": os.path.relpath(
            outdir, calculation_dir
        ),
        "geometry_mode": str(molecule),
        "basis": basis,
        "status": "running",
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": None,
        "elapsed_seconds": None,
        "audit_seed": audit_seed,
        "normalization": {
            "occupation": "n_a=occupation_spin_summed[a]/2 in [0,1]",
            "hole": "h_a=1-n_a",
            "signed_amplitude": "c_a=s_a*sqrt(n_a)",
            "target": "Delta=(Gamma-Gamma0)/2",
            "two_rdm_trace": "N(N-1)/2",
        },
        "scope": (
            "one scalar expression for a spin-restricted closed-shell system "
            "trained on every ordered (i,j,k,l) tensor slot, including "
            "i=j=k=l; exact 2-RDM symmetry is retained for validation and "
            "copy-based final reconstruction"
        ),
        "p_equals_q_policy": (
            "all-equal slots are included as equality signature 0000 and are "
            "learned by the same PySR expression; symmetry-equivalent values "
            "are copied, but no FCI tensor elements are retained during "
            "reconstruction"
        ),
        "feature_names": names,
        "feature_schema": {
            "count": len(names),
            "policy": "exact_22_input_holes_cp_schema",
            "standalone_orbital_roles_supplied": True,
        },
        "derived_one_orbital_features": {
            "holes": "h_a=1-n_a",
            "signed_amplitudes": "c_a=s_a*sqrt(n_a)",
            "pair_products_supplied": False,
            "reason": (
                "expose physically meaningful one-orbital coordinates while "
                "leaving PySR to discover every pair product and index mask"
            ),
        },
        "forbidden_prefabricated_inputs": [
            "J/K/L labels", "J/K/L masks", "same_pair", "pair sgn",
            "z=n_p*n_q", "r=sgn*sqrt(n_p*n_q)", "c_i*c_j",
            "raw ordinal orbital indices", "canonical J/K/L pair labels",
        ],
        "orbital_roles": {
            "values": roles.astype(int).tolist(),
            "source": "all calculation geometries used for training",
            "definition": (
                "individual s_a=+1 when full-scan mean spin-summed occupation "
                ">= threshold, else -1; PySR is not given s_i*s_j"
            ),
            "threshold": role_threshold,
            "strong_orbital_count": int(np.count_nonzero(roles > 0.0)),
            "closed_shell_pair_count": (
                int(electron_count // 2) if electron_count % 2 == 0 else None
            ),
            "full_scan_mean_occupations_spin_summed": training_mean.tolist(),
            "classification_stable_over_full_scan": bool(np.all(
                role_by_geometry == roles[None, :]
            )),
            "phase_information_warning": (
                "occupations alone do not determine natural-amplitude phases; "
                "the individual role is a supplied gauge/phase descriptor"
            ),
        },
        "electron_count": int(electron_count),
        "n_geometry": int(len(n_data)),
        "norb": int(norb),
        "data_fingerprint_sha256": _data_fingerprint(
            n_data, rdm2_no_data
        ),
        "rows_per_geometry": int(len(metadata["index_table"])),
        "rows": int(len(X)),
        "ordered_rows_per_geometry": int(len(
            ordered_metadata["index_table"]
        )),
        "ordered_rows": int(len(ordered_X)),
        "fit_rows_per_geometry": int(len(
            ordered_metadata["index_table"]
        )),
        "fit_rows": int(len(ordered_X)),
        "symmetry_reduction": {
            "enabled": True,
            "training_rows_reduced": False,
            "tensor_convention": "real spin-summed spatial 2-RDM",
            "group_actions": [
                "(i,j,k,l)", "(j,i,l,k)",
                "(k,l,i,j)", "(l,k,j,i)",
            ],
            "representative_policy": "lexicographic minimum index tuple",
            "target_policy": "arithmetic mean over each verified FCI orbit",
            "training_target_policy": (
                "use every ordered FCI cumulant target directly"
            ),
            "prediction_policy": (
                "evaluate one representative and copy it to the complete orbit"
            ),
            "raw_expression_caveat": (
                "the scalar PySR tree is trained on all ordered orientations; "
                "ordered-tuple and orbital-relabeling audits test whether it "
                "learned the required invariance, while representative copying "
                "remains a final reconstruction safeguard"
            ),
            "training_policy": (
                "supply every ordered (i,j,k,l) orientation directly to PySR"
            ),
            "reconstruction_policy": (
                "evaluate each lexicographic representative and copy it across "
                "its verified FCI symmetry orbit"
            ),
            "unique_rows_per_geometry": int(len(metadata["index_table"])),
            "ordered_rows_per_geometry": int(len(
                ordered_metadata["index_table"]
            )),
            "orbit_size_counts": _symmetry_orbit_size_distribution(
                metadata["symmetry_groups"]
            ),
            "weighting_policy": (
                "ordinary global MSE over every ordered row; no row weights "
                "are passed to PySR"
                if weighting_mode == "global_mse"
                else "compute and apply weights directly on every ordered row"
            ),
        },
        "equality_patterns": {
            signature: int(count)
            for signature, count in zip(unique_signatures, signature_counts)
        },
        "equality_pattern_coverage": {
            "observed": int(len(unique_signatures)),
            "expected": int(expected_signature_count),
            "complete": bool(
                len(unique_signatures) == expected_signature_count
            ),
        },
        "representative_symmetry_patterns": {
            signature: int(count)
            for signature, count in zip(
                reduced_signatures, reduced_signature_counts
            )
        },
        "weighting": weighting_summary,
        "metric_semantics": {
            "primary_expression_metrics": (
                "evaluate the learned scalar expression independently on every "
                "ordered (i,j,k,l) row"
            ),
            "copied_reconstruction_metrics": (
                "evaluate symmetry representatives and copy each value across "
                "its verified orbit"
            ),
            "energy_and_tensor_plots": "copy-symmetrized reconstruction",
        },
        "training": {
            "policy": "all_geometries",
            "geometries": all_geometries.tolist(),
            "geometry_count": int(len(all_geometries)),
            "rows": int(len(full_rows)),
            "ordered_rows": int(len(ordered_full_rows)),
            "fit_rows": int(len(ordered_full_rows)),
            "held_out_rows": 0,
        },
        "target_preflight": {
            "analytical_formula_used": False,
            "electron_count": int(electron_count),
            "electron_count_max_abs_error": float(np.max(np.abs(
                electron_counts - electron_count
            ))),
            "tensor_symmetry": {
                "pair_swap_max_abs": float(symmetry["pair_swap"]),
                "pair_exchange_max_abs": float(symmetry["pair_exchange"]),
            },
        },
        "pysr_settings_source": (
            "config.py plus FULL_INDEX_* settings and explicit CLI/runner "
            "overrides"
        ),
        "pysr_settings": pysr_settings,
        "experiment_settings_overrides": settings_overrides,
        "sqrt_delta_search_policy": sqrt_delta_policy,
        "planned_pysr_run_directory": planned_run_directory,
        "live_hall_of_fame": os.path.join(
            planned_run_directory, "hall_of_fame.csv"
        ),
        "support_tolerance": support_tolerance,
        "positivity_tolerance": float(getattr(
            cfg, "RDM2_SDP_TOL", support_tolerance
        )),
        "plot_settings": {
            "all_2rdm_elements": (
                False if compact_postprocessing else bool(getattr(
                    cfg, "FULL_INDEX_PLOT_ALL_ELEMENTS", True
                ))
            ),
            "all_cumulant_elements": (
                False if compact_postprocessing else bool(getattr(
                    cfg, "FULL_INDEX_PLOT_CUMULANT_ELEMENTS", True
                ))
            ),
            "compact_postprocessing": bool(compact_postprocessing),
        },
        "expression": None,
        "partial_expression": None,
        "postprocessing": None,
    }
    _write_results(outdir, payload)

    print(
        f"Full-index {molecule} discovery: one ordinary scalar PySR expression"
    )
    print(f"  electrons: {electron_count}")
    print(
        f"  ordered PySR rows: {len(ordered_X)} "
        f"({len(ordered_metadata['index_table'])} per geometry)"
    )
    print(
        f"  symmetry-unique reconstruction rows: {len(X)} "
        f"({len(metadata['index_table'])} per geometry)"
    )
    print(f"  features: {', '.join(names)}")
    print(f"  basis: {basis}")
    print(f"  output directory: {outdir}")
    print("  sqrt/delta search policy: unrestricted")
    print(f"  equality patterns: {len(unique_signatures)}")
    print(f"  orbital roles supplied individually: {roles.astype(int).tolist()}")
    if weighting_mode == "global_mse":
        print("  training loss: global_mse (uniform rows; no PySR weights)")
    else:
        print(
            "  training weighting: "
            f"{weighting_summary['mode']} "
            f"({weighting_summary.get('contexts', weighting_summary.get('patterns'))} "
            "classes)"
        )
    print(f"  live equations: {payload['live_hall_of_fame']}")
    print(
        "  final equation: "
        f"{os.path.join(outdir, 'full_index_cumulant_equation.log')}"
    )

    sink = {}
    model = None
    started = time.perf_counter()
    try:
        with _capture_search_sigterm():
            model = _fit_symbolic_regression(
                ordered_X, ordered_y,
                variable_names=names,
                binary_operators=pysr_settings["binary_operators"],
                unary_operators=pysr_settings["unary_operators"],
                weights=fit_weights,
                sink=sink,
                print_settings=True,
                output_directory=pysr_root,
                run_id=run_id,
                deterministic=pysr_settings["random_state"] is not None,
                maxsize=pysr_settings["maxsize"],
                progress=pysr_settings["progress"],
                settings_overrides=settings_overrides,
            )
        elapsed = time.perf_counter() - started
        best = _best_model_record(model)
        raw = best["raw"]
        clean = str(_snap_equation(raw))
        backend_sqrt_delta_audit = _sqrt_delta_dependency_audit(
            best["backend_equation"]
        )
        raw_sqrt_delta_audit = _sqrt_delta_dependency_audit(raw)
        clean_sqrt_delta_audit = _sqrt_delta_dependency_audit(clean)
        raw_prediction = evaluate_index_expression(
            raw, X, FULL_INDEX_FEATURE_NAMES
        )
        clean_prediction = evaluate_index_expression(
            clean, X, FULL_INDEX_FEATURE_NAMES
        )
        model_prediction = np.asarray(model.predict(X), dtype=float).reshape(-1)
        raw_ordered_prediction = expand_full_index_row_values(
            raw_prediction, metadata, len(n_data), norb
        )
        clean_ordered_prediction = expand_full_index_row_values(
            clean_prediction, metadata, len(n_data), norb
        )
        raw_independent_ordered_prediction = evaluate_index_expression(
            raw, ordered_X, FULL_INDEX_FEATURE_NAMES
        )
        clean_independent_ordered_prediction = evaluate_index_expression(
            clean, ordered_X, FULL_INDEX_FEATURE_NAMES
        )
        run_directory = _model_run_directory(model)
        pareto_path, hall_path, pareto_records = _save_pareto_front(
            model, outdir, run_directory
        )
        row_sets = {"full": full_rows}
        ordered_row_sets = {"full": ordered_full_rows}
        raw_independent_metrics = {
            split_name: _metric_bundle(
                raw_independent_ordered_prediction, ordered_y,
                ordered_signatures, split_rows
            )
            for split_name, split_rows in ordered_row_sets.items()
        }
        clean_independent_metrics = {
            split_name: _metric_bundle(
                clean_independent_ordered_prediction, ordered_y,
                ordered_signatures, split_rows
            )
            for split_name, split_rows in ordered_row_sets.items()
        }
        raw_copied_metrics = {
            split_name: _metric_bundle(
                raw_ordered_prediction, ordered_y,
                ordered_signatures, split_rows
            )
            for split_name, split_rows in ordered_row_sets.items()
        }
        clean_copied_metrics = {
            split_name: _metric_bundle(
                clean_ordered_prediction, ordered_y,
                ordered_signatures, split_rows
            )
            for split_name, split_rows in ordered_row_sets.items()
        }
        payload["expression"] = {
            "raw": {
                "expression": raw,
                **raw_independent_metrics,
                "representative_metrics": {
                    split_name: _metric_bundle(
                        raw_prediction, y, signatures, split_rows
                    )
                    for split_name, split_rows in row_sets.items()
                },
                "independent_expression_metrics": raw_independent_metrics,
                "copied_reconstruction_metrics": raw_copied_metrics,
            },
            "clean": {
                "expression": clean,
                **clean_independent_metrics,
                "representative_metrics": {
                    split_name: _metric_bundle(
                        clean_prediction, y, signatures, split_rows
                    )
                    for split_name, split_rows in row_sets.items()
                },
                "independent_expression_metrics": clean_independent_metrics,
                "copied_reconstruction_metrics": clean_copied_metrics,
            },
            "selected_candidate": best,
            "sqrt_delta_dependency_audit": {
                "backend": backend_sqrt_delta_audit,
                "raw": raw_sqrt_delta_audit,
                "clean": clean_sqrt_delta_audit,
            },
            "model_predict_vs_raw_expression_max_abs": float(np.max(np.abs(
                model_prediction - raw_prediction
            ))),
            "pysr_run_directory": run_directory,
            "pysr_hall_of_fame": hall_path,
            "pysr_pareto_csv": pareto_path,
            "pareto_front": pareto_records,
        }
        payload["elapsed_seconds"] = float(elapsed)
        payload["status"] = "search_complete"
        payload["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        _write_results(outdir, payload)

        if run_postprocessing:
            payload = postprocess_full_index_cumulant_payload(
                payload, n_data, rdm2_no_data, X, y, metadata, outdir
            )
        payload["status"] = "complete"
        payload["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    except BaseException as exc:
        elapsed = time.perf_counter() - started
        fitted_model = model if model is not None else sink.get("model")
        partial = _recover_best_equation(fitted_model)
        if partial is not None:
            partial = str(partial)
            payload["partial_expression"] = partial
            payload["partial_expression_sqrt_delta_audit"] = (
                _sqrt_delta_dependency_audit(partial)
            )
            run_directory = _model_run_directory(fitted_model)
            pareto_path, hall_path, pareto_records = _save_pareto_front(
                fitted_model, outdir, run_directory
            )
            payload["partial_search_artifacts"] = {
                "pysr_run_directory": run_directory,
                "pysr_hall_of_fame": hall_path,
                "pysr_pareto_csv": pareto_path,
                "pareto_front": pareto_records,
            }
        payload["elapsed_seconds"] = float(elapsed)
        payload["status"] = (
            "interrupted" if isinstance(exc, KeyboardInterrupt)
            else (
                "postprocessing_error"
                if payload.get("expression") is not None else "error"
            )
        )
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        _write_results(outdir, payload)
        raise

    json_path, equation_path, timing_path = _write_results(outdir, payload)
    print(f"  [full-index raw]   {payload['expression']['raw']['expression']}")
    print(f"  [full-index clean] {payload['expression']['clean']['expression']}")
    raw_full = payload["expression"]["raw"]["full"]["unweighted"]
    print(
        "  full-dataset raw direct-ordered MAE/NRMSE: "
        f"{raw_full['mae']:.3e}/{raw_full['normalized_rmse']:.3e}"
    )
    for variant in ("raw", "clean"):
        diagonal = payload["expression"][variant]["full"][
            "by_equality_signature"
        ].get("0000")
        if diagonal is not None:
            print(
                f"  full-dataset {variant} direct-ordered "
                "all-equal MAE/NRMSE: "
                f"{diagonal['mae']:.3e}/"
                f"{diagonal['normalized_rmse']:.3e}"
            )
    print(f"  elapsed: {payload['elapsed_seconds']:.1f} s")
    for variant, result in (payload.get("postprocessing") or {}).items():
        energy = result.get("energy", {})
        if "mean_absolute_error_millihartree" in energy:
            print(
                f"  {variant} mean/max |energy error|: "
                f"{energy['mean_absolute_error_millihartree']:.3e}/"
                f"{energy['max_absolute_error_millihartree']:.3e} mHa"
            )
        for plot_name, plot_path in result.get("plots", {}).items():
            print(f"  {variant} {plot_name} plot: {plot_path}")
        for directory_name, record in result.get(
                "plot_directories", {}).items():
            print(
                f"  {variant} {directory_name}: {record['path']} "
                f"({record['plots']} plots)"
            )
        for diagnostic_name, diagnostic_path in result.get(
                "diagnostic_files", {}).items():
            print(
                f"  {variant} {diagnostic_name}: {diagnostic_path}"
            )
    print(f"Wrote {json_path}")
    print(f"Wrote {equation_path}")
    print(f"Wrote {timing_path}")
    return payload


def run_full_index_h2_cumulant_discovery(
        molecule=None, run_postprocessing=True, backend=None):
    """Backward-compatible alias for the generic full-index runner."""
    return run_full_index_cumulant_discovery(
        molecule=molecule,
        run_postprocessing=run_postprocessing,
        backend=backend,
    )


def rerun_full_index_cumulant_postprocessing(
        molecule=None, basis=None, weighting=None,
        output_subdirectory=None, compact_postprocessing=None, backend=None):
    """Regenerate certifications/tensors/plots from a saved expression."""
    if molecule is None:
        molecule = cfg.MOLECULE
    if basis is None:
        basis = cfg.BASIS
    basis = str(basis).strip()
    if not basis:
        raise ValueError("basis must be a non-empty string")
    selected_backend = normalize_data_backend(backend)
    if weighting is not None:
        weighting = str(weighting).strip().lower()
        if weighting not in {
            "global_mse", "context_relative_l2",
            "context_support_balanced", "topology_balanced",
        }:
            raise ValueError("unknown full-index weighting mode")
    output_subdirectory = _full_index_output_subdirectory(
        output_subdirectory
    )
    dataset = get_calculation_name(TEMPLATE, molecule=molecule)
    calculation_dir = get_calculation_directory(
        TEMPLATE, molecule=molecule, basis=basis, backend=selected_backend
    )
    outdir_parts = [
        calculation_dir, "index_discovery", output_subdirectory,
    ]
    if weighting is not None:
        outdir_parts.append(_full_index_output_subdirectory(weighting))
    outdir = os.path.join(*outdir_parts)
    artifact = os.path.join(outdir, "full_index_cumulant_results.json")
    with open(artifact) as handle:
        payload = json.load(handle)
    if payload.get("expression") is None:
        raise ValueError("saved artifact has no completed expression")
    if int(payload.get("schema_version", 0)) < 4:
        raise ValueError(
            "saved full-index artifact predates the holes/signed-amplitudes "
            "feature schema; rerun the symbolic search before using "
            "full-tensor postprocessing"
        )
    if str(payload.get("geometry_mode")) != str(molecule):
        raise ValueError("saved geometry mode does not match the requested mode")
    if normalize_basis_name(payload.get("basis", "")) != normalize_basis_name(
            basis):
        raise ValueError("saved basis does not match the requested basis")
    if normalize_data_backend(
            payload.get("data_backend", selected_backend)
            ) != selected_backend:
        raise ValueError("saved backend does not match the requested backend")
    # Legacy payloads predate explicit backend provenance. Bind the replay to
    # the backend selected above so energy postprocessing cannot fall back to a
    # different current config value.
    payload["data_backend"] = selected_backend
    if (
        weighting is not None
        and payload.get("weighting", {}).get("mode") != weighting
    ):
        raise ValueError("saved weighting does not match the requested mode")
    if int(payload.get("schema_version", 0)) >= 7:
        if payload.get("output_subdirectory") != output_subdirectory:
            raise ValueError(
                "saved output subdirectory does not match the requested one"
            )
        if payload.get("objective_subdirectory") != weighting:
            raise ValueError(
                "saved objective subdirectory does not match the requested one"
            )
        feature_schema = payload.get("feature_schema", {})
        if (
            feature_schema.get("policy")
            != "exact_22_input_holes_cp_schema"
            or int(feature_schema.get("count", -1))
            != len(FULL_INDEX_FEATURE_NAMES)
        ):
            raise ValueError("saved 22-input feature-schema metadata is invalid")
    if compact_postprocessing is not None:
        compact_postprocessing = bool(compact_postprocessing)
        payload["plot_settings"] = {
            "all_2rdm_elements": not compact_postprocessing,
            "all_cumulant_elements": not compact_postprocessing,
            "compact_postprocessing": compact_postprocessing,
        }
    n_data, rdm2_no_data, norb = load_regression_data(
        molecule=molecule, basis=basis, backend=selected_backend
    )
    if int(payload.get("norb", -1)) != int(norb):
        raise ValueError("saved orbital count does not match the current dataset")
    if int(payload.get("n_geometry", -1)) != len(n_data):
        raise ValueError("saved geometry count does not match the current dataset")
    current_fingerprint = _data_fingerprint(n_data, rdm2_no_data)
    saved_fingerprint = payload.get("data_fingerprint_sha256")
    if saved_fingerprint != current_fingerprint:
        raise ValueError(
            "current occupations/2-RDMs differ from the dataset used for "
            "this saved expression; refusing to replay its serialized metadata"
        )
    roles = np.asarray(payload["orbital_roles"]["values"], dtype=float)
    symmetry_reduced = bool(
        payload.get("symmetry_reduction", {}).get("enabled", False)
    )
    X, y, names, metadata = build_full_index_cumulant_dataset(
        n_data, rdm2_no_data, roles,
        symmetry_reduced=symmetry_reduced,
    )
    if names != payload["feature_names"]:
        raise ValueError("saved feature schema does not match the current code")
    if int(payload.get("rows", -1)) != len(X):
        raise ValueError("saved row count does not match the current dataset")
    if symmetry_reduced:
        expected_unique = (int(norb) ** 4 + 3 * int(norb) ** 2) // 4
        saved_unique = int(payload["symmetry_reduction"].get(
            "unique_rows_per_geometry", -1
        ))
        if saved_unique != expected_unique:
            raise ValueError(
                "saved symmetry-reduced row count does not match the current "
                "2-RDM symmetry groups"
            )
    payload["status"] = "postprocessing"
    payload.pop("error", None)
    _write_results(outdir, payload)
    try:
        payload = postprocess_full_index_cumulant_payload(
            payload, n_data, rdm2_no_data, X, y, metadata, outdir
        )
    except BaseException as exc:
        payload["status"] = "postprocessing_error"
        payload["error"] = f"{type(exc).__name__}: {exc}"
        _write_results(outdir, payload)
        raise
    payload["status"] = "complete"
    payload["postprocessing_rerun_at_utc"] = (
        datetime.now(timezone.utc).isoformat()
    )
    _write_results(outdir, payload)
    return payload
