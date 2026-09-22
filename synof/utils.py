import json
import os
import re
from collections import Counter


_FORMULA_NAME_ALIASES = {
    "HLi": "LiH",
}


_GEOMETRY_DATASET_ALIASES = {
    # Original fixed-aspect rectangle scan.
    "H4_rect": "H4_rectangular",
    "H4_rectangular": "H4_rectangular",
    "H4_rectangle": "H4_rectangular",
    "H4r": "H4_rectangular",
    # Fixed-bond path from square H4 toward two separated H2 fragments.
    "H4_square_to_2H2": "H4_square_to_2H2",
    # Far-separated 2H2 scan: R changes the intrafragment H-H distance.
    "H4_2H2": "H4_2H2",
    "H4_two_h2": "H4_2H2",
    "H4_two_H2": "H4_2H2",
    # Keep the cube scan distinct from the historical linear-H8 folder.
    "H8_cube": "H8_cube",
    "H8c": "H8_cube",
}


CALCULATION_MANIFEST = "calculation_dataset.json"
_NESTED_BASIS_DATASET_PATTERN = re.compile(
    r"^.+_basis_[a-z0-9]+_calculations$"
)


_DATA_BACKEND_ALIASES = {
    "pyscf": "pyscf_fci",
    "pyscf_fci": "pyscf_fci",
    "fci": "pyscf_fci",
    "quantum_package": "quantum_package",
    "quantum-package": "quantum_package",
    "qp": "quantum_package",
    "cipsi": "quantum_package",
    "pyscf_doci": "pyscf_doci",
    "doci": "pyscf_doci",
    "seniority_zero": "pyscf_doci",
}


def normalize_data_backend(backend):
    """Return the canonical calculation backend identifier."""
    if backend is None:
        try:
            from synof.config import DATA_BACKEND
        except ImportError:
            DATA_BACKEND = "pyscf_fci"
        backend = DATA_BACKEND
    key = str(backend).strip().casefold().replace(" ", "_")
    try:
        return _DATA_BACKEND_ALIASES[key]
    except KeyError as exc:
        supported = ", ".join(sorted(set(_DATA_BACKEND_ALIASES.values())))
        raise ValueError(
            f"unsupported data backend {backend!r}; choose one of {supported}"
        ) from exc


_REGRESSION_MODE_ALIASES = {
    "element": "element",
    "elementwise": "element",
    "elements": "element",
    "jklblock": "jklblock",
    "jkl_block": "jklblock",
    "jkl-block": "jklblock",
    "jkl": "jklblock",
    "block": "jklblock",
}


def normalize_regression_mode(mode):
    """Return the canonical learning-mode identifier for main.py."""
    if mode is None:
        try:
            from synof.config import REGRESSION_MODE
        except ImportError:
            REGRESSION_MODE = "element"
        mode = REGRESSION_MODE
    key = str(mode).strip().casefold().replace(" ", "_")
    try:
        return _REGRESSION_MODE_ALIASES[key]
    except KeyError as exc:
        supported = ", ".join(sorted(set(_REGRESSION_MODE_ALIASES.values())))
        raise ValueError(
            f"unsupported regression mode {mode!r}; choose one of {supported}"
        ) from exc


def normalize_basis_name(basis):
    """Return a comparison key for a PySCF basis-set specification."""
    if not isinstance(basis, str) or not basis.strip():
        raise ValueError("basis must be a non-empty string")
    normalized = basis.strip().casefold()
    # Preserve punctuation that changes the basis as an explicit token, while
    # accepting PySCF spelling aliases such as 6-31G/631g and
    # aug-cc-pVDZ/augccpvdz.
    normalized = normalized.replace("+", "plus").replace("*", "star")
    return re.sub(r"[^a-z0-9]+", "", normalized)


def basis_directory_slug(basis):
    """Return a readable, filesystem-safe basis identifier."""
    slug = normalize_basis_name(basis)
    if not slug:
        raise ValueError(f"could not derive a directory name from basis {basis!r}")
    return slug


def _calculation_path(parent, name):
    return os.path.join(os.fspath(parent), name)


def _default_calculation_parent():
    """Return the repository root, independent of the caller's current cwd."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _directory_has_entries(directory):
    try:
        with os.scandir(directory) as entries:
            return next(entries, None) is not None
    except FileNotFoundError:
        return False


def walk_calculation_dataset(directory):
    """Walk one dataset without entering nested manifest-bearing datasets.

    A historical flat PySCF directory may also serve as the outer molecule
    container for new basis-specific Quantum Package datasets.  Treat every
    descendant containing ``calculation_dataset.json`` as a separate dataset
    boundary. A basis-dataset-shaped child is also pruned when its manifest is
    missing, preventing a damaged nested dataset from being mixed silently.
    """
    base = os.path.abspath(os.fspath(directory))
    for root, directories, filenames in os.walk(base):
        directories[:] = [
            name for name in directories
            if not os.path.isfile(os.path.join(
                root, name, CALCULATION_MANIFEST
            )) and not _NESTED_BASIS_DATASET_PATTERN.fullmatch(name)
        ]
        yield root, directories, filenames


def _basis_values_recorded_in(directory):
    """Read basis identifiers from a dataset manifest and generated scripts."""
    if not os.path.isdir(directory):
        return set()
    values = set()
    manifest_path = os.path.join(directory, CALCULATION_MANIFEST)
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, encoding="utf-8") as handle:
                manifest = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"cannot read calculation manifest '{manifest_path}': {exc}"
            ) from exc
        if manifest.get("basis") is not None:
            values.add(normalize_basis_name(manifest["basis"]))

    basis_pattern = re.compile(
        r"^\s*basis\s*=\s*(['\"])(.*?)\1\s*$", re.MULTILINE
    )
    skipped_directories = {"index_discovery", "plots", "pysr_runs"}
    for root, directories, filenames in walk_calculation_dataset(directory):
        directories[:] = [
            name for name in directories if name not in skipped_directories
        ]
        for filename in filenames:
            if not filename.endswith(".py"):
                continue
            path = os.path.join(root, filename)
            try:
                with open(path, encoding="utf-8", errors="ignore") as handle:
                    source = handle.read(8192)
            except OSError:
                continue
            match = basis_pattern.search(source)
            if match:
                values.add(normalize_basis_name(match.group(2)))
    return values


def _validated_manifest_directory(
        directory, dataset, geometry_mode, requested_basis, backend):
    """Return whether a nonempty candidate is a matching manifested dataset."""
    if not os.path.isdir(directory) or not _directory_has_entries(directory):
        return False
    manifest_path = os.path.join(directory, CALCULATION_MANIFEST)
    if not os.path.isfile(manifest_path):
        raise ValueError(
            f"calculation directory '{directory}' is nonempty but contains "
            f"no {CALCULATION_MANIFEST}"
        )
    try:
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"cannot read calculation manifest '{manifest_path}': {exc}"
        ) from exc
    recorded_backend = normalize_data_backend(
        manifest.get("backend", "pyscf_fci")
    )
    if (
        manifest.get("dataset") != dataset
        or manifest.get("geometry_mode") != geometry_mode
        or normalize_basis_name(manifest.get("basis", ""))
        != requested_basis
        or recorded_backend != backend
    ):
        raise ValueError(
            f"calculation manifest '{manifest_path}' does not match dataset "
            f"{dataset!r}, geometry {geometry_mode!r}, basis "
            f"{requested_basis!r}, and backend {backend!r}"
        )
    return True


def get_calculation_directory(
        template, molecule=None, basis=None, parent=None, backend=None,
        for_write=False):
    """Resolve the basis- and solver-aware dataset directory.

    Every run of one molecule lives under a single ``<dataset>_Results``
    folder, with the basis (and, for Quantum Package, the solver) in the leaf
    name::

        <dataset>_Results/<dataset>_basis_<basis>_calculations
        <dataset>_Results/<dataset>_basis_<basis>_quantum_package_calculations

    Datasets written before this grouping existed sit directly beside the
    repository root, or under ``<dataset>_calculations`` for Quantum Package.
    Those remain read fallbacks, so existing scans keep resolving; only new
    datasets are created inside ``<dataset>_Results``.
    """
    if basis is None:
        from synof.config import BASIS
        basis = BASIS
    if parent is None:
        parent = _default_calculation_parent()
    requested = normalize_basis_name(basis)
    selected_backend = normalize_data_backend(backend)
    if molecule is None:
        from synof.config import MOLECULE
        geometry_source = str(MOLECULE).strip()
    else:
        geometry_source = str(molecule).strip()
    dataset = get_calculation_name(template, molecule=molecule)
    geometry_mode = _GEOMETRY_DATASET_ALIASES.get(
        geometry_source, geometry_source
    )

    results_root = _calculation_path(parent, f"{dataset}_Results")
    basis_leaf = f"{dataset}_basis_{basis_directory_slug(basis)}_calculations"
    if selected_backend == "pyscf_doci":
        # Seniority-zero data is a different dataset, not a variant of the FCI
        # one: it has a different wavefunction and, by construction, nothing
        # outside J/K/L. It also never carries the gauge suffix below, because
        # gauge fixing is switched OFF for DOCI by definition -- a rotation
        # inside a degenerate block would destroy the exact block structure.
        return _calculation_path(
            results_root,
            f"{dataset}_basis_{basis_directory_slug(basis)}_doci_calculations",
        )
    # Gauge fixing changes the stored orbitals, so gauge-on and gauge-off data
    # are different datasets and must not share a folder. Gauge-on keeps the
    # plain name; gauge-off is suffixed, so existing scans still resolve.
    try:
        from synof.config import GAUGE_FIX_DEGENERATE as _gauge
    except ImportError:
        _gauge = True
    if not _gauge:
        basis_leaf += "_nogauge"

    if selected_backend == "quantum_package":
        qp_leaf = (
            f"{dataset}_basis_{basis_directory_slug(basis)}"
            "_quantum_package_calculations"
        )
        canonical = _calculation_path(results_root, qp_leaf)
        # Layouts predating the <dataset>_Results grouping, newest first.
        fallbacks = (
            _calculation_path(
                _calculation_path(parent, f"{dataset}_calculations"),
                basis_leaf,
            ),
            _calculation_path(parent, qp_leaf),
        )
        if for_write or _validated_manifest_directory(
                canonical, dataset, geometry_mode, requested,
                selected_backend):
            return canonical
        for candidate in fallbacks:
            if _validated_manifest_directory(
                    candidate, dataset, geometry_mode, requested,
                    selected_backend):
                return candidate
        return canonical

    basis_directory = _calculation_path(results_root, basis_leaf)
    if not for_write and not os.path.isdir(basis_directory):
        # Pre-grouping PySCF datasets sat directly under the repository root.
        flat = _calculation_path(parent, basis_leaf)
        if os.path.isdir(flat) and _directory_has_entries(flat):
            basis_directory = flat
    basis_directory_exists = os.path.isdir(basis_directory)
    basis_manifest = os.path.join(
        basis_directory, CALCULATION_MANIFEST
    )
    if os.path.isfile(basis_manifest):
        _validated_manifest_directory(
            basis_directory, dataset, geometry_mode, requested,
            selected_backend,
        )
        return basis_directory
    basis_directory_recorded = (
        _basis_values_recorded_in(basis_directory)
        if basis_directory_exists else set()
    )
    if basis_directory_recorded:
        if basis_directory_recorded != {requested}:
            raise ValueError(
                f"basis-specific directory '{basis_directory}' records "
                f"{sorted(basis_directory_recorded)}, but config requests "
                f"{requested!r}"
            )
        return basis_directory

    legacy_directory = _calculation_path(
        parent, f"{dataset}_calculations"
    )
    if os.path.isdir(legacy_directory):
        legacy_manifest = os.path.join(
            legacy_directory, CALCULATION_MANIFEST
        )
        if os.path.isfile(legacy_manifest):
            _validated_manifest_directory(
                legacy_directory, dataset, geometry_mode, requested,
                selected_backend,
            )
            return legacy_directory
        recorded = _basis_values_recorded_in(legacy_directory)
        if recorded == {requested}:
            return legacy_directory
    if basis_directory_exists:
        if _directory_has_entries(basis_directory):
            raise ValueError(
                f"basis-specific directory '{basis_directory}' is nonempty "
                "but contains no verifiable basis metadata; add a valid "
                f"{CALCULATION_MANIFEST} or move the ambiguous contents"
            )
        return basis_directory
    return basis_directory


def ensure_calculation_manifest(
        directory, template, molecule=None, basis=None, extra=None,
        backend=None):
    """Create or validate the metadata identifying one calculation dataset."""
    if basis is None:
        from synof.config import BASIS
        basis = BASIS
    if molecule is None:
        from synof.config import MOLECULE
        molecule = MOLECULE
    dataset = get_calculation_name(template, molecule=molecule)
    geometry_mode = _GEOMETRY_DATASET_ALIASES.get(
        str(molecule).strip(), str(molecule).strip()
    )
    requested = normalize_basis_name(basis)
    selected_backend = normalize_data_backend(backend)
    identity = {
        "dataset": dataset,
        "geometry_mode": geometry_mode,
        "basis": str(basis),
        "basis_normalized": requested,
        "backend": selected_backend,
    }
    extra = {} if extra is None else dict(extra)
    overlap = set(identity).intersection(extra)
    if overlap:
        raise ValueError(
            "extra manifest metadata cannot replace identity fields: "
            f"{sorted(overlap)}"
        )
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, CALCULATION_MANIFEST)
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        recorded = normalize_basis_name(manifest.get("basis", ""))
        recorded_backend = normalize_data_backend(
            manifest.get("backend", "pyscf_fci")
        )
        if (recorded != requested or manifest.get("dataset") != dataset or
                manifest.get("geometry_mode") != geometry_mode or
                recorded_backend != selected_backend):
            raise ValueError(
                f"calculation manifest '{path}' does not match dataset "
                f"{dataset!r} with basis {basis!r}"
            )
        mismatched = {
            key: {"recorded": manifest.get(key), "requested": value}
            for key, value in extra.items()
            if not _manifest_setting_is_compatible(
                key, manifest.get(key), value
            )
        }
        if mismatched:
            raise ValueError(
                f"calculation manifest '{path}' has incompatible run "
                f"settings: {mismatched}"
            )
        upgraded = _upgrade_manifest_provenance(manifest, extra)
        if upgraded != manifest:
            temporary = f"{path}.tmp"
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump(upgraded, handle, indent=2, sort_keys=True)
                handle.write("\n")
            os.replace(temporary, path)
        return path

    payload = {
        "schema_version": 2,
        **identity,
    }
    payload.update(extra)
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)
    return path


def _manifest_setting_is_compatible(key, recorded, requested):
    """Compare immutable settings while tolerating volatile provenance.

    A Quantum Package checkout acquires generated and untracked files during
    configuration, compilation, and ordinary calculations.  Consequently the
    raw ``git status`` fingerprint can change without changing the QP source
    revision used by the dataset.  The commit SHA is the stable solver
    identity.  A hash of the tracked source diff, when available, protects
    against two different patched QP sources at the same commit.  The raw
    dirty-status fields remain recorded provenance, not compatibility keys.
    """
    if key != "quantum_package_checkout":
        return recorded == requested
    if not isinstance(recorded, dict) or not isinstance(requested, dict):
        return recorded == requested
    recorded_sha = recorded.get("git_sha")
    requested_sha = requested.get("git_sha")
    if not recorded_sha or not requested_sha:
        return recorded == requested
    if recorded_sha != requested_sha:
        return False
    recorded_diff = recorded.get("git_diff_sha256")
    requested_diff = requested.get("git_diff_sha256")
    if recorded_diff is not None and requested_diff is not None:
        return recorded_diff == requested_diff
    if recorded_diff is not None:
        return False
    # Schema-2 manifests created before tracked-source fingerprints existed
    # can only be compared by commit.  A previously clean checkout must not
    # silently become source-modified; an old dirty checkout did not record
    # enough content to distinguish patches, so it is accepted once and then
    # upgraded after this check.
    if (
            recorded.get("worktree_dirty") is False and
            requested.get("tracked_worktree_dirty") is True):
        return False
    return True


def _upgrade_manifest_provenance(manifest, requested_extra):
    """Add a stable tracked-source hash to a compatible legacy manifest."""
    recorded = manifest.get("quantum_package_checkout")
    requested = requested_extra.get("quantum_package_checkout")
    if not isinstance(recorded, dict) or not isinstance(requested, dict):
        return manifest
    tracked_diff = requested.get("git_diff_sha256")
    if (
            tracked_diff is None or
            recorded.get("git_diff_sha256") is not None or
            recorded.get("git_sha") != requested.get("git_sha")):
        return manifest
    upgraded = dict(manifest)
    checkout = dict(recorded)
    checkout["git_diff_sha256"] = tracked_diff
    checkout["tracked_worktree_dirty"] = requested.get(
        "tracked_worktree_dirty"
    )
    checkout["git_diff_sha256_backfilled"] = True
    upgraded["quantum_package_checkout"] = checkout
    return upgraded


def _canonical_formula_name(name):
    """Return the conventional output label for a composition-derived name."""
    return _FORMULA_NAME_ALIASES.get(name, name)


def get_calculation_name(template, molecule=None):
    """Return the dataset label used for calculation folders.

    Most geometries retain the historical molecular-formula label (for example,
    H4_linear -> H4). Geometry scans that share a formula but are not the same
    dataset receive an explicit label so they cannot silently reuse one another's
    files.
    """
    explicit_molecule = molecule is not None
    if molecule is None:
        from synof.config import MOLECULE
        molecule = MOLECULE
    mode = str(molecule).strip()
    if mode in _GEOMETRY_DATASET_ALIASES:
        return _GEOMETRY_DATASET_ALIASES[mode]
    if explicit_molecule:
        from .template import generate_atom_geometry
        return get_molecule_name_from_geometry(
            generate_atom_geometry(1.0, molecule=mode)
        )
    return get_molecule_name(template)


def get_molecule_name_from_geometry(geometry_string):
    """
    Extract molecule name from an atom geometry string.
    """
    # Extract element symbols from geometry string
    elements = re.findall(r'^\s*([A-Z][a-z]?)\s+', geometry_string, re.MULTILINE)
    
    if not elements:
        return "Unknown"
    
    # Count occurrences of each element
    element_counts = Counter(elements)
    
    # Build molecule name (e.g., "Be2", "H4", "H2O")
    molecule_name = ""
    for element in sorted(element_counts.keys()):
        count = element_counts[element]
        molecule_name += element
        if count > 1:
            molecule_name += str(count)
    
    return _canonical_formula_name(molecule_name)


def get_molecule_name(template):
    """
    Extract molecule name from PySCF template or geometry generator.
    First tries to parse from template, falls back to geometry generator.
    """
    # Try to parse from template first
    atom_match = re.search(r'atom\s*=\s*f?"""(.*?)"""', template, re.DOTALL)
    
    if atom_match:
        atom_block = atom_match.group(1)
        
        # Check if it's a placeholder
        if '{ATOM_SPEC}' in atom_block:
            # Import here to avoid circular imports
            from .template import generate_atom_geometry
            # Use a dummy R value to get the geometry structure
            dummy_geometry = generate_atom_geometry(1.0)
            return get_molecule_name_from_geometry(dummy_geometry)
        
        # Extract element symbols
        elements = re.findall(r'^\s*([A-Z][a-z]?)\s+', atom_block, re.MULTILINE)
        
        if elements:
            element_counts = Counter(elements)
            molecule_name = ""
            for element in sorted(element_counts.keys()):
                count = element_counts[element]
                molecule_name += element
                if count > 1:
                    molecule_name += str(count)
            return _canonical_formula_name(molecule_name)
    
    return "Unknown"
