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
}


CALCULATION_MANIFEST = "calculation_dataset.json"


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
    skipped_directories = {
        "block_discovery", "index_discovery", "plots", "pysr_runs"
    }
    for root, directories, filenames in os.walk(directory):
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


def get_calculation_directory(
        template, molecule=None, basis=None, parent=None):
    """Resolve the basis-aware dataset directory.

    New datasets use ``<dataset>__basis_<basis>_calculations``. An existing
    legacy ``<dataset>_calculations`` directory remains in use only when all
    basis information recorded inside it matches the requested basis. This
    makes changing ``config.BASIS`` sufficient to switch datasets without
    mixing or deleting earlier calculations. Unless ``parent`` is supplied,
    paths are anchored to the repository root rather than the caller's cwd.
    """
    if basis is None:
        from synof.config import BASIS
        basis = BASIS
    if parent is None:
        parent = _default_calculation_parent()
    requested = normalize_basis_name(basis)
    dataset = get_calculation_name(template, molecule=molecule)
    basis_directory = _calculation_path(
        parent,
        f"{dataset}__basis_{basis_directory_slug(basis)}_calculations",
    )
    basis_directory_exists = os.path.isdir(basis_directory)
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
        directory, template, molecule=None, basis=None, extra=None):
    """Create or validate the metadata identifying one calculation dataset."""
    if basis is None:
        from synof.config import BASIS
        basis = BASIS
    if molecule is None:
        from synof.config import MOLECULE
        molecule = MOLECULE
    dataset = get_calculation_name(template, molecule=molecule)
    requested = normalize_basis_name(basis)
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, CALCULATION_MANIFEST)
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        recorded = normalize_basis_name(manifest.get("basis", ""))
        if recorded != requested or manifest.get("dataset") != dataset:
            raise ValueError(
                f"calculation manifest '{path}' does not match dataset "
                f"{dataset!r} with basis {basis!r}"
            )
        return path

    payload = {
        "schema_version": 1,
        "dataset": dataset,
        "geometry_mode": str(molecule),
        "basis": str(basis),
        "basis_normalized": requested,
    }
    if extra:
        payload.update(extra)
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)
    return path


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
