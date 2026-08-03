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
