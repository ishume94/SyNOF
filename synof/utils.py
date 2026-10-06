import re 
from collections import Counter


# Shared by the plotting routines, including standalone convergence plots.
PLOT_STYLE = {
    "font.size": 14,
    "axes.labelsize": 18,
    "axes.titlesize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "figure.titlesize": 20,
    "figure.figsize": (9, 6),
    "svg.fonttype": "none",
}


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
    
    return molecule_name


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
            return molecule_name
    
    return "Unknown"
