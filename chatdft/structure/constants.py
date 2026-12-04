"""Physical constants, DFT-calibrated lattice parameters, gas symmetry/spin catalog, and radii."""

from __future__ import annotations

from typing import Any, Dict, Tuple

# DFT-PBE equilibrium lattice constants (Angstrom) & crystal structures
# Prevents artificial lateral strain when bottom slab layers are fixed.
DFT_LATTICE_PBE: Dict[str, Dict[str, Any]] = {
    "Pt": {"crystal": "fcc", "a": 3.976},
    "Pd": {"crystal": "fcc", "a": 3.956},
    "Cu": {"crystal": "fcc", "a": 3.635},
    "Ag": {"crystal": "fcc", "a": 4.152},
    "Au": {"crystal": "fcc", "a": 4.160},
    "Ni": {"crystal": "fcc", "a": 3.520},
    "Rh": {"crystal": "fcc", "a": 3.840},
    "Ir": {"crystal": "fcc", "a": 3.875},
    "Al": {"crystal": "fcc", "a": 4.040},
    "Pb": {"crystal": "fcc", "a": 5.030},
    "Fe": {"crystal": "bcc", "a": 2.834},
    "Mo": {"crystal": "bcc", "a": 3.163},
    "W": {"crystal": "bcc", "a": 3.185},
    "V": {"crystal": "bcc", "a": 2.997},
    "Nb": {"crystal": "bcc", "a": 3.322},
    "Cr": {"crystal": "bcc", "a": 2.850},
    "Ru": {"crystal": "hcp", "a": 2.726, "c": 4.306},
    "Co": {"crystal": "hcp", "a": 2.505, "c": 4.060},
    "Os": {"crystal": "hcp", "a": 2.755, "c": 4.342},
    "Re": {"crystal": "hcp", "a": 2.775, "c": 4.479},
    "Zn": {"crystal": "hcp", "a": 2.662, "c": 5.048},
    "Ti": {"crystal": "hcp", "a": 2.936, "c": 4.646},
    "Zr": {"crystal": "hcp", "a": 3.237, "c": 5.172},
}

MAGNETIC_ELEMENTS: Dict[str, float] = {
    "Fe": 2.5,
    "Co": 1.8,
    "Ni": 1.0,
    "Mn": 3.0,
    "Cr": 2.0,
}

# Standard gas-phase species catalog for IdealGasThermo & open-shell spin handling:
#   sigma: rotational symmetry number
#   geometry: "monatomic" | "linear" | "nonlinear"
#   spin: total electronic spin S (0 for singlet, 0.5 for doublet, 1.0 for triplet O2)
#   smiles: fallback SMILES if not in ASE's G2 molecule database
GAS_SPECIES_CATALOG: Dict[str, Dict[str, Any]] = {
    "H2": {"geometry": "linear", "sigma": 2, "spin": 0.0, "smiles": "[HH]"},
    "N2": {"geometry": "linear", "sigma": 2, "spin": 0.0, "smiles": "N#N"},
    "O2": {"geometry": "linear", "sigma": 2, "spin": 1.0, "smiles": "O=O"},
    "CO": {"geometry": "linear", "sigma": 1, "spin": 0.0, "smiles": "[C-]#[O+]"},
    "CO2": {"geometry": "linear", "sigma": 2, "spin": 0.0, "smiles": "O=C=O"},
    "NO": {"geometry": "linear", "sigma": 1, "spin": 0.5, "smiles": "[N]=O"},
    "N2O": {"geometry": "linear", "sigma": 1, "spin": 0.0, "smiles": "[N-]=[N+]=O"},
    "C2H2": {"geometry": "linear", "sigma": 2, "spin": 0.0, "smiles": "C#C"},
    "HCN": {"geometry": "linear", "sigma": 1, "spin": 0.0, "smiles": "C#N"},
    "HCl": {"geometry": "linear", "sigma": 1, "spin": 0.0, "smiles": "Cl"},
    "H2O": {
        "geometry": "nonlinear",
        "sigma": 2,
        "spin": 0.0,
        "smiles": "O",
        "liquid_eq_pressure_Pa": 3534.0,  # Vapor pressure of H2O(l) at 298.15 K
    },
    "H2O2": {"geometry": "nonlinear", "sigma": 2, "spin": 0.0, "smiles": "OO"},
    "NH3": {"geometry": "nonlinear", "sigma": 3, "spin": 0.0, "smiles": "N"},
    "N2H4": {"geometry": "nonlinear", "sigma": 2, "spin": 0.0, "smiles": "NN"},
    "CH4": {"geometry": "nonlinear", "sigma": 12, "spin": 0.0, "smiles": "C"},
    "C2H4": {"geometry": "nonlinear", "sigma": 4, "spin": 0.0, "smiles": "C=C"},
    "C2H6": {"geometry": "nonlinear", "sigma": 6, "spin": 0.0, "smiles": "CC"},
    "C3H6": {"geometry": "nonlinear", "sigma": 1, "spin": 0.0, "smiles": "C=CC"},
    "C3H8": {"geometry": "nonlinear", "sigma": 2, "spin": 0.0, "smiles": "CCC"},
    "C4H8": {"geometry": "nonlinear", "sigma": 1, "spin": 0.0, "smiles": "C=CCC"},
    "C4H10": {"geometry": "nonlinear", "sigma": 2, "spin": 0.0, "smiles": "CCCC"},
    "CH3OH": {"geometry": "nonlinear", "sigma": 1, "spin": 0.0, "smiles": "CO"},
    "C2H5OH": {"geometry": "nonlinear", "sigma": 1, "spin": 0.0, "smiles": "CCO"},
    "CH2O": {"geometry": "nonlinear", "sigma": 2, "spin": 0.0, "smiles": "C=O"},
    "HCOOH": {"geometry": "nonlinear", "sigma": 1, "spin": 0.0, "smiles": "OC=O"},
    "CH3COOH": {"geometry": "nonlinear", "sigma": 1, "spin": 0.0, "smiles": "CC(=O)O"},
    "CH3COCH3": {"geometry": "nonlinear", "sigma": 2, "spin": 0.0, "smiles": "CC(=O)C"},
    "NO2": {"geometry": "nonlinear", "sigma": 2, "spin": 0.5, "smiles": "O=[N]=O"},
    "HNO3": {"geometry": "nonlinear", "sigma": 1, "spin": 0.0, "smiles": "O[N+](=O)[O-]"},
    "OH": {"geometry": "linear", "sigma": 1, "spin": 0.5, "smiles": "[OH]"},
    "CH3": {"geometry": "nonlinear", "sigma": 6, "spin": 0.5, "smiles": "[CH3]"},
    "Ar": {"geometry": "monatomic", "sigma": 1, "spin": 0.0, "smiles": "[Ar]"},
    "He": {"geometry": "monatomic", "sigma": 1, "spin": 0.0, "smiles": "[He]"},
}

# Standard PAW_PBE valence electron counts (ZVAL) used as fallback when POTCAR isn't stored locally
STANDARD_PAW_ZVAL: Dict[str, float] = {
    "H": 1.0,
    "He": 2.0,
    "Li": 1.0,
    "Be": 2.0,
    "B": 3.0,
    "C": 4.0,
    "N": 5.0,
    "O": 6.0,
    "F": 7.0,
    "Na": 1.0,
    "Mg": 2.0,
    "Al": 3.0,
    "Si": 4.0,
    "P": 5.0,
    "S": 6.0,
    "Cl": 7.0,
    "K": 7.0,
    "Ca": 8.0,
    "Ti": 4.0,
    "V": 5.0,
    "Cr": 6.0,
    "Mn": 7.0,
    "Fe": 8.0,
    "Co": 9.0,
    "Ni": 10.0,
    "Cu": 11.0,
    "Zn": 12.0,
    "Ga": 3.0,
    "Ge": 4.0,
    "Ru": 8.0,
    "Rh": 9.0,
    "Pd": 10.0,
    "Ag": 11.0,
    "Sn": 4.0,
    "Cs": 9.0,
    "W": 6.0,
    "Re": 7.0,
    "Os": 8.0,
    "Ir": 9.0,
    "Pt": 10.0,
    "Au": 11.0,
    "Pb": 4.0,
}

# Common surface adsorbates with default anchor atom index and height (Angstrom)
ADSORBATE_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "H": {"atoms": [("H", (0.0, 0.0, 0.0))], "anchor": 0, "height": 1.55},
    "O": {"atoms": [("O", (0.0, 0.0, 0.0))], "anchor": 0, "height": 1.65},
    "N": {"atoms": [("N", (0.0, 0.0, 0.0))], "anchor": 0, "height": 1.65},
    "C": {"atoms": [("C", (0.0, 0.0, 0.0))], "anchor": 0, "height": 1.65},
    "S": {"atoms": [("S", (0.0, 0.0, 0.0))], "anchor": 0, "height": 1.95},
    "OH": {"atoms": [("O", (0.0, 0.0, 0.0)), ("H", (0.70, 0.0, 0.68))], "anchor": 0, "height": 1.95},
    "OOH": {
        "atoms": [("O", (0.0, 0.0, 0.0)), ("O", (0.95, 0.0, 1.08)), ("H", (0.55, 0.72, 1.62))],
        "anchor": 0,
        "height": 2.00,
    },
    "H2O": {
        "atoms": [("O", (0.0, 0.0, 0.0)), ("H", (0.76, 0.0, 0.59)), ("H", (-0.76, 0.0, 0.59))],
        "anchor": 0,
        "height": 2.30,
    },
    "CO": {"atoms": [("C", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 1.15))], "anchor": 0, "height": 1.90},
    "NO": {"atoms": [("N", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 1.17))], "anchor": 0, "height": 1.90},
    "CHO": {
        "atoms": [("C", (0.0, 0.0, 0.0)), ("O", (0.98, 0.0, 0.72)), ("H", (-0.94, 0.0, 0.58))],
        "anchor": 0,
        "height": 1.98,
    },
    "COH": {
        "atoms": [("C", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 1.32)), ("H", (0.82, 0.0, 1.84))],
        "anchor": 0,
        "height": 1.85,
    },
    "COOH": {
        "atoms": [
            ("C", (0.0, 0.0, 0.0)),
            ("O", (0.98, 0.0, 0.70)),
            ("O", (-1.04, 0.0, 0.80)),
            ("H", (-0.82, 0.0, 1.75)),
        ],
        "anchor": 0,
        "height": 1.98,
    },
    "HCOO": {
        "atoms": [
            ("O", (-1.12, 0.0, 0.0)),
            ("C", (0.0, 0.0, 0.55)),
            ("O", (1.12, 0.0, 0.0)),
            ("H", (0.0, 0.0, 1.65)),
        ],
        "anchor": 0,
        "bidentate_anchors": (0, 2),
        "height": 2.05,
    },
    "OCH3": {
        "atoms": [
            ("O", (0.0, 0.0, 0.0)),
            ("C", (0.0, 0.0, 1.42)),
            ("H", (1.03, 0.0, 1.78)),
            ("H", (-0.51, 0.89, 1.78)),
            ("H", (-0.51, -0.89, 1.78)),
        ],
        "anchor": 0,
        "height": 1.95,
    },
    "NH": {"atoms": [("N", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.02))], "anchor": 0, "height": 1.75},
    "NH2": {
        "atoms": [("N", (0.0, 0.0, 0.0)), ("H", (0.82, 0.0, 0.60)), ("H", (-0.82, 0.0, 0.60))],
        "anchor": 0,
        "height": 1.95,
    },
    "NH3": {
        "atoms": [
            ("N", (0.0, 0.0, 0.0)),
            ("H", (0.94, 0.0, 0.38)),
            ("H", (-0.47, 0.81, 0.38)),
            ("H", (-0.47, -0.81, 0.38)),
        ],
        "anchor": 0,
        "height": 2.15,
    },
    "CH": {"atoms": [("C", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.09))], "anchor": 0, "height": 1.75},
    "CH2": {
        "atoms": [("C", (0.0, 0.0, 0.0)), ("H", (0.90, 0.0, 0.62)), ("H", (-0.90, 0.0, 0.62))],
        "anchor": 0,
        "height": 1.90,
    },
    "CH3": {
        "atoms": [
            ("C", (0.0, 0.0, 0.0)),
            ("H", (1.03, 0.0, 0.36)),
            ("H", (-0.51, 0.89, 0.36)),
            ("H", (-0.51, -0.89, 0.36)),
        ],
        "anchor": 0,
        "height": 2.02,
    },
}


def auto_kpoints_for_slab(cell_lengths: Tuple[float, float, float], kspacing_inv_A: float = 0.22) -> Tuple[int, int, int]:
    """Compute sensible (kx, ky, 1) mesh from lateral slab lattice constants."""
    import math

    a, b, _ = cell_lengths
    kx = max(1, int(math.ceil((2.0 * math.pi / max(a, 1.0)) / kspacing_inv_A / 2.0)))
    ky = max(1, int(math.ceil((2.0 * math.pi / max(b, 1.0)) / kspacing_inv_A / 2.0)))
    # Sautet-group practical convention: ~30 / a_Angstrom
    kx = max(1, int(round(32.0 / max(a, 1.0))))
    ky = max(1, int(round(32.0 / max(b, 1.0))))
    return (kx, ky, 1)
