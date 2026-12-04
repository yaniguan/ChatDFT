"""Clean, DFT-calibrated structure builders for gas molecules, slabs, symmetric slabs, and alloys."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import ase
import ase.build
import ase.constraints
import ase.io
import numpy as np
from ase import Atoms

from chatdft.structure.constants import (
    ADSORBATE_TEMPLATES,
    DFT_LATTICE_PBE,
    GAS_SPECIES_CATALOG,
)


def sort_atoms_preserving_constraints(atoms: Atoms) -> Atoms:
    """Group identical chemical symbols contiguously for clean VASP POTCAR order while remapping FixAtoms."""
    order = np.lexsort((atoms.positions[:, 2], atoms.get_atomic_numbers()))
    # Keep slab atoms before adsorbate atoms within same species if tagged, else group by symbol appearance order
    seen_order: Dict[str, int] = {}
    for sym in atoms.get_chemical_symbols():
        if sym not in seen_order:
            seen_order[sym] = len(seen_order)
    order = sorted(range(len(atoms)), key=lambda idx: (seen_order[atoms[idx].symbol], atoms.positions[idx, 2]))

    inv_map = {old_i: new_i for new_i, old_i in enumerate(order)}
    new_atoms = atoms[order]
    new_constraints = []
    for c in atoms.constraints:
        if isinstance(c, ase.constraints.FixAtoms):
            remapped = sorted(inv_map[int(i)] for i in c.index if int(i) in inv_map)
            new_constraints.append(ase.constraints.FixAtoms(indices=remapped))
        else:
            new_constraints.append(deepcopy(c))
    new_atoms.set_constraint(new_constraints)
    return new_atoms


def write_poscar(atoms: Atoms, path: Path | str, sort_elements: bool = True) -> List[str]:
    """Write VASP5 POSCAR with contiguous element blocks and return ordered unique element list."""
    out_atoms = sort_atoms_preserving_constraints(atoms) if sort_elements else atoms.copy()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ase.io.write(str(p), out_atoms, format="vasp", direct=False, vasp5=True)
    unique_elems: List[str] = []
    for s in out_atoms.get_chemical_symbols():
        if not unique_elems or unique_elems[-1] != s:
            unique_elems.append(s)
    return unique_elems


def infer_gas_metadata(name_or_formula: str, atoms: Atoms) -> Dict[str, Any]:
    """Determine IdealGasThermo geometry ('monatomic'|'linear'|'nonlinear'), symmetry number σ, and spin S."""
    key = name_or_formula.strip()
    if key in GAS_SPECIES_CATALOG:
        cat = GAS_SPECIES_CATALOG[key]
        return {
            "geometry": cat["geometry"],
            "symmetrynumber": int(cat["sigma"]),
            "spin": float(cat["spin"]),
            "liquid_eq_pressure_Pa": cat.get("liquid_eq_pressure_Pa"),
        }

    formula = atoms.get_chemical_formula()
    if formula in GAS_SPECIES_CATALOG:
        cat = GAS_SPECIES_CATALOG[formula]
        return {
            "geometry": cat["geometry"],
            "symmetrynumber": int(cat["sigma"]),
            "spin": float(cat["spin"]),
            "liquid_eq_pressure_Pa": cat.get("liquid_eq_pressure_Pa"),
        }

    if len(atoms) == 1:
        return {"geometry": "monatomic", "symmetrynumber": 1, "spin": 0.0, "liquid_eq_pressure_Pa": None}

    inertias = np.sort(atoms.get_moments_of_inertia())
    is_linear = bool(inertias[0] < 1e-3 and inertias[-1] > 1e-3)
    sigma = 1
    if len(atoms) == 2 and atoms[0].symbol == atoms[1].symbol:
        sigma = 2

    # Try pymatgen PointGroupAnalyzer if installed for exact rotational symmetry number
    try:
        from pymatgen.core import Molecule
        from pymatgen.symmetry.analyzer import PointGroupAnalyzer

        mol = Molecule(atoms.get_chemical_symbols(), atoms.get_positions())
        pga = PointGroupAnalyzer(mol)
        sigma = int(pga.get_rotational_symmetry_number())
    except Exception:
        pass

    # Odd electron count implies doublet radical (S = 0.5)
    total_z = sum(atoms.get_atomic_numbers())
    spin = 0.5 if (total_z % 2 == 1) else 0.0
    return {
        "geometry": "linear" if is_linear else "nonlinear",
        "symmetrynumber": max(1, sigma),
        "spin": spin,
        "liquid_eq_pressure_Pa": None,
    }


def build_gas_molecule(
    spec: str,
    *,
    smiles: Optional[str] = None,
    box_size: float = 20.0,
) -> Tuple[Atoms, Dict[str, Any]]:
    """Build gas-phase molecule in a periodic cubic box from formula, G2 name, SMILES, or file path."""
    p = Path(spec)
    atoms: Optional[Atoms] = None

    if p.exists() and p.is_file():
        atoms = ase.io.read(str(p))
    else:
        try:
            atoms = ase.build.molecule(spec)
        except Exception:
            if spec in ADSORBATE_TEMPLATES:
                tpl = ADSORBATE_TEMPLATES[spec]
                atoms = Atoms(
                    symbols=[x[0] for x in tpl["atoms"]],
                    positions=[x[1] for x in tpl["atoms"]],
                )
            else:
                smi = smiles or GAS_SPECIES_CATALOG.get(spec, {}).get("smiles") or spec
                from ase.data.pubchem import pubchem_atoms_search

                atoms = pubchem_atoms_search(smiles=smi)

    atoms = atoms.copy()
    atoms.set_constraint([])
    atoms.set_cell([box_size, box_size, box_size])
    atoms.set_pbc([True, True, True])
    atoms.center()
    meta = infer_gas_metadata(spec, atoms)
    return atoms, meta


def cluster_slab_layers(atoms: Atoms, tol_A: float = 0.35) -> List[List[int]]:
    """Group slab atom indices into discrete z-layers sorted from bottom to top."""
    z_vals = atoms.positions[:, 2]
    sorted_idx = np.argsort(z_vals)
    layers: List[List[int]] = []
    current_layer: List[int] = [int(sorted_idx[0])]
    current_z = float(z_vals[sorted_idx[0]])

    for idx in sorted_idx[1:]:
        z = float(z_vals[idx])
        if abs(z - current_z) <= tol_A:
            current_layer.append(int(idx))
            current_z = float(np.mean([z_vals[i] for i in current_layer]))
        else:
            layers.append(current_layer)
            current_layer = [int(idx)]
            current_z = z
    layers.append(current_layer)
    return layers


def make_symmetric_slab(atoms: Atoms, c_length: float = 60.0) -> Atoms:
    """Exact Sautet-group symmetric slab inversion matching `/u/home/y/yaniguan/forsub/symm.py`."""
    slab = atoms.copy()
    slab.center(axis=2)
    layers = cluster_slab_layers(slab, tol_A=0.25)
    base_indices = layers[0]
    base_center = slab.positions[base_indices].mean(axis=0)

    inverted_list = []
    for atom in slab:
        if atom.index not in base_indices:
            dup = deepcopy(atom)
            dup.position = 2.0 * base_center - atom.position
            inverted_list.append(dup)

    combined = slab + Atoms(inverted_list)
    combined.set_constraint([ase.constraints.FixAtoms(indices=base_indices)])
    cell = combined.get_cell().copy()
    cell[2, :] = [0.0, 0.0, float(c_length)]
    combined.set_cell(cell)
    combined.set_pbc([True, True, True])
    combined.center(axis=2)
    return combined


def build_slab(
    metal_or_path: str = "Pt",
    *,
    facet: str = "111",
    size: Tuple[int, int, int] = (3, 3, 4),
    vacuum: float = 15.0,
    fix_bottom_layers: int = 2,
    symmetric: bool = False,
    symmetric_c: float = 60.0,
    lattice_a: Optional[float] = None,
    dopant: Optional[str] = None,
    n_dopants: int = 0,
) -> Atoms:
    """Build DFT-calibrated surface slab (or load & constrain existing POSCAR/CIF)."""
    src = Path(metal_or_path)
    if src.exists() and src.is_file():
        slab = ase.io.read(str(src))
        slab.set_pbc([True, True, True])
    else:
        elem = metal_or_path.strip()
        info = DFT_LATTICE_PBE.get(elem, {"crystal": "fcc", "a": None})
        a0 = lattice_a or info.get("a")
        cryst = info.get("crystal", "fcc")
        nx, ny, nlayers = int(size[0]), int(size[1]), int(size[2])
        fac = str(facet).strip()

        if cryst == "fcc" and fac in ("111", "100", "110", "211"):
            fn = getattr(ase.build, f"fcc{fac}")
            slab = fn(elem, size=(nx, ny, nlayers), a=a0, vacuum=vacuum / 2.0)
        elif cryst == "bcc" and fac in ("110", "100", "111"):
            fn = getattr(ase.build, f"bcc{fac}")
            slab = fn(elem, size=(nx, ny, nlayers), a=a0, vacuum=vacuum / 2.0)
        elif cryst == "hcp" and fac in ("0001", "10m10"):
            fn = getattr(ase.build, f"hcp{fac}")
            c0 = info.get("c")
            slab = fn(elem, size=(nx, ny, nlayers), a=a0, c=c0, vacuum=vacuum / 2.0)
        else:
            # General Miller index cleavage
            miller = tuple(int(ch) for ch in fac) if len(fac) == 3 and fac.isdigit() else (1, 1, 1)
            bulk = ase.build.bulk(elem, a=a0, cubic=True)
            slab = ase.build.surface(bulk, miller, layers=nlayers, vacuum=vacuum / 2.0)
            slab = slab.repeat((nx, ny, 1))

        slab.set_pbc([True, True, True])

    # Optional surface doping (replace top-layer atom(s))
    if dopant and n_dopants > 0:
        layers = cluster_slab_layers(slab)
        top_layer = layers[-1]
        for idx in top_layer[: min(n_dopants, len(top_layer))]:
            slab[idx].symbol = dopant

    if symmetric:
        return make_symmetric_slab(slab, c_length=symmetric_c)

    # Set total vacuum thickness cleanly and fix bottom layers
    z_span = float(slab.positions[:, 2].max() - slab.positions[:, 2].min())
    cell = slab.get_cell().copy()
    cell[2, :] = [0.0, 0.0, z_span + float(vacuum)]
    slab.set_cell(cell)
    slab.center(axis=2)

    layers = cluster_slab_layers(slab)
    n_fix = min(max(0, int(fix_bottom_layers)), max(0, len(layers) - 1))
    fixed_indices = sorted(idx for layer in layers[:n_fix] for idx in layer)
    if fixed_indices:
        slab.set_constraint([ase.constraints.FixAtoms(indices=fixed_indices)])
    return slab


def build_adsorbate_atoms(adsorbate: str, smiles: Optional[str] = None) -> Tuple[Atoms, int, float]:
    """Return (Atoms, default_anchor_index, recommended_height_A) for an adsorbate."""
    clean = adsorbate.strip().rstrip("*")
    if clean in ADSORBATE_TEMPLATES:
        tpl = ADSORBATE_TEMPLATES[clean]
        ads = Atoms(
            symbols=[x[0] for x in tpl["atoms"]],
            positions=[x[1] for x in tpl["atoms"]],
        )
        return ads, int(tpl.get("anchor", 0)), float(tpl.get("height", 1.90))

    mol, _ = build_gas_molecule(clean, smiles=smiles, box_size=15.0)
    mol.positions -= mol.positions.mean(axis=0)
    # Pick lowest-coordination heavy atom (or first heavy atom) as default anchor
    heavy = [i for i, s in enumerate(mol.get_chemical_symbols()) if s != "H"]
    anchor = heavy[0] if heavy else 0
    return mol, anchor, 2.00
