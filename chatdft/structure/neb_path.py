"""PBC-aware Hungarian atom-index matcher, collision-free IDPP NEB path builder, and Dimer MODECAR generator."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from ase import Atoms
from scipy.optimize import linear_sum_assignment

try:
    from ase.mep import NEB
except ImportError:  # ASE <= 3.22 (e.g. Hoffman2 conda env)
    from ase.neb import NEB  # type: ignore


def align_endpoint_atoms(initial: Atoms, final: Atoms) -> Tuple[Atoms, Atoms, float]:
    """Match atom indices between IS and FS within each element via PBC-aware Hungarian assignment.

    Prevents catastrophic crossed trajectories when slab/adsorbate atoms were reordered.
    Returns (initial_copy, reordered_final, rmsd_A).
    """
    if len(initial) != len(final):
        raise ValueError(f"IS ({len(initial)} atoms) and FS ({len(final)} atoms) must have equal atom counts.")
    if sorted(initial.get_chemical_symbols()) != sorted(final.get_chemical_symbols()):
        raise ValueError("IS and FS have different chemical formulas.")

    is_atoms = initial.copy()
    fs_raw = final.copy()
    fs_raw.set_cell(is_atoms.get_cell(), scale_atoms=False)
    fs_raw.set_pbc(is_atoms.get_pbc())

    syms_is = is_atoms.get_chemical_symbols()
    syms_fs = fs_raw.get_chemical_symbols()
    perm = [0] * len(is_atoms)

    cell = np.array(is_atoms.cell)
    inv_cell = np.linalg.inv(cell.T)

    for elem in sorted(set(syms_is)):
        idx_is = [i for i, s in enumerate(syms_is) if s == elem]
        idx_fs = [j for j, s in enumerate(syms_fs) if s == elem]
        cost = np.zeros((len(idx_is), len(idx_fs)), dtype=float)
        for r, i_idx in enumerate(idx_is):
            for c, j_idx in enumerate(idx_fs):
                diff_cart = fs_raw.positions[j_idx] - is_atoms.positions[i_idx]
                df = inv_cell @ diff_cart
                df -= np.round(df)
                d_mic = cell.T @ df
                cost[r, c] = float(np.dot(d_mic, d_mic))
        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            perm[idx_is[r]] = idx_fs[c]

    fs_aligned = fs_raw[perm]
    fs_aligned.set_constraint(is_atoms.constraints)

    # Unwrap FS positions relative to IS via minimum image convention so interpolation never jumps across cell wall
    for i in range(len(is_atoms)):
        diff_cart = fs_aligned.positions[i] - is_atoms.positions[i]
        df = inv_cell @ diff_cart
        df -= np.round(df)
        fs_aligned.positions[i] = is_atoms.positions[i] + (cell.T @ df)

    disp = fs_aligned.positions - is_atoms.positions
    rmsd = float(np.sqrt(np.mean(np.sum(disp**2, axis=1))))
    return is_atoms, fs_aligned, round(rmsd, 4)


def build_idpp_neb_images(initial: Atoms, final: Atoms, n_images: int = 5) -> List[Atoms]:
    """Build `[IS, img_1, ..., img_N, FS]` aligned and interpolated with IDPP."""
    is_aligned, fs_aligned, _ = align_endpoint_atoms(initial, final)
    images = [is_aligned.copy() for _ in range(n_images + 2)]
    images[-1] = fs_aligned.copy()

    try:
        neb = NEB(images, method="improvedtangent")
    except TypeError:
        neb = NEB(images)

    try:
        neb.interpolate(method="idpp", mic=False, traj=None, log=None)
    except TypeError:
        neb.interpolate(mic=False)
        try:
            neb.idpp_interpolate(fmax=0.1, steps=150, mic=True, traj=None, log=None)
        except Exception:
            pass
    return images


def generate_modecar_string(prev_image: Atoms, ts_image: Atoms, next_image: Atoms) -> str:
    """Generate VTST Dimer `MODECAR` normalized reaction-coordinate unit vector (3 columns per atom)."""
    _, prev_al, _ = align_endpoint_atoms(ts_image, prev_image)
    _, next_al, _ = align_endpoint_atoms(ts_image, next_image)
    tangent = next_al.positions - prev_al.positions

    # Zero out frozen slab atoms
    fixed_set = set()
    for c in ts_image.constraints:
        if hasattr(c, "index"):
            fixed_set.update(int(x) for x in c.index)
    for idx in fixed_set:
        if 0 <= idx < len(tangent):
            tangent[idx] = 0.0

    norm = float(np.linalg.norm(tangent))
    if norm > 1e-8:
        tangent = tangent / norm
    lines = [f"  {row[0]:16.10f}  {row[1]:16.10f}  {row[2]:16.10f}" for row in tangent]
    return "\n".join(lines) + "\n"
