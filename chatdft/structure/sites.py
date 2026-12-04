"""Exhaustive symmetry-aware adsorption site enumeration, multi-pose placement, clash guard, & migration analysis."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from scipy.spatial import Delaunay

from chatdft.structure.builder import build_adsorbate_atoms, cluster_slab_layers
from chatdft.structure.constants import ADSORBATE_TEMPLATES


@dataclass
class AdsorptionSite:
    site_id: str
    site_type: str  # "ontop" | "bridge" | "hollow_3f" | "hollow_fcc" | "hollow_hcp" | "hollow_4f"
    position_xyz: Tuple[float, float, float]
    coordinating_atoms: List[int] = field(default_factory=list)
    chemical_env: str = ""  # e.g. "Pt" or "Pt-Ru" or "Pt2-Ru_hcp"


@dataclass
class AdsorptionCandidate:
    candidate_id: str
    adsorbate: str
    site: AdsorptionSite
    anchor_index: int
    anchor_symbol: str
    rotation_deg: float
    tilt_deg: float
    mode: str  # "monodentate" | "bidentate" | "flat"
    atoms: Atoms
    min_ads_slab_dist_A: float


def _wrap_xy(xy: np.ndarray, cell_2d: np.ndarray) -> np.ndarray:
    inv_cell = np.linalg.inv(cell_2d.T)
    frac = inv_cell @ xy
    frac_wrapped = frac - np.floor(frac + 1e-7)
    frac_wrapped[np.abs(frac_wrapped - 1.0) < 1e-6] = 0.0
    return (cell_2d.T @ frac_wrapped)


def _min_pbc_xy_dist(xy_a: np.ndarray, xy_b: np.ndarray, cell_2d: np.ndarray) -> float:
    inv_cell = np.linalg.inv(cell_2d.T)
    df = inv_cell @ (xy_a - xy_b)
    df -= np.round(df)
    dcart = cell_2d.T @ df
    return float(np.linalg.norm(dcart))


def enumerate_adsorption_sites(
    slab: Atoms,
    *,
    include_types: Sequence[str] = ("ontop", "bridge", "hollow"),
    symm_deduplicate: bool = True,
    xy_tol_A: float = 0.45,
) -> List[AdsorptionSite]:
    """Enumerate chemically distinct top, bridge, and fcc/hcp/4-fold hollow sites on any slab."""
    layers = cluster_slab_layers(slab, tol_A=0.45)
    top_indices = layers[-1]
    sub_indices = layers[-2] if len(layers) >= 2 else []
    sub2_indices = layers[-3] if len(layers) >= 3 else []

    cell_2d = np.array(slab.cell[:2, :2], dtype=float)
    syms = slab.get_chemical_symbols()
    pos = slab.positions

    # Tile top-layer atoms 3x3 in XY so Delaunay triangulation respects periodic boundary conditions
    tiled_pts: List[np.ndarray] = []
    tiled_orig_idx: List[int] = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            shift = di * slab.cell[0, :2] + dj * slab.cell[1, :2]
            for idx in top_indices:
                tiled_pts.append(pos[idx, :2] + shift)
                tiled_orig_idx.append(idx)
    pts_arr = np.array(tiled_pts)

    raw_sites: List[AdsorptionSite] = []
    want_top = "ontop" in include_types or "top" in include_types
    want_bridge = "bridge" in include_types
    want_hollow = any(t.startswith("hollow") or t in ("fcc", "hcp") for t in include_types)

    # 1. Ontop sites
    if want_top:
        for idx in top_indices:
            xy = _wrap_xy(pos[idx, :2], cell_2d)
            # Neighbour composition signature in top + subsurface layer for alloy distinction
            nn_syms = sorted(
                syms[j]
                for j in top_indices + sub_indices
                if j != idx and slab.get_distance(idx, j, mic=True) < 3.25
            )
            env = f"{syms[idx]}({'-'.join(nn_syms[:6])})"
            raw_sites.append(
                AdsorptionSite(
                    site_id="",
                    site_type="ontop",
                    position_xyz=(float(xy[0]), float(xy[1]), float(pos[idx, 2])),
                    coordinating_atoms=[int(idx)],
                    chemical_env=env,
                )
            )

    # 2. Delaunay triangulation for bridge and hollow sites
    if (want_bridge or want_hollow) and len(pts_arr) >= 4:
        # Scale max triangle edge relative to surface nearest-neighbor spacing so large-lattice (100) slabs
        # (where square hypotenuse = sqrt(2) * d_NN ~ 4.0-5.0 A) are handled cleanly!
        nn_candidates = [
            slab.get_distance(i, j, mic=True)
            for idx_a, i in enumerate(top_indices)
            for j in top_indices[idx_a + 1 :]
        ]
        d_nn_surf = min(nn_candidates) if nn_candidates else 2.80
        max_allowed_edge = max(4.5, 1.68 * float(d_nn_surf))

        tri = Delaunay(pts_arr)
        edges_seen = set()
        for simplex in tri.simplices:
            verts_xy = pts_arr[simplex]
            orig_ids = [tiled_orig_idx[v] for v in simplex]
            edge_lens = [
                float(np.linalg.norm(verts_xy[0] - verts_xy[1])),
                float(np.linalg.norm(verts_xy[1] - verts_xy[2])),
                float(np.linalg.norm(verts_xy[2] - verts_xy[0])),
            ]
            max_edge = max(edge_lens)
            min_edge = min(edge_lens)
            if max_edge > max_allowed_edge:
                continue

            # Bridge sites along edges <= 1.25 * min_edge (excludes diagonal across square 4-fold hollow)
            if want_bridge:
                for (va, vb), elen in zip(((0, 1), (1, 2), (2, 0)), edge_lens):
                    if elen > min_edge * 1.28:
                        continue
                    mid_xy = 0.5 * (verts_xy[va] + verts_xy[vb])
                    wrapped = _wrap_xy(mid_xy, cell_2d)
                    ia, ib = orig_ids[va], orig_ids[vb]
                    z_mid = 0.5 * (pos[ia, 2] + pos[ib, 2])
                    key_r = (round(wrapped[0], 2), round(wrapped[1], 2))
                    if key_r in edges_seen:
                        continue
                    edges_seen.add(key_r)
                    pair_syms = "-".join(sorted([syms[ia], syms[ib]]))
                    raw_sites.append(
                        AdsorptionSite(
                            site_id="",
                            site_type="bridge",
                            position_xyz=(float(wrapped[0]), float(wrapped[1]), float(z_mid)),
                            coordinating_atoms=sorted({int(ia), int(ib)}),
                            chemical_env=pair_syms,
                        )
                    )

            # Hollow sites (distinguish 4-fold right-triangle hypotenuse vs 3-fold fcc/hcp)
            if want_hollow:
                if max_edge > min_edge * 1.30:
                    # Right triangle of a square (100) mesh -> 4-fold hollow is midpoint of hypotenuse!
                    hyp_idx = int(np.argmax(edge_lens))
                    ha, hb = ((0, 1), (1, 2), (2, 0))[hyp_idx]
                    center_xy = 0.5 * (verts_xy[ha] + verts_xy[hb])
                    stype = "hollow_4f"
                else:
                    center_xy = verts_xy.mean(axis=0)
                    stype = "hollow_3f"

                wrapped = _wrap_xy(center_xy, cell_2d)
                z_avg = float(np.mean([pos[i, 2] for i in orig_ids]))
                tri_syms = "-".join(sorted(syms[i] for i in orig_ids))

                # Classify fcc vs hcp by checking if a 2nd-layer subsurface atom sits directly underneath
                if stype == "hollow_3f" and sub_indices:
                    sub_dists = [_min_pbc_xy_dist(wrapped, pos[si, :2], cell_2d) for si in sub_indices]
                    if min(sub_dists) < 0.75:
                        sub_el = syms[sub_indices[int(np.argmin(sub_dists))]]
                        stype = "hollow_hcp"
                        tri_syms = f"{tri_syms}|sub:{sub_el}"
                    elif sub2_indices:
                        sub2_dists = [_min_pbc_xy_dist(wrapped, pos[si, :2], cell_2d) for si in sub2_indices]
                        stype = "hollow_fcc" if min(sub2_dists) < 0.75 else "hollow_3f"
                    else:
                        stype = "hollow_fcc"

                raw_sites.append(
                    AdsorptionSite(
                        site_id="",
                        site_type=stype,
                        position_xyz=(float(wrapped[0]), float(wrapped[1]), z_avg),
                        coordinating_atoms=sorted(set(int(i) for i in orig_ids)),
                        chemical_env=tri_syms,
                    )
                )

    # Spatial deduplication inside unit cell + optional chemical-symmetry deduplication
    unique_spatial: List[AdsorptionSite] = []
    for s in raw_sites:
        xy = np.array(s.position_xyz[:2])
        if any(
            s.site_type == u.site_type and _min_pbc_xy_dist(xy, np.array(u.position_xyz[:2]), cell_2d) < xy_tol_A
            for u in unique_spatial
        ):
            continue
        unique_spatial.append(s)

    if symm_deduplicate:
        seen_envs = set()
        deduped: List[AdsorptionSite] = []
        for s in unique_spatial:
            sig = (s.site_type, s.chemical_env)
            if sig in seen_envs:
                continue
            seen_envs.add(sig)
            deduped.append(s)
        unique_spatial = deduped

    counters: Dict[str, int] = {}
    for s in unique_spatial:
        idx = counters.get(s.site_type, 0)
        counters[s.site_type] = idx + 1
        s.site_id = f"{s.site_type}_{idx}"
    return unique_spatial


def _place_adsorbate_on_site(
    slab: Atoms,
    ads_template: Atoms,
    site: AdsorptionSite,
    *,
    anchor_index: int,
    height_A: float,
    rotation_deg: float = 0.0,
    tilt_deg: float = 0.0,
    min_scale_covalent: float = 0.72,
) -> Tuple[Atoms, float]:
    """Place adsorbate onto site with anchor atom at (x, y, z + height), rotate, and resolve steric clashes."""
    ads = ads_template.copy()
    # Shift anchor atom to origin
    ads.positions -= ads.positions[anchor_index].copy()

    if len(ads) > 1 and abs(tilt_deg) > 1e-3:
        ads.rotate(tilt_deg, "x", center=(0.0, 0.0, 0.0))
    if len(ads) > 1 and abs(rotation_deg) > 1e-3:
        ads.rotate(rotation_deg, "z", center=(0.0, 0.0, 0.0))

    target = np.array([site.position_xyz[0], site.position_xyz[1], site.position_xyz[2] + height_A])
    ads.positions += target

    combined = slab.copy() + ads
    n_slab = len(slab)

    # Steric clash lift: ensure every adsorbate atom is >= min_scale_covalent * (r_i + r_j) from all slab atoms
    for _ in range(12):
        min_ratio = 999.0
        min_dist = 999.0
        for ia in range(n_slab, len(combined)):
            ra = covalent_radii[combined[ia].number]
            for islab in range(n_slab):
                rb = covalent_radii[combined[islab].number]
                d = combined.get_distance(ia, islab, mic=True)
                min_dist = min(min_dist, d)
                min_ratio = min(min_ratio, d / max(ra + rb, 0.5))
        if min_ratio >= min_scale_covalent:
            break
        combined.positions[n_slab:, 2] += 0.18

    # Recompute final closest adsorbate-slab distance
    min_final = min(
        combined.get_distance(ia, islab, mic=True)
        for ia in range(n_slab, len(combined))
        for islab in range(n_slab)
    )
    return combined, round(float(min_final), 4)


def _pose_fingerprint(combined: Atoms, n_slab: int) -> Tuple[float, ...]:
    """Sorted inverse-distance fingerprint between adsorbate atoms and nearby slab atoms for pose deduplication."""
    vals: List[float] = []
    for ia in range(n_slab, len(combined)):
        sym_a = combined[ia].symbol
        dists = sorted(combined.get_distance(ia, islab, mic=True) for islab in range(n_slab))[:6]
        vals.extend(round(d, 2) for d in dists)
        vals.append(float(ord(sym_a[0])))
    return tuple(sorted(vals))


def generate_adsorption_candidates(
    slab: Atoms,
    adsorbate: str,
    *,
    smiles: Optional[str] = None,
    site_types: Sequence[str] = ("ontop", "bridge", "hollow"),
    symm_deduplicate: bool = True,
    anchors: Optional[Sequence[int]] = None,
    rotations_deg: Optional[Sequence[float]] = None,
    tilts_deg: Sequence[float] = (0.0,),
    height_override_A: Optional[float] = None,
    include_bidentate: bool = True,
) -> List[AdsorptionCandidate]:
    """Generate clash-free, symmetry-deduplicated adsorption configurations across sites and binding modes."""
    sites = enumerate_adsorption_sites(slab, include_types=site_types, symm_deduplicate=symm_deduplicate)
    ads_atoms, default_anchor, default_h = build_adsorbate_atoms(adsorbate, smiles=smiles)
    height = height_override_A if height_override_A is not None else default_h
    n_slab = len(slab)

    # Determine anchor indices and rotational angles automatically based on adsorbate complexity
    if anchors is None:
        anchor_list = [default_anchor]
    else:
        anchor_list = [int(a) for a in anchors if 0 <= int(a) < len(ads_atoms)] or [default_anchor]

    if rotations_deg is None:
        if len(ads_atoms) == 1:
            rot_list = [0.0]
        elif len(ads_atoms) == 2 and np.linalg.norm(ads_atoms.positions[1, :2] - ads_atoms.positions[0, :2]) < 0.05:
            # Linear vertical diatomic (CO, NO) -> z-rotation invariant when tilt=0
            rot_list = [0.0]
        else:
            rot_list = [0.0, 60.0, 120.0] if symm_deduplicate else [0.0, 60.0, 120.0, 180.0, 240.0, 300.0]
    else:
        rot_list = [float(r) for r in rotations_deg]

    candidates: List[AdsorptionCandidate] = []
    seen_fps: List[Tuple[str, int, Tuple[float, ...]]] = []

    for site in sites:
        for anc in anchor_list:
            for tilt in tilts_deg:
                eff_rots = [0.0] if (len(ads_atoms) == 1 or (len(ads_atoms) == 2 and abs(tilt) < 1e-3 and np.linalg.norm(ads_atoms.positions[1, :2] - ads_atoms.positions[0, :2]) < 0.05)) else rot_list
                for rot in eff_rots:
                    placed, min_d = _place_adsorbate_on_site(
                        slab,
                        ads_atoms,
                        site,
                        anchor_index=anc,
                        height_A=height,
                        rotation_deg=rot,
                        tilt_deg=tilt,
                    )
                    fp = _pose_fingerprint(placed, n_slab)
                    if symm_deduplicate:
                        is_dup = False
                        for st_prev, anc_prev, fp_prev in seen_fps:
                            if st_prev == site.site_type and anc_prev == anc and len(fp) == len(fp_prev):
                                diff = max(abs(a - b) for a, b in zip(fp, fp_prev))
                                if diff < 0.08:
                                    is_dup = True
                                    break
                        if is_dup:
                            continue
                    seen_fps.append((site.site_type, anc, fp))
                    anc_sym = ads_atoms[anc].symbol
                    cid = f"{adsorbate.rstrip('*')}_{site.site_id}_{anc_sym}{anc}_r{int(rot)}_t{int(tilt)}"
                    candidates.append(
                        AdsorptionCandidate(
                            candidate_id=cid,
                            adsorbate=adsorbate.rstrip("*"),
                            site=site,
                            anchor_index=anc,
                            anchor_symbol=anc_sym,
                            rotation_deg=rot,
                            tilt_deg=tilt,
                            mode="monodentate",
                            atoms=placed,
                            min_ads_slab_dist_A=min_d,
                        )
                    )

    # Optional bidentate placement (e.g. HCOO* bridging two adjacent top atoms)
    clean_name = adsorbate.strip().rstrip("*")
    tpl = ADSORBATE_TEMPLATES.get(clean_name, {})
    if include_bidentate and "bidentate_anchors" in tpl:
        a1, a2 = tpl["bidentate_anchors"]
        bridge_sites = [s for s in sites if s.site_type == "bridge"]
        for bs in bridge_sites:
            if len(bs.coordinating_atoms) == 2:
                i1, i2 = bs.coordinating_atoms
                vec_surf = slab.positions[i2, :2] - slab.positions[i1, :2]
                angle_deg = math.degrees(math.atan2(vec_surf[1], vec_surf[0]))
                ads_bi = ads_atoms.copy()
                mid_anc = 0.5 * (ads_bi.positions[a1] + ads_bi.positions[a2])
                ads_bi.positions -= mid_anc
                ads_bi.rotate(angle_deg, "z", center=(0.0, 0.0, 0.0))
                ads_bi.positions += np.array([bs.position_xyz[0], bs.position_xyz[1], bs.position_xyz[2] + height])
                combined = slab.copy() + ads_bi
                min_d = min(
                    combined.get_distance(ia, islab, mic=True)
                    for ia in range(n_slab, len(combined))
                    for islab in range(n_slab)
                )
                candidates.append(
                    AdsorptionCandidate(
                        candidate_id=f"{clean_name}_{bs.site_id}_bidentate",
                        adsorbate=clean_name,
                        site=bs,
                        anchor_index=a1,
                        anchor_symbol=f"{ads_atoms[a1].symbol}-{ads_atoms[a2].symbol}",
                        rotation_deg=round(angle_deg, 1),
                        tilt_deg=0.0,
                        mode="bidentate",
                        atoms=combined,
                        min_ads_slab_dist_A=round(float(min_d), 4),
                    )
                )

    return candidates


def detect_site_migration(initial_atoms: Atoms, relaxed_atoms: Atoms, n_slab_atoms: int) -> Dict[str, Any]:
    """Compare initial vs relaxed adsorbate geometry to detect site migration, desorption, or dissociation."""
    if len(relaxed_atoms) <= n_slab_atoms:
        return {"migrated": False, "final_coordination": "clean_slab"}

    init_com = initial_atoms.positions[n_slab_atoms:].mean(axis=0)
    fin_com = relaxed_atoms.positions[n_slab_atoms:].mean(axis=0)
    cell_2d = np.array(relaxed_atoms.cell[:2, :2], dtype=float)
    xy_drift = _min_pbc_xy_dist(init_com[:2], fin_com[:2], cell_2d)

    # Count slab atoms within 2.65 A of any adsorbate atom
    bonded_slab = set()
    min_surf_dist = 999.0
    for ia in range(n_slab_atoms, len(relaxed_atoms)):
        for islab in range(n_slab_atoms):
            d = relaxed_atoms.get_distance(ia, islab, mic=True)
            min_surf_dist = min(min_surf_dist, d)
            if d <= 2.65:
                bonded_slab.add(islab)

    if min_surf_dist > 3.20:
        coord_label = "desorbed"
    elif len(bonded_slab) <= 1:
        coord_label = "ontop_1f"
    elif len(bonded_slab) == 2:
        coord_label = "bridge_2f"
    elif len(bonded_slab) == 3:
        coord_label = "hollow_3f"
    else:
        coord_label = f"multicoord_{len(bonded_slab)}f"

    return {
        "lateral_drift_A": round(xy_drift, 3),
        "migrated": xy_drift > 0.55,
        "min_surface_dist_A": round(min_surf_dist, 3),
        "desorbed": min_surf_dist > 3.20,
        "final_coordination": coord_label,
        "bonded_slab_indices": sorted(bonded_slab),
    }
