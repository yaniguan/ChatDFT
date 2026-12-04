"""Robust VASP output parsers (OUTCAR / OUTCAR.gz, OSZICAR, vasp.out, ACF.dat, DOSCAR, COHPCAR, neb.dat)."""

from __future__ import annotations

import gzip
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from chatdft.structure.constants import STANDARD_PAW_ZVAL

RE_SIGMA0 = re.compile(r"entropy=\s*[-+]?\d+(?:\.\d+)?\s+energy\(sigma->0\)\s*=\s*([-+]?\d+(?:\.\d+)?)")
RE_EFERMI = re.compile(r"E-fermi\s*:\s*([-+]?\d+(?:\.\d+)?)")
RE_NELECT = re.compile(r"NELECT\s*=\s*(\d+(?:\.\d+)?)")
RE_FERMI_SHIFT = re.compile(r"FERMI_SHIFT\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")
RE_VIB_REAL = re.compile(r"^\s*\d+\s+f\s*=\s*[\d.]+\s*THz\s+[\d.]+\s*2PiTHz\s+([\d.]+)\s*cm-1\s+([\d.]+)\s*meV")
RE_VIB_IMAG = re.compile(r"^\s*\d+\s+f/i=\s*[\d.]+\s*THz\s+[\d.]+\s*2PiTHz\s+([\d.]+)\s*cm-1\s+([\d.]+)\s*meV")
RE_NELM = re.compile(r"NELM\s*=\s*(\d+)")
RE_ZVAL = re.compile(r"ZVAL\s*=\s*([\d.]+)")
RE_IONS_PER_TYPE = re.compile(r"ions per type\s*=\s*([\d\s]+)")
RE_VRHFIN = re.compile(r"VRHFIN\s*=\s*([A-Za-z]+)\s*:")


def read_text_maybe_gz(path: Path) -> str:
    if not path.exists():
        gz = path.with_name(path.name + ".gz")
        if gz.exists():
            path = gz
        else:
            return ""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    return path.read_text(encoding="utf-8", errors="replace")


def parse_outcar(job_dir: Path | str) -> Dict[str, Any]:
    """Extract energies, Fermi level, FERMI_SHIFT, NELECT, forces, convergence, and frequencies."""
    d = Path(job_dir)
    text = read_text_maybe_gz(d / "OUTCAR")
    if not text:
        return {"found": False}

    energies = [float(x) for x in RE_SIGMA0.findall(text)]
    e_fermis = [float(x) for x in RE_EFERMI.findall(text)]
    nelects = [float(x) for x in RE_NELECT.findall(text)]

    # Look for FERMI_SHIFT in vasp.out, *.log, ase.out, and OUTCAR
    fermi_shift: Optional[float] = None
    f_matches = RE_FERMI_SHIFT.findall(text)
    if f_matches:
        fermi_shift = float(f_matches[-1])
    else:
        for cand in [d / "vasp.out", *sorted(d.glob("*.log")), d / "ase.out"]:
            if cand.is_file():
                m = RE_FERMI_SHIFT.findall(cand.read_text(encoding="utf-8", errors="replace"))
                if m:
                    fermi_shift = float(m[-1])
                    break

    # Vibrational modes
    real_cm1: List[float] = []
    real_meV: List[float] = []
    imag_cm1: List[float] = []
    imag_meV: List[float] = []
    for line in text.splitlines():
        mr = RE_VIB_REAL.match(line)
        if mr:
            real_cm1.append(float(mr.group(1)))
            real_meV.append(float(mr.group(2)))
            continue
        mi = RE_VIB_IMAG.match(line)
        if mi:
            imag_cm1.append(float(mi.group(1)))
            imag_meV.append(float(mi.group(2)))

    # Parse last TOTAL-FORCE block & apply Selective Dynamics mask from POSCAR/CONTCAR if present
    max_force = _parse_last_max_force(text, d)

    # Convergence checks
    reached_ionic = "reached required accuracy - stopping structural energy minimisation" in text
    has_footer = "Total CPU time used" in text or "Voluntary context switches" in text
    nelm_m = RE_NELM.search(text)
    nelm = int(nelm_m.group(1)) if nelm_m else 60
    scf_converged = bool(energies) and _check_oszicar_scf_converged(d, nelm)

    # Extract POTCAR element order & ZVAL from OUTCAR header
    elements = RE_VRHFIN.findall(text)
    zvals = [float(x) for x in RE_ZVAL.findall(text)]
    ions_m = RE_IONS_PER_TYPE.search(text)
    ions_per_type = [int(x) for x in ions_m.group(1).split()] if ions_m else []

    return {
        "found": True,
        "energy_eV": energies[-1] if energies else None,
        "energy_trajectory": energies,
        "e_fermi_eV": e_fermis[-1] if e_fermis else None,
        "nelect": nelects[-1] if nelects else None,
        "fermi_shift_eV": fermi_shift,
        "max_force_eV_A": max_force,
        "converged_electronic": scf_converged,
        "converged_ionic": reached_ionic or (has_footer and len(energies) == 1),
        "has_footer": has_footer,
        "real_frequencies_cm1": real_cm1,
        "real_frequencies_meV": real_meV,
        "imag_frequencies_cm1": imag_cm1,
        "imag_frequencies_meV": imag_meV,
        "n_imaginary_modes": len(imag_cm1),
        "elements": elements,
        "zvals": zvals[: len(elements)] if elements else zvals,
        "ions_per_type": ions_per_type,
    }


def _check_oszicar_scf_converged(job_dir: Path, nelm: int) -> bool:
    osz = job_dir / "OSZICAR"
    if not osz.is_file():
        return True
    lines = osz.read_text(encoding="utf-8", errors="replace").splitlines()
    last_scf_step = 0
    for line in reversed(lines):
        parts = line.split()
        if len(parts) >= 4 and parts[0].endswith(":") and parts[1].isdigit():
            last_scf_step = int(parts[1])
            break
    return last_scf_step < nelm


def _parse_last_max_force(outcar_text: str, job_dir: Path) -> Optional[float]:
    idx = outcar_text.rfind("TOTAL-FORCE (eV/Angst)")
    if idx < 0:
        return None
    block = outcar_text[idx:].splitlines()
    forces: List[Tuple[float, float, float]] = []
    started = False
    for line in block[1:]:
        s = line.strip()
        if s.startswith("---"):
            if started:
                break
            started = True
            continue
        if started:
            parts = s.split()
            if len(parts) >= 6:
                try:
                    forces.append((float(parts[3]), float(parts[4]), float(parts[5])))
                except ValueError:
                    break

    if not forces:
        return None

    # Respect Selective Dynamics / FixAtoms if CONTCAR or POSCAR is available
    free_mask: Optional[List[Tuple[bool, bool, bool]]] = None
    for sfile in (job_dir / "CONTCAR", job_dir / "POSCAR"):
        if sfile.is_file() and sfile.stat().st_size > 20:
            free_mask = _read_poscar_free_mask(sfile, len(forces))
            if free_mask is not None:
                break

    mags: List[float] = []
    for i, (fx, fy, fz) in enumerate(forces):
        if free_mask and i < len(free_mask):
            mx, my, mz = free_mask[i]
            fx = fx if mx else 0.0
            fy = fy if my else 0.0
            fz = fz if mz else 0.0
        mags.append(math.sqrt(fx * fx + fy * fy + fz * fz))
    return round(max(mags), 6) if mags else None


def _read_poscar_free_mask(poscar_path: Path, n_atoms: int) -> Optional[List[Tuple[bool, bool, bool]]]:
    lines = poscar_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 9:
        return None
    idx = 7
    if lines[idx].strip().lower().startswith("s"):  # Selective dynamics
        coord_start = idx + 2
        mask: List[Tuple[bool, bool, bool]] = []
        for line in lines[coord_start : coord_start + n_atoms]:
            parts = line.split()
            if len(parts) >= 6:
                mask.append((parts[3].upper() == "T", parts[4].upper() == "T", parts[5].upper() == "T"))
            else:
                mask.append((True, True, True))
        return mask
    return None


def parse_bader_acf(
    job_dir: Path | str,
    adsorbate_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Parse Henkelman `ACF.dat` and compute net Bader charge q_i = ZVAL_i - N_bader_i."""
    d = Path(job_dir)
    acf_path = d / "ACF.dat"
    if not acf_path.is_file():
        return {"found": False}

    # Determine per-atom symbols and ZVALs
    out_meta = parse_outcar(d)
    symbols: List[str] = []
    atom_zvals: List[float] = []

    if out_meta.get("elements") and out_meta.get("ions_per_type"):
        elems = out_meta["elements"]
        counts = out_meta["ions_per_type"]
        zvals = out_meta.get("zvals") or [STANDARD_PAW_ZVAL.get(el, 0.0) for el in elems]
        for el, cnt, zv in zip(elems, counts, zvals):
            symbols.extend([el] * cnt)
            atom_zvals.extend([zv] * cnt)
    else:
        import ase.io

        for p in (d / "CONTCAR", d / "POSCAR"):
            if p.is_file() and p.stat().st_size > 10:
                atoms = ase.io.read(str(p))
                symbols = atoms.get_chemical_symbols()
                atom_zvals = [STANDARD_PAW_ZVAL.get(el, 0.0) for el in symbols]
                break

    bader_electrons: List[float] = []
    for line in acf_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "-")) or "VACUUM" in s or "NUMBER OF ELECTRONS" in s:
            continue
        parts = s.split()
        if len(parts) >= 5 and parts[0].isdigit():
            bader_electrons.append(float(parts[4]))

    net_charges: List[float] = []
    per_atom: List[Dict[str, Any]] = []
    for i, ne in enumerate(bader_electrons):
        sym = symbols[i] if i < len(symbols) else "?"
        zv = atom_zvals[i] if i < len(atom_zvals) else STANDARD_PAW_ZVAL.get(sym, 0.0)
        q_net = round(zv - ne, 5)
        net_charges.append(q_net)
        per_atom.append({"index": i, "symbol": sym, "zval": zv, "bader_e": round(ne, 5), "net_charge_e": q_net})

    ads_idx = list(adsorbate_indices) if adsorbate_indices is not None else [
        a["index"] for a in per_atom if a["symbol"] in ("H", "C", "N", "O", "S", "F", "Cl")
    ]
    q_adsorbate = round(sum(net_charges[i] for i in ads_idx if i < len(net_charges)), 5) if ads_idx else None

    return {
        "found": True,
        "n_atoms": len(bader_electrons),
        "total_electrons": round(sum(bader_electrons), 4),
        "adsorbate_indices": ads_idx,
        "adsorbate_net_charge_e": q_adsorbate,
        "atoms": per_atom,
    }


def parse_doscar_dband(job_dir: Path | str, atom_indices: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Parse VASP DOSCAR (total + lm/spd-projected) and compute metal d-band center ε_d and width."""
    d = Path(job_dir)
    dos_path = d / "DOSCAR"
    if not dos_path.is_file():
        dos_path = d / "02_nscf" / "DOSCAR"
    if not dos_path.is_file():
        return {"found": False}

    lines = dos_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 7:
        return {"found": False}

    n_atoms = int(lines[0].split()[0])
    header = lines[5].split()
    nedos = int(header[2])
    e_fermi = float(header[3])

    total_block = np.array([[float(x) for x in ln.split()] for ln in lines[6 : 6 + nedos]])
    energies = total_block[:, 0] - e_fermi
    total_dos = total_block[:, 1] + (total_block[:, 2] if total_block.shape[1] >= 5 else 0.0)

    # Parse site-projected blocks if LORBIT >= 10 was set
    cursor = 6 + nedos
    d_dos_sum = np.zeros_like(energies)
    target_set = set(atom_indices) if atom_indices is not None else set(range(n_atoms))
    has_pdos = False

    for ia in range(n_atoms):
        if cursor + nedos >= len(lines):
            break
        cursor += 1  # skip per-atom header line
        atom_arr = np.array([[float(x) for x in ln.split()] for ln in lines[cursor : cursor + nedos]])
        cursor += nedos
        if ia not in target_set:
            continue
        ncol = atom_arr.shape[1]
        # LORBIT=10: E, s, p, d (4 cols spin=1; 7 cols spin=2)
        # LORBIT=11: E, s, py, pz, px, dxy, dyz, dz2, dxz, dx2-y2 (10 cols spin=1; 19 cols spin=2)
        if ncol == 4:
            d_dos_sum += atom_arr[:, 3]
            has_pdos = True
        elif ncol == 7:
            d_dos_sum += atom_arr[:, 5] + atom_arr[:, 6]
            has_pdos = True
        elif ncol == 10:
            d_dos_sum += atom_arr[:, 5:10].sum(axis=1)
            has_pdos = True
        elif ncol >= 19:
            d_dos_sum += atom_arr[:, 9:19].sum(axis=1)
            has_pdos = True

    d_band_center = None
    d_band_width = None
    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    if has_pdos and _trapz is not None and float(_trapz(d_dos_sum, energies)) > 1e-6:
        norm = float(_trapz(d_dos_sum, energies))
        d_band_center = round(float(_trapz(energies * d_dos_sum, energies) / norm), 4)
        var = float(_trapz(((energies - d_band_center) ** 2) * d_dos_sum, energies) / norm)
        d_band_width = round(math.sqrt(max(var, 0.0)), 4)

    return {
        "found": True,
        "e_fermi_eV": e_fermi,
        "d_band_center_eV": d_band_center,
        "d_band_width_eV": d_band_width,
        "energies_eV": energies.tolist(),
        "total_dos": total_dos.tolist(),
        "d_dos": d_dos_sum.tolist() if has_pdos else [],
    }


def parse_icohp_lobster(job_dir: Path | str) -> Dict[str, Any]:
    """Parse LOBSTER `ICOHPLIST.lobster` and `COHPCAR.lobster`."""
    d = Path(job_dir)
    icohp_file = d / "ICOHPLIST.lobster"
    if not icohp_file.is_file():
        return {"found": False}

    bonds: List[Dict[str, Any]] = []
    for line in icohp_file.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("COHP#") or "distance" in s:
            continue
        parts = s.split()
        if len(parts) >= 8 and parts[0].isdigit():
            bonds.append(
                {
                    "id": int(parts[0]),
                    "atom_a": parts[1],
                    "atom_b": parts[2],
                    "distance_A": float(parts[3]),
                    "icohp_eV": float(parts[7]),
                    "minus_icohp_eV": round(-float(parts[7]), 4),
                }
            )
    return {
        "found": True,
        "n_bonds": len(bonds),
        "sum_minus_icohp_eV": round(sum(b["minus_icohp_eV"] for b in bonds), 4),
        "bonds": bonds,
    }


def parse_neb_profile(job_dir: Path | str) -> Dict[str, Any]:
    """Parse VTST CI-NEB energies across `neb.dat` or image subdirectories `00..0N`."""
    d = Path(job_dir)
    neb_dat = d / "neb.dat"
    if neb_dat.is_file():
        coords: List[float] = []
        rel_e: List[float] = []
        forces: List[float] = []
        for line in neb_dat.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) >= 4:
                try:
                    coords.append(float(parts[1]))
                    rel_e.append(float(parts[2]))
                    forces.append(float(parts[3]))
                except ValueError:
                    continue
        if rel_e:
            ts_idx = int(np.argmax(rel_e))
            return {
                "found": True,
                "n_images": len(rel_e),
                "reaction_coord_A": coords,
                "relative_energies_eV": rel_e,
                "tangent_forces_eV_A": forces,
                "barrier_forward_eV": round(max(rel_e) - rel_e[0], 4),
                "barrier_reverse_eV": round(max(rel_e) - rel_e[-1], 4),
                "delta_e_eV": round(rel_e[-1] - rel_e[0], 4),
                "ts_image_index": ts_idx,
            }

    # Fallback: read 00..0N/OUTCAR directly
    img_dirs = sorted([p for p in d.iterdir() if p.is_dir() and re.fullmatch(r"\d{2}", p.name)])
    energies: List[float] = []
    for imd in img_dirs:
        meta = parse_outcar(imd)
        if meta.get("energy_eV") is None:
            return {"found": False}
        energies.append(float(meta["energy_eV"]))
    if len(energies) >= 3:
        rel_e = [round(e - energies[0], 5) for e in energies]
        ts_idx = int(np.argmax(rel_e))
        return {
            "found": True,
            "n_images": len(energies),
            "absolute_energies_eV": energies,
            "relative_energies_eV": rel_e,
            "barrier_forward_eV": round(max(rel_e), 4),
            "barrier_reverse_eV": round(max(rel_e) - rel_e[-1], 4),
            "delta_e_eV": round(rel_e[-1], 4),
            "ts_image_index": ts_idx,
        }
    return {"found": False}
