"""Single unified VASP INCAR / KPOINTS profile builder calibrated for Sautet-group & Hoffman2 catalysis."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

from chatdft.structure.constants import MAGNETIC_ELEMENTS


def detect_spin_settings(
    symbols: Sequence[str],
    explicit_spin: Optional[float] = None,
) -> Dict[str, Any]:
    """Automatically set ISPIN=2 and sensible MAGMOM / NUPDOWN when magnetic elements or open-shell spin present."""
    if explicit_spin is not None and explicit_spin > 0:
        return {"ispin": 2, "nupdown": round(2.0 * explicit_spin, 2)}

    has_mag = any(sym in MAGNETIC_ELEMENTS for sym in symbols)
    if not has_mag:
        return {"ispin": 1}

    magmoms = [MAGNETIC_ELEMENTS.get(sym, 0.6) for sym in symbols]
    return {"ispin": 2, "magmom": magmoms}


def build_vasp_kwargs(
    calc_type: str,
    *,
    symbols: Sequence[str] = (),
    encut: int = 400,
    kpts: Tuple[int, int, int] = (5, 5, 1),
    lsol: bool = False,
    eb_k: float = 78.4,
    lambda_d_k: float = 9.6,
    ivdw: int = 4,  # 4 = dDsC (Sautet group standard), 11 = DFT-D3(zero), 12 = DFT-D3(BJ), 0 = none
    ediff: float = 1e-6,
    ediffg: float = -0.01,
    nsw: int = 400,
    npar: int = 4,
    explicit_spin: Optional[float] = None,
    asymmetric_dipole: bool = False,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return canonical ASE Vasp/Vasp2 keyword dictionary for a given calculation type."""
    ct = calc_type.lower().strip()
    spin_kw = detect_spin_settings(symbols, explicit_spin=explicit_spin)

    # 1. Gas-phase molecule optimization / frequency
    if ct in ("mol_opt", "gas_opt"):
        kw: Dict[str, Any] = {
            "xc": "pbe",
            "encut": encut,
            "kpts": [1, 1, 1],
            "kgamma": True,
            "ediff": 1e-7,
            "ediffg": -0.005,
            "prec": "Accurate",
            "algo": "Fast",
            "ismear": 0,
            "sigma": 0.01,
            "nelm": 80,
            "nsw": 300,
            "ibrion": 2,
            "isif": 2,
            "lreal": False,
            "lwave": False,
            "lcharg": False,
            "istart": 0,
            "icharg": 2,
        }
        if ivdw:
            kw["ivdw"] = ivdw
        kw.update(spin_kw)
    elif ct in ("mol_freq", "gas_freq"):
        kw = {
            "xc": "pbe",
            "encut": encut,
            "kpts": [1, 1, 1],
            "kgamma": True,
            "ediff": 1e-7,
            "prec": "Accurate",
            "algo": "Fast",
            "ismear": 0,
            "sigma": 0.01,
            "nelm": 80,
            "nsw": 1,
            "ibrion": 5,
            "nfree": 2,
            "potim": 0.015,
            "isym": 0,
            "isif": 0,
            "lreal": False,
            "lwave": False,
            "lcharg": False,
            "istart": 0,
            "icharg": 2,
        }
        if ivdw:
            kw["ivdw"] = ivdw
        kw.update(spin_kw)

    # 2. Slab / Adsorption optimization (coarse vs production)
    elif ct in ("coarse_opt", "screen_opt"):
        kw = {
            "xc": "pbe",
            "encut": min(encut, 380),
            "kpts": [max(1, kpts[0] // 2 or 2), max(1, kpts[1] // 2 or 2), 1],
            "kgamma": True,
            "ediff": 1e-5,
            "ediffg": -0.05,
            "prec": "Normal",
            "algo": "Fast",
            "ismear": 2,
            "sigma": 0.1,
            "nelm": 60,
            "nsw": min(nsw, 100),
            "ibrion": 2,
            "isif": 2,
            "npar": npar,
            "lreal": "Auto",
            "lwave": False,
            "lcharg": False,
            "istart": 0,
            "icharg": 2,
        }
        if ivdw:
            kw["ivdw"] = ivdw
        kw.update(spin_kw)
    elif ct in ("slab_opt", "ads_opt", "geo", "fine_opt"):
        kw = {
            "xc": "pbe",
            "encut": encut,
            "kpts": list(kpts),
            "kgamma": True,
            "ediff": ediff,
            "ediffg": ediffg,
            "prec": "Accurate",
            "algo": "Fast",
            "ismear": 2,
            "sigma": 0.1,
            "nelm": 60,
            "nsw": nsw,
            "ibrion": 2,
            "isif": 2,
            "npar": npar,
            "lreal": "Auto",
            "lwave": False,
            "lcharg": False,
            "istart": 0,
            "icharg": 2,
        }
        if ivdw:
            kw["ivdw"] = ivdw
        if lsol:
            kw.update({"lsol": True, "tau": 0.0, "lambda_d_k": lambda_d_k, "eb_k": eb_k})
        elif asymmetric_dipole:
            kw.update({"ldipol": True, "idipol": 3})
        kw.update(spin_kw)

    # 3. Adsorbate / Transition State Frequency (IBRION=5 with frozen slab via Selective Dynamics)
    elif ct in ("ads_freq", "ts_freq", "freq"):
        kw = {
            "xc": "pbe",
            "encut": encut,
            "kpts": list(kpts),
            "kgamma": True,
            "ediff": 1e-7,
            "prec": "Accurate",
            "algo": "Fast",
            "ismear": 2,
            "sigma": 0.1,
            "nelm": 80,
            "nsw": 1,
            "ibrion": 5,
            "nfree": 2,
            "potim": 0.015,
            "isif": 2,
            "isym": 0,
            "npar": npar,
            "lreal": "Auto",
            "lwave": False,
            "lcharg": False,
            "istart": 0,
            "icharg": 2,
        }
        if ivdw:
            kw["ivdw"] = ivdw
        if lsol:
            kw.update({"lsol": True, "tau": 0.0, "lambda_d_k": lambda_d_k, "eb_k": eb_k})
        kw.update(spin_kw)

    # 4. Electrochemistry Surface Charging point (matches /u/home/y/yaniguan/forsub/sc/ase-bfgs.py)
    elif ct == "sc_point":
        kw = {
            "xc": "pbe",
            "encut": encut,
            "kpts": list(kpts),
            "kgamma": True,
            "ediff": 1e-6,
            "ediffg": ediffg,
            "prec": "Accurate",
            "algo": "Fast",
            "ismear": 2,
            "sigma": 0.1,
            "nelm": 80,
            "nsw": nsw,
            "ibrion": 2,
            "isif": 2,
            "npar": npar,
            "ivdw": ivdw,
            "lsol": True,
            "tau": 0.0,
            "lambda_d_k": lambda_d_k,
            "eb_k": eb_k,
            "lreal": "Auto",
            "istart": 0,
            "icharg": 2,
        }
        kw.update(spin_kw)

    # 5. Electronic Structure: Bader, DOS SCF/NSCF, COHP/LOBSTER, Work Function, ELF, CDD
    elif ct == "bader":
        kw = {
            "xc": "pbe",
            "encut": max(encut, 450),
            "kpts": list(kpts),
            "kgamma": True,
            "ediff": 1e-6,
            "prec": "Accurate",
            "algo": "Fast",
            "ismear": 2,
            "sigma": 0.1,
            "nelm": 80,
            "nsw": 0,
            "ibrion": -1,
            "isif": 2,
            "laechg": True,
            "lcharg": True,
            "lwave": False,
            "lreal": False,
            "npar": npar,
            "istart": 0,
            "icharg": 2,
        }
        if ivdw:
            kw["ivdw"] = ivdw
        if lsol:
            kw.update({"lsol": True, "tau": 0.0, "lambda_d_k": lambda_d_k, "eb_k": eb_k})
        kw.update(spin_kw)
    elif ct == "dos_scf":
        kw = {
            "xc": "pbe",
            "encut": encut,
            "kpts": list(kpts),
            "kgamma": True,
            "ediff": 1e-6,
            "prec": "Accurate",
            "algo": "Fast",
            "ismear": 0,
            "sigma": 0.05,
            "nelm": 80,
            "nsw": 0,
            "ibrion": -1,
            "lcharg": True,
            "lwave": True,
            "npar": npar,
            "lreal": "Auto",
            "istart": 0,
            "icharg": 2,
        }
        if ivdw:
            kw["ivdw"] = ivdw
        if lsol:
            kw.update({"lsol": True, "tau": 0.0, "lambda_d_k": lambda_d_k, "eb_k": eb_k})
        kw.update(spin_kw)
    elif ct == "dos_nscf":
        dense_k = [max(kpts[0] * 2, 9), max(kpts[1] * 2, 9), 1]
        total_k = dense_k[0] * dense_k[1] * dense_k[2]
        kw = {
            "xc": "pbe",
            "encut": encut,
            "kpts": dense_k,
            "kgamma": True,
            "ediff": 1e-6,
            "prec": "Accurate",
            "algo": "Fast",
            "ismear": -5 if total_k >= 4 else 0,
            "sigma": 0.05,
            "lorbit": 11,
            "nedos": 3001,
            "emin": -15.0,
            "emax": 10.0,
            "nsw": 0,
            "ibrion": -1,
            "istart": 1,
            "icharg": 11,
            "lcharg": False,
            "lwave": False,
            "npar": npar,
            "lreal": "Auto",
        }
        if lsol:
            kw.update({"lsol": True, "tau": 0.0, "lambda_d_k": lambda_d_k, "eb_k": eb_k})
        kw.update(spin_kw)
    elif ct == "cohp":
        # LOBSTER requires ISYM=-1 (or 0), LWAVE=True, and sufficient NBANDS >= basis functions
        nbands_est = max(64, int(len(symbols) * 10))
        kw = {
            "xc": "pbe",
            "encut": encut,
            "kpts": [max(kpts[0], 7), max(kpts[1], 7), 1],
            "kgamma": True,
            "ediff": 1e-7,
            "prec": "Accurate",
            "algo": "Fast",
            "isym": -1,
            "ismear": 0,
            "sigma": 0.05,
            "nsw": 0,
            "ibrion": -1,
            "nbands": nbands_est,
            "nedos": 3001,
            "lorbit": 12,
            "npar": 1,
            "lwave": True,
            "lcharg": False,
            "lreal": "Auto",
            "istart": 0,
            "icharg": 2,
        }
        if lsol:
            kw.update({"lsol": True, "tau": 0.0, "lambda_d_k": lambda_d_k, "eb_k": eb_k})
        kw.update(spin_kw)
    elif ct in ("wf", "work_function"):
        kw = {
            "xc": "pbe",
            "encut": max(encut, 450),
            "kpts": [max(kpts[0], 7), max(kpts[1], 7), 1],
            "kgamma": True,
            "ediff": 1e-6,
            "prec": "Accurate",
            "algo": "Fast",
            "ismear": 1,
            "sigma": 0.1,
            "nsw": 0,
            "ibrion": -1,
            "lvhar": True,
            "lwave": False,
            "lcharg": False,
            "npar": npar,
            "istart": 0,
            "icharg": 2,
        }
        if lsol:
            kw.update({"lsol": True, "tau": 0.0, "lambda_d_k": lambda_d_k, "eb_k": eb_k})
        else:
            kw.update({"ldipol": True, "idipol": 3})
        kw.update(spin_kw)
    elif ct == "elf":
        kw = {
            "xc": "pbe",
            "encut": encut,
            "kpts": list(kpts),
            "kgamma": True,
            "ediff": 1e-6,
            "prec": "Accurate",
            "algo": "Fast",
            "ismear": 1,
            "sigma": 0.1,
            "nsw": 0,
            "ibrion": -1,
            "lelf": True,
            "ncore": 1,  # Hard VASP requirement when LELF=True
            "lwave": False,
            "lcharg": True,
            "istart": 0,
            "icharg": 2,
        }
        kw.update(spin_kw)
    else:
        kw = {
            "xc": "pbe",
            "encut": encut,
            "kpts": list(kpts),
            "kgamma": True,
            "ediff": ediff,
            "prec": "Accurate",
            "algo": "Fast",
            "ismear": 1,
            "sigma": 0.1,
            "nsw": 0,
            "ibrion": -1,
            "lwave": False,
            "lcharg": True,
        }
        kw.update(spin_kw)

    if overrides:
        kw.update(overrides)
    return kw


def format_incar_dict(params: Dict[str, Any], comment: str = "Generated by ChatDFT 2.0") -> str:
    """Format an INCAR dictionary for direct raw-VASP runs (e.g. parallel VTST CI-NEB & Dimer)."""
    lines = [f"# {comment}"]
    for k, v in params.items():
        if v is None or str(k).startswith("_"):
            continue
        key = str(k).upper()
        if isinstance(v, bool):
            val = ".TRUE." if v else ".FALSE."
        elif isinstance(v, (list, tuple)):
            val = " ".join(str(x) for x in v)
        else:
            val = str(v)
        lines.append(f"  {key} = {val}")
    return "\n".join(lines) + "\n"


def format_kpoints_gamma(kpts: Tuple[int, int, int]) -> str:
    return f"Automatic mesh\n0\nGamma\n{kpts[0]} {kpts[1]} {kpts[2]}\n0 0 0\n"
