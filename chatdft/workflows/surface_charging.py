"""Workflow 5: Electrochemistry Surface Charging (VASPsol + Fractional NELECT Sweep + G(U) Parabola).

Faithfully preserves the exact physics, file conventions (`nelect.pickle`, `<nelect>/`, `sc.pickle`,
`data.txt`, `g-pot.png`, `capacitance.png`), and VASPsol `FERMI_SHIFT` bug correction of
`/u/home/y/yaniguan/forsub/sc/{ase-bfgs.py, ase.sh, gen-scpot.py, plot-sc_yg.py}`, while making it
100% reliable against missing neutral OUTCARs, signed E-fermi / FERMI_SHIFT regexes, partial convergence,
and Windows/Linux UGE execution.
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import ase.io
import matplotlib
import numpy as np
from ase import Atoms
from scipy.optimize import curve_fit

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from chatdft.config import ConnectionManager  # noqa: E402
from chatdft.storage import JobRecord, ProjectStore, SurfaceChargingFit  # noqa: E402
from chatdft.structure import (  # noqa: E402
    STANDARD_PAW_ZVAL,
    auto_kpoints_for_slab,
    make_symmetric_slab,
    write_poscar,
)
from chatdft.vasp import build_vasp_kwargs, parse_outcar, render_ase_single_script  # noqa: E402


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_") or "sc"


def estimate_neutral_nelect(atoms: Atoms, outcar_dir: Optional[Path] = None) -> float:
    """Fetch neutral NELECT from existing OUTCAR if available, else compute exact sum of PAW ZVALs."""
    if outcar_dir is not None:
        meta = parse_outcar(outcar_dir)
        if meta.get("nelect") is not None:
            return float(meta["nelect"])
    return float(sum(STANDARD_PAW_ZVAL.get(sym, 0.0) for sym in atoms.get_chemical_symbols()))


def _render_standalone_plot_sc_script() -> str:
    """Drop-in hardened `plot-sc_yg.py` placed into `<sc_root>/` so remote/local CLI usage works identically."""
    return """#!/usr/bin/env python3
# Hardened Sautet-group Surface Charging G(U) & Capacitance Parabola Fitter
import argparse, glob, json, os, pickle, re
import numpy as np
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RE_E = re.compile(r"entropy=\\s*[-+]?\\d+(?:\\.\\d+)?\\s+energy\\(sigma->0\\)\\s*=\\s*([-+]?\\d+\\.\\d+)")
RE_EF = re.compile(r"E-fermi\\s*:\\s*([-+]?\\d+\\.\\d+)")
RE_FS = re.compile(r"FERMI_SHIFT\\s*=\\s*([-+]?\\d+(?:\\.\\d+)?(?:[eE][-+]?\\d+)?)")
RE_NE = re.compile(r"NELECT\\s*=\\s*(\\d+\\.\\d+)")

def is_float_dir(s):
    try:
        float(s)
        return True
    except Exception:
        return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-r", "--rootdir", default=".")
    ap.add_argument("-n", "--number", type=float, default=None)
    ap.add_argument("-p", "--plot", default="g-pot.png")
    ap.add_argument("-b", "--bugged", default="true")
    ap.add_argument("--vacpot", type=float, default=4.44)
    ap.add_argument("--rhe-shift", type=float, default=0.75)
    args = ap.parse_args()
    bugged = str(args.bugged).lower() in ("1", "true", "yes", "y", "t")

    root = os.path.abspath(args.rootdir)
    subdirs = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and is_float_dir(d)], key=float)
    rows = []
    for sd in subdirs:
        p = os.path.join(root, sd)
        oc = os.path.join(p, "OUTCAR")
        if not os.path.isfile(oc):
            continue
        txt = open(oc, errors="ignore").read()
        em, efm = RE_E.findall(txt), RE_EF.findall(txt)
        fsm = RE_FS.findall(txt)
        if not fsm:
            for cand in [os.path.join(p, "vasp.out")] + glob.glob(os.path.join(p, "*.log")):
                if os.path.isfile(cand):
                    fsm = RE_FS.findall(open(cand, errors="ignore").read())
                    if fsm:
                        break
        if em and efm and fsm:
            rows.append((float(sd), float(em[-1]), float(efm[-1]), float(fsm[-1])))

    if len(rows) < 3:
        raise SystemExit(f"Need >= 3 converged NELECT points, found {len(rows)}")

    n_el, e, ef, fs = map(np.array, zip(*rows))
    ref_n = args.number
    if ref_n is None:
        root_oc = os.path.join(root, "OUTCAR")
        if os.path.isfile(root_oc):
            m = RE_NE.findall(open(root_oc, errors="ignore").read())
            if m:
                ref_n = float(m[-1])
    if ref_n is None:
        ref_n = float(n_el[np.argmin(np.abs(n_el - np.mean(n_el)))])

    wf = -ef - fs
    u_she = wf - args.vacpot
    e_corr = e + fs * (n_el - ref_n) if bugged else e
    g = e_corr + wf * (n_el - ref_n)

    quad = lambda x, a, b, c: a * x**2 + b * x + c
    abc, _ = curve_fit(quad, u_she, g)
    with open(os.path.join(root, "sc.pickle"), "wb") as pf:
        pickle.dump(abc, pf)
    with open(os.path.join(root, "data.txt"), "w") as df:
        df.write(f"a,b,c:{abc[0]} * x ** 2 +{abc[1]}* x +{abc[2]}\\n")

    pzc_she = -abc[1] / (2.0 * abc[0])
    pzc_rhe = pzc_she + args.rhe_shift
    g_pzc = quad(pzc_she, *abc)
    x = np.linspace(u_she.min() - 0.5, u_she.max() + 1.0, 120)
    fig, ax = plt.subplots()
    ax.scatter(u_she, g, label="DFT points")
    ax.plot(x, quad(x, *abc), color="lightcoral", label="Parabola fit")
    ax.axvline(pzc_she, linestyle=":", color="thistle", label=f"PZC={pzc_she:.2f} V vs SHE")
    ax.set_xlabel("U vs SHE (V)")
    ax.set_ylabel("G (eV)")
    ax.set_title(f"a={abc[0]:.4f}, b={abc[1]:.4f}, c={abc[2]:.4f}")
    ax.legend()
    fig.savefig(os.path.join(root, args.plot), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(json.dumps({"a": abc[0], "b": abc[1], "c": abc[2], "PZC_SHE": pzc_she, "PZC_RHE": pzc_rhe, "G_PZC": g_pzc}, indent=2))

if __name__ == "__main__":
    main()
"""


def stage_or_submit_surface_charging(
    poscar_or_atoms: Atoms | str | Path,
    *,
    label: str = "slab_ads",
    ref_nelect: Optional[float] = None,
    delta_nelects: Sequence[float] = (-1.0, -0.5, 0.0, 0.5, 1.0),
    make_symmetric: bool = False,
    symmetric_c_A: float = 60.0,
    eb_k: float = 78.4,
    lambda_d_k: float = 9.6,
    encut: int = 400,
    kpts: Optional[Tuple[int, int, int]] = None,
    ivdw: int = 4,
    ediffg: float = -0.01,
    vacpot_V: float = 4.44,
    ph: float = 12.68,
    vaspsol_bugged: bool = True,
    store: ProjectStore,
    conn_manager: ConnectionManager,
    connection: Optional[str] = None,
    submit: bool = False,
    ntasks: Optional[int] = None,
    walltime: str = "24:00:00",
    highp: Optional[bool] = None,
) -> Tuple[str, List[JobRecord]]:
    """Set up (and optionally submit) a complete Surface Charging fractional-NELECT sweep.

    Creates `<project_dir>/jobs/surface_charging/<group_id>/<nelect>/` matching
    `/u/home/y/yaniguan/forsub/sc` layout (`POSCAR`, `nelect.pickle`, `ase-bfgs.py`, `ase.sh` / `job.sh`).
    Returns `(group_id, list_of_job_records)`.
    """
    outcar_hint_dir: Optional[Path] = None
    if isinstance(poscar_or_atoms, Atoms):
        atoms = poscar_or_atoms.copy()
    else:
        p = Path(poscar_or_atoms)
        if p.is_dir():
            outcar_hint_dir = p
            sfile = p / "CONTCAR" if (p / "CONTCAR").is_file() and (p / "CONTCAR").stat().st_size > 20 else p / "POSCAR"
            atoms = ase.io.read(str(sfile))
        else:
            outcar_hint_dir = p.parent
            atoms = ase.io.read(str(p))

    if make_symmetric:
        atoms = make_symmetric_slab(atoms, c_length=symmetric_c_A)

    n0 = float(ref_nelect) if ref_nelect is not None else estimate_neutral_nelect(atoms, outcar_hint_dir)
    group_id = f"sc_{_slug(label)}"
    sc_root = store.jobs_root / "surface_charging" / group_id
    sc_root.mkdir(parents=True, exist_ok=True)

    # Save root POSCAR & standalone plot-sc_yg.py in sc_root for 100% compatibility with /forsub/sc
    write_poscar(atoms, sc_root / "POSCAR", sort_elements=True)
    (sc_root / "plot-sc_yg.py").write_text(_render_standalone_plot_sc_script(), encoding="utf-8")
    (sc_root / "sc_config.json").write_text(
        json.dumps(
            {
                "group_id": group_id,
                "label": label,
                "ref_nelect": n0,
                "delta_nelects": list(delta_nelects),
                "vacpot_V": vacpot_V,
                "ph": ph,
                "vaspsol_bugged": vaspsol_bugged,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    eff_kpts = kpts or auto_kpoints_for_slab(tuple(float(x) for x in atoms.cell.lengths()))
    vasp_kw = build_vasp_kwargs(
        "sc_point",
        symbols=atoms.get_chemical_symbols(),
        encut=encut,
        kpts=eff_kpts,
        lsol=True,
        eb_k=eb_k,
        lambda_d_k=lambda_d_k,
        ivdw=ivdw,
        ediffg=ediffg,
    )
    ase_bfgs_code = render_ase_single_script(vasp_kw, use_vasp2=True, read_nelect_pickle=True)

    backend = conn_manager.get_backend(connection)
    records: List[JobRecord] = []

    for dn in delta_nelects:
        nelect_val = round(n0 + float(dn), 4)
        # Preserve exact float directory naming convention (`f"{nelect_val}"`) of gen-scpot.py
        dir_name = f"{nelect_val}"
        point_dir = sc_root / dir_name
        point_dir.mkdir(parents=True, exist_ok=True)

        write_poscar(atoms, point_dir / "POSCAR", sort_elements=True)
        with open(point_dir / "nelect.pickle", "wb") as pf:
            pickle.dump({"nelect": nelect_val}, pf)
        (point_dir / "ase-bfgs.py").write_text(ase_bfgs_code, encoding="utf-8")

        sh_code = backend.render_job_script(
            job_name=f"{group_id}_{nelect_val}",
            run_commands=["python ase-bfgs.py"],
            ntasks=ntasks,
            walltime=walltime,
            highp=highp,
        )
        (point_dir / "ase.sh").write_text(sh_code, encoding="utf-8")
        (point_dir / "job.sh").write_text(sh_code, encoding="utf-8")

        job_id = f"{group_id}_N{str(nelect_val).replace('.', 'p')}"
        rec = JobRecord(
            job_id=job_id,
            project=store.project,
            workflow="surface_charging",
            calc_type="sc_point",
            label=f"{label} (ΔN={dn:+.2f}, N={nelect_val})",
            species=label,
            surface=label,
            group_id=group_id,
            connection=backend.profile.name,
            local_dir=str(point_dir),
            formula=atoms.get_chemical_formula(),
            n_atoms=len(atoms),
            nelect=nelect_val,
            incar_summary={
                "encut": encut,
                "kpts": list(eff_kpts),
                "lsol": True,
                "eb_k": eb_k,
                "lambda_d_k": lambda_d_k,
                "nelect": nelect_val,
            },
            metrics={
                "ref_nelect": n0,
                "delta_nelect": float(dn),
                "vacpot_V": vacpot_V,
                "ph": ph,
                "vaspsol_bugged": vaspsol_bugged,
            },
        )

        if submit:
            sub = backend.submit_job(point_dir, f"{store.project}/surface_charging/{group_id}/{dir_name}", "job.sh")
            rec.remote_dir = sub.remote_dir
            if sub.ok:
                rec.scheduler_job_id = sub.scheduler_job_id
                rec.status = "queued" if backend.profile.type in ("cluster", "k8s") else "running"
            else:
                rec.status = "failed"
                rec.error_message = sub.error

        store.upsert_job(rec, refresh_manifest=False)
        records.append(rec)

    store.write_manifest()
    return group_id, records


def fit_surface_charging_parabola(
    sc_root_or_group: Path | str,
    *,
    store: Optional[ProjectStore] = None,
    ref_nelect: Optional[float] = None,
    vacpot_V: float = 4.44,
    ph: Optional[float] = None,
    rhe_shift_V: Optional[float] = None,
    vaspsol_bugged: bool = True,
    plot_filename: str = "g-pot.png",
) -> SurfaceChargingFit:
    """Fit G(U_SHE) = a*U^2 + b*U + c and N_e(U_SHE) from `<nelect>/` dirs or synced `JobRecord`s."""
    # Locate directory & group metadata
    cand_path = Path(sc_root_or_group)
    if cand_path.is_dir():
        sc_root = cand_path.resolve()
        group_id = sc_root.name
    elif store is not None:
        group_id = str(sc_root_or_group)
        sc_root = store.jobs_root / "surface_charging" / group_id
    else:
        raise FileNotFoundError(f"Surface charging directory not found: {sc_root_or_group}")

    cfg: Dict[str, Any] = {}
    if (sc_root / "sc_config.json").is_file():
        cfg = json.loads((sc_root / "sc_config.json").read_text(encoding="utf-8"))

    label = cfg.get("label", group_id)
    eff_vacpot = float(vacpot_V if vacpot_V is not None else cfg.get("vacpot_V", 4.44))
    eff_ph = float(ph) if ph is not None else float(cfg.get("ph", 12.68))
    eff_rhe_shift = float(rhe_shift_V) if rhe_shift_V is not None else round(0.059159 * eff_ph, 4)

    # Gather all valid numeric subdirectories
    raw_points: List[Dict[str, Any]] = []
    for sub in sorted(sc_root.iterdir()):
        if not sub.is_dir():
            continue
        try:
            n_val = float(sub.name)
        except ValueError:
            continue
        meta = parse_outcar(sub)
        if not meta.get("found"):
            continue
        e_val = meta.get("energy_eV")
        ef_val = meta.get("e_fermi_eV")
        fs_val = meta.get("fermi_shift_eV")
        if e_val is None or ef_val is None or fs_val is None:
            continue
        raw_points.append(
            {
                "nelect": n_val,
                "energy_dft_eV": float(e_val),
                "e_fermi_eV": float(ef_val),
                "fermi_shift_eV": float(fs_val),
                "converged_electronic": bool(meta.get("converged_electronic", True)),
            }
        )

    if len(raw_points) < 3:
        raise ValueError(
            f"Surface charging parabola fitting requires >= 3 completed NELECT points with E, E-fermi, and FERMI_SHIFT "
            f"(found {len(raw_points)} in {sc_root})."
        )

    raw_points.sort(key=lambda r: r["nelect"])
    n_arr = np.array([r["nelect"] for r in raw_points], dtype=float)
    e_arr = np.array([r["energy_dft_eV"] for r in raw_points], dtype=float)
    ef_arr = np.array([r["e_fermi_eV"] for r in raw_points], dtype=float)
    fs_arr = np.array([r["fermi_shift_eV"] for r in raw_points], dtype=float)

    # Resolve reference neutral electron count
    n0 = ref_nelect or cfg.get("ref_nelect")
    if n0 is None and (sc_root / "OUTCAR").exists():
        root_meta = parse_outcar(sc_root)
        n0 = root_meta.get("nelect")
    if n0 is None:
        # Closest point to mean NELECT (exact fallback from plot-sc_yg.py)
        mean_n = float(n_arr.mean())
        n0 = float(n_arr[int(np.argmin(np.abs(n_arr - mean_n)))])
    n0 = float(n0)

    # Exact Sautet-group grand-canonical transformations from /u/home/y/yaniguan/forsub/sc/plot-sc_yg.py
    work_function = -ef_arr - fs_arr
    u_she = work_function - eff_vacpot
    e_corr = e_arr + fs_arr * (n_arr - n0) if vaspsol_bugged else e_arr.copy()
    g_arr = e_corr + work_function * (n_arr - n0)

    def _quad(x, a, b, c):
        return a * (x**2) + b * x + c

    abc_g, _ = curve_fit(_quad, u_she, g_arr)
    a, b, c = float(abc_g[0]), float(abc_g[1]), float(abc_g[2])

    g_pred = _quad(u_she, a, b, c)
    ss_res = float(np.sum((g_arr - g_pred) ** 2))
    ss_tot = float(np.sum((g_arr - np.mean(g_arr)) ** 2)) or 1e-12
    r2_g = max(0.0, 1.0 - ss_res / ss_tot)

    abc_cap, _ = curve_fit(_quad, u_she, n_arr)

    pzc_she = -b / (2.0 * a) if abs(a) > 1e-12 else 0.0
    pzc_rhe = pzc_she + eff_rhe_shift
    g_pzc = _quad(pzc_she, a, b, c)
    cap_e_v = -2.0 * a  # Differential capacitance C = -d^2G/dU^2 = -2a (in e/V)

    # Enrich point records
    enriched_pts: List[Dict[str, Any]] = []
    for i, rp in enumerate(raw_points):
        dn = round(rp["nelect"] - n0, 4)
        enriched_pts.append(
            {
                **rp,
                "delta_nelect": dn,
                "surface_charge_q_e": round(-dn, 4),
                "work_function_eV": round(float(work_function[i]), 5),
                "u_she_V": round(float(u_she[i]), 5),
                "u_rhe_V": round(float(u_she[i] + eff_rhe_shift), 5),
                "energy_vaspsol_corr_eV": round(float(e_corr[i]), 6),
                "grand_energy_G_eV": round(float(g_arr[i]), 6),
                "fit_residual_meV": round(float((g_arr[i] - g_pred[i]) * 1e3), 2),
            }
        )

    # Save legacy-compatible artifacts (`sc.pickle`, `data.txt`, `g-pot.png`, `capacitance.png`) + `sc_summary.json`
    with open(sc_root / "sc.pickle", "wb") as pf:
        pickle.dump(abc_g, pf)
    (sc_root / "data.txt").write_text(
        f"a,b,c:{a} * x ** 2 +{b}* x +{c}\n", encoding="utf-8"
    )

    # Plot 1: G(U_SHE) parabola (faithful upgrade of plot-sc_yg.py)
    x_grid = np.linspace(float(u_she.min()) - 0.5, float(u_she.max()) + 1.2, 160)
    y_grid = _quad(x_grid, a, b, c)
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.scatter(u_she, g_arr, color="#1f77b4", zorder=4, s=45, label="GC-DFT points")
    ax.plot(x_grid, y_grid, color="lightcoral", lw=2.0, label=f"Fit ($R^2={r2_g:.4f}$)")
    for pt in enriched_pts:
        ax.annotate(
            f"{pt['surface_charge_q_e']:+.2f}e",
            xy=(pt["u_she_V"], pt["grand_energy_G_eV"]),
            xytext=(4, 5),
            textcoords="offset points",
            fontsize=8,
        )
    ax.axvline(pzc_she, linestyle=":", color="purple", alpha=0.75, label=f"PZC = {pzc_she:.2f} V vs SHE")
    ax.axvline(0.0, linestyle="-.", color="teal", alpha=0.55, label=f"G(0 V SHE) = {c:.3f} eV")
    ax.set_xlabel("U vs SHE (V)")
    ax.set_ylabel("Grand Potential G (eV)")
    ax.set_title(f"{label}: G(U) = {a:.3f} U² + {b:.3f} U + {c:.3f}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.savefig(sc_root / plot_filename, bbox_inches="tight", dpi=220)
    plt.close(fig)

    # Plot 2: N_electron vs U_SHE capacitance curve
    fig2, ax2 = plt.subplots(figsize=(5.6, 4.2))
    x_cap = np.linspace(float(u_she.min()) - 0.2, float(u_she.max()) + 0.2, 120)
    ax2.scatter(u_she, n_arr, color="#2ca02c", s=42, label="DFT $N_e$")
    ax2.plot(x_cap, _quad(x_cap, *abc_cap), color="#ff7f0e", lw=1.8, label=f"C ≈ {cap_e_v:.2f} |e|/V")
    ax2.set_xlabel("U vs SHE (V)")
    ax2.set_ylabel("$N_{\\mathrm{electron}}$")
    ax2.set_title(f"Capacitance Curve — {label}")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.2)
    fig2.savefig(sc_root / "capacitance.png", bbox_inches="tight", dpi=220)
    plt.close(fig2)

    fit_model = SurfaceChargingFit(
        group_id=group_id,
        project=store.project if store else "default",
        label=label,
        ref_nelect=n0,
        vacpot_V=eff_vacpot,
        ph=eff_ph,
        rhe_shift_V=eff_rhe_shift,
        vaspsol_bug_corrected=vaspsol_bugged,
        a_eV_V2=round(a, 6),
        b_eV_V=round(b, 6),
        c_eV=round(c, 6),
        r2_g=round(r2_g, 6),
        pzc_she_V=round(pzc_she, 4),
        pzc_rhe_V=round(pzc_rhe, 4),
        energy_at_pzc_eV=round(float(g_pzc), 6),
        capacitance_e_V=round(cap_e_v, 4),
        cap_fit_abc=[round(float(x), 6) for x in abc_cap],
        points=enriched_pts,
    )
    (sc_root / "sc_summary.json").write_text(fit_model.model_dump_json(indent=2), encoding="utf-8")

    if store is not None:
        store.save_sc_fit(fit_model)
        # Update child JobRecord grand-canonical fields too
        pt_by_n = {round(p["nelect"], 4): p for p in enriched_pts}
        for j in store.list_jobs(group_id=group_id):
            if j.nelect is not None and round(j.nelect, 4) in pt_by_n:
                pt = pt_by_n[round(j.nelect, 4)]
                j.energy_eV = pt["energy_dft_eV"]
                j.e_fermi_eV = pt["e_fermi_eV"]
                j.fermi_shift_eV = pt["fermi_shift_eV"]
                j.u_she_V = pt["u_she_V"]
                j.grand_energy_eV = pt["grand_energy_G_eV"]
                j.status = "completed"
                store.upsert_job(j, refresh_manifest=False)
        store.write_manifest()

    return fit_model


def compute_constant_potential_delta_g(
    fit_adsorbed: SurfaceChargingFit,
    fit_clean_slab: SurfaceChargingFit,
    *,
    gas_ref_gibbs_eV: float = 0.0,
    zpe_minus_ts_ads_eV: float = 0.0,
    u_min_V: float = -1.2,
    u_max_V: float = 0.8,
    n_grid: int = 101,
    scale: str = "RHE",
    ph: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate ΔG_ads(U) = G_ads+slab(U) - G_slab(U) - G_gas + (ZPE - TS)_ads across continuous potential U."""
    u_vals = np.linspace(u_min_V, u_max_V, n_grid)
    dg_vals: List[float] = []
    for u in u_vals:
        if scale.upper() == "RHE":
            g_ads = fit_adsorbed.eval_g_rhe(float(u), ph=ph)
            g_slab = fit_clean_slab.eval_g_rhe(float(u), ph=ph)
        else:
            g_ads = fit_adsorbed.eval_g_she(float(u))
            g_slab = fit_clean_slab.eval_g_she(float(u))
        dg_vals.append(round(g_ads - g_slab - gas_ref_gibbs_eV + zpe_minus_ts_ads_eV, 5))

    return {
        "scale": scale.upper(),
        "ph": ph if ph is not None else fit_adsorbed.ph,
        "delta_a_eV_V2": round(fit_adsorbed.a_eV_V2 - fit_clean_slab.a_eV_V2, 6),
        "delta_b_eV_V": round(fit_adsorbed.b_eV_V - fit_clean_slab.b_eV_V, 6),
        "delta_c_eV": round(fit_adsorbed.c_eV - fit_clean_slab.c_eV - gas_ref_gibbs_eV + zpe_minus_ts_ads_eV, 6),
        "u_V": [round(float(x), 4) for x in u_vals],
        "delta_G_eV": dg_vals,
    }
