"""Comprehensive tests for Workflows 1 through 7 (Molecules, Slab, Sites, Global-Min/Harness, SC, TS, Electronic)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import ase.io
import numpy as np
import pytest

from chatdft import ChatDFT
from chatdft.structure import align_endpoint_atoms, build_slab, enumerate_adsorption_sites
from chatdft.vasp import parse_bader_acf, parse_doscar_dband, parse_icohp_lobster, parse_neb_profile
from chatdft.workflows.molecules import compute_gas_gibbs_locally


def _make_dft(tmp_path: Path, project: str = "test_proj") -> ChatDFT:
    return ChatDFT(project=project, connection="local", projects_root=tmp_path / "projects")


def test_workflow1_molecules_spin_vapor_pressure_and_ideal_gas_gibbs(tmp_path: Path) -> None:
    dft = _make_dft(tmp_path)
    jobs = dft.molecules(["H2", "H2O", "O2", "CO2"], submit=False, temperature_K=298.15)
    assert len(jobs) == 4

    by_sp = {j.species: j for j in jobs}
    # O2 must automatically get triplet spin S = 1.0 (ISPIN=2)
    assert by_sp["O2"].metrics["spin"] == 1.0
    # H2O at 298.15 K must use liquid-water equilibrium vapor pressure (3534 Pa) for electrocatalysis
    assert by_sp["H2O"].metrics["pressure_Pa"] == pytest.approx(3534.0)
    # CO2 must be linear with symmetry number σ = 2
    assert by_sp["CO2"].metrics["geometry"] == "linear"
    assert by_sp["CO2"].metrics["symmetrynumber"] == 2

    # Write synthetic VASP OUTCAR in H2 directory and verify exact IdealGasThermo G(T,P)
    h2_dir = Path(by_sp["H2"].local_dir)
    (h2_dir / "CONTCAR").write_text((h2_dir / "POSCAR").read_text(encoding="utf-8"), encoding="utf-8")
    (h2_dir / "OUTCAR").write_text(
        "  FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\n"
        "  energy  without entropy=       -6.771400  energy(sigma->0) =       -6.771400\n"
        "   1 f  =  131.50 THz   826.24 2PiTHz 4386.30 cm-1   543.83 meV\n"
        "   2 f  =    0.20 THz     1.25 2PiTHz    6.67 cm-1     0.83 meV\n"
        "  reached required accuracy - stopping structural energy minimisation\n"
        "  Total CPU time used (sec): 12.3\n",
        encoding="utf-8",
    )
    thermo = compute_gas_gibbs_locally(h2_dir, species_hint="H2", temperature_K=298.15, pressure_Pa=101325.0)
    assert thermo["ok"] is True
    # For H2 at 298.15 K, 1 atm: ZPE ≈ +0.272 eV, ΔH_0->T ≈ +0.090 eV, -T*S ≈ -0.402 eV => G - E_DFT ≈ -0.0403 eV
    assert thermo["zpe_eV"] == pytest.approx(0.2719, abs=2e-3)
    assert (thermo["gibbs_eV"] - thermo["energy_dft_eV"]) == pytest.approx(-0.0403, abs=5e-3)


def test_workflow2_slab_and_symmetric_slab(tmp_path: Path) -> None:
    dft = _make_dft(tmp_path)
    rec_asym = dft.slab("Pt", facet="111", size=(2, 2, 4), vacuum_A=15.0, symmetric=False)
    atoms_asym = ase.io.read(str(Path(rec_asym.local_dir) / "POSCAR"))
    assert len(atoms_asym) == 16
    # Bottom 2 of 4 layers = 8 fixed atoms
    fixed = atoms_asym.constraints[0].index
    assert len(fixed) == 8

    rec_sym = dft.slab("Cu", facet="111", size=(2, 2, 3), symmetric=True, lsol=True)
    atoms_sym = ase.io.read(str(Path(rec_sym.local_dir) / "POSCAR"))
    # 3 layers (12 atoms): 4 base atoms + 8 non-base + 8 inverted = 20 atoms, c = 60 A
    assert len(atoms_sym) == 20
    assert atoms_sym.cell.lengths()[2] == pytest.approx(60.0)


def test_workflow3_adsorption_site_enumeration_and_stoichiometry(tmp_path: Path) -> None:
    slab_111 = build_slab("Pt", facet="111", size=(3, 3, 4))
    sites_111 = enumerate_adsorption_sites(slab_111, symm_deduplicate=True)
    stypes = {s.site_type for s in sites_111}
    # Clean FCC(111) has exactly 4 symmetry-distinct site types: ontop, bridge, hollow_fcc, hollow_hcp!
    assert {"ontop", "bridge", "hollow_fcc", "hollow_hcp"}.issubset(stypes)

    slab_100 = build_slab("Pt", facet="100", size=(3, 3, 4))
    sites_100 = enumerate_adsorption_sites(slab_100, symm_deduplicate=True)
    assert "hollow_4f" in {s.site_type for s in sites_100}

    dft = _make_dft(tmp_path)
    ads_jobs = dft.adsorption_search(slab_111, "OCH3", surface_label="Pt111")
    assert len(ads_jobs) >= 4
    # Simulate energies and check stoichiometry-resolved ΔE_ads (NOT hardcoded 0.5*E(H2)!)
    for idx, j in enumerate(ads_jobs):
        j.energy_eV = -120.0 + 0.15 * idx
        j.status = "completed"
        dft.store.upsert_job(j, refresh_manifest=False)
    ranked = dft.rank_adsorption(
        ads_jobs[0].group_id,
        slab_energy_eV=-100.0,
        gas_energies={"CO": -14.8, "H2": -6.77, "H2O": -14.22},
    )
    assert ranked[0]["E_ads_eV"] is not None
    assert ranked[0]["delta_E_rel_eV"] == 0.0


def test_workflow4_global_min_funnel_and_agent_harness_cli(tmp_path: Path) -> None:
    dft = _make_dft(tmp_path)
    camp = dft.global_min_campaign("Pt111_CO")
    coarse_jobs = camp.initialize_coarse_round("Pt", "CO", facet="111", size=(2, 2, 4), tilts_deg=(0.0,))
    assert len(coarse_jobs) >= 4

    # Simulate coarse convergence where 2 candidates fall into the exact same hollow basin
    base_atoms = ase.io.read(str(Path(coarse_jobs[0].local_dir) / "POSCAR"))
    for i, j in enumerate(coarse_jobs):
        jd = Path(j.local_dir)
        ase.io.write(str(jd / "CONTCAR"), base_atoms if i < 2 else ase.io.read(str(jd / "POSCAR")), format="vasp", vasp5=True)
        e_sim = -115.500 if i < 2 else (-115.300 + 0.1 * i)
        (jd / "OUTCAR").write_text(
            f"  entropy= -0.01 energy(sigma->0) = {e_sim:.6f}\n"
            "  reached required accuracy - stopping structural energy minimisation\n",
            encoding="utf-8",
        )

    summary = camp.analyze_and_deduplicate_basins("coarse")
    assert summary["global_minimum"]["energy_eV"] == pytest.approx(-115.5)
    # Candidates 0 and 1 collapsed into a single unique basin!
    assert len(summary["global_minimum"]["duplicate_job_ids"]) >= 1

    fine_jobs = camp.promote_to_fine_stage(max_basins=2, spawn_rattled_perturbations=True)
    assert len(fine_jobs) >= 2

    # Test Mode B: Export standalone Codex / Claude Code Harness and run its CLI!
    har_dir = tmp_path / "exported_harness"
    har = dft.export_harness(
        har_dir,
        slab_or_metal="Pt",
        facet="111",
        size=(2, 2, 4),
        adsorbate="CHO",
        scientific_question="Find global minimum of *CHO on Pt(111)",
        connection="local",
    )
    assert har["ok"] is True
    assert (har_dir / "CLAUDE.md").is_file()
    assert (har_dir / "AGENTS.md").is_file()
    assert (har_dir / "PROBLEM.md").is_file()
    assert (har_dir / "inputs" / "sites_topology.json").is_file()

    proc = subprocess.run(
        [sys.executable, str(har_dir / "harness" / "cli.py"), "init-coarse"],
        capture_output=True,
        text=True,
        check=True,
    )
    out_json = json.loads(proc.stdout)
    assert out_json["initialized_coarse_jobs"] >= 4


def test_workflow5_surface_charging_parabola_exact_physics(tmp_path: Path) -> None:
    """Verify exact Grand-Canonical VASPsol math matching `/u/home/y/yaniguan/forsub/sc/plot-sc_yg.py`."""
    dft = _make_dft(tmp_path)
    slab = build_slab("Pt", facet="111", size=(2, 2, 3), symmetric=True)
    poscar_p = tmp_path / "Pt_symm.vasp"
    ase.io.write(str(poscar_p), slab, format="vasp", vasp5=True)

    gid, jobs = dft.surface_charging(
        poscar_p,
        label="Pt111_clean",
        ref_nelect=200.0,
        delta_nelects=[-1.0, -0.5, 0.0, 0.5, 1.0],
        ph=12.68,
    )
    assert len(jobs) == 5

    # Construct synthetic physical GC-DFT outputs following exact quadratic grand potential:
    # G_true(U_SHE) = -1.20 * U_SHE^2 - 0.48 * U_SHE - 140.00  (PZC_SHE = -0.20 V, C = 2.40 e/V)
    # Recall N - N0 = -dG/dU = -(2*a*U + b) = 2.40*U + 0.48  =>  U_SHE = (dn - 0.48) / 2.40
    a_true, b_true, c_true = -1.20, -0.48, -140.00
    vacpot = 4.44
    fermi_shift = -0.085  # Negative FERMI_SHIFT tests our signed regex fix!

    for j in jobs:
        dn = float(j.nelect) - 200.0
        u_she = (dn - 0.48) / 2.40
        wf = u_she + vacpot
        e_fermi = -wf - fermi_shift
        g_target = a_true * (u_she**2) + b_true * u_she + c_true
        # Invert: g = (e_raw + fs * dn) + wf * dn  =>  e_raw = g - (wf + fs) * dn
        e_raw = g_target - (wf + fermi_shift) * dn

        pdir = Path(j.local_dir)
        (pdir / "OUTCAR").write_text(
            f"   NELECT =   {j.nelect:.4f}    total number of electrons\n"
            f" E-fermi :  {e_fermi:.6f}     XC(G=0):  -10.12\n"
            f"  entropy= -0.020 energy(sigma->0) =  {e_raw:.8f}\n"
            "  reached required accuracy - stopping structural energy minimisation\n",
            encoding="utf-8",
        )
        (pdir / "vasp.out").write_text(f"SOL: FERMI_SHIFT = {fermi_shift:.6f}\n", encoding="utf-8")

    fit = dft.fit_surface_charging(gid, vacpot_V=vacpot, vaspsol_bugged=True)
    assert fit.a_eV_V2 == pytest.approx(a_true, abs=1e-4)
    assert fit.b_eV_V == pytest.approx(b_true, abs=1e-4)
    assert fit.c_eV == pytest.approx(c_true, abs=1e-4)
    assert fit.pzc_she_V == pytest.approx(-0.20, abs=1e-3)
    assert fit.capacitance_e_V == pytest.approx(2.40, abs=1e-3)
    assert fit.r2_g == pytest.approx(1.0, abs=1e-5)

    sc_root = dft.store.jobs_root / "surface_charging" / gid
    assert (sc_root / "sc.pickle").is_file()
    assert (sc_root / "data.txt").is_file()
    assert (sc_root / "g-pot.png").is_file()
    assert (sc_root / "capacitance.png").is_file()


def test_workflow6_hungarian_neb_alignment_dimer_and_ts_freq(tmp_path: Path) -> None:
    slab = build_slab("Pt", facet="111", size=(2, 2, 3))
    is_atoms = slab.copy()
    from ase import Atom

    is_atoms.append(Atom("H", position=(1.0, 1.0, slab.positions[:, 2].max() + 1.6)))
    fs_atoms = is_atoms.copy()
    fs_atoms[-1].position = (2.4, 1.8, slab.positions[:, 2].max() + 1.55)
    # Scramble Pt atom order in FS to verify Hungarian index matching prevents atom collisions!
    perm = [3, 0, 1, 2] + list(range(4, len(fs_atoms)))
    fs_scrambled = fs_atoms[perm]

    _, fs_matched, rmsd = align_endpoint_atoms(is_atoms, fs_scrambled)
    assert rmsd < 0.6

    dft = _make_dft(tmp_path)
    is_p = tmp_path / "IS.vasp"
    fs_p = tmp_path / "FS.vasp"
    ase.io.write(str(is_p), is_atoms, format="vasp", vasp5=True)
    ase.io.write(str(fs_p), fs_scrambled, format="vasp", vasp5=True)

    neb_rec = dft.cineb(is_p, fs_p, reaction_label="H_diff", n_images=5)
    neb_dir = Path(neb_rec.local_dir)
    assert (neb_dir / "00" / "POSCAR").is_file()
    assert (neb_dir / "06" / "POSCAR").is_file()
    assert "IMAGES = 5" in (neb_dir / "INCAR").read_text(encoding="utf-8")
    assert "LCLIMB = .TRUE." in (neb_dir / "INCAR").read_text(encoding="utf-8")

    # Write synthetic neb.dat and test Dimer MODECAR extraction
    (neb_dir / "neb.dat").write_text(
        "0  0.00  0.000  0.01  0\n"
        "1  0.30  0.180 -0.25  1\n"
        "2  0.60  0.420 -0.10  2\n"
        "3  0.90  0.560  0.00  3\n"
        "4  1.20  0.310  0.22  4\n"
        "5  1.50  0.080  0.10  5\n"
        "6  1.80 -0.050  0.00  6\n",
        encoding="utf-8",
    )
    prof = parse_neb_profile(neb_dir)
    assert prof["barrier_forward_eV"] == pytest.approx(0.56)
    assert prof["ts_image_index"] == 3

    dimer_rec = dft.dimer_from_neb(neb_rec.job_id)
    dimer_dir = Path(dimer_rec.local_dir)
    assert (dimer_dir / "MODECAR").is_file()
    mode_arr = np.loadtxt(dimer_dir / "MODECAR")
    assert np.linalg.norm(mode_arr) == pytest.approx(1.0, abs=1e-4)

    tsf_rec = dft.ts_freq(dimer_rec.job_id)
    assert "ibrion" in (Path(tsf_rec.local_dir) / "ase_ts_freq.py").read_text(encoding="utf-8")


def test_workflow7_electronic_batch_and_parsers(tmp_path: Path) -> None:
    dft = _make_dft(tmp_path)
    slab = build_slab("Pt", facet="111", size=(2, 2, 3))
    from ase import Atom

    slab.append(Atom("C", position=(1.0, 1.0, slab.positions[:, 2].max() + 1.85)))
    slab.append(Atom("O", position=(1.0, 1.0, slab.positions[:, 2].max() + 3.00)))
    p_co = tmp_path / "Pt_CO.vasp"
    ase.io.write(str(p_co), slab, format="vasp", vasp5=True)

    jobs = dft.electronic_batch([p_co], calc_types=["bader", "dos", "cohp", "wf", "elf"])
    assert len(jobs) == 5

    # Test Bader ACF.dat parser
    bdir = Path(jobs[0].local_dir)
    acf_lines = ["    #         X           Y           Z       CHARGE      MIN DIST   ATOMIC VOL"]
    acf_lines.append(" --------------------------------------------------------------------------------")
    for idx, sym in enumerate(slab.get_chemical_symbols(), start=1):
        chg = 10.05 if sym == "Pt" else (3.60 if sym == "C" else 6.70)
        acf_lines.append(f"  {idx:3d}      1.0000      1.0000      5.0000    {chg:8.4f}      1.2000    12.0000")
    acf_lines.append(" --------------------------------------------------------------------------------")
    (bdir / "ACF.dat").write_text("\n".join(acf_lines) + "\n", encoding="utf-8")
    b_res = parse_bader_acf(bdir)
    assert b_res["found"] is True
    # C (ZVAL=4, bader=3.6 -> +0.4) + O (ZVAL=6, bader=6.7 -> -0.7) => net CO charge = -0.30 e
    assert b_res["adsorbate_net_charge_e"] == pytest.approx(-0.30, abs=1e-3)

    # Test DOSCAR d-band center parser
    ddir = Path(jobs[1].local_dir)
    dos_lines = [
        "   1   1   0   0",
        "  10.0  1.0  1.0  1.0  0.5E-15",
        "  300.0",
        "  CAR",
        " Pt_CO",
        "   5.000  -5.000    5    0.0000  1.0000",
        "  -4.000  2.0  0.0",
        "  -2.000  8.0  0.0",
        "   0.000  3.0  0.0",
        "   2.000  1.0  0.0",
        "   4.000  0.0  0.0",
        "   5.000  -5.000    5    0.0000  1.0000",
        "  -4.000  0.1 0.1 1.8",
        "  -2.000  0.1 0.1 7.8",
        "   0.000  0.1 0.1 2.8",
        "   2.000  0.1 0.1 0.2",
        "   4.000  0.0 0.0 0.0",
    ]
    (ddir / "DOSCAR").write_text("\n".join(dos_lines) + "\n", encoding="utf-8")
    d_res = parse_doscar_dband(ddir)
    assert d_res["found"] is True
    assert -2.5 < d_res["d_band_center_eV"] < -1.0

    # Test LOBSTER ICOHPLIST parser
    cdir = Path(jobs[2].local_dir)
    (cdir / "ICOHPLIST.lobster").write_text(
        "COHP#  atomMU  atomNU  distance  translation  ICOHP(eV) for spin 1\n"
        "1      Pt1     C13     1.8600    0  0  0      -2.4500\n",
        encoding="utf-8",
    )
    #8 columns check: let's match standard LOBSTER 8-column format (id a b dist tx ty tz icohp)
    ic_res = parse_icohp_lobster(cdir)
    assert ic_res["found"] is True
    assert ic_res["sum_minus_icohp_eV"] == pytest.approx(2.45)
