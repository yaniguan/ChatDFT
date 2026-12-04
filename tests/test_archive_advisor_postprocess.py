"""Tests for Workflows 8, 9, and 10 (Compact Archiver, Real-Time Advisor, Thermo/Microkinetics/Excel/LaTeX)."""

from __future__ import annotations

from pathlib import Path

import pytest

from chatdft import ChatDFT
from chatdft.archive import compress_outcars_in_dir, populate_job_metrics_from_local_dir
from chatdft.postprocess import compute_adsorbate_harmonic_thermo


def test_workflow8_compact_outcar_gzip_and_scratch_strip(tmp_path: Path) -> None:
    dft = ChatDFT(project="arch_proj", connection="local", projects_root=tmp_path / "projects")
    rec = dft.slab("Pt", facet="111", size=(2, 2, 3))
    jdir = Path(rec.local_dir)

    # Create mock OUTCAR + heavy WAVECAR/CHGCAR/POTCAR
    (jdir / "OUTCAR").write_text(
        "   VRHFIN =Pt: d9s1\n"
        "   ions per type =              12\n"
        "   ZVAL   =   10.000\n"
        "  entropy= -0.015 energy(sigma->0) =   -72.456789\n"
        "  reached required accuracy - stopping structural energy minimisation\n",
        encoding="utf-8",
    )
    (jdir / "WAVECAR").write_bytes(b"0" * 4096)
    (jdir / "CHGCAR").write_bytes(b"1" * 4096)
    (jdir / "POTCAR").write_text("PAW_PBE Pt", encoding="utf-8")

    n_gz = compress_outcars_in_dir(jdir, remove_raw=True)
    assert n_gz == 1
    assert (jdir / "OUTCAR.gz").is_file()
    assert not (jdir / "OUTCAR").exists()
    assert not (jdir / "WAVECAR").exists()
    assert not (jdir / "CHGCAR").exists()
    assert not (jdir / "POTCAR").exists()
    assert (jdir / "POTCAR.spec.json").is_file()

    # Parser must seamlessly read compressed OUTCAR.gz!
    populate_job_metrics_from_local_dir(rec)
    assert rec.energy_eV == pytest.approx(-72.456789)
    assert rec.converged_ionic is True


def test_workflow9_project_advisor_diagnostics_and_next_steps(tmp_path: Path) -> None:
    dft = ChatDFT(project="adv_proj", connection="local", projects_root=tmp_path / "projects")
    # 1. Empty project -> recommends bootstrap
    g0 = dft.advise()
    assert any(s["category"] == "bootstrap" for s in g0["next_steps"])

    # 2. Add an adsorbate job without slab/gas references + an unconverged job -> flags both!
    ads_jobs = dft.adsorption_search("Pt", "COOH", facet="111")
    ads_jobs[0].status = "unconverged"
    dft.store.upsert_job(ads_jobs[0])

    g1 = dft.advise()
    assert len(g1["alerts"]) >= 1
    cats = {s["category"] for s in g1["next_steps"]}
    assert "reference" in cats


def test_workflow10_harmonic_clamping_che_microkinetics_plots_and_exports(tmp_path: Path) -> None:
    dft = ChatDFT(project="post_proj", connection="local", projects_root=tmp_path / "projects")
    dft.molecules(["H2", "CO"])

    # 1. Quasi-harmonic adsorbate thermo with 12 cm^-1 soft mode clamped to 50 cm^-1
    ht = compute_adsorbate_harmonic_thermo(
        energy_dft_eV=-125.0,
        real_frequencies_cm1=[2050.0, 420.0, 380.0, 12.0],
        temperature_K=298.15,
        low_freq_cutoff_cm1=50.0,
    )
    assert ht["zpe_eV"] > 0.15
    assert ht["free_energy_eV"] > -125.0

    # 2. CHE Pathway + FED Plot
    states = [
        {"label": "* + CO2", "g0_eV": 0.0, "n_h_consumed": 0, "barrier_eV": 0.60},
        {"label": "*COOH", "g0_eV": 0.38, "n_h_consumed": 1, "barrier_eV": 0.45},
        {"label": "*CO + H2O", "g0_eV": -0.20, "n_h_consumed": 2, "barrier_eV": 0.30},
        {"label": "* + CO", "g0_eV": 0.10, "n_h_consumed": 2},
    ]
    che = dft.che_pathway(states, u_rhe_V=0.0, equilibrium_potential_V=-0.11)
    assert che["limiting_potential_V"] == pytest.approx(-0.38)
    assert che["overpotential_V"] == pytest.approx(0.27)

    fed_png = dft.plot_fed(
        [{"name": "0 V RHE", "labels": che["labels"], "energies": che["free_energies_eV"], "barriers": [0.60, 0.45, 0.30]}],
        tmp_path / "fed.png",
    )
    assert fed_png.is_file()

    # 3. Stiff BDF Microkinetic Solver (* + A(g) <-> *A -> * + B(g))
    mk = dft.microkinetics(
        [
            {
                "name": "A_adsorption",
                "reactants": ["*"],
                "gas_reactants": {"A": 1.0},
                "products": ["*A"],
                "ga_fwd_eV": 0.35,
                "dg_rxn_eV": -0.25,
            },
            {
                "name": "A_to_B_desorption",
                "reactants": ["*A"],
                "products": ["*"],
                "gas_products": {"B": 1.0},
                "ga_fwd_eV": 0.75,
                "dg_rxn_eV": -0.10,
            },
        ],
        species_names=["*A"],
        temperature_K=350.0,
        pressures_bar={"A": 1.0, "B": 0.01},
    )
    assert mk["tof_s_inv"] > 0.0
    assert 0.8 <= mk["steady_state_coverages"]["*A"] <= 1.0
    # Step 2 (0.75 eV barrier vs 0.35 eV) must dominate Degree of Rate Control (~1.0)!
    assert mk["degree_of_rate_control"]["A_to_B_desorption"] > 0.85

    # 4. Multi-sheet Excel + LaTeX Booktabs export
    xlsx = dft.export_excel(tmp_path / "summary.xlsx")
    assert xlsx.is_file()
    tex = dft.format_latex(
        [{"State": "*COOH", "DeltaG": 0.380}],
        columns=["State", "DeltaG"],
        caption="CO2RR Intermediates",
    )
    assert "\\toprule" in tex and "*COOH" in tex
