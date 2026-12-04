"""ChatDFT 2.0 Interactive Workbench (Streamlit).

Zero external server or PostgreSQL needed — calls `chatdft` engine + SQLite ProjectStore directly.
Run with: `streamlit run client/app.py` or `chatdft ui`.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chatdft import ChatDFT, ProjectStore  # noqa: E402

st.set_page_config(page_title="ChatDFT 2.0 — Hoffman2 Workbench", layout="wide")

st.title("⚡ ChatDFT 2.0 — Catalysis & Electrocatalysis Workbench")
st.caption("UCLA Hoffman2 (UGE/SGE) · SLURM/PBS · Cloud SSH · Kubernetes · Local Agent Harness")

# ── Sidebar: Active Project & Connection Selector ─────────────────────────
with st.sidebar:
    st.header("Workspace & Target")
    existing_projects = ProjectStore.list_projects()
    proj_choice = st.selectbox("Select Project", existing_projects + ["+ New Project..."])
    if proj_choice == "+ New Project...":
        active_project = st.text_input("New Project Name", value="irox_oer")
    else:
        active_project = proj_choice

    dft_probe = ChatDFT(project=active_project)
    conn_names = [p.name for p in dft_probe.conn_manager.list_profiles()]
    default_idx = conn_names.index(dft_probe.conn_manager.default_name) if dft_probe.conn_manager.default_name in conn_names else 0
    active_conn = st.selectbox("Active Connection", conn_names, index=default_idx)

    dft = ChatDFT(project=active_project, connection=active_conn)
    counts = dft.store.summary_counts()
    st.metric("Tracked Jobs", counts["total_jobs"])
    st.json(counts["by_status"])

    if st.button("🔄 Sync Cluster Queue Now", use_container_width=True):
        with st.spinner(f"Polling `{active_conn}` and archiving finished jobs..."):
            res = dft.sync(connection=active_conn)
            st.success(f"Polled {res['polled']} jobs · Newly archived: {res['newly_archived']}")
            st.rerun()

tabs = st.tabs(
    [
        "🔌 Connection Board (连接板)",
        "🧪 1–3: Molecules · Slab · Sites",
        "🎯 4: Global Min & Codex/Claude Harness",
        "⚡ 5–7: Surface Charging · TS · Electronic",
        "📦 8–9: Archive & Live Advisor",
        "📊 10: Post-Processing Studio",
    ]
)

# ══════════════════════════════════════════════════════════════════════════
# TAB 1: Connection Board ("连接板")
# ══════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.subheader("🔌 Compute Connection Board — Cluster / Cloud SSH / Kubernetes")
    col_a, col_b = st.columns([1.2, 1.0])

    with col_a:
        prof = dft.conn_manager.get_profile(active_conn)
        st.markdown(f"**Selected Profile**: `{prof.name}` (`{prof.type}`) — {prof.description}")
        edited_yaml = st.text_area(
            "Edit Profile YAML",
            value=yaml.safe_dump(prof.model_dump(exclude={"name"}), sort_keys=False, allow_unicode=True),
            height=330,
        )
        c1, c2, c3 = st.columns(3)
        if c1.button("💾 Save Profile", use_container_width=True):
            dft.conn_manager.upsert_profile(active_conn, yaml.safe_load(edited_yaml))
            st.success(f"Saved `{active_conn}` to `configs/connections.yaml`.")
        if c2.button("⭐ Set as Default", use_container_width=True):
            dft.conn_manager.set_default(active_conn)
            st.success(f"`{active_conn}` is now the default connection.")
        if c3.button("🩺 Test Connection", type="primary", use_container_width=True):
            with st.spinner(f"Testing `{active_conn}`..."):
                chk = dft.test_connection(active_conn)
                if chk.ok:
                    st.success(
                        f"Connected in {chk.latency_ms:.0f} ms! Scheduler: `{chk.scheduler_info}` | "
                        f"VASP: {chk.vasp_ok} | POTCAR: {chk.potcar_ok} | Bader: {chk.bader_ok}"
                    )
                else:
                    st.error(f"Connection failed: {chk.error}")
                st.json(asdict(chk))

    with col_b:
        st.markdown("**Import New Cluster / Cloud / K8s Config (YAML or JSON)**")
        uploaded = st.file_uploader("Upload `.yaml` / `.json` config", type=["yaml", "yml", "json"])
        pasted = st.text_area("Or paste connection YAML / JSON", height=210, placeholder="my-k8s:\n  type: k8s\n  namespace: dft\n  image: ...")
        if st.button("📥 Import into Connection Board", use_container_width=True):
            raw_txt = uploaded.read().decode("utf-8") if uploaded else pasted
            if raw_txt.strip():
                names = dft.import_connection_config(raw_txt, merge=True)
                st.success(f"Imported connection profile(s): {names}")
                st.rerun()

# ══════════════════════════════════════════════════════════════════════════
# TAB 2: Workflows 1–3 (Small Molecules, Slab Opt, Batch Adsorption Sites)
# ══════════════════════════════════════════════════════════════════════════
with tabs[1]:
    c_mol, c_slab, c_ads = st.columns(3)

    with c_mol:
        st.markdown("### 1. Small Molecules + Gibbs $G(T,P)$")
        mol_input = st.text_input("Species / SMILES (space or comma separated)", value="H2 H2O CO CO2")
        mol_t = st.number_input("Temperature (K)", value=298.15, step=10.0)
        mol_p = st.number_input("Default Pressure (Pa)", value=101325.0, step=1000.0)
        mol_sub = st.checkbox("Submit immediately to Hoffman2/target", value=False, key="mol_sub")
        if st.button("🚀 Prepare / Submit Molecules", use_container_width=True):
            sp_list = [x.strip() for x in mol_input.replace(",", " ").split() if x.strip()]
            jobs = dft.molecules(sp_list, submit=mol_sub, temperature_K=mol_t, pressure_Pa=mol_p)
            st.success(f"{'Submitted' if mol_sub else 'Staged'} {len(jobs)} molecule opt+freq+Gibbs jobs.")

    with c_slab:
        st.markdown("### 2. Slab Builder & Optimization")
        sl_metal = st.text_input("Element or POSCAR/CIF path", value="Pt")
        sl_facet = st.text_input("Facet (111, 100, 110, 211, 0001...)", value="111")
        sc1, sc2, sc3 = st.columns(3)
        nx = sc1.number_input("nx", value=3, min_value=1)
        ny = sc2.number_input("ny", value=3, min_value=1)
        nl = sc3.number_input("layers", value=4, min_value=2)
        sl_symm = st.checkbox("Symmetric Slab (`symm.py`, c=60 Å)", value=False)
        sl_lsol = st.checkbox("VASPsol (`LSOL=True`)", value=False, key="sl_lsol")
        sl_sub = st.checkbox("Submit immediately", value=False, key="sl_sub")
        if st.button("🧱 Build & Stage/Submit Slab", use_container_width=True):
            rec = dft.slab(sl_metal, facet=sl_facet, size=(int(nx), int(ny), int(nl)), symmetric=sl_symm, lsol=sl_lsol, submit=sl_sub)
            st.success(f"Slab `{rec.job_id}` -> `{rec.status}` (`{rec.local_dir}`)")

    with c_ads:
        st.markdown("### 3. Batch Adsorption Site Search")
        ads_slab = st.text_input("Slab POSCAR/CONTCAR path or Element", value="Pt")
        ads_sp = st.text_input("Adsorbate (H, CO, OH, OOH, CHO, COOH, HCOO...)", value="CO")
        ads_lsol = st.checkbox("VASPsol (`LSOL=True`)", value=False, key="ads_lsol")
        ads_sub = st.checkbox("Submit all unique sites", value=False, key="ads_sub")
        if st.button("🔍 Enumerate Sites & Stage/Submit", use_container_width=True):
            jobs = dft.adsorption_search(ads_slab, ads_sp, lsol=ads_lsol, submit=ads_sub)
            st.success(f"Generated {len(jobs)} symmetry-unique clash-free candidates (`{jobs[0].group_id if jobs else ''}`).")

# ══════════════════════════════════════════════════════════════════════════
# TAB 3: Workflow 4 (Global Minimum Funnel + Codex / Claude Code Harness)
# ══════════════════════════════════════════════════════════════════════════
with tabs[2]:
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("### 🎯 Built-in Staged Global Minimum Funnel")
        gm_id = st.text_input("Campaign ID", value="Pt111_COOH")
        gm_slab = st.text_input("Slab POSCAR or Metal", value="Pt", key="gm_slab")
        gm_ads = st.text_input("Adsorbate", value="COOH", key="gm_ads")
        gm_lsol = st.checkbox("Enable VASPsol", value=True, key="gm_lsol")
        gm_sub = st.checkbox("Submit to cluster", value=False, key="gm_sub")
        camp = dft.global_min_campaign(gm_id)
        b1, b2, b3 = st.columns(3)
        if b1.button("1️⃣ Init Coarse"):
            jobs = camp.initialize_coarse_round(gm_slab, gm_ads, lsol=gm_lsol, submit=gm_sub)
            st.success(f"Initialized {len(jobs)} coarse screening candidates.")
        if b2.button("2️⃣ Promote Fine"):
            jobs = camp.promote_to_fine_stage(submit=gm_sub)
            st.success(f"Promoted {len(jobs)} unique basins to production VASP.")
        if b3.button("3️⃣ Winner Freq"):
            jobs = camp.promote_winner_to_freq(submit=gm_sub)
            st.success(f"Created {len(jobs)} vibrational verification job(s).")
        st.json(camp.analyze_and_deduplicate_basins("fine" if camp.get_state().get("stage") == "fine" else "coarse"))

    with g2:
        st.markdown("### 🤖 Export Local Harness for Codex / Claude Code")
        st.info(
            "Generates a standalone workspace containing `CLAUDE.md`, `AGENTS.md`, `PROBLEM.md`, "
            "`inputs/sites_topology.json`, and `harness/cli.py` so Claude Code or Codex can autonomously "
            "propose sites, submit to Hoffman2, deduplicate basins, and prove the Global Minimum."
        )
        har_dir = st.text_input("Target Local Harness Directory", value=str(REPO_ROOT / "harnesses" / "Pt111_COOH_harness"))
        har_q = st.text_area(
            "Scientific Question / Hypothesis",
            value="Find the global minimum adsorption configuration of *COOH vs *HCOO on Pt(111) under aqueous VASPsol conditions.",
        )
        if st.button("📦 Export Codex / Claude Code Harness", type="primary", use_container_width=True):
            res = dft.export_harness(
                har_dir,
                slab_or_metal=gm_slab,
                adsorbate=gm_ads,
                scientific_question=har_q,
                lsol=gm_lsol,
            )
            st.success(f"Harness exported to `{res['harness_dir']}` ({res['unique_sites_found']} unique base sites)!")
            st.code(f"cd \"{res['harness_dir']}\"\n# Run with Claude Code or OpenAI Codex:\nclaude\n# or:\ncodex", language="bash")

# ══════════════════════════════════════════════════════════════════════════
# TAB 4: Workflows 5–7 (Surface Charging /forsub/sc, Global TS, Electronic)
# ══════════════════════════════════════════════════════════════════════════
with tabs[3]:
    e1, e2, e3 = st.columns(3)
    with e1:
        st.markdown("### ⚡ 5. Surface Charging (`/forsub/sc`)")
        sc_struct = st.text_input("Slab+Adsorbate POSCAR or Job Dir", value="")
        sc_lbl = st.text_input("System Label", value="Pt111_CO")
        sc_symm = st.checkbox("Auto-apply `symm.py` inversion (c=60 Å)", value=False)
        sc_ph = st.number_input("Electrolyte pH", value=12.68)
        sc_sub = st.checkbox("Submit 5-point NELECT sweep", value=False, key="sc_sub")
        if st.button("⚡ Setup / Submit Surface Charging", use_container_width=True) and sc_struct:
            gid, jobs = dft.surface_charging(sc_struct, label=sc_lbl, make_symmetric=sc_symm, ph=sc_ph, submit=sc_sub)
            st.success(f"Created SC sweep `{gid}`: NELECT = {[j.nelect for j in jobs]}")
        sc_fit_target = st.text_input("Fit Parabola (Group ID or Directory)", value="")
        if st.button("📈 Fit G(U) Parabola & PZC", use_container_width=True) and sc_fit_target:
            fit = dft.fit_surface_charging(sc_fit_target, ph=sc_ph)
            st.success(f"PZC = {fit.pzc_she_V:.3f} V vs SHE ({fit.pzc_rhe_V:.3f} V vs RHE) · R² = {fit.r2_g:.4f}")
            img_p = dft.store.jobs_root / "surface_charging" / fit.group_id / "g-pot.png"
            if img_p.is_file():
                st.image(str(img_p))

    with e2:
        st.markdown("### ⛰️ 6. Global Transition State Search")
        ts_is = st.text_input("Initial State (IS POSCAR / Dir)", value="")
        ts_fs = st.text_input("Final State (FS POSCAR / Dir)", value="")
        ts_lbl = st.text_input("Reaction Step Label", value="CO_H_to_CHO")
        ts_imgs = st.number_input("Intermediate Images", value=5, min_value=3, max_value=12)
        ts_sub = st.checkbox("Submit VTST CI-NEB", value=False, key="ts_sub")
        if st.button("⛰️ Build IDPP Path & Run CI-NEB", use_container_width=True) and ts_is and ts_fs:
            rec = dft.cineb(ts_is, ts_fs, reaction_label=ts_lbl, n_images=int(ts_imgs), submit=ts_sub)
            st.success(f"CI-NEB `{rec.job_id}` prepared (endpoint RMSD = {rec.metrics.get('endpoint_rmsd_A')} Å).")
        neb_ref = st.text_input("Refine Completed NEB Job ID -> Dimer / Freq", value="")
        d_col, f_col = st.columns(2)
        if d_col.button("🎯 Launch Dimer") and neb_ref:
            r = dft.dimer_from_neb(neb_ref, submit=ts_sub)
            st.success(f"Dimer `{r.job_id}` ready.")
        if f_col.button("〰️ TS Freq") and neb_ref:
            r = dft.ts_freq(neb_ref, submit=ts_sub)
            st.success(f"TS Freq `{r.job_id}` ready.")

    with e3:
        st.markdown("### 🔬 7. Batch Electronic Structure")
        el_targets = st.text_area("Target POSCAR/CONTCAR paths or Job Dirs (one per line)", height=110)
        el_types = st.multiselect("Calculations", ["bader", "dos", "cohp", "wf", "elf"], default=["bader", "dos"])
        el_lsol = st.checkbox("VASPsol (`LSOL=True`)", value=False, key="el_lsol")
        el_sub = st.checkbox("Submit Batch", value=False, key="el_sub")
        if st.button("🔬 Stage / Submit Electronic Batch", use_container_width=True) and el_targets.strip():
            t_list = [ln.strip() for ln in el_targets.splitlines() if ln.strip()]
            jobs = dft.electronic_batch(t_list, calc_types=el_types, lsol=el_lsol, submit=el_sub)
            st.success(f"Prepared {len(jobs)} electronic structure job(s).")

# ══════════════════════════════════════════════════════════════════════════
# TAB 5: Workflows 8–9 (Compact Archive, Remote Tree Import, & Live Advisor)
# ══════════════════════════════════════════════════════════════════════════
with tabs[4]:
    a_left, a_right = st.columns([1.1, 1.2])
    with a_left:
        st.markdown("### 📦 8. Compact Cluster Archiver")
        st.caption("Skips `WAVECAR`/`CHGCAR`/`AECCAR*`, compresses `OUTCAR -> OUTCAR.gz` (~15× smaller), and indexes SQLite.")
        rem_tree = st.text_input("Import Existing Remote Hoffman2 Directory Tree", placeholder="/u/scratch/y/yaniguan/my_calc_folder")
        if st.button("📥 Stream & Archive Remote Tree Locally", use_container_width=True) and rem_tree.strip():
            with st.spinner(f"Streaming compact archive from `{active_conn}:{rem_tree}`..."):
                imp = dft.import_remote(rem_tree.strip())
                st.success(f"Archived {imp['calculations_indexed']} calculation(s) into `{imp['local_archive_dir']}`!")

        jobs_all = dft.store.list_jobs()
        if jobs_all:
            st.dataframe(
                pd.DataFrame([j.model_dump(include={"job_id", "workflow", "calc_type", "species", "status", "energy_eV", "gibbs_eV", "max_force_eV_A"}) for j in jobs_all]),
                use_container_width=True,
            )

    with a_right:
        st.markdown("### 🧭 9. Real-Time Project State & Next-Step Guidance")
        guidance = dft.advise()
        if guidance["alerts"]:
            for al in guidance["alerts"]:
                st.warning(f"**{al['title']}** — {al['detail']}")
        else:
            st.success("No convergence or imaginary-frequency errors detected.")

        for step in guidance["next_steps"]:
            with st.container(border=True):
                st.markdown(f"**[{step['priority'].upper()}] {step['title']}**")
                st.caption(step["rationale"])
                st.code(step["cli_command"], language="bash")

# ══════════════════════════════════════════════════════════════════════════
# TAB 6: Workflow 10 (Post-Processing Studio)
# ══════════════════════════════════════════════════════════════════════════
with tabs[5]:
    p1, p2 = st.columns(2)
    with p1:
        st.markdown("### 📊 Reaction Free Energy & Barrier Diagram (CHE)")
        default_pathway = [
            {"label": "* + CO2", "g0_eV": 0.0, "n_h_consumed": 0, "barrier_eV": 0.58},
            {"label": "*COOH", "g0_eV": 0.32, "n_h_consumed": 1, "barrier_eV": 0.42},
            {"label": "*CO + H2O", "g0_eV": -0.24, "n_h_consumed": 2, "barrier_eV": 0.35},
            {"label": "* + CO(g)", "g0_eV": 0.12, "n_h_consumed": 2},
        ]
        che_json = st.text_area("Pathway States JSON", value=json.dumps(default_pathway, indent=2), height=200)
        u_applied = st.slider("Applied Potential U vs RHE (V)", min_value=-1.5, max_value=1.5, value=-0.5, step=0.05)
        if st.button("🎨 Compute CHE & Plot FED", use_container_width=True):
            states = json.loads(che_json)
            che_0 = dft.che_pathway(states, u_rhe_V=0.0)
            che_u = dft.che_pathway(states, u_rhe_V=u_applied)
            out_fig = dft.store.plots_root / "fed_preview.png"
            dft.plot_fed(
                [
                    {"name": "0.00 V vs RHE", "labels": che_0["labels"], "energies": che_0["free_energies_eV"], "barriers": [s["barrier_eV"] for s in che_0["steps"]]},
                    {"name": f"{u_applied:+.2f} V vs RHE", "labels": che_u["labels"], "energies": che_u["free_energies_eV"], "barriers": [s["barrier_eV"] for s in che_u["steps"]]},
                ],
                out_fig,
            )
            st.image(str(out_fig))
            st.json({"U_limiting_V": che_0["limiting_potential_V"], "PDS": che_u["pds_step"], "steps": che_u["steps"]})

    with p2:
        st.markdown("### 📑 Export Multi-Sheet Excel & LaTeX Tables")
        if st.button("📥 Generate Project `.xlsx` Workbook", type="primary", use_container_width=True):
            xlsx_path = dft.export_excel()
            st.success(f"Saved Excel workbook: `{xlsx_path}`")
            with open(xlsx_path, "rb") as fh:
                st.download_button("⬇️ Download Excel Results", data=fh.read(), file_name=xlsx_path.name)

        sc_fits = dft.store.list_sc_fits()
        if sc_fits:
            st.markdown("#### Saved Surface Charging Parabolas")
            st.dataframe(pd.DataFrame([f.model_dump(exclude={"points", "cap_fit_abc"}) for f in sc_fits]))
