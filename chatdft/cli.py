"""Unified `chatdft` Command-Line Interface covering Connection Hub + all 10 DFT workflows."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from chatdft.config import REPO_ROOT
from chatdft.sdk import ChatDFT


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="chatdft",
        description="ChatDFT 2.0 — UCLA Hoffman2, Cluster, Cloud & K8s Catalysis/Electrocatalysis Workbench",
    )
    p.add_argument("--project", default="default", help="Project name (stored in ./projects/<project>)")
    p.add_argument("--connection", default=None, help="Connection profile name (default from connections.yaml)")
    sub = p.add_subparsers(dest="cmd", required=True)

    # 0. Connection Hub ("连接板")
    p_conn = sub.add_parser("connect", help="Manage & test Cluster / Cloud / K8s connection profiles")
    c_sub = p_conn.add_subparsers(dest="conn_cmd", required=True)
    c_sub.add_parser("list", help="List configured connection profiles")
    c_test = c_sub.add_parser("test", help="Live-test connectivity, scheduler, VASP, POTCAR, and Bader")
    c_test.add_argument("name", nargs="?", default=None)
    c_imp = c_sub.add_parser("import", help="Import YAML/JSON connection config file")
    c_imp.add_argument("file", help="Path to YAML or JSON config file")
    c_def = c_sub.add_parser("use", help="Set default connection profile")
    c_def.add_argument("name")

    # 1. Molecules + Gibbs
    p_mol = sub.add_parser("mol", help="1. Batch small molecule opt + freq + IdealGasThermo Gibbs G(T,P)")
    p_mol.add_argument("species", nargs="+", help="Formulas/names/SMILES/files (e.g. H2 H2O CO CO2 NH3)")
    p_mol.add_argument("--temp", type=float, default=298.15)
    p_mol.add_argument("--pressure", type=float, default=101325.0)
    p_mol.add_argument("--encut", type=int, default=400)
    p_mol.add_argument("--submit", action="store_true", help="Submit immediately to cluster")

    # 2. Slab Optimization
    p_slab = sub.add_parser("slab", help="2. Build & optimize surface slab (vacuum or symmetric VASPsol)")
    p_slab.add_argument("metal_or_path", help="Element symbol (Pt, Cu, Ir, Ru...) or path to POSCAR/CIF")
    p_slab.add_argument("--facet", default="111")
    p_slab.add_argument("--size", nargs=3, type=int, default=[3, 3, 4], metavar=("NX", "NY", "NLAYERS"))
    p_slab.add_argument("--vacuum", type=float, default=15.0)
    p_slab.add_argument("--symmetric", action="store_true", help="Build inversion-symmetric slab (c=60 A)")
    p_slab.add_argument("--lsol", action="store_true", help="Enable VASPsol implicit water")
    p_slab.add_argument("--dopant", default=None)
    p_slab.add_argument("--n-dopants", type=int, default=0)
    p_slab.add_argument("--encut", type=int, default=400)
    p_slab.add_argument("--submit", action="store_true")

    # 3. Batch Adsorption Site Search
    p_ads = sub.add_parser("ads", help="3. Enumerate all unique adsorption sites & batch submit")
    p_ads.add_argument("slab", help="Element symbol or path to relaxed slab POSCAR/CONTCAR")
    p_ads.add_argument("adsorbate", help="Adsorbate formula/template (H, CO, OH, OOH, CHO, COOH, HCOO...)")
    p_ads.add_argument("--facet", default="111")
    p_ads.add_argument("--lsol", action="store_true")
    p_ads.add_argument("--encut", type=int, default=400)
    p_ads.add_argument("--no-dedupe", action="store_true")
    p_ads.add_argument("--submit", action="store_true")

    # 4A. Built-in Global Minimum Funnel
    p_gm = sub.add_parser("global-min", help="4A. Multi-stage Global Minimum optimization engine")
    gm_sub = p_gm.add_subparsers(dest="gm_cmd", required=True)
    gm_init = gm_sub.add_parser("init", help="Initialize Stage 1 coarse screening")
    gm_init.add_argument("--campaign", required=True)
    gm_init.add_argument("--slab", required=True)
    gm_init.add_argument("--adsorbate", required=True)
    gm_init.add_argument("--lsol", action="store_true")
    gm_init.add_argument("--submit", action="store_true")

    gm_rank = gm_sub.add_parser("rank", help="Deduplicate & rank basins by energy and Boltzmann weight")
    gm_rank.add_argument("--campaign", required=True)
    gm_rank.add_argument("--stage", default="coarse", choices=["coarse", "fine"])

    gm_fine = gm_sub.add_parser("promote-fine", help="Promote top unique basins to production VASP opt")
    gm_fine.add_argument("--campaign", required=True)
    gm_fine.add_argument("--window", type=float, default=0.35)
    gm_fine.add_argument("--max-basins", type=int, default=5)
    gm_fine.add_argument("--submit", action="store_true")

    gm_freq = gm_sub.add_parser("promote-freq", help="Run IBRION=5 frequency check on winning Global Min")
    gm_freq.add_argument("--campaign", required=True)
    gm_freq.add_argument("--submit", action="store_true")

    # 4B. Export Local Agent Harness for Codex / Claude Code
    p_har = sub.add_parser("harness", help="4B. Export standalone local harness for Codex / Claude Code")
    p_har.add_argument("target_dir", help="Local directory to initialize")
    p_har.add_argument("--slab", default="Pt")
    p_har.add_argument("--facet", default="111")
    p_har.add_argument("--size", nargs=3, type=int, default=[3, 3, 4])
    p_har.add_argument("--adsorbate", default="CO")
    p_har.add_argument("--question", default="", help="Scientific question / hypothesis for Codex or Claude Code")
    p_har.add_argument("--lsol", action="store_true")

    # 5. Electrochemistry Surface Charging (/forsub/sc)
    p_sc = sub.add_parser("sc", help="5. Electrochemistry Surface Charging NELECT sweep & G(U) parabola")
    sc_sub = p_sc.add_subparsers(dest="sc_cmd", required=True)
    sc_run = sc_sub.add_parser("run", help="Set up & submit fractional NELECT sweep")
    sc_run.add_argument("structure", help="Path to slab/adsorbate POSCAR/CONTCAR or job dir")
    sc_run.add_argument("--label", default="slab_ads")
    sc_run.add_argument("--ref-nelect", type=float, default=None)
    sc_run.add_argument("--deltas", nargs="+", type=float, default=[-1.0, -0.5, 0.0, 0.5, 1.0])
    sc_run.add_argument("--make-symmetric", action="store_true", help="Apply symm.py inversion (c=60 A)")
    sc_run.add_argument("--ph", type=float, default=12.68)
    sc_run.add_argument("--submit", action="store_true")

    sc_fit = sc_sub.add_parser("fit", help="Fit G(U_SHE) = a*U^2 + b*U + c parabola & PZC")
    sc_fit.add_argument("group_or_dir", help="SC group_id or path to root directory containing <nelect>/ folders")
    sc_fit.add_argument("--ref-nelect", type=float, default=None)
    sc_fit.add_argument("--ph", type=float, default=None)

    # 6. Global Transition State Search (CI-NEB -> Dimer -> Freq)
    p_ts = sub.add_parser("ts", help="6. Transition state search (Hungarian IDPP CI-NEB -> Dimer -> Freq)")
    ts_sub = p_ts.add_subparsers(dest="ts_cmd", required=True)
    ts_neb = ts_sub.add_parser("neb", help="Build atom-mapped IDPP path & run parallel VTST CI-NEB")
    ts_neb.add_argument("initial", help="IS POSCAR/CONTCAR or job dir")
    ts_neb.add_argument("final", help="FS POSCAR/CONTCAR or job dir")
    ts_neb.add_argument("--label", default="IS_to_FS")
    ts_neb.add_argument("--images", type=int, default=5)
    ts_neb.add_argument("--cores-per-image", type=int, default=8)
    ts_neb.add_argument("--lsol", action="store_true")
    ts_neb.add_argument("--submit", action="store_true")

    ts_dim = ts_sub.add_parser("dimer", help="Launch VTST Dimer refinement from highest CI-NEB image")
    ts_dim.add_argument("neb_job_or_dir")
    ts_dim.add_argument("--lsol", action="store_true")
    ts_dim.add_argument("--submit", action="store_true")

    ts_frq = ts_sub.add_parser("freq", help="Verify TS saddle point has 1 imaginary frequency")
    ts_frq.add_argument("ts_job_or_dir")
    ts_frq.add_argument("--lsol", action="store_true")
    ts_frq.add_argument("--submit", action="store_true")

    # 7. Batch Electronic Structure
    p_el = sub.add_parser("elec", help="7. Batch Bader charge, 2-step PDOS, LOBSTER COHP, Work Function, ELF")
    p_el.add_argument("targets", nargs="+", help="Paths to POSCAR/CONTCAR or calculation directories")
    p_el.add_argument("--types", nargs="+", default=["bader"], choices=["bader", "dos", "cohp", "wf", "elf"])
    p_el.add_argument("--lsol", action="store_true")
    p_el.add_argument("--submit", action="store_true")

    # 8. Compact Archiving & Sync
    p_ar = sub.add_parser("archive", help="8. Sync active cluster jobs & import remote Hoffman2 trees compactly")
    ar_sub = p_ar.add_subparsers(dest="ar_cmd", required=True)
    ar_sub.add_parser("sync", help="Batch-poll active jobs & download compact outputs (OUTCAR.gz + CONTCAR)")
    ar_imp = ar_sub.add_parser("import-remote", help="Stream & index an entire remote cluster directory tree")
    ar_imp.add_argument("remote_path", help="Remote path on Hoffman2 (e.g. /u/scratch/y/yaniguan/my_project)")

    # 9. Live Status & Next-Step Advisor
    sub.add_parser("status", help="Show local project summary & job statuses")
    sub.add_parser("advise", help="9. Diagnose convergence/references & get real-time next-step guidance")

    # 10. Post-Processing & Export
    p_post = sub.add_parser("export", help="10. Export multi-sheet Excel (.xlsx) results workbook")
    p_post.add_argument("--out", default=None, help="Output .xlsx path")

    # 11. GPU-Trained ML Surrogates & Intent Parser
    p_ml = sub.add_parser("ml", help="11. Hoffman2 GPU-trained GNN surrogates, SCF predictor, and Intent LoRA")
    ml_sub = p_ml.add_subparsers(dest="ml_cmd", required=True)
    ml_ads = ml_sub.add_parser("predict-ads", help="Predict adsorption energy E_ads ± σ via SE(3)-Transformer ensemble")
    ml_ads.add_argument("slab", help="Metal symbol (Pt, Cu, Ir...) or POSCAR/CONTCAR path")
    ml_ads.add_argument("adsorbate", help="Adsorbate formula (*CO, *OH, *OOH, *H...)")
    ml_ads.add_argument("--facet", default="111")

    ml_psc = ml_sub.add_parser("predict-sc", help="Predict VASPsol Surface Charging U_PZC, C_diff, and parabola curvature")
    ml_psc.add_argument("slab", help="Metal symbol or POSCAR/CONTCAR path")
    ml_psc.add_argument("--adsorbate", default="clean")
    ml_psc.add_argument("--facet", default="111")
    ml_psc.add_argument("--coverage", type=float, default=0.0)

    ml_scf = ml_sub.add_parser("diagnose-scf", help="Diagnose VASP OSZICAR SCF sloshing & remaining electronic steps")
    ml_scf.add_argument("oszicar", help="Path to OSZICAR file or VASP calculation directory")
    ml_scf.add_argument("--nelm", type=int, default=60)
    ml_scf.add_argument("--ediff", type=float, default=1e-5)

    ml_int = ml_sub.add_parser("parse-intent", help="Parse catalysis natural-language query into structured IntentSchema")
    ml_int.add_argument("query", help="Natural-language catalysis research request")
    ml_int.add_argument("--mode", default="auto", choices=["auto", "lora", "rule"])

    ml_hyp = ml_sub.add_parser("score-hypothesis", help="Score trimodal InfoNCE alignment of hypothesis, graph, and ΔG")
    ml_hyp.add_argument("hypothesis", help="Mechanistic hypothesis statement")
    ml_hyp.add_argument("--intermediates", nargs="+", required=True)
    ml_hyp.add_argument("--dg", nargs="+", type=float, required=True)

    ml_sub.add_parser("benchmarks", help="Display Hoffman2 GPU training benchmark metrics")

    # UI & Server Launchers
    p_ui = sub.add_parser("ui", help="Launch interactive Streamlit Workbench (zero DB setup required)")
    p_ui.add_argument("--port", type=int, default=8501)
    p_srv = sub.add_parser("serve", help="Launch FastAPI REST server")
    p_srv.add_argument("--port", type=int, default=8000)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dft = ChatDFT(project=args.project, connection=args.connection)

    if args.cmd == "connect":
        if args.conn_cmd == "list":
            out = {
                "default": dft.conn_manager.default_name,
                "profiles": [
                    {"name": pr.name, "type": pr.type, "host": pr.host, "scheduler": pr.scheduler, "description": pr.description}
                    for pr in dft.conn_manager.list_profiles()
                ],
            }
            print(json.dumps(out, indent=2, ensure_ascii=False))
        elif args.conn_cmd == "test":
            chk = dft.test_connection(args.name)
            print(json.dumps(asdict(chk), indent=2, ensure_ascii=False))
            return 0 if chk.ok else 1
        elif args.conn_cmd == "import":
            names = dft.import_connection_config(Path(args.file).read_text(encoding="utf-8"))
            print(json.dumps({"imported": names}, indent=2))
        elif args.conn_cmd == "use":
            dft.conn_manager.set_default(args.name)
            print(json.dumps({"default_connection": args.name}, indent=2))

    elif args.cmd == "mol":
        jobs = dft.molecules(
            args.species,
            submit=args.submit,
            temperature_K=args.temp,
            pressure_Pa=args.pressure,
            encut=args.encut,
        )
        print(json.dumps([j.model_dump() for j in jobs], indent=2))

    elif args.cmd == "slab":
        rec = dft.slab(
            args.metal_or_path,
            facet=args.facet,
            size=tuple(args.size),
            vacuum_A=args.vacuum,
            symmetric=args.symmetric,
            lsol=args.lsol,
            dopant=args.dopant,
            n_dopants=args.n_dopants,
            encut=args.encut,
            submit=args.submit,
        )
        print(rec.model_dump_json(indent=2))

    elif args.cmd == "ads":
        jobs = dft.adsorption_search(
            args.slab,
            args.adsorbate,
            facet=args.facet,
            symm_deduplicate=(not args.no_dedupe),
            lsol=args.lsol,
            encut=args.encut,
            submit=args.submit,
        )
        print(json.dumps({"n_candidates": len(jobs), "group_id": jobs[0].group_id if jobs else "", "jobs": [j.job_id for j in jobs]}, indent=2))

    elif args.cmd == "global-min":
        camp = dft.global_min_campaign(args.campaign)
        if args.gm_cmd == "init":
            jobs = camp.initialize_coarse_round(args.slab, args.adsorbate, lsol=args.lsol, submit=args.submit)
            print(json.dumps({"campaign": args.campaign, "coarse_jobs": len(jobs)}, indent=2))
        elif args.gm_cmd == "rank":
            print(json.dumps(camp.analyze_and_deduplicate_basins(args.stage), indent=2))
        elif args.gm_cmd == "promote-fine":
            jobs = camp.promote_to_fine_stage(max_basins=args.max_basins, energy_window_eV=args.window, submit=args.submit)
            print(json.dumps({"promoted_fine": [j.job_id for j in jobs]}, indent=2))
        elif args.gm_cmd == "promote-freq":
            jobs = camp.promote_winner_to_freq(submit=args.submit)
            print(json.dumps({"promoted_freq": [j.job_id for j in jobs]}, indent=2))

    elif args.cmd == "harness":
        res = dft.export_harness(
            args.target_dir,
            slab_or_metal=args.slab,
            facet=args.facet,
            size=tuple(args.size),
            adsorbate=args.adsorbate,
            scientific_question=args.question,
            lsol=args.lsol,
        )
        print(json.dumps(res, indent=2))

    elif args.cmd == "sc":
        if args.sc_cmd == "run":
            gid, jobs = dft.surface_charging(
                args.structure,
                label=args.label,
                ref_nelect=args.ref_nelect,
                delta_nelects=args.deltas,
                make_symmetric=args.make_symmetric,
                ph=args.ph,
                submit=args.submit,
            )
            print(json.dumps({"group_id": gid, "points": [j.nelect for j in jobs], "submitted": args.submit}, indent=2))
        elif args.sc_cmd == "fit":
            fit = dft.fit_surface_charging(args.group_or_dir, ref_nelect=args.ref_nelect, ph=args.ph)
            print(fit.model_dump_json(indent=2))

    elif args.cmd == "ts":
        if args.ts_cmd == "neb":
            rec = dft.cineb(
                args.initial,
                args.final,
                reaction_label=args.label,
                n_images=args.images,
                cores_per_image=args.cores_per_image,
                lsol=args.lsol,
                submit=args.submit,
            )
            print(rec.model_dump_json(indent=2))
        elif args.ts_cmd == "dimer":
            rec = dft.dimer_from_neb(args.neb_job_or_dir, lsol=args.lsol, submit=args.submit)
            print(rec.model_dump_json(indent=2))
        elif args.ts_cmd == "freq":
            rec = dft.ts_freq(args.ts_job_or_dir, lsol=args.lsol, submit=args.submit)
            print(rec.model_dump_json(indent=2))

    elif args.cmd == "elec":
        jobs = dft.electronic_batch(args.targets, calc_types=args.types, lsol=args.lsol, submit=args.submit)
        print(json.dumps([j.job_id for j in jobs], indent=2))

    elif args.cmd == "archive":
        if args.ar_cmd == "sync":
            print(json.dumps(dft.sync(), indent=2))
        elif args.ar_cmd == "import-remote":
            print(json.dumps(dft.import_remote(args.remote_path), indent=2))

    elif args.cmd == "status":
        print(json.dumps(dft.store.summary_counts(), indent=2))

    elif args.cmd == "advise":
        print(json.dumps(dft.advise(), indent=2, ensure_ascii=False))

    elif args.cmd == "export":
        xlsx = dft.export_excel(args.out)
        print(json.dumps({"excel_path": str(xlsx)}, indent=2))

    elif args.cmd == "ml":
        if args.ml_cmd == "predict-ads":
            print(json.dumps(dft.predict_adsorption(args.slab, args.adsorbate, facet=args.facet), indent=2))
        elif args.ml_cmd == "predict-sc":
            print(
                json.dumps(
                    dft.predict_surface_charging(
                        args.slab, adsorbate=args.adsorbate, facet=args.facet, coverage_ml=args.coverage
                    ),
                    indent=2,
                )
            )
        elif args.ml_cmd == "diagnose-scf":
            print(json.dumps(dft.diagnose_scf(args.oszicar, nelm=args.nelm, ediff=args.ediff), indent=2))
        elif args.ml_cmd == "parse-intent":
            print(json.dumps(dft.parse_intent(args.query, mode=args.mode), indent=2, ensure_ascii=False))
        elif args.ml_cmd == "score-hypothesis":
            print(json.dumps(dft.score_hypothesis(args.hypothesis, args.intermediates, args.dg), indent=2))
        elif args.ml_cmd == "benchmarks":
            print(json.dumps(dft.ml_benchmarks(), indent=2))

    elif args.cmd == "ui":
        app_path = REPO_ROOT / "client" / "app.py"
        return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(args.port)])

    elif args.cmd == "serve":
        return subprocess.call([sys.executable, "-m", "uvicorn", "server.main:app", "--port", str(args.port), "--reload"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
