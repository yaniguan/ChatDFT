"""Prompt & protocol templates for exported Local Agent Harnesses (Claude Code & OpenAI Codex)."""

from __future__ import annotations


def render_problem_md(
    *,
    project: str,
    campaign_id: str,
    surface: str,
    adsorbate: str,
    scientific_question: str,
    connection: str,
    lsol: bool,
    encut: int,
    temperature_K: float,
) -> str:
    return f"""# Scientific Problem Specification — `{campaign_id}`

- **Project**: `{project}`
- **Target Catalyst Surface**: `{surface}` (`inputs/slab_POSCAR`)
- **Adsorbate / Intermediate**: `{adsorbate}`
- **Primary HPC Connection**: `{connection}` (configured in `configs/connections.yaml`)
- **Implicit Solvation (VASPsol)**: `{"Enabled (LSOL=True, eb_k=78.4)" if lsol else "Disabled (Vacuum + Dipole Correction)"}`
- **Plane-Wave Cutoff (`ENCUT`)**: `{encut} eV`
- **Target Temperature**: `{temperature_K} K`

## Scientific Question & Goal
{scientific_question or f"Systematically discover all plausible adsorption sites, binding denticities, and conformers of {adsorbate} on {surface}, optimize step-by-step on {connection}, and identify the true thermodynamic Global Minimum."}

## Definition of Done
1. All symmetry-inequivalent surface sites (`ontop`, `bridge`, `fcc`/`hcp`/`4fold` hollows, step/dopant sites) and chemically plausible binding modes (e.g., C-down vs O-down, monodentate vs bidentate bridging, H-bond orientations) have been generated without steric clashes.
2. Coarse screening (`coarse`) jobs have been submitted, monitored, synced, and deduplicated into unique energy basins.
3. All unique low-energy basins within `0.35 eV` of the lowest energy (plus symmetry-breaking rattled conformers if needed) have been tightly relaxed (`fine`, `EDIFF=1e-6`, `EDIFFG=-0.01`).
4. Vibrational frequency verification (`freq`, `IBRION=5` with frozen metal slab) confirms `0` imaginary modes (or soft frustrated modes `< 50 cm^-1`) on the Global Minimum.
5. `reports/global_min_report.md` and `reports/basins.json` clearly document the Global Minimum structure (`CONTCAR`), relative energies, Boltzmann populations, and site-migration history.
"""


def render_agents_md(campaign_id: str, connection: str) -> str:
    return f"""# AutonomousDFT Agent Runbook (`AGENTS.md` / `CLAUDE.md`)

You are an expert computational catalysis researcher operating a deterministic local DFT harness connected to `{connection}` (UCLA Hoffman2 UGE / HPC cluster).

**CRITICAL RULES**:
1. **Never hand-write raw `qsub` / `INCAR` files from scratch** when `harness/cli.py` provides validated, CRLF-safe, UGE-verified commands.
2. **Always reason scientifically about the adsorbate & surface**:
   - Inspect `inputs/sites_topology.json` and `PROBLEM.md` first.
   - Think carefully about **ambidentate anchors** (e.g., `*NO2` N-bound nitro vs O-bound nitrito; `*COOH` C-bound carboxyl vs `*HCOO` O,O-bidentate formate; `*CHO` $\\eta^1$-C vs $\\eta^2$-C,O bridge), **internal dihedral rotamers**, **hydrogen bonding** to surface O/OH, and **alloy/step chemical inequivalence**.
3. **Follow the Step-by-Step Global Minimum Funnel**:

### Step 1 — Inspect Topology & Initialize Coarse Candidates
```bash
python harness/cli.py status
python harness/cli.py init-coarse
```
Review generated candidates in `projects/`. Then propose any missing chemically motivated binding modes in `candidates/custom_hypotheses.json` and add them:
```bash
python harness/cli.py add-custom --spec candidates/custom_hypotheses.json
```

### Step 2 — Submit Coarse Screening Batch to `{connection}` & Sync
```bash
python harness/cli.py submit --stage coarse
python harness/cli.py sync --wait-seconds 0
```
*(When running interactively or via cron/loop, re-run `python harness/cli.py sync` to batch-poll `qstat` and download compact `OUTCAR.gz` + `CONTCAR` archives without pulling giant `WAVECAR`/`CHGCAR` files.)*

### Step 3 — Analyze Basins, Check Site Migration, & Propose Refinements
```bash
python harness/cli.py rank --stage coarse
```
Inspect `reports/basins_coarse.json`:
- Did atop or bridge candidates spontaneously migrate into hollow sites?
- Are there unexplored orientations around the lowest-energy site? If so, add targeted custom candidates with `add-custom`!

### Step 4 — Promote Top Unique Basins to Tight Production Relaxation (`fine`)
```bash
python harness/cli.py promote-fine --window 0.35 --max-basins 5 --submit
python harness/cli.py sync
python harness/cli.py rank --stage fine
```

### Step 5 — Vibrational Verification (`IBRION=5`) & Final Global Minimum Report
```bash
python harness/cli.py promote-freq --top-k 1 --submit
python harness/cli.py sync
python harness/cli.py report
```
Campaign ID: `{campaign_id}`
"""


def render_harness_cli_py(repo_root_str: str, project: str, campaign_id: str, default_conn: str) -> str:
    return f'''#!/usr/bin/env python3
"""Standalone Local Agent Harness CLI for Claude Code & OpenAI Codex (`{campaign_id}`)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HARNESS_ROOT = Path(__file__).resolve().parent.parent
CHATDFT_ROOT = Path({repo_root_str!r})
if str(CHATDFT_ROOT) not in sys.path:
    sys.path.insert(0, str(CHATDFT_ROOT))

from chatdft.archive import ArchiveManager
from chatdft.config import ConnectionManager
from chatdft.storage import ProjectStore
from chatdft.workflows.global_min import GlobalMinimumCampaign


def _ctx(conn_override: str | None = None):
    cfg_file = HARNESS_ROOT / "configs" / "connections.yaml"
    cm = ConnectionManager(cfg_file if cfg_file.is_file() else None)
    store = ProjectStore(project={project!r}, projects_root=HARNESS_ROOT / "projects")
    conn = conn_override or {default_conn!r}
    camp = GlobalMinimumCampaign(
        campaign_id={campaign_id!r},
        store=store,
        conn_manager=cm,
        connection=conn,
    )
    arch = ArchiveManager(store=store, conn_manager=cm)
    return cm, store, camp, arch, conn


def main() -> None:
    parser = argparse.ArgumentParser(description="ChatDFT Local Global-Min Harness CLI")
    parser.add_argument("--connection", default=None, help="Override connection profile")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show campaign state and job counts")

    p_init = sub.add_parser("init-coarse", help="Generate clash-free symmetry-unique coarse candidates")
    p_init.add_argument("--submit", action="store_true", help="Immediately submit to cluster")

    p_cust = sub.add_parser("add-custom", help="Add custom agent-designed adsorption hypotheses from JSON")
    p_cust.add_argument("--spec", required=True, help="Path to custom hypotheses JSON file")
    p_cust.add_argument("--stage", default="coarse_opt", choices=["coarse_opt", "fine_opt"])
    p_cust.add_argument("--submit", action="store_true")

    p_sub = sub.add_parser("submit", help="Submit all staged jobs in a stage")
    p_sub.add_argument("--stage", default="coarse", choices=["coarse", "fine", "freq"])

    p_sync = sub.add_parser("sync", help="Poll cluster queue & sync compact outputs locally")
    p_sync.add_argument("--wait-seconds", type=int, default=0, help="Optional poll loop duration")

    p_rank = sub.add_parser("rank", help="Deduplicate converged basins and rank by energy + Boltzmann weight")
    p_rank.add_argument("--stage", default="coarse", choices=["coarse", "fine"])

    p_fine = sub.add_parser("promote-fine", help="Promote top unique coarse basins to tight production VASP opt")
    p_fine.add_argument("--window", type=float, default=0.35)
    p_fine.add_argument("--max-basins", type=int, default=5)
    p_fine.add_argument("--submit", action="store_true")

    p_freq = sub.add_parser("promote-freq", help="Run harmonic frequency verification on winning minimum")
    p_freq.add_argument("--top-k", type=int, default=1)
    p_freq.add_argument("--submit", action="store_true")

    sub.add_parser("report", help="Write Markdown & JSON Global Minimum report into reports/")

    args = parser.parse_args()
    cm, store, camp, arch, conn = _ctx(args.connection)
    spec_meta = json.loads((HARNESS_ROOT / "inputs" / "problem_spec.json").read_text(encoding="utf-8"))

    if args.cmd == "status":
        print(json.dumps({{"campaign": camp.get_state(), "counts": store.summary_counts()}}, indent=2))

    elif args.cmd == "init-coarse":
        jobs = camp.initialize_coarse_round(
            str(HARNESS_ROOT / "inputs" / "slab_POSCAR"),
            spec_meta["adsorbate"],
            surface_label=spec_meta["surface"],
            lsol=spec_meta["lsol"],
            encut=spec_meta["encut"],
            temperature_K=spec_meta["temperature_K"],
            submit=args.submit,
        )
        print(json.dumps({{"initialized_coarse_jobs": len(jobs), "submitted": args.submit}}, indent=2))

    elif args.cmd == "add-custom":
        specs = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        if isinstance(specs, dict) and "hypotheses" in specs:
            specs = specs["hypotheses"]
        jobs = camp.add_custom_hypotheses(specs, stage=args.stage, submit=args.submit)
        print(json.dumps({{"added_custom_jobs": [j.job_id for j in jobs]}}, indent=2))

    elif args.cmd == "submit":
        backend = cm.get_backend(conn)
        grp = f"{{camp.campaign_id}}:{{args.stage}}"
        staged = [j for j in store.list_jobs(group_id=grp) if j.status == "staged"]
        submitted = []
        for j in staged:
            res = backend.submit_job(Path(j.local_dir), f"{{store.project}}/global_min/{{j.job_id}}", "job.sh")
            j.remote_dir = res.remote_dir
            if res.ok:
                j.scheduler_job_id = res.scheduler_job_id
                j.status = "queued"
                submitted.append(j.job_id)
            else:
                j.status = "failed"
                j.error_message = res.error
            store.upsert_job(j, refresh_manifest=False)
        store.write_manifest()
        print(json.dumps({{"submitted_count": len(submitted), "jobs": submitted}}, indent=2))

    elif args.cmd == "sync":
        deadline = time.time() + max(0, args.wait_seconds)
        while True:
            sync_res = arch.sync_project_jobs(connection=conn)
            print(json.dumps(sync_res, indent=2))
            if time.time() >= deadline or sync_res.get("active_remaining", 0) == 0:
                break
            time.sleep(30)

    elif args.cmd == "rank":
        res = camp.analyze_and_deduplicate_basins(args.stage)
        rep_dir = HARNESS_ROOT / "reports"
        rep_dir.mkdir(parents=True, exist_ok=True)
        (rep_dir / f"basins_{{args.stage}}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))

    elif args.cmd == "promote-fine":
        jobs = camp.promote_to_fine_stage(
            max_basins=args.max_basins, energy_window_eV=args.window, submit=args.submit
        )
        print(json.dumps({{"promoted_fine_jobs": [j.job_id for j in jobs]}}, indent=2))

    elif args.cmd == "promote-freq":
        jobs = camp.promote_winner_to_freq(top_k=args.top_k, submit=args.submit)
        print(json.dumps({{"promoted_freq_jobs": [j.job_id for j in jobs]}}, indent=2))

    elif args.cmd == "report":
        fine_res = camp.analyze_and_deduplicate_basins("fine")
        res = fine_res if fine_res["basins"] else camp.analyze_and_deduplicate_basins("coarse")
        rep_dir = HARNESS_ROOT / "reports"
        rep_dir.mkdir(parents=True, exist_ok=True)
        (rep_dir / "basins.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        lines = [
            f"# Global Minimum Search Report — `{{camp.campaign_id}}`",
            "",
            f"- **Stage Evaluated**: `{{res['stage']}}`",
            f"- **Unique Basins Found**: `{{res['n_unique_basins']}}`",
            "",
        ]
        if res["global_minimum"]:
            gm = res["global_minimum"]
            lines.extend(
                [
                    "## Winning Global Minimum",
                    f"- **Job ID**: `{{gm['representative_job_id']}}` (`{{gm['label']}}`)",
                    f"- **DFT Energy**: `{{gm['energy_eV']:.6f}} eV`",
                    f"- **Final Binding Coordination**: `{{gm['final_coordination']}}` (initial: `{{gm['initial_site_type']}}`)",
                    f"- **Boltzmann Population**: `{{gm['boltzmann_pop'] * 100:.1f}}%`",
                    f"- **Structure Directory**: `{{gm['local_dir']}}`",
                    "",
                    "## All Unique Energy Basins",
                    "| Rank | Label | Initial Site | Final Coord | E (eV) | ΔE (eV) | Pop (%) |",
                    "|---:|---|---|---|---:|---:|---:|",
                ]
            )
            for b in res["basins"]:
                lines.append(
                    f"| {{b['basin_rank']}} | `{{b['label']}}` | {{b['initial_site_type']}} | {{b['final_coordination']}} | {{b['energy_eV']:.5f}} | {{b['delta_E_eV']:.4f}} | {{b['boltzmann_pop']*100:.1f}} |"
                )
        md_path = rep_dir / "global_min_report.md"
        md_path.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
        print(f"Wrote {{md_path}}")


if __name__ == "__main__":
    main()
'''
