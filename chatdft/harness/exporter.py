"""Exports a self-contained Local Agent Harness directory ready for OpenAI Codex & Claude Code."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import ase.io
from ase import Atoms

from chatdft.config import REPO_ROOT, ConnectionManager
from chatdft.harness.templates import render_agents_md, render_harness_cli_py, render_problem_md
from chatdft.structure import build_slab, enumerate_adsorption_sites, write_poscar


def export_agent_harness(
    target_dir: Path | str,
    *,
    slab_or_metal: Atoms | str = "Pt",
    facet: str = "111",
    size: Tuple[int, int, int] = (3, 3, 4),
    adsorbate: str = "CO",
    scientific_question: str = "",
    project: str = "gmin_study",
    connection: str = "hoffman2",
    lsol: bool = False,
    encut: int = 400,
    temperature_K: float = 298.15,
    conn_manager: Optional[ConnectionManager] = None,
) -> Dict[str, Any]:
    """Create a complete local workspace bundle with `CLAUDE.md`, `AGENTS.md`, `PROBLEM.md`, & `harness/cli.py`."""
    out = Path(target_dir).expanduser().resolve()
    for sub in ("inputs", "candidates", "harness", "reports", "configs", ".claude/commands"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    if isinstance(slab_or_metal, Atoms):
        slab = slab_or_metal.copy()
        surf_label = slab.get_chemical_formula()
    else:
        p = Path(slab_or_metal)
        if p.exists() and p.is_file():
            slab = ase.io.read(str(p))
            surf_label = p.stem
        else:
            slab = build_slab(slab_or_metal, facet=facet, size=size)
            surf_label = f"{slab_or_metal}({facet})_{size[0]}x{size[1]}x{size[2]}"

    write_poscar(slab, out / "inputs" / "slab_POSCAR", sort_elements=True)

    # Export complete surface site topology JSON so Codex / Claude Code can inspect exact coordinates
    all_sites = enumerate_adsorption_sites(slab, symm_deduplicate=False)
    unique_sites = enumerate_adsorption_sites(slab, symm_deduplicate=True)
    topo = {
        "surface": surf_label,
        "n_slab_atoms": len(slab),
        "cell_A": slab.cell.tolist(),
        "unique_sites": [
            {
                "site_id": s.site_id,
                "site_type": s.site_type,
                "xyz": list(s.position_xyz),
                "coordinating_atoms": s.coordinating_atoms,
                "chemical_env": s.chemical_env,
            }
            for s in unique_sites
        ],
        "all_sites_count": len(all_sites),
    }
    (out / "inputs" / "sites_topology.json").write_text(json.dumps(topo, indent=2), encoding="utf-8")

    campaign_id = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{surf_label}_{adsorbate}").strip("_")
    spec_meta = {
        "project": project,
        "campaign_id": campaign_id,
        "surface": surf_label,
        "adsorbate": adsorbate.rstrip("*"),
        "scientific_question": scientific_question,
        "connection": connection,
        "lsol": lsol,
        "encut": encut,
        "temperature_K": temperature_K,
    }
    (out / "inputs" / "problem_spec.json").write_text(json.dumps(spec_meta, indent=2), encoding="utf-8")

    # Copy connection config so harness works standalone anywhere on user's machine
    cm = conn_manager or ConnectionManager()
    if cm.config_path.is_file():
        shutil.copy2(cm.config_path, out / "configs" / "connections.yaml")

    # Write PROBLEM.md, AGENTS.md (Codex), CLAUDE.md + slash command (Claude Code)
    prob_md = render_problem_md(**spec_meta)
    agent_md = render_agents_md(campaign_id=campaign_id, connection=connection)
    (out / "PROBLEM.md").write_text(prob_md, encoding="utf-8")
    (out / "AGENTS.md").write_text(agent_md, encoding="utf-8")
    (out / "CLAUDE.md").write_text(agent_md, encoding="utf-8")
    (out / ".claude" / "commands" / "find-global-min.md").write_text(
        "Read `PROBLEM.md`, `CLAUDE.md`, and `inputs/sites_topology.json`, then execute the step-by-step "
        "Global Minimum discovery workflow using `python harness/cli.py` until `reports/global_min_report.md` is complete.\n",
        encoding="utf-8",
    )

    # Example custom hypothesis template for agent inspiration
    first_site = unique_sites[0].site_id if unique_sites else "ontop_0"
    example_custom = {
        "hypotheses": [
            {
                "name": f"{adsorbate.rstrip('*')}_tilted_explore",
                "site_id": first_site,
                "anchor_index": 0,
                "height_A": 1.95,
                "rotation_deg": 30.0,
                "tilt_deg": 25.0,
                "rattle_std_A": 0.04,
                "rationale": "Test symmetry-broken tilted conformer for potential bidentate / H-bond stabilization",
            }
        ]
    }
    (out / "candidates" / "custom_hypotheses.example.json").write_text(
        json.dumps(example_custom, indent=2), encoding="utf-8"
    )

    cli_code = render_harness_cli_py(
        repo_root_str=str(REPO_ROOT),
        project=project,
        campaign_id=campaign_id,
        default_conn=connection,
    )
    cli_path = out / "harness" / "cli.py"
    cli_path.write_text(cli_code, encoding="utf-8")

    return {
        "ok": True,
        "harness_dir": str(out),
        "campaign_id": campaign_id,
        "unique_sites_found": len(unique_sites),
        "files": [
            str(out / "PROBLEM.md"),
            str(out / "AGENTS.md"),
            str(out / "CLAUDE.md"),
            str(out / ".claude" / "commands" / "find-global-min.md"),
            str(out / "inputs" / "slab_POSCAR"),
            str(out / "inputs" / "sites_topology.json"),
            str(cli_path),
        ],
    }
