# ChatDFT

**High-Throughput & Agent-Ready Catalysis / Electrocatalysis DFT Workbench**

[![CI](https://github.com/yaniguan/ChatDFT/actions/workflows/ci.yml/badge.svg)](https://github.com/yaniguan/ChatDFT/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![DFT Engine](https://img.shields.io/badge/DFT-VASP%20%7C%20VTST%20%7C%20VASPsol-orange.svg)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**ChatDFT** is a lightweight, end-to-end computational catalysis and electrocatalysis workbench that turns scientific specifications into **validated, production-ready VASP calculations** across HPC clusters (UGE/SGE such as UCLA Hoffman2, SLURM, and PBS), Cloud SSH instances, and Kubernetes clusters—with **zero PostgreSQL, Redis, or Docker boilerplate**.

It provides a unified Python SDK, CLI, interactive Streamlit Workbench, FastAPI server, and **standalone Local Agent Harnesses** engineered for autonomous exploration with **Claude Code** and **OpenAI Codex**.

---

## Highlights & Core Capabilities

| # | Workflow | Scientific & Engineering Highlights | CLI / SDK Entry |
|---:|---|---|---|
| **1** | **Gas Molecules & Gibbs Free Energy** | Auto-detects open-shell spin ($S=1$ for $\mathrm{O_2}$, radicals), point-group $\sigma$, linearity, and $298.15\ \mathrm{K}$ liquid-$\mathrm{H_2O}$ vapor pressure ($3534\ \mathrm{Pa}$); chains `opt -> freq -> IdealGasThermo` in a single job. | `chatdft mol` / `dft.molecules()` |
| **2** | **Surface Slab Optimization** | PBE-calibrated lattice constants (zero artificial lateral strain), automatic $z$-layer clustering, surface doping, and inversion-symmetric VASPsol slabs ($c = 60\ \text{\AA}$). | `chatdft slab` / `dft.slab()` |
| **3** | **Batch Adsorption Site Search** | Periodic Delaunay/Voronoi enumeration (`ontop`, `bridge`, `hollow_fcc`, `hollow_hcp`, `hollow_4f`, bidentate), covalent steric-clash guard, symmetry deduplication, stoichiometric $\Delta E_{\mathrm{ads}}$, and site-migration tracking. | `chatdft ads` / `dft.adsorption_search()` |
| **4** | **Global Minimum Search & Agent Harness** | Multi-stage funnel (`coarse -> basin deduplication + Boltzmann weights -> fine + rattle -> freq`) **plus** one-click standalone workspace export (`CLAUDE.md`, `AGENTS.md`, `PROBLEM.md`, `harness/cli.py`) for **Claude Code** & **Codex**. | `chatdft global-min` / `chatdft harness` |
| **5** | **Electrochemistry Surface Charging** | Fractional `NELECT` VASPsol sweeps, `FERMI_SHIFT` potential calibration, quadratic $G(U_{\mathrm{SHE}}) = aU^2 + bU + c$ parabola fitting, $U_{\mathrm{PZC}}$, differential capacitance $C_{\mathrm{diff}}$, and continuous $\Delta G_{\mathrm{ads}}(U)$. | `chatdft sc` / `dft.surface_charging()` |
| **6** | **Global Transition State Search** | PBC-aware Hungarian atom-index alignment, collision-free IDPP interpolation, multi-rank parallel VTST CI-NEB (`00..0N`), automated tangent `MODECAR` VTST Dimer refinement, and single-imaginary-mode verification. | `chatdft ts` / `dft.cineb()` |
| **7** | **Batch Electronic Structure** | Automated Henkelman Bader charge ($\Delta q = Z_{\mathrm{val}} - N_{\mathrm{Bader}}$), 2-step `SCF -> NSCF` PDOS with $d$-band center $\varepsilon_d$, unfolded `LOBSTER` `-COHP`/`-ICOHP`, planar-averaged Work Function $\Phi$, and `ELF`. | `chatdft elec` / `dft.electronic_batch()` |
| **8** | **Compact Local Cluster Archiver** | Single-roundtrip SSH tar streaming skipping multi-GB scratch cubes (`WAVECAR`, `CHGCAR`, `AECCAR*`), auto-compressing `OUTCAR -> OUTCAR.gz` (~15× smaller), and importing arbitrary existing cluster directory trees. | `chatdft archive` / `dft.import_remote()` |
| **9** | **Live Diagnostics & Next-Step Advisor** | FFT charge-sloshing & `OUTCAR` error remediation (`ZBRENT`, `BRMIX`, `EDDDAV`), imaginary-mode checks, missing gas/slab reference audits, and actionable next-calculation guidance. | `chatdft advise` / `dft.advise()` |
| **10** | **Thermodynamics & Microkinetics** | Low-frequency clamped quasi-harmonic `HarmonicThermo`, CHE & GC-DFT reaction diagrams with TS saddle peaks, stiff `BDF` microkinetic solver + Campbell's Degree of Rate Control ($X_{\mathrm{RC}}$), multi-sheet `.xlsx`, and LaTeX `booktabs` export. | `chatdft export` / `dft.microkinetics()` |

---

## System Architecture

```mermaid
flowchart TD
    subgraph Interfaces["User & Agent Interfaces"]
        CLI["chatdft CLI"]
        SDK["Python SDK (ChatDFT)"]
        UI["Streamlit Workbench"]
        API["FastAPI Server"]
        HAR["Local Agent Harness\n(Claude Code / Codex)"]
    end

    subgraph Engine["ChatDFT Core Engine"]
        STRUCT["Structure & Symmetry\nSlab / Mol / Voronoi Sites / Hungarian IDPP"]
        VASP["VASP + VTST + VASPsol Layer\nProfiles / Pre-Flight Validator / Parsers"]
        WF["Workflows 1–7\nMol · Slab · Ads · GlobalMin · SC · TS · Elec"]
        ARCH["Compact Archiver & Advisor\nOUTCAR.gz · SQLite Store · Next-Step DAG"]
        POST["Post-Processing\nCHE & GC-DFT · Stiff BDF Microkinetics · Plots/Excel/LaTeX"]
    end

    subgraph Backends["Unified Connection Board (configs/connections.yaml)"]
        UGE["UCLA Hoffman2 (UGE qsub/qstat)"]
        SLURM["SLURM / PBS Clusters"]
        CLOUD["Cloud SSH / Docker / Apptainer"]
        K8S["Kubernetes batch/v1 Jobs"]
    end

    CLI & SDK & UI & API & HAR --> Engine
    STRUCT --> WF
    VASP --> WF
    WF --> ARCH --> POST
    WF --> Backends
    Backends --> ARCH
```

---

## Installation & Quick Start

### 1. Install

```bash
git clone https://github.com/yaniguan/ChatDFT.git
cd ChatDFT
pip install -e ".[ssh,ui,dev]"
```

### 2. Configure & Verify Compute Target

Edit [`configs/connections.yaml`](configs/connections.yaml) (or import a `.yaml`/`.json` profile via CLI/UI) and probe live connectivity, scheduler availability, VASP binary, `POTCAR` directory, and Bader tools:

```bash
chatdft connect list
chatdft connect test hoffman2
```

### 3. Launch the Interactive Workbench

```bash
chatdft ui
```

Opens the full browser console at `http://localhost:8501` with **zero external database setup**—featuring the **Connection Board**, **Workflows 1–7 Launchpad**, **Global-Min & Harness Exporter**, **Remote Tree Archiver**, **Live Advisor**, and **Post-Processing Studio**.

---

## Unified Connection Board

ChatDFT abstracts cluster schedulers, cloud VMs, and Kubernetes clusters behind a single `ComputeBackend` interface with automatic **Windows/macOS/Linux CRLF-to-LF tar-over-SSH streaming** and **single-SSH batch queue polling**:

```yaml
default_connection: hoffman2

connections:
  hoffman2:
    type: cluster
    host: hoffman2.idre.ucla.edu
    user: <your_username>
    scheduler: uge                 # Supports: uge | sge | slurm | pbs
    remote_base: /u/scratch/u/user/chatdft
    pe: "dc*"
    ntasks: 32
    h_data: "4G"
    h_vmem: "16G"
    walltime: "24:00:00"
    highp: false                   # Set true for group-dedicated nodes (up to 14d)
    modules: ["intel/17.0.7"]
    conda_env: ~/miniconda3/envs/ase
    vasp_pp_path: ~/vasp/mypps
    vasp_bin: ~/vasp_std_vtst_sol
    bader_bin: ~/bin/bader
    chgsum_bin: ~/bin/chgsum.pl
    lobster_bin: ~/software/lobster/lobster

  k8s-runner:
    type: k8s
    kubeconfig: ~/.kube/config
    namespace: dft-jobs
    image: ghcr.io/org/vasp-runner:latest
    pvc_name: dft-shared-pvc
    cpu_request: "16"
    memory_request: "32Gi"
```

---

## End-to-End Workflows

### 1. Gas-Phase Molecules + Vibrational Frequencies + Gibbs $G(T, P)$

```bash
chatdft --project co2rr mol H2 H2O O2 CO CO2 HCOOH --temp 298.15 --submit
```

### 2. Slab Construction & Relaxation (Vacuum or Symmetric VASPsol)

```bash
# Asymmetric vacuum slab with automatic bottom-2-layer FixAtoms & dipole correction
chatdft --project co2rr slab Pt --facet 111 --size 3 3 4 --vacuum 15 --submit

# Inversion-symmetric slab (c = 60 Å) with implicit water (VASPsol) for electrochemistry
chatdft --project co2rr slab Cu --facet 111 --size 3 3 3 --symmetric --lsol --submit
```

### 3. Exhaustive Symmetry-Aware Adsorption Site Search

```bash
chatdft --project co2rr ads ./projects/co2rr/jobs/slab/slab_Cu_111_3x3x3_symm_lsol/CONTCAR COOH --lsol --submit
```

### 4. Global Minimum Discovery & Claude Code / Codex Local Harness

ChatDFT supports two complementary modes for finding the true global minimum adsorption configuration:

- **Mode A — Built-in Staged Optimization Funnel**:
  ```bash
  chatdft --project co2rr global-min init --campaign Cu111_COOH --slab Cu --adsorbate COOH --lsol --submit
  chatdft --project co2rr archive sync
  chatdft --project co2rr global-min promote-fine --campaign Cu111_COOH --window 0.35 --max-basins 5 --submit
  chatdft --project co2rr global-min promote-freq --campaign Cu111_COOH --submit
  ```

- **Mode B — Standalone Local Agent Harness for Claude Code & OpenAI Codex**:
  Export a self-contained research directory pre-loaded with surface site coordinates (`inputs/sites_topology.json`), scientific problem statement (`PROBLEM.md`), agent protocols (`CLAUDE.md` & `AGENTS.md`), and deterministic execution tools (`harness/cli.py`):
  ```bash
  chatdft harness ./Cu111_COOH_study --slab Cu --facet 111 --adsorbate COOH --lsol \
    --question "Generate all monodentate, bidentate, and tilted *COOH / *HCOO configurations on Cu(111) and identify the global minimum."

  cd ./Cu111_COOH_study
  claude    # or: codex
  ```

### 5. Grand-Canonical Electrochemistry Surface Charging

Performs fractional `NELECT` sweeps ($\Delta N \in [-1.0, +1.0]$) under VASPsol (`LSOL = .TRUE.`, $\varepsilon_b = 78.4$, $\lambda_D = 9.6\ \text{\AA}$), applies the `FERMI_SHIFT` electrostatic reference correction, and fits the grand-canonical free energy parabola:

$$\Phi = -E_{\mathrm{Fermi}} - V_{\mathrm{Fermi\text{-}shift}}, \qquad U_{\mathrm{SHE}} = \frac{\Phi}{e} - 4.44\ \mathrm{V}$$

$$\Omega(U_{\mathrm{SHE}}) = E_{\mathrm{DFT}}^{\mathrm{corr}}(N) + \Phi \cdot (N - N_0) = a\,U_{\mathrm{SHE}}^2 + b\,U_{\mathrm{SHE}} + c$$

yielding the potential of zero charge $U_{\mathrm{PZC}} = -b / (2a)$, differential capacitance $C_{\mathrm{diff}} = -2a$, compatibility artifacts (`sc.pickle`, `data.txt`, `g-pot.png`, `capacitance.png`), and continuous potential-dependent adsorption free energies $\Delta G_{\mathrm{ads}}(U)$:

```bash
chatdft --project co2rr sc run ./Pt111_CO/CONTCAR --label Pt111_CO --deltas -1.0 -0.5 0.0 0.5 1.0 --ph 12.68 --submit
chatdft --project co2rr archive sync
chatdft --project co2rr sc fit sc_Pt111_CO
```

### 6. Global Transition State Search (`CI-NEB -> Dimer -> TS Freq`)

```bash
# Step 1: PBC Hungarian atom-index matching + IDPP path + multi-rank parallel VTST CI-NEB
chatdft --project co2rr ts neb ./IS/CONTCAR ./FS/CONTCAR --label CO_H_to_CHO --images 5 --cores-per-image 8 --lsol --submit

# Step 2: Extract highest-energy image & tangent MODECAR for VTST Dimer saddle refinement
chatdft --project co2rr ts dimer neb_CO_H_to_CHO --lsol --submit

# Step 3: Verify single imaginary mode along reaction coordinate (metal slab frozen)
chatdft --project co2rr ts freq dimer_CO_H_to_CHO --lsol --submit
```

### 7. Batch Electronic Structure (`Bader`, `PDOS`, `COHP`, `Work Function`, `ELF`)

```bash
chatdft --project co2rr elec ./Pt_CO/CONTCAR ./Pt_CHO/CONTCAR --types bader dos cohp wf --lsol --submit
```

### 8. Compact Cluster Archiving & Existing Remote Directory Import

```bash
# Sync all active jobs in the project (skips WAVECAR/CHGCAR/AECCAR*, gzips OUTCAR -> OUTCAR.gz)
chatdft --project co2rr archive sync

# Import & index ANY existing calculation folder tree from Hoffman2 in one compressed stream
chatdft --project co2rr archive import-remote /u/scratch/u/user/existing_dft_project
```

### 9 & 10. Real-Time Guidance & Post-Processing Export

```bash
chatdft --project co2rr advise
chatdft --project co2rr export --out ./co2rr_results.xlsx
```

---

## Python SDK Example

```python
from chatdft import ChatDFT

dft = ChatDFT(project="pt_electro", connection="hoffman2")

# 1. Submit gas references & symmetric VASPsol slab
dft.molecules(["H2", "H2O", "CO", "CO2"], submit=True)
slab_job = dft.slab("Pt", facet="111", size=(3, 3, 4), symmetric=True, lsol=True, submit=True)

# 2. Sync finished results & run live project diagnostics
dft.sync()
print(dft.advise())

# 3. Evaluate CHE pathway & stiff BDF microkinetics
che = dft.che_pathway(
    [
        {"label": "* + CO2", "g0_eV": 0.00, "n_h_consumed": 0, "barrier_eV": 0.58},
        {"label": "*COOH",   "g0_eV": 0.32, "n_h_consumed": 1, "barrier_eV": 0.42},
        {"label": "*CO",     "g0_eV": -0.24, "n_h_consumed": 2, "barrier_eV": 0.35},
        {"label": "* + CO",  "g0_eV": 0.12, "n_h_consumed": 2},
    ],
    u_rhe_V=-0.50,
)
dft.plot_fed([{"name": "-0.50 V vs RHE", "labels": che["labels"], "energies": che["free_energies_eV"], "barriers": [0.58, 0.42, 0.35]}], "fed.png")
dft.export_excel("pt_electro_summary.xlsx")
```

---

## Repository Structure

```text
ChatDFT/
├── chatdft/
│   ├── backends/        # Cluster (UGE/SLURM/PBS), Cloud SSH, Kubernetes Jobs, Tar-over-SSH
│   ├── structure/       # PBE lattice constants, slab/symm builders, Voronoi sites, Hungarian IDPP
│   ├── vasp/            # Unified INCAR/KPOINTS profiles, ASE/VTST script generators, parsers, validator
│   ├── workflows/       # 1. Molecules, 2. Slab, 3. Adsorption, 4. Global-Min, 5. SC, 6. TS, 7. Electronic
│   ├── harness/         # Standalone Local Agent Harness exporter for Claude Code & OpenAI Codex
│   ├── archive/         # Compact OUTCAR.gz archiver & remote cluster directory importer
│   ├── advisor/         # Real-time convergence diagnostics, reference auditor, & next-step engine
│   ├── postprocess/     # Quasi-harmonic thermo, CHE/GC-DFT, BDF microkinetics, plots, Excel/LaTeX
│   ├── storage/         # Zero-config embedded SQLite + JSON manifest ProjectStore
│   ├── cli.py           # Unified `chatdft` CLI
│   └── sdk.py           # High-level `ChatDFT` Python SDK
├── client/app.py        # Zero-DB interactive Streamlit Workbench
├── server/main.py       # FastAPI REST Server (`chatdft serve`)
├── configs/             # Connection Board YAML profiles (`connections.yaml`)
├── science/             # Surface topology graph, SCF FFT sloshing analysis, INCAR auto-remediation
└── tests/               # End-to-end pytest suite across all 10 workflows, CLI, & API
```

---

## Development & Testing

```bash
make test    # Run pytest suite
make lint    # Run ruff linter
make ui      # Start Streamlit Workbench on :8501
make serve   # Start FastAPI server on :8000
```

---

## License

Released under the [MIT License](LICENSE).
