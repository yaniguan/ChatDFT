"""Unified ChatDFT ML Predictors with Automatic GPU Checkpoint Loading & Zero-Torch Fallbacks.

Integrates all 4 Hoffman2 GPU-trained model families into ChatDFT:
  1. 3-Seed `SE(3)-Transformer` Surface Adsorption Energy + Uncertainty Ensemble (`gnn_surrogates/`)
  2. Trimodal InfoNCE `TrainableGrounder` for Hypothesis <-> Network <-> Free-Energy Alignment (`hypothesis_grounder/`)
  3. Dual-Head `SCFTrajectoryNet` (1D-Conv + BiGRU + FFT) for VASP OSZICAR Diagnosis (`scf_predictor/`)
  4. `Qwen2.5-7B-Instruct` LoRA Structured Catalysis Intent Parser (`intent_lora/`) + Schema-Valid Rule Parser
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from ase import Atoms
from ase.build import fcc100, fcc110, fcc111, hcp0001
from ase.io import read as ase_read

from chatdft.config import REPO_ROOT
from chatdft.ml.intent_prompt import INTENT_SYSTEM_PROMPT
from chatdft.ml.intent_schema import IntentSchema
from chatdft.ml.sc_surrogate import analytical_sc_targets, extract_sc_features
from chatdft.ml.scf_neural import _HAS_TORCH, SCF_CLASSES, extract_scf_sequence_and_fft
from science.alignment.hypothesis_grounder import HypothesisGrounder, ReactionNetwork, TrainableGrounder
from science.core.constants import FCC_LATTICE_CONSTANTS
from science.predictions.energy_predictor import (
    predict_adsorption_ensemble,
    synthetic_adsorption_energy,
)
from science.representations.surface_graph import SurfaceTopologyGraph

MODELS_DIR = REPO_ROOT / "models"

_INCAR_REMEDIATION_MAP: Dict[str, Dict[str, Any]] = {
    "healthy": {},
    "charge_sloshing": {
        "ALGO": "All",
        "AMIX": 0.1,
        "BMIX": 0.0001,
        "LMAXMIX": 4,
        "NELMDL": -8,
    },
    "slow_monotonic": {
        "NELM": 150,
        "ALGO": "Fast",
        "TIME": 0.4,
    },
    "magnetic_instability": {
        "ALGO": "All",
        "AMIX": 0.2,
        "BMIX": 0.0001,
        "AMIX_MAG": 0.8,
        "BMIX_MAG": 0.0001,
    },
    "diverging": {
        "ALGO": "Normal",
        "ICHARG": 2,
        "AMIX": 0.05,
        "BMIX": 0.0001,
        "NELMDL": -10,
    },
}


def resolve_slab_geometry(
    slab_or_atoms: Atoms | Path | str,
    facet: str = "111",
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Convert an ASE Atoms object, POSCAR/CONTCAR path, or metal symbol into (positions, elements, cell)."""
    if isinstance(slab_or_atoms, Atoms):
        atoms = slab_or_atoms
    else:
        s = str(slab_or_atoms).strip()
        p = Path(s)
        if p.is_file():
            atoms = ase_read(str(p))
        elif p.is_dir() and (p / "CONTCAR").is_file() and (p / "CONTCAR").stat().st_size > 0:
            atoms = ase_read(str(p / "CONTCAR"))
        elif p.is_dir() and (p / "POSCAR").is_file():
            atoms = ase_read(str(p / "POSCAR"))
        else:
            elem = re.sub(r"[^A-Za-z]", "", s)[:2].capitalize() or "Pt"
            a = FCC_LATTICE_CONSTANTS.get(elem)
            if elem in ("Ru", "Co", "Zn", "Ti"):
                atoms = hcp0001(elem, size=(3, 3, 3), vacuum=10.0)
            elif facet == "100":
                atoms = fcc100(elem, size=(3, 3, 3), a=a, vacuum=10.0)
            elif facet == "110":
                atoms = fcc110(elem, size=(3, 3, 3), a=a, vacuum=10.0)
            else:
                atoms = fcc111(elem, size=(3, 3, 3), a=a, vacuum=10.0)
    return (
        np.asarray(atoms.get_positions(), dtype=np.float64),
        list(atoms.get_chemical_symbols()),
        np.asarray(atoms.get_cell().array, dtype=np.float64),
    )


def predict_adsorption_energy(
    slab_or_atoms: Atoms | Path | str,
    adsorbate: str = "*CO",
    *,
    facet: str = "111",
    models_dir: Optional[Path] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Predict surface adsorption energy E_ads ± σ (eV) via GPU-trained SE(3)-Transformer ensemble."""
    mdir = Path(models_dir) if models_dir else MODELS_DIR
    gnn_dir = mdir / "gnn_surrogates"
    positions, elements, cell = resolve_slab_geometry(slab_or_atoms, facet=facet)
    ads_clean = adsorbate if adsorbate.startswith("*") else f"*{adsorbate.rstrip('*')}"

    ckpts = sorted(gnn_dir.glob("se3_ensemble_*.pt"))
    if not ckpts and (gnn_dir / "se3_transformer.pt").is_file():
        ckpts = [gnn_dir / "se3_transformer.pt"]

    if _HAS_TORCH and ckpts:
        ens = predict_adsorption_ensemble(positions, elements, cell, ads_clean, ckpts, device=device)
        ens["backend"] = "se3_transformer_ensemble_gpu_trained"
        return ens

    # Deterministic Hammer-Norskov d-band + Voronoi coordination + strain fallback when PyTorch is absent
    stg = SurfaceTopologyGraph(positions, elements, cell)
    stg.build()
    surf_cns = [n.coordination for n in stg.nodes if n.layer == 0]
    cn_mean = float(np.mean(surf_cns)) if surf_cns else 9.0
    dists = [e.length for e in stg.edges if e.length > 1.5]
    min_d = float(min(dists)) if dists else 2.75
    dom_elem = max(set(elements), key=elements.count) if elements else "Pt"
    e_val = synthetic_adsorption_energy(
        dom_elem,
        adsorbate=ads_clean,
        cn=cn_mean,
        min_dist_A=min_d,
        noise_std=0.0,
    )
    return {
        "adsorbate": ads_clean,
        "mean_eV": round(float(e_val), 4),
        "std_eV": 0.115,
        "ensemble_size": 0,
        "member_predictions_eV": [round(float(e_val), 4)],
        "dominant_element": dom_elem,
        "mean_surface_cn": round(cn_mean, 3),
        "backend": "d_band_analytical_fallback",
    }


def score_hypothesis_alignment(
    hypothesis: str,
    intermediates: Sequence[str],
    dG_profile: Sequence[float],
    *,
    is_electrochemical: bool = True,
    models_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Score trimodal alignment across mechanistic text, reaction graph, and free-energy landscape."""
    mdir = Path(models_dir) if models_dir else MODELS_DIR
    ckpt = mdir / "hypothesis_grounder" / "hypothesis_grounder.pt"
    inter_list = list(intermediates)
    dg_list = [float(x) for x in dG_profile]
    steps = [
        {"lhs": [inter_list[i]], "rhs": [inter_list[i + 1]], "is_ec": is_electrochemical}
        for i in range(max(0, len(inter_list) - 1))
    ]
    net = ReactionNetwork.from_dict({"intermediates": inter_list, "steps": steps, "ts_edges": []})

    if _HAS_TORCH and ckpt.is_file():
        tg = TrainableGrounder.load(str(ckpt), device="cpu")
        score = float(tg.score(hypothesis, net, dg_list))
        backend = "infonce_trainable_grounder_gpu_trained"
    else:
        fg = HypothesisGrounder(d_embed=64)
        score = float(fg.score(hypothesis, net, dg_list))
        backend = "frozen_projection_fallback"

    breakdown = HypothesisGrounder(d_embed=64).score_breakdown(hypothesis, net, dg_list)
    return {
        "alignment_score": round(score, 4),
        "modality_breakdown": {k: round(float(v), 4) for k, v in breakdown.items()},
        "n_intermediates": len(inter_list),
        "limiting_step_dG_eV": round(max((dg_list[i + 1] - dg_list[i] for i in range(len(dg_list) - 1)), default=0.0), 4),
        "backend": backend,
    }


def parse_oszicar_scf_de(path_or_text: Path | str) -> List[float]:
    """Extract electronic |dE| trajectory of the latest ionic step from VASP OSZICAR or raw text."""
    if isinstance(path_or_text, Path) or (isinstance(path_or_text, str) and "\n" not in path_or_text and Path(path_or_text).exists()):
        p = Path(path_or_text)
        if p.is_dir():
            p = p / "OSZICAR"
        if not p.is_file():
            return []
        text = p.read_text(encoding="utf-8", errors="replace")
    else:
        text = str(path_or_text)

    current_ionic: List[float] = []
    last_nonempty: List[float] = []
    scf_pat = re.compile(r"^\s*(?:DAV|RMM|CG|DIA|SUB|N)\s*:\s*(\d+)\s+\S+\s+([+-]?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?)")
    for line in text.splitlines():
        m = scf_pat.match(line)
        if m:
            step_idx = int(m.group(1))
            de_val = abs(float(m.group(2)))
            if step_idx == 1 and current_ionic:
                last_nonempty = current_ionic
                current_ionic = []
            current_ionic.append(max(de_val, 1e-18))
        elif "F=" in line and "E0=" in line and current_ionic:
            last_nonempty = current_ionic
            current_ionic = []
    return current_ionic if current_ionic else last_nonempty


def diagnose_scf_trajectory(
    de_or_path: Sequence[float] | Path | str,
    *,
    nelm: int = 60,
    ediff: float = 1e-5,
    models_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Diagnose VASP SCF regime (5 classes) & predict remaining electronic steps to EDIFF."""
    if isinstance(de_or_path, (Path, str)):
        de_list = parse_oszicar_scf_de(de_or_path)
    else:
        de_list = [abs(float(x)) for x in de_or_path]

    if not de_list:
        return {
            "diagnosis": "no_scf_data",
            "confidence": 0.0,
            "observed_steps": 0,
            "estimated_remaining_steps": None,
            "will_converge_within_nelm": False,
            "recommended_incar_patch": {},
            "backend": "none",
        }

    mdir = Path(models_dir) if models_dir else MODELS_DIR
    ckpt = mdir / "scf_predictor" / "scf_predictor.pt"
    seq, stats = extract_scf_sequence_and_fft(de_list, seq_len=32, target_ediff=ediff)

    if _HAS_TORCH and ckpt.is_file():
        import torch

        from chatdft.ml.scf_neural import SCFTrajectoryNet

        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        net = SCFTrajectoryNet(d_hidden=int(payload.get("d_hidden", 64)), n_classes=len(SCF_CLASSES))
        net.load_state_dict(payload["state_dict"])
        net.eval()
        with torch.no_grad():
            s_t = torch.from_numpy(seq).unsqueeze(0)
            st_t = torch.from_numpy(stats).unsqueeze(0)
            logits, rem_t = net(s_t, st_t)
            probs = torch.softmax(logits[0], dim=-1).cpu().numpy()
            cls_idx = int(np.argmax(probs))
            diagnosis = SCF_CLASSES[cls_idx]
            conf = float(probs[cls_idx])
            est_rem = max(0.0, float(rem_t[0].item()))
        backend = "scf_trajectory_net_gpu_trained"
    else:
        # Spectral FFT + log-linear slope fallback
        slope = float(stats[3])
        ac_ratio = float(stats[5])
        gap = float(stats[8] * 6.0)
        max_jump = float(stats[10])
        if gap <= 0.0:
            diagnosis, conf, est_rem = "healthy", 0.98, 0.0
        elif slope > 0.01:
            diagnosis, conf, est_rem = "diverging", 0.90, 120.0
        elif ac_ratio > 0.42 and slope > -0.09:
            diagnosis, conf, est_rem = "charge_sloshing", 0.88, min(120.0, gap / max(-slope, 0.015))
        elif max_jump > 0.85:
            diagnosis, conf, est_rem = "magnetic_instability", 0.80, min(120.0, gap / max(-slope, 0.05))
        elif slope > -0.09:
            diagnosis, conf, est_rem = "slow_monotonic", 0.85, min(120.0, gap / max(-slope, 0.03))
        else:
            diagnosis, conf, est_rem = "healthy", 0.92, max(0.0, gap / max(-slope, 0.08))
        backend = "spectral_fft_ols_fallback"

    obs_n = len(de_list)
    if de_list[-1] <= ediff:
        est_rem = 0.0
        diagnosis = "healthy"

    return {
        "diagnosis": diagnosis,
        "confidence": round(conf, 4),
        "observed_steps": obs_n,
        "last_dE_eV": float(de_list[-1]),
        "estimated_remaining_steps": round(est_rem, 1),
        "will_converge_within_nelm": (obs_n + est_rem) <= float(nelm) and diagnosis != "diverging",
        "recommended_incar_patch": dict(_INCAR_REMEDIATION_MAP.get(diagnosis, {})),
        "backend": backend,
    }


def _rule_parse_intent(query: str) -> Dict[str, Any]:
    """Fast, schema-compliant domain-expert catalysis intent parser for CPU / zero-GPU environments."""
    ql = query.lower()
    stage = "catalysis"
    area = "heterogeneous_catalysis"

    if any(k in ql for k in ("co2rr", "co2 reduction", "co2 electroreduction", "co2 to ", "co2 hydrogenation")):
        is_ec = any(k in ql for k in ("co2rr", "electro", "rhe", "v vs", "potential", "faradaic", "vaspsol", "bicarbonate"))
        area = "electrochemistry" if is_ec else "thermal_catalysis"
        reaction = "CO2 electroreduction (CO2RR)" if is_ec else "CO2 hydrogenation"
        intermediates = ["*", "*COOH", "*CO", "*CHO", "*CH2O", "*CH3O", "CH4(g)"] if "ch4" in ql or "methane" in ql else ["*", "*COOH", "*CO", "CO(g)"]
    elif any(k in ql for k in ("oer", "oxygen evolution", "water oxidation")):
        area = "electrochemistry"
        reaction = "Oxygen evolution reaction (OER)"
        intermediates = ["*", "*OH", "*O", "*OOH", "O2(g)"]
    elif any(k in ql for k in ("orr", "oxygen reduction")):
        area = "electrochemistry"
        reaction = "Oxygen reduction reaction (ORR)"
        intermediates = ["O2(g)", "*OOH", "*O", "*OH", "H2O(l)"]
    elif any(k in ql for k in ("her", "hydrogen evolution", "volmer", "tafel", "heyrovsky")):
        area = "electrochemistry"
        reaction = "Hydrogen evolution reaction (HER)"
        intermediates = ["*", "*H", "1/2 H2(g)"]
    elif any(k in ql for k in ("nrr", "n2 reduction", "nitrogen reduction", "ammonia electrosynthesis", "no3rr", "nitrate")):
        area = "electrochemistry"
        reaction = "Nitrogen/nitrate electroreduction to NH3"
        intermediates = ["*", "*N2", "*NNH", "*NNH2", "*N", "*NH", "*NH2", "*NH3", "NH3(g)"]
    elif any(k in ql for k in ("water-gas shift", "wgs")):
        area = "thermal_catalysis"
        reaction = "Water-gas shift (WGS)"
        intermediates = ["*CO + *H2O", "*CO + *OH + *H", "*COOH + *H", "CO2(g) + H2(g)"]
    else:
        is_ec = any(k in ql for k in ("rhe", "she", "electro", "potential", "ph ", "ph=", "vaspsol"))
        area = "electrochemistry" if is_ec else "heterogeneous_catalysis"
        reaction = "Surface catalytic pathway"
        intermediates = ["*", "*ads"]

    # Extract surface / facet
    m_surf = re.search(r"\b([A-Z][a-z]?(?:[0-9]*[A-Z][a-z]?)*(?:@[A-Z][a-z]?)?)\s*\((\d{3,4})\)", query)
    facet = m_surf.group(2) if m_surf else "111"
    catalyst = f"{m_surf.group(1)}({facet})" if m_surf else "Pt(111)"

    m_u = re.search(r"([+-]?\d+(?:\.\d+)?)\s*V\s*(?:vs\.?\s*)?(?:RHE|SHE)", query, flags=re.IGNORECASE)
    u_val = float(m_u.group(1)) if m_u else (0.0 if area == "electrochemistry" else None)

    m_ph = re.search(r"\bpH\s*[=:]?\s*(\d+(?:\.\d+)?)", query, flags=re.IGNORECASE)
    ph_val = float(m_ph.group(1)) if m_ph else None

    conds: Dict[str, Any] = {"facet": facet}
    if u_val is not None:
        conds["potential_V_vs_RHE"] = u_val
    if ph_val is not None:
        conds["pH"] = ph_val
    if "vaspsol" in ql or area == "electrochemistry":
        conds["solvation"] = "VASPsol implicit water"

    raw = {
        "stage": stage,
        "area": area,
        "task": query.strip()[:240],
        "summary": f"{reaction} study on {catalyst}",
        "system": {
            "catalyst": catalyst,
            "material": catalyst.split("(")[0],
            "facet": facet,
            "molecule": [x for x in intermediates if x != "*"][:6],
        },
        "reaction_network": {
            "intermediates": intermediates,
            "steps": [f"{intermediates[i]} -> {intermediates[i+1]}" for i in range(len(intermediates) - 1)],
        },
        "conditions": conds,
        "dft_recommended": {
            "functional": "RPBE-D3" if "co" in ql else "PBE-D3",
            "encut_eV": 450,
            "lsol": area == "electrochemistry",
            "dipole_correction": True,
        },
    }
    return IntentSchema.model_validate(raw).model_dump()


def parse_intent_query(
    query: str,
    *,
    mode: str = "auto",
    adapter_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Parse natural-language catalysis query into validated IntentSchema JSON.

    Modes:
      - "auto": uses local GPU Qwen2.5-7B + ChatDFT-LoRA if `CHATDFT_USE_LOCAL_LORA=1` and CUDA + adapter exist,
                otherwise uses fast deterministic rule parser.
      - "lora": forces GPU Qwen2.5-7B + ChatDFT-LoRA inference.
      - "rule": forces deterministic schema-validated rule parser.
    """
    adir = Path(adapter_dir) if adapter_dir else (MODELS_DIR / "intent_lora" / "qwen25_7b_intent_adapter")
    want_lora = mode == "lora" or (
        mode == "auto"
        and os.environ.get("CHATDFT_USE_LOCAL_LORA") == "1"
        and _HAS_TORCH
        and (adir / "adapter_model.safetensors").is_file()
    )
    if want_lora:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cfg = json.loads((adir / "adapter_config.json").read_text(encoding="utf-8"))
        base_id = cfg.get("base_model_name_or_path", "Qwen/Qwen2.5-7B-Instruct")
        tok = AutoTokenizer.from_pretrained(str(adir))
        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=dtype, device_map="auto")
        model = PeftModel.from_pretrained(base, str(adir))
        model.eval()
        msgs = [
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ]
        prompt_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt_txt, return_tensors="pt", add_special_tokens=False)
        inp = enc["input_ids"].to(model.device)
        att = enc["attention_mask"].to(model.device)
        with torch.no_grad():
            out = model.generate(input_ids=inp, attention_mask=att, max_new_tokens=640, do_sample=False)
        decoded = tok.decode(out[0, inp.shape[1] :], skip_special_tokens=True).strip()
        s, e = decoded.find("{"), decoded.rfind("}")
        parsed = json.loads(decoded[s : e + 1]) if (s >= 0 and e > s) else {}
        validated = IntentSchema.model_validate(parsed).model_dump()
        validated["_backend"] = "qwen25_7b_chatdft_lora"
        return validated

    res = _rule_parse_intent(query)
    res["_backend"] = "deterministic_rule_fallback"
    return res


def predict_surface_charging_params(
    slab_or_atoms: Atoms | Path | str,
    *,
    adsorbate: str = "clean",
    facet: str = "111",
    coverage_ml: float = 0.0,
    ionic_strength_M: float = 0.1,
    models_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Predict Grand-Canonical VASPsol parabola parameters (U_PZC, C_diff, curvature a) before NELECT sweep."""
    mdir = Path(models_dir) if models_dir else MODELS_DIR
    ckpt = mdir / "sc_surrogate" / "sc_surrogate.pt"
    positions, elements, cell = resolve_slab_geometry(slab_or_atoms, facet=facet)

    stg = SurfaceTopologyGraph(positions, elements, cell)
    stg.build()
    surf_cns = [n.coordination for n in stg.nodes if n.layer == 0]
    cn_mean = float(np.mean(surf_cns)) if surf_cns else 9.0
    area_A2 = float(np.linalg.norm(np.cross(cell[0], cell[1]))) if cell.shape == (3, 3) else 62.0

    counts = {el: elements.count(el) for el in set(elements)}
    ranked_elems = sorted(counts.items(), key=lambda kv: -kv[1])
    host_metal = ranked_elems[0][0] if ranked_elems else "Pt"
    dop_metal = ranked_elems[1][0] if len(ranked_elems) > 1 else host_metal
    dop_frac = (ranked_elems[1][1] / max(len(elements), 1)) if len(ranked_elems) > 1 else 0.0

    feat = extract_sc_features(
        host_metal,
        dopant_metal=dop_metal,
        dopant_frac=dop_frac,
        facet=facet,
        adsorbate=adsorbate,
        coverage_ml=coverage_ml,
        mean_surface_cn=cn_mean,
        surface_area_A2=area_A2,
        ionic_strength_M=ionic_strength_M,
    )

    if _HAS_TORCH and ckpt.is_file():
        import torch

        from chatdft.ml.sc_surrogate import SurfaceChargingNet

        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        net = SurfaceChargingNet(d_in=int(payload.get("d_in", 18)), d_hidden=int(payload.get("d_hidden", 128)))
        net.load_state_dict(payload["state_dict"])
        net.eval()
        with torch.no_grad():
            pred = net(torch.from_numpy(feat).unsqueeze(0))[0].cpu().numpy()
        u_pzc, c_diff, curv_a = float(pred[0]), float(pred[1]), float(pred[2])
        c_tot = -2.0 * curv_a
        return {
            "host_metal": host_metal,
            "adsorbate": adsorbate,
            "facet": facet,
            "u_pzc_she_V": round(u_pzc, 4),
            "c_diff_uF_cm2": round(c_diff, 3),
            "curvature_a_eV_V2": round(curv_a, 5),
            "recommended_delta_nelect_for_minus_05V": round(c_tot * (-0.50 - u_pzc), 3),
            "backend": "sc_surrogate_net_gpu_trained",
        }

    ana = analytical_sc_targets(
        host_metal,
        dopant_metal=dop_metal,
        dopant_frac=dop_frac,
        facet=facet,
        adsorbate=adsorbate,
        coverage_ml=coverage_ml,
        mean_surface_cn=cn_mean,
        surface_area_A2=area_A2,
        ionic_strength_M=ionic_strength_M,
    )
    ana.update({"host_metal": host_metal, "adsorbate": adsorbate, "facet": facet, "backend": "trasatti_helmholtz_fallback"})
    return ana


def load_training_benchmarks(models_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Load all Hoffman2 GPU training benchmark JSON reports stored in `models/`."""
    mdir = Path(models_dir) if models_dir else MODELS_DIR
    files = {
        "science_summary": mdir / "science_models_summary.json",
        "gnn_surrogates": mdir / "gnn_surrogates" / "gnn_benchmark.json",
        "hypothesis_grounder": mdir / "hypothesis_grounder" / "grounder_benchmark.json",
        "scf_predictor": mdir / "scf_predictor" / "scf_benchmark.json",
        "sc_surrogate": mdir / "sc_surrogate" / "sc_benchmark.json",
        "intent_lora": mdir / "intent_lora" / "qwen_lora_benchmark.json",
    }
    out: Dict[str, Any] = {}
    for key, fp in files.items():
        if fp.is_file():
            out[key] = json.loads(fp.read_text(encoding="utf-8"))
    return out
