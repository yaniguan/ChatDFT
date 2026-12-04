"""Pre-flight VASP validation, OUTCAR error pattern matching, & FFT SCF sloshing remediation."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from science.vasp.auto_remediation import analyze_scf_trajectory, auto_fix, validate_consistency

OUTCAR_ERROR_RULES = [
    (
        "ZBRENT",
        r"ZBRENT:\s*fatal internal in bracketing",
        "error",
        "Brent line-search bracketing failed near flat PES; switch IBRION=1 (quasi-Newton) or IBRION=3 (FIRE/Quick-Min) from CONTCAR.",
        {"IBRION": 1, "POTIM": 0.2},
    ),
    (
        "EDDDAV_ZHEGV",
        r"(?:EDDDAV|ZHEGV|SICK MATRIX)",
        "error",
        "Davidson subspace diagonalization failed (often due to close interatomic contact or ALGO=Fast instability).",
        {"ALGO": "Normal", "ISYM": 0},
    ),
    (
        "BRMIX",
        r"BRMIX:\s*very serious problems",
        "error",
        "Broyden charge mixing failed; switch to ALGO=All or set ISYM=0 + conservative linear mixing.",
        {"ALGO": "All", "AMIX": 0.1, "BMIX": 0.0001, "ISYM": 0},
    ),
    (
        "SUBSPACE_MATRIX",
        r"Sub-Space-Matrix is not hermitian",
        "error",
        "Non-Hermitian subspace matrix encountered with LREAL=Auto / ALGO=Fast; switch ALGO=Normal.",
        {"ALGO": "Normal", "PREC": "Accurate"},
    ),
    (
        "TOO_FEW_BANDS",
        r"TOO FEW BANDS",
        "error",
        "Electronic bands saturated; increase NBANDS by ~25%.",
        {"NBANDS": "+25%"},
    ),
]


def validate_and_fix_incar(
    incar: Dict[str, Any],
    elements: List[str],
    n_atoms: int,
    calc_type: str = "static",
    kpoints: Optional[str] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[str]]:
    """Validate INCAR consistency and apply safe auto-fixes before submission."""
    upper_incar = {str(k).upper(): v for k, v in incar.items()}
    issues = validate_consistency(upper_incar, elements, n_atoms, calc_type=calc_type, kpoints=kpoints)
    fixed_upper, applied = auto_fix(upper_incar, issues)
    issue_dicts = [
        {
            "severity": i.severity,
            "category": i.category,
            "message": i.message,
            "fix": i.fix,
            "auto_fixable": i.auto_fixable,
        }
        for i in issues
    ]
    return fixed_upper, issue_dicts, applied


def diagnose_failed_outcar(outcar_text: str, energy_diffs: Optional[List[float]] = None) -> List[Dict[str, Any]]:
    """Diagnose VASP OUTCAR errors and SCF sloshing trajectories into concrete INCAR patches."""
    findings: List[Dict[str, Any]] = []
    for code, pat, sev, expl, patch in OUTCAR_ERROR_RULES:
        if re.search(pat, outcar_text, re.IGNORECASE):
            findings.append(
                {
                    "error_code": code,
                    "severity": sev,
                    "explanation": expl,
                    "incar_patches": dict(patch),
                }
            )

    if energy_diffs and len(energy_diffs) >= 4:
        scf_res = analyze_scf_trajectory(energy_diffs)
        if scf_res.recommended_fix:
            findings.append(
                {
                    "error_code": scf_res.diagnosis.value.upper(),
                    "severity": "warning",
                    "explanation": scf_res.explanation,
                    "incar_patches": scf_res.recommended_fix,
                }
            )
    return findings
