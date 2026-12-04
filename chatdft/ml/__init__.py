"""ChatDFT Machine Learning & Surrogate Integration Layer."""

from __future__ import annotations

from chatdft.ml.intent_prompt import INTENT_SYSTEM_PROMPT
from chatdft.ml.intent_schema import IntentSchema, validate_intent
from chatdft.ml.predictors import (
    MODELS_DIR,
    diagnose_scf_trajectory,
    load_training_benchmarks,
    parse_intent_query,
    parse_oszicar_scf_de,
    predict_adsorption_energy,
    predict_surface_charging_params,
    resolve_slab_geometry,
    score_hypothesis_alignment,
)

__all__ = [
    "MODELS_DIR",
    "INTENT_SYSTEM_PROMPT",
    "IntentSchema",
    "validate_intent",
    "resolve_slab_geometry",
    "predict_adsorption_energy",
    "predict_surface_charging_params",
    "score_hypothesis_alignment",
    "parse_oszicar_scf_de",
    "diagnose_scf_trajectory",
    "parse_intent_query",
    "load_training_benchmarks",
]
