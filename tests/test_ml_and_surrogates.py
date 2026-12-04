"""Unit tests for ChatDFT ML Surrogates, SCF Neural+FFT Diagnosis, Intent SFT/Eval, and SDK/CLI."""

from __future__ import annotations

import json
from pathlib import Path

from chatdft.cli import main as cli_main
from chatdft.config import REPO_ROOT
from chatdft.ml import (
    IntentSchema,
    diagnose_scf_trajectory,
    parse_intent_query,
    parse_oszicar_scf_de,
    predict_adsorption_energy,
    score_hypothesis_alignment,
    validate_intent,
)
from chatdft.ml.intent_eval import aggregate, load_eval_set
from chatdft.ml.intent_eval import run as run_eval
from chatdft.sdk import ChatDFT
from chatdft.storage import JobRecord
from training.build_intent_sft_corpus import generate_sft_examples


def test_intent_eval_benchmark_and_zero_leakage_sft_corpus() -> None:
    eval_path = REPO_ROOT / "chatdft" / "ml" / "eval_set.jsonl"
    base_path = REPO_ROOT / "chatdft" / "ml" / "baseline_gpt4o_mini.json"
    cases = load_eval_set(eval_path)
    assert len(cases) == 30

    baseline = json.loads(base_path.read_text(encoding="utf-8"))
    assert 0.75 <= baseline["field_accuracy"] <= 0.90
    assert 0.35 <= baseline["critical_em_rate"] <= 0.60

    # Gold predictions must score 1.0 field accuracy & 1.0 critical EM
    gold_by_query = {c.query: c.gold for c in cases}
    gold_results = run_eval(cases, lambda q: gold_by_query[q])
    rep = aggregate(gold_results)
    assert rep.field_accuracy == 1.0
    assert rep.critical_em_rate == 1.0

    # SFT corpus must validate 100% against IntentSchema and have zero query overlap with eval_set.jsonl
    train_rows, val_rows = generate_sft_examples(n_train=120, n_val=20, seed=2026)
    assert len(train_rows) == 120
    assert len(val_rows) == 20
    eval_queries = {c.query.strip().lower() for c in cases}
    for row in train_rows + val_rows:
        q = row["messages"][1]["content"].strip().lower()
        assert q not in eval_queries
        parsed = json.loads(row["messages"][2]["content"])
        ok, errs = validate_intent(parsed)
        assert ok, errs


def test_adsorption_predictor_and_hypothesis_grounder() -> None:
    pt_co = predict_adsorption_energy("Pt", "*CO", facet="111")
    au_co = predict_adsorption_energy("Au", "*CO", facet="111")
    assert "mean_eV" in pt_co and "std_eV" in pt_co
    # Noble Au(111) binds *CO weaker (less negative E_ads) than Pt(111)
    assert pt_co["mean_eV"] < au_co["mean_eV"]

    aligned = score_hypothesis_alignment(
        "CO2 electroreduction to CO on Au(111) proceeds via *COOH rate-limiting protonation.",
        ["*", "*COOH", "*CO", "CO(g)"],
        [0.0, 0.62, -0.18, -0.52],
    )
    assert -1.0 <= aligned["alignment_score"] <= 1.0
    assert aligned["n_intermediates"] == 4
    assert aligned["limiting_step_dG_eV"] == 0.62


def test_oszicar_parser_scf_diagnosis_and_advisor_hook(tmp_path: Path) -> None:
    sloshing_oszicar = "\n".join(
        [
            "       N       E                     dE             d eps       ncg     rms",
            "DAV:   1    -0.18523412E+03   -0.18523E+03   -0.412E+02  1840   0.25E+01",
            "DAV:   2    -0.18610000E+03   -0.86588E+00   -0.210E+01  1920   0.88E+00",
            "DAV:   3    -0.18540000E+03    0.70000E+00   -0.140E+01  1950   0.95E+00",
            "DAV:   4    -0.18625000E+03   -0.85000E+00   -0.180E+01  1910   0.82E+00",
            "DAV:   5    -0.18535000E+03    0.90000E+00   -0.160E+01  1980   0.99E+00",
            "DAV:   6    -0.18620000E+03   -0.85000E+00   -0.150E+01  1940   0.85E+00",
            "DAV:   7    -0.18542000E+03    0.78000E+00   -0.130E+01  1960   0.91E+00",
            "DAV:   8    -0.18618000E+03   -0.76000E+00   -0.125E+01  1930   0.84E+00",
            "DAV:   9    -0.18548000E+03    0.70000E+00   -0.118E+01  1970   0.89E+00",
            "DAV:  10    -0.18612000E+03   -0.64000E+00   -0.110E+01  1920   0.81E+00",
            "DAV:  11    -0.18551000E+03    0.61000E+00   -0.105E+01  1950   0.86E+00",
            "DAV:  12    -0.18609000E+03   -0.58000E+00   -0.101E+01  1910   0.79E+00",
        ]
    )
    job_dir = tmp_path / "slosh_job"
    job_dir.mkdir()
    (job_dir / "OSZICAR").write_text(sloshing_oszicar, encoding="utf-8")

    de_vals = parse_oszicar_scf_de(job_dir / "OSZICAR")
    assert len(de_vals) == 12

    diag = diagnose_scf_trajectory(job_dir)
    assert diag["diagnosis"] in ("charge_sloshing", "diverging", "slow_monotonic", "magnetic_instability")
    assert diag["recommended_incar_patch"]

    # Verify ProjectAdvisor surfaces SCF diagnosis on unconverged jobs
    dft = ChatDFT(project="scf_test", projects_root=tmp_path / "projects")
    dft.store.upsert_job(
        JobRecord(
            job_id="j_slosh_01",
            project="scf_test",
            workflow="slab",
            calc_type="slab_opt",
            label="Pt111_slab",
            status="unconverged",
            local_dir=str(job_dir),
        )
    )
    guidance = dft.advise()
    assert len(guidance["alerts"]) == 1
    assert "scf_diagnosis" in guidance["alerts"][0]


def test_parse_intent_and_cli_ml_subcommands(capsys) -> None:
    parsed = parse_intent_query("Study CO2 electroreduction on Cu(100) at -0.8 V vs RHE at pH 6.8 with VASPsol", mode="rule")
    validated = IntentSchema.model_validate(parsed)
    assert validated.area == "electrochemistry"
    assert validated.system.facet == "100"
    assert validated.model_dump()["conditions"]["potential_V_vs_RHE"] == -0.8

    rc = cli_main(["ml", "predict-ads", "Pt", "*OH", "--facet", "111"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["adsorbate"] == "*OH"

    rc_sc = cli_main(["ml", "predict-sc", "Pt", "--adsorbate", "*CO", "--facet", "111", "--coverage", "0.25"])
    assert rc_sc == 0
    sc_out = json.loads(capsys.readouterr().out)
    assert "u_pzc_she_V" in sc_out and "c_diff_uF_cm2" in sc_out and sc_out["curvature_a_eV_V2"] < 0.0


def test_hoffman2_gpu_trained_benchmarks_and_checkpoints(capsys) -> None:
    benchmarks = ChatDFT.ml_benchmarks()
    assert {
        "science_summary",
        "gnn_surrogates",
        "hypothesis_grounder",
        "scf_predictor",
        "sc_surrogate",
        "intent_lora",
    } <= set(benchmarks.keys())

    gnn = benchmarks["gnn_surrogates"]
    assert gnn["best_test_mae_eV"] < 0.075
    assert gnn["best_test_r2"] > 0.985
    assert gnn["se3_5seed_ensemble_combined"]["ensemble_test_mae_eV"] < 0.07
    assert (REPO_ROOT / "models" / "gnn_surrogates" / "se3_transformer.pt").is_file()
    assert (REPO_ROOT / "models" / "gnn_surrogates" / "se3_ensemble_4.pt").is_file()

    gr = benchmarks["hypothesis_grounder"]
    assert gr["trained_infonce_auc"] > 0.94

    scf = benchmarks["scf_predictor"]
    assert scf["test_5way_accuracy"] > 0.98
    assert scf["sloshing_detection_accuracy"] >= 0.99
    assert scf["remaining_step_mae"] < 1.50
    assert (REPO_ROOT / "models" / "scf_predictor" / "scf_predictor.pt").is_file()

    sc = benchmarks["sc_surrogate"]
    assert sc["pzc_mae_V"] < 0.04
    assert sc["pzc_r2"] > 0.99
    assert (REPO_ROOT / "models" / "sc_surrogate" / "sc_surrogate.pt").is_file()

    lora = benchmarks["intent_lora"]
    assert lora["beats_gpt4o_mini_baseline"] is True
    assert lora["beats_wave1_lora"] is True
    comp = lora["benchmark_comparison"]
    assert comp["qwen25_7b_chatdft_lora"]["field_accuracy"] >= 0.99
    assert comp["qwen25_7b_chatdft_lora"]["critical_em_rate"] >= 0.96
    assert (REPO_ROOT / "models" / "intent_lora" / "qwen25_7b_intent_adapter" / "adapter_config.json").is_file()

    rc = cli_main(["ml", "benchmarks"])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["intent_lora"]["beats_wave1_lora"] is True
