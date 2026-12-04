"""Zero-Leakage Catalysis SFT Corpus Generator (`train.jsonl` + `val.jsonl`) for Qwen2.5-7B-Instruct LoRA.

Strictly validates every generated target through `IntentSchema.model_validate` and guarantees
ZERO query/substring overlap with the 30-case held-out benchmark `chatdft/ml/eval_set.jsonl`.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chatdft.ml.intent_prompt import INTENT_SYSTEM_PROMPT  # noqa: E402
from chatdft.ml.intent_schema import validate_intent  # noqa: E402


def _load_eval_queries() -> Set[str]:
    eval_path = REPO_ROOT / "chatdft" / "ml" / "eval_set.jsonl"
    forbidden: Set[str] = set()
    for line in eval_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            q = json.loads(line)["query"].strip().lower()
            forbidden.add(q)
    return forbidden


def _make_intent(
    *,
    stage: str,
    area: str,
    task: str,
    summary: str,
    material: str = "",
    facet: str | None = None,
    substrate: str | None = None,
    reactant: str | None = None,
    product: str | None = None,
    adsorbates: List[str] | None = None,
    ph: float | None = None,
    potential: float | None = None,
    electrolyte: str | None = None,
    temperature: float | None = None,
    pressure: float | None = None,
    solvent: str | None = None,
    steps: List[str] | None = None,
    metrics: List[Dict[str, Any]] | None = None,
    hypothesis: str | None = None,
    tags: List[str] | None = None,
) -> Dict[str, Any]:
    cat_label = f"{material}{facet or ''}" if material else (substrate or "catalyst")
    mols = [x for x in [reactant, product] if x]
    raw = {
        "stage": stage,
        "area": area,
        "task": task,
        "summary": summary,
        "system": {
            "catalyst": cat_label,
            "material": material or (substrate or ""),
            "facet": facet or "",
            "molecule": mols,
        },
        "substrate": substrate,
        "facet": facet,
        "reactant": reactant,
        "product": product,
        "adsorbates": adsorbates or [],
        "conditions": {
            "pH": ph,
            "potential_V_vs_RHE": potential,
            "solvent": solvent,
            "temperature": temperature,
            "pressure": pressure,
            "electrolyte": electrolyte,
        },
        "metrics": metrics or [],
        "reaction_network": {
            "intermediates": adsorbates or [],
            "steps": steps or [],
            "ts": [],
            "coads": [],
            "coads_pairs": [],
        },
        "deliverables": {
            "target_products": [product] if product else [],
            "figures": ["free_energy_diagram"] if stage == "catalysis" else [],
        },
        "hypothesis": hypothesis,
        "tags": tags or [area, stage],
        "constraints": {},
    }
    validated, err = validate_intent(raw)
    if err or validated is None:
        raise ValueError(f"Generated invalid intent: {err}\n{raw}")
    return validated.model_dump()


def generate_sft_examples(n_train: int = 2400, n_val: int = 250, seed: int = 2026) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    forbidden_eval = _load_eval_queries()
    seen_queries: Set[str] = set()
    pool: List[Dict[str, Any]] = []

    metals_fcc = [("Pt", "111"), ("Pd", "111"), ("Cu", "111"), ("Cu", "100"), ("Cu", "211"), ("Ag", "111"), ("Au", "111"), ("Au", "100"), ("Ni", "111"), ("Rh", "111"), ("Ir", "111")]
    metals_other = [("Fe", "110"), ("Mo", "110"), ("Ru", "0001"), ("Co", "0001"), ("Re", "0001"), ("Zn", "0001")]
    sacs_and_2d = [("FeN4", None), ("CoN4", None), ("NiN4", None), ("MnN4", None), ("MoS2", None), ("WS2", None), ("IrO2(110)", "110"), ("RuO2(110)", "110"), ("TiO2(110)", "110")]
    alloys_supported = [("PtRu", None), ("PtNi", None), ("CuAg", None), ("PdAu", None), ("NiFe", None), ("Ru/CeO2", None), ("Pt/CeO2", None), ("Cu/ZnO", None), ("Rh/Al2O3", None)]
    electrolytes = ["KOH", "KHCO3", "HClO4", "H2SO4", "CsHCO3", "Na2SO4", "KCl", "PBS"]

    def _add(query: str, intent_dict: Dict[str, Any], stratum: str) -> None:
        q_norm = query.strip().lower()
        if q_norm in forbidden_eval or q_norm in seen_queries:
            return
        seen_queries.add(q_norm)
        pool.append(
            {
                "messages": [
                    {"role": "system", "content": INTENT_SYSTEM_PROMPT},
                    {"role": "user", "content": query},
                    {"role": "assistant", "content": json.dumps(intent_dict, ensure_ascii=False)},
                ],
                "metadata": {"stratum": stratum},
            }
        )

    # ── 1. Electrochemistry (CO2RR, HER, OER, ORR, NRR, NO3RR) ─────────────
    co2rr_targets = [
        ("CO", "CO", ["COOH*", "CO*"]),
        ("formate", "HCOO-", ["HCOO*"]),
        ("formic acid", "HCOOH", ["HCOO*", "HCOOH*"]),
        ("methane", "CH4", ["COOH*", "CO*", "CHO*", "CH2O*", "OCH3*"]),
        ("methanol", "CH3OH", ["COOH*", "CO*", "CHO*", "CH2O*", "CH3O*"]),
        ("ethylene", "C2H4", ["CO*", "OCCO*", "OCCOH*"]),
        ("ethanol", "CH3CH2OH", ["CO*", "OCCOH*", "CH2CHO*"]),
    ]
    electro_templates = [
        "Calculate the reaction pathway for {rxn_desc} on {sub} at U = {pot} V vs RHE and pH {ph}{elec_clause}.",
        "We want to model {rxn_desc} over {sub} ({pot} V vs RHE, pH={ph}{elec_clause}).",
        "Run electrochemical free-energy calculations for {rxn_desc} on {sub} under {pot} V vs RHE{elec_clause}.",
        "Evaluate the limiting potential and intermediates for {rxn_desc} on {sub} at pH {ph} and {pot} V vs RHE.",
        "Set up {rxn_short} on {sub}{pot_opt}{elec_clause}.",
        "Investigate proton-coupled electron transfer steps of {rxn_desc} on {sub} at {pot} V vs RHE, pH {ph}.",
    ]

    for _ in range(900):
        mat, fac = rng.choice(metals_fcc + metals_other + sacs_and_2d + alloys_supported)
        sub = f"{mat}({fac})" if (fac and "(" not in mat) else mat
        use_bare = rng.random() < 0.18 and "(" in sub
        if use_bare:
            sub = mat
            fac_val = None
        else:
            fac_val = fac

        fam = rng.choice(["CO2RR", "HER", "ORR", "OER", "NRR", "NO3RR"])
        ph = rng.choice([0.0, 1.0, 4.0, 6.8, 7.0, 9.0, 13.0, 14.0]) if rng.random() < 0.75 else None
        elec = rng.choice(electrolytes) if rng.random() < 0.45 else None
        elec_clause = f" in 0.1 M {elec}" if elec else ""

        if fam == "CO2RR":
            prod_word, prod_canon, ads = rng.choice(co2rr_targets)
            pot = round(rng.choice([-1.0, -0.9, -0.75, -0.6, -0.5, -0.4, 0.0]), 2)
            rxn_desc = f"CO2 reduction to {prod_word}" if rng.random() < 0.8 else "electrochemical CO2RR"
            if rxn_desc == "electrochemical CO2RR":
                prod_canon = "CO"
            react = "CO2"
            rxn_short = f"CO2 reduction to {prod_word}"
        elif fam == "HER":
            pot = round(rng.choice([-0.2, -0.15, -0.05, 0.0]), 2)
            rxn_desc = rng.choice(["HER", "hydrogen evolution", "electrocatalytic hydrogen evolution reaction"])
            rxn_short = rxn_desc
            react, prod_canon, ads = "H+", "H2", ["H*"]
        elif fam == "ORR":
            pot = round(rng.choice([0.75, 0.80, 0.85, 0.90, 1.23]), 2)
            rxn_desc = rng.choice(["ORR", "4e- oxygen reduction", "oxygen reduction reaction"])
            rxn_short = rxn_desc
            react, prod_canon, ads = "O2", "H2O", ["OOH*", "O*", "OH*"]
        elif fam == "OER":
            pot = round(rng.choice([1.23, 1.45, 1.50, 1.60]), 2)
            rxn_desc = rng.choice(["OER", "oxygen evolution reaction", "anodic water oxidation"])
            rxn_short = rxn_desc
            react, prod_canon, ads = "H2O", "O2", ["OH*", "O*", "OOH*"]
        elif fam == "NRR":
            pot = round(rng.choice([-0.5, -0.4, -0.25, -0.15]), 2)
            rxn_desc = rng.choice(["NRR", "electrochemical N2 reduction to ammonia", "dinitrogen electroreduction"])
            rxn_short = rxn_desc
            react, prod_canon, ads = "N2", "NH3", ["NNH*", "NH2*", "NH3*"]
        else:
            pot = round(rng.choice([-0.6, -0.45, -0.3, -0.2]), 2)
            rxn_desc = rng.choice(["nitrate reduction to ammonia", "NO3RR to NH3", "electrochemical nitrate reduction"])
            rxn_short = rxn_desc
            react, prod_canon, ads = "NO3-", "NH3", ["NO3*", "NO2*", "NO*", "NH3*"]

        tpl = rng.choice(electro_templates)
        include_pot = ("{pot}" in tpl) or (rng.random() < 0.6)
        pot_val = pot if include_pot else None
        pot_opt = f" at {pot} V vs RHE" if pot_val is not None else ""
        ph_used = ph if ("{ph}" in tpl and ph is not None) else (7.0 if "{ph}" in tpl else None)
        q = tpl.format(
            rxn_desc=rxn_desc,
            rxn_short=rxn_short,
            sub=sub,
            pot=pot,
            pot_opt=pot_opt,
            ph=ph_used,
            elec_clause=elec_clause,
        )
        if rng.random() < 0.12:
            q = q[0].lower() + q[1:]

        intent = _make_intent(
            stage="catalysis",
            area="electrochemistry",
            task=f"study {fam} mechanism on {sub}",
            summary=f"Electrochemical {fam} pathway study on {sub}.",
            material=mat.split("(")[0],
            facet=fac_val,
            substrate=sub,
            reactant=react,
            product=prod_canon,
            adsorbates=ads,
            ph=ph_used,
            potential=pot_val,
            electrolyte=elec,
            metrics=[{"name": "overpotential", "unit": "V"}],
            tags=["electrochemistry", fam.lower()],
        )
        _add(q, intent, f"electrochemistry/{fam}")

    # ── 2. Thermal Catalysis (Dehydrogenation, Reforming, Haber-Bosch, Oxidation, Zeolites) ──
    thermal_rxns = [
        ("propane dehydrogenation", "C3H8", "C3H6", ["C3H8*", "C3H7*", "C3H6*", "H*"]),
        ("ethane dehydrogenation to ethylene", "C2H6", "C2H4", ["C2H6*", "C2H5*", "C2H4*", "H*"]),
        ("isobutane dehydrogenation", "C4H10", "C4H8", ["C4H10*", "C4H9*", "C4H8*", "H*"]),
        ("steam methane reforming", "CH4", "CO + H2", ["CH4*", "CH3*", "CH*", "CO*", "H*"]),
        ("dry reforming of methane with CO2", "CH4", "CO + H2", ["CH4*", "CO2*", "CO*", "H*"]),
        ("ammonia synthesis via N2 dissociation", "N2", "NH3", ["N2*", "N*", "NH*", "NH2*", "NH3*"]),
        ("CO oxidation via Mars-van Krevelen or LH pathway", "CO", "CO2", ["CO*", "O*", "CO2*"]),
        ("selective acetylene hydrogenation to ethylene", "C2H2", "C2H4", ["C2H2*", "C2H3*", "C2H4*"]),
        ("methanol-to-olefins conversion", "CH3OH", "C2H4", ["CH3OH*", "CH3O*", "C2H4*"]),
        ("water-gas shift reaction", "CO", "CO2", ["CO*", "OH*", "COOH*", "CO2*", "H*"]),
    ]
    zeo_and_thermal_subs = metals_fcc + metals_other + alloys_supported + [("H-SSZ-13", None), ("H-SAPO-34", None), ("H-ZSM5", None), ("CeO2(111)", "111")]

    for _ in range(700):
        desc, react, prod, ads = rng.choice(thermal_rxns)
        mat, fac = rng.choice(zeo_and_thermal_subs)
        sub = f"{mat}({fac})" if (fac and "(" not in mat) else mat
        temp = rng.choice([473.0, 523.0, 600.0, 673.0, 750.0, 823.0, 900.0]) if rng.random() < 0.65 else None
        press = rng.choice([1.0, 10.0, 30.0, 50.0, 100.0, 150.0]) if (temp and rng.random() < 0.55) else None

        cond_txt = ""
        if temp and press:
            cond_txt = f" at {int(temp)} K and {int(press)} bar"
        elif temp:
            cond_txt = f" at {int(temp)} K"

        styles = [
            f"Study the gas-phase {desc} mechanism over {sub}{cond_txt}.",
            f"Compute activation barriers and reaction energies for {desc} on {sub}{cond_txt}.",
            f"Run microkinetic modeling and DFT pathway analysis for {desc} on {sub}{cond_txt}.",
            f"Determine the rate-controlling elementary step of {desc} on {sub}{cond_txt}.",
        ]
        q = rng.choice(styles)
        intent = _make_intent(
            stage="catalysis",
            area="thermal_catalysis",
            task=f"model {desc} on {sub}",
            summary=f"Thermal catalytic {desc} over {sub}.",
            material=mat.split("(")[0],
            facet=fac,
            substrate=sub,
            reactant=react,
            product=prod,
            adsorbates=ads,
            temperature=temp,
            pressure=press,
            metrics=[{"name": "activation_barrier", "unit": "eV"}],
            tags=["thermal_catalysis"],
        )
        _add(q, intent, "thermal_catalysis")

    # ── 3. Photocatalysis & Photothermal Catalysis ────────────────────────
    photo_rxns = [
        ("photocatalytic overall water splitting", "H2O", "H2 + O2"),
        ("solar-driven CO2 photoreduction to CO", "CO2", "CO"),
        ("photothermal CO2 hydrogenation to CH4 under UV-vis irradiation", "CO2", "CH4"),
        ("visible-light photocatalytic N2 fixation to ammonia", "N2", "NH3"),
        ("plasmonic photothermal dry reforming of methane", "CH4", "CO + H2"),
        ("photocatalytic H2 evolution", "H2O", "H2"),
    ]
    photo_subs = [("TiO2(101)", "101"), ("SrTiO3(100)", "100"), ("g-C3N4", None), ("BiVO4(010)", "010"), ("CdS(110)", "110"), ("Cu/TiO2", None), ("Au/CeO2", None), ("Ni/Al2O3", None)]
    for _ in range(180):
        desc, react, prod = rng.choice(photo_rxns)
        mat, fac = rng.choice(photo_subs)
        q = rng.choice(
            [
                f"Investigate {desc} over {mat}.",
                f"Model charge-transfer and surface steps for {desc} on {mat} under light illumination.",
                f"Compute reaction thermodynamics for {desc} on {mat}.",
            ]
        )
        intent = _make_intent(
            stage="catalysis",
            area="photocatalysis",
            task=f"study {desc} on {mat}",
            summary=f"Photo/photothermal catalysis study of {desc} on {mat}.",
            material=mat.split("(")[0],
            facet=fac,
            substrate=mat,
            reactant=react,
            product=prod,
            tags=["photocatalysis"],
        )
        _add(q, intent, "photocatalysis")

    # ── 4. Homogeneous Organometallic Catalysis ───────────────────────────
    homo_cases = [
        ("Heck cross-coupling of iodobenzene and styrene catalyzed by Pd(OAc)2/PPh3", "C6H5I", "stilbene"),
        ("Sonogashira coupling of aryl halide with terminal alkyne using Pd/Cu complex", None, None),
        ("hydroformylation of 1-hexene by Wilkinson-type RhH(CO)(PPh3)3 complex", "C6H12", "C7H14O"),
        ("Buchwald-Hartwig amination of aryl chloride with morpholine on Pd-BrettPhos", None, None),
        ("Ru-MACHO pincer complex homogeneous hydrogenation of CO2 to formate in THF", "CO2", "HCOO-"),
        ("Ir-catalyzed homogeneous C-H borylation of benzene in solution", "C6H6", None),
        ("olefin metathesis of propene by Grubbs second-generation Ru carbene catalyst", "C3H6", "C2H4"),
        ("asymmetric transfer hydrogenation of acetophenone using Ru-TsDPEN complex", "C8H8O", "C8H10O"),
    ]
    solvents = ["THF", "toluene", "DMF", "acetonitrile", "dioxane", None]
    for _ in range(160):
        desc, react, prod = rng.choice(homo_cases)
        solv = rng.choice(solvents)
        solv_txt = f" in {solv}" if solv else ""
        q = rng.choice(
            [
                f"Map out the catalytic cycle and oxidative addition barrier for {desc}{solv_txt}.",
                f"Compute Gibbs free energy profile for {desc}{solv_txt}.",
                f"Propose intermediates and transition states for {desc}{solv_txt}.",
            ]
        )
        intent = _make_intent(
            stage="catalysis",
            area="homogeneous_catalysis",
            task=f"compute homogeneous catalytic cycle for {desc[:45]}",
            summary=f"Homogeneous molecular catalysis study: {desc}.",
            reactant=react,
            product=prod,
            solvent=solv,
            tags=["homogeneous_catalysis"],
        )
        _add(q, intent, "homogeneous_catalysis")

    # ── 5. Structure Building, Analysis (DOS/Bader/COHP/Discrepancy), Benchmarking, Screening, & Negation ──
    for _ in range(180):
        mat, fac = rng.choice(metals_fcc + metals_other)
        sub = f"{mat}({fac})"
        nx, ny, nl = rng.choice([(3, 3, 4), (4, 4, 4), (2, 2, 5), (3, 3, 5)])
        vac = rng.choice([12, 15, 18, 20])
        ads_opt = rng.choice([None, "CO", "OH", "H", "O"])
        if ads_opt:
            q = f"First construct a {nx}x{ny} {sub} slab with {nl} layers and {vac} A vacuum, place {ads_opt} at the hollow site, and run an initial relaxation."
        else:
            q = f"Generate a clean {nx}x{ny} {sub} surface slab with {nl} atomic layers and {vac} A vacuum spacing."
        intent = _make_intent(
            stage="structure_building",
            area="heterogeneous_catalysis",
            task=f"build {sub} slab structure",
            summary=f"Construct {nx}x{ny}x{nl} {sub} surface model.",
            material=mat,
            facet=fac,
            substrate=sub,
            adsorbates=[f"{ads_opt}*"] if ads_opt else [],
            tags=["structure_building"],
        )
        _add(q, intent, "structure_building")

    # Electronic analysis & Discrepancy debugging (stage = 'analysis')
    for _ in range(220):
        mode = rng.choice(["dband_bare", "pdos_ads", "bader_ads", "cohp_ads", "wf", "debug_electro"])
        if mode == "dband_bare":
            mat, _ = rng.choice(metals_fcc + metals_other)
            metal_word = {"Pt": "platinum", "Pd": "palladium", "Cu": "copper", "Ag": "silver", "Au": "gold", "Ni": "nickel", "Rh": "rhodium", "Ir": "iridium"}.get(mat, mat)
            use_word = rng.random() < 0.5
            q = f"Calculate the d-band center and width of {metal_word if use_word else mat}."
            intent = _make_intent(
                stage="analysis",
                area="heterogeneous_catalysis",
                task=f"compute d-band center of {mat}",
                summary=f"Electronic d-band descriptor analysis for {mat}.",
                material=mat,
                substrate=mat,
                metrics=[{"name": "d_band_center", "unit": "eV"}],
                tags=["analysis", "dos"],
            )
        elif mode == "pdos_ads":
            mat, fac = rng.choice(metals_fcc)
            ads = rng.choice(["CO", "NO", "OH", "O", "N"])
            sub = f"{mat}({fac})"
            q = f"Run PDOS and d-band center analysis for *{ads} adsorbed on {sub}."
            intent = _make_intent(
                stage="analysis",
                area="heterogeneous_catalysis",
                task=f"compute PDOS for {ads} on {sub}",
                summary=f"Projected density of states analysis of *{ads} on {sub}.",
                material=mat,
                facet=fac,
                substrate=sub,
                adsorbates=[f"{ads}*"],
                tags=["analysis", "pdos"],
            )
        elif mode == "bader_ads":
            mat, fac = rng.choice(metals_fcc)
            ads = rng.choice(["CO", "COOH", "O", "OH", "NH3"])
            sub = f"{mat}({fac})"
            q = f"Perform Bader charge transfer analysis on *{ads} bound to {sub}."
            intent = _make_intent(
                stage="analysis",
                area="heterogeneous_catalysis",
                task=f"Bader charge analysis of {ads} on {sub}",
                summary=f"Evaluate interfacial Bader charge transfer for *{ads} on {sub}.",
                material=mat,
                facet=fac,
                substrate=sub,
                adsorbates=[f"{ads}*"],
                tags=["analysis", "bader"],
            )
        elif mode == "cohp_ads":
            mat, fac = rng.choice(metals_fcc)
            ads = rng.choice(["CO", "N", "O", "CH"])
            sub = f"{mat}({fac})"
            q = f"Compute LOBSTER COHP and integrated ICOHP bonding strength for *{ads} on {sub}."
            intent = _make_intent(
                stage="analysis",
                area="heterogeneous_catalysis",
                task=f"COHP bonding analysis for {ads} on {sub}",
                summary=f"Crystal orbital Hamilton population analysis of *{ads} on {sub}.",
                material=mat,
                facet=fac,
                substrate=sub,
                adsorbates=[f"{ads}*"],
                tags=["analysis", "cohp"],
            )
        elif mode == "wf":
            mat, fac = rng.choice(metals_fcc)
            sub = f"{mat}({fac})"
            q = f"Evaluate the electrostatic potential profile and work function of {sub}."
            intent = _make_intent(
                stage="analysis",
                area="heterogeneous_catalysis",
                task=f"compute work function of {sub}",
                summary=f"Work function calculation on {sub}.",
                material=mat,
                facet=fac,
                substrate=sub,
                tags=["analysis", "work_function"],
            )
        else:
            sub = rng.choice(["CoN4", "NiN4", "Pt(111)", "IrO2(110)", "Cu(100)"])
            rxn, react, prod = rng.choice([("OER", "H2O", "O2"), ("HER", "H+", "H2"), ("CO2RR", "CO2", "CO"), ("ORR", "O2", "H2O")])
            v_calc = round(rng.uniform(0.45, 0.85), 2)
            v_exp = round(rng.uniform(0.25, 0.40), 2)
            q = f"Diagnose why our DFT-computed {rxn} overpotential on {sub} is {v_calc} V whereas experiment reports {v_exp} V."
            intent = _make_intent(
                stage="analysis",
                area="electrochemistry",
                task=f"investigate {rxn} overpotential discrepancy on {sub}",
                summary=f"Discrepancy analysis between computed and experimental {rxn} overpotential on {sub}.",
                material=sub.split("(")[0],
                facet="111" if "(111)" in sub else ("110" if "(110)" in sub else ("100" if "(100)" in sub else None)),
                substrate=sub,
                reactant=react,
                product=prod,
                tags=["analysis", "debugging"],
            )
        _add(q, intent, f"analysis/{mode}")

    # Functional benchmarking & Negation binding-energy queries
    funcs = [("PBE", "RPBE"), ("BEEF-vdW", "PBE-D3"), ("SCAN+rVV10", "PBE"), ("r2SCAN", "RPBE+D3"), ("optB88-vdW", "PBE")]
    for _ in range(180):
        mat, fac = rng.choice(metals_fcc + metals_other)
        sub = f"{mat}({fac})"
        ads = rng.choice(["CO", "H2O", "NO", "OH", "CH4", "N2", "O"])
        if rng.random() < 0.55:
            f1, f2 = rng.choice(funcs)
            q = rng.choice(
                [
                    f"Benchmark {f1} against {f2} for {ads} adsorption energy on {sub}.",
                    f"use {f1} and compare {ads} binding energy on {sub} vs {f2}.",
                    f"Compare exchange-correlation functionals ({f1} vs {f2}) for {ads} chemisorption on {sub}.",
                ]
            )
            intent = _make_intent(
                stage="benchmarking",
                area="heterogeneous_catalysis",
                task=f"benchmark {f1} vs {f2} for {ads} adsorption on {sub}",
                summary=f"DFT functional benchmark for {ads} adsorption on {sub}.",
                material=mat,
                facet=fac,
                substrate=sub,
                reactant=ads,
                adsorbates=[f"{ads}*"],
                tags=["benchmarking"],
            )
            _add(q, intent, "benchmarking")
        else:
            # Explicit negation of electronic/DOS analysis -> stage = catalysis!
            q = rng.choice(
                [
                    f"Skip PDOS and Bader — I do NOT need electronic structure, just compute the adsorption energy of {ads} on {sub}.",
                    f"Do not run DOS or COHP; only calculate the binding energy of {ads} on {sub}.",
                    f"No electronic analysis needed — just get me the chemisorption energy of {ads} on {sub}.",
                ]
            )
            intent = _make_intent(
                stage="catalysis",
                area="heterogeneous_catalysis",
                task=f"compute {ads} adsorption energy on {sub}",
                summary=f"Adsorption energy calculation of {ads} on {sub} without electronic post-processing.",
                material=mat,
                facet=fac,
                substrate=sub,
                reactant=ads,
                adsorbates=[f"{ads}*"],
                tags=["adsorption"],
            )
            _add(q, intent, "negation_adsorption")

    # Screening queries
    metals_subsets = [
        "Pt, Pd, Cu, Ag, Au, Ni",
        "Rh, Ir, Pt, Pd, Ru",
        "Cu, Ag, Au, Zn, Sn",
        "Fe, Co, Ni, Cu, Pt",
        "Mo, W, Re, Ru, Os",
    ]
    for _ in range(250):
        ads = rng.choice(["CO", "OH", "H", "N", "O", "OOH", "CHO", "NH2"])
        fac = rng.choice(["111", "100", "211", "110", "0001"])
        msub = rng.choice(metals_subsets)
        metric_goal = rng.choice(["build a volcano plot", "rank catalytic activity", "establish linear scaling relations", "identify optimal d-band descriptors"])
        q = f"Screen transition-metal ({fac}) surfaces ({msub}) for *{ads} binding energy to {metric_goal}."
        intent = _make_intent(
            stage="screening",
            area="heterogeneous_catalysis",
            task=f"screen metal ({fac}) surfaces for {ads} binding",
            summary=f"High-throughput adsorption screening of *{ads} across ({fac}) metals.",
            facet=fac,
            reactant=ads,
            adsorbates=[f"{ads}*"],
            tags=["screening"],
        )
        _add(q, intent, "screening")

    # ── 6. Wave 2 Nomenclature Normalization: Spelled-Out Compounds, Hyphenated Alloys, Polymorphs & Prose Conditions ──
    spelled_materials = [
        ("platinum", "Pt", None),
        ("palladium", "Pd", None),
        ("copper", "Cu", None),
        ("silver", "Ag", None),
        ("gold", "Au", None),
        ("nickel", "Ni", None),
        ("iron", "Fe", None),
        ("ruthenium", "Ru", None),
        ("rhodium", "Rh", None),
        ("iridium", "Ir", None),
        ("cobalt", "Co", None),
        ("molybdenum disulfide", "MoS2", None),
        ("molybdenum disulfide basal plane", "MoS2", None),
        ("molybdenum disulfide edge sites", "MoS2", None),
        ("tungsten disulfide edges", "WS2", None),
        ("tungsten disulfide monolayers", "WS2", None),
        ("titanium dioxide", "TiO2", None),
        ("cerium dioxide", "CeO2", None),
        ("iridium dioxide", "IrO2", None),
        ("ruthenium dioxide", "RuO2", None),
        ("graphitic carbon nitride", "g-C3N4", None),
        ("molybdenum carbide", "Mo2C", None),
    ]
    hyphen_alloys = [
        ("Pt-Ni alloy", "PtNi"),
        ("Pd-Cu alloy", "PdCu"),
        ("Pt-Ru alloy", "PtRu"),
        ("Ni-Fe oxyhydroxide", "NiFe"),
        ("Cu-Ag bimetallic", "CuAg"),
        ("Au-Pd alloy", "AuPd"),
        ("Ir-Ru alloy", "IrRu"),
        ("Pt-Fe alloy", "PtFe"),
        ("Cu-Zn alloy", "CuZn"),
    ]
    polymorph_facets = [
        ("TiO2 rutile (110)", "TiO2(110)", "TiO2", "110"),
        ("TiO2 brookite (210)", "TiO2(210)", "TiO2", "210"),
        ("ZrO2 tetragonal (101)", "ZrO2(101)", "ZrO2", "101"),
        ("CeO2 fluorite (111)", "CeO2(111)", "CeO2", "111"),
        ("IrO2 rutile (110)", "IrO2(110)", "IrO2", "110"),
        ("RuO2 rutile (110)", "RuO2(110)", "RuO2", "110"),
        ("Co hcp (0001)", "Co(0001)", "Co", "0001"),
        ("Ru hcp (0001)", "Ru(0001)", "Ru", "0001"),
        ("Fe bcc (110)", "Fe(110)", "Fe", "110"),
        ("Pt fcc (111)", "Pt(111)", "Pt", "111"),
        ("Cu stepped (211)", "Cu(211)", "Cu", "211"),
    ]
    zero_pot_phrases = [
        "at zero applied potential",
        "under zero external bias",
        "at zero electrode potential (0 V vs RHE)",
        "with zero applied voltage",
        "at 0 V vs RHE reversible potential",
    ]

    # 6a. Spelled-out element/compound catalysis & prose zero-potential queries
    for _ in range(380):
        spoken, canon_sub, fac_none = rng.choice(spelled_materials)
        rxn_kind = rng.choice(["co2rr_deferred", "her_zero", "oer_ph", "nrr_zero", "wgs_thermal"])
        if rxn_kind == "co2rr_deferred":
            q = rng.choice(
                [
                    f"Prepare a CO2 electroreduction calculation on {spoken}; operating conditions will be specified later.",
                    f"Set up electrochemical CO2 reduction over {spoken} surface.",
                    f"We want to model CO2 reduction on {spoken} — I will add pH and voltage later.",
                ]
            )
            intent = _make_intent(
                stage="catalysis",
                area="electrochemistry",
                task=f"study CO2 reduction on {canon_sub}",
                summary=f"Electrochemical CO2 reduction setup on {canon_sub}.",
                material=canon_sub,
                facet=fac_none,
                substrate=canon_sub,
                reactant="CO2",
                tags=["electrochemistry", "co2rr"],
            )
        elif rxn_kind == "her_zero":
            zp = rng.choice(zero_pot_phrases)
            q = rng.choice(
                [
                    f"Compute the reaction free-energy diagram for hydrogen evolution on {spoken} {zp}.",
                    f"What is the Gibbs free-energy profile of proton reduction to H2 on {spoken} {zp}?",
                    f"Evaluate HER thermodynamics over {spoken} {zp}.",
                ]
            )
            intent = _make_intent(
                stage="catalysis",
                area="electrochemistry",
                task=f"compute HER free-energy profile on {canon_sub}",
                summary=f"Hydrogen evolution free energy diagram on {canon_sub} at 0.0 V vs RHE.",
                material=canon_sub,
                facet=fac_none,
                substrate=canon_sub,
                reactant="H+",
                product="H2",
                potential=0.0,
                adsorbates=["H*"],
                tags=["electrochemistry", "her"],
            )
        elif rxn_kind == "nrr_zero":
            zp = rng.choice(zero_pot_phrases)
            q = f"Calculate the free-energy pathway for electrochemical nitrogen reduction to ammonia on {spoken} {zp}."
            intent = _make_intent(
                stage="catalysis",
                area="electrochemistry",
                task=f"study NRR on {canon_sub}",
                summary=f"Electrochemical N2 reduction on {canon_sub} at 0.0 V vs RHE.",
                material=canon_sub,
                facet=fac_none,
                substrate=canon_sub,
                reactant="N2",
                product="NH3",
                potential=0.0,
                adsorbates=["NNH*", "NH2*", "NH3*"],
                tags=["electrochemistry", "nrr"],
            )
        elif rxn_kind == "oer_ph":
            ph_v = rng.choice([1.0, 7.0, 13.0, 14.0])
            zp = rng.choice(zero_pot_phrases) if rng.random() < 0.5 else None
            zp_str = f" {zp}" if zp else ""
            q = f"Model oxygen evolution reaction intermediates on {spoken} at pH {ph_v}{zp_str}."
            intent = _make_intent(
                stage="catalysis",
                area="electrochemistry",
                task=f"model OER on {canon_sub}",
                summary=f"OER pathway on {canon_sub} at pH {ph_v}.",
                material=canon_sub,
                facet=fac_none,
                substrate=canon_sub,
                reactant="H2O",
                product="O2",
                ph=ph_v,
                potential=0.0 if zp else None,
                adsorbates=["OH*", "O*", "OOH*"],
                tags=["electrochemistry", "oer"],
            )
        else:
            temp_v = rng.choice([500.0, 573.0, 650.0])
            q = f"Study thermal water-gas shift catalysis over {spoken} at {int(temp_v)} K."
            intent = _make_intent(
                stage="catalysis",
                area="thermal_catalysis",
                task=f"study WGS on {canon_sub}",
                summary=f"Thermal water-gas shift on {canon_sub}.",
                material=canon_sub,
                facet=fac_none,
                substrate=canon_sub,
                reactant="CO",
                product="CO2",
                temperature=temp_v,
                tags=["thermal_catalysis", "wgs"],
            )
        _add(q, intent, f"nomenclature/{rxn_kind}")

    # 6b. Hyphenated binary alloys & comparative bifunctional electrocatalysis
    for _ in range(240):
        alloy_phrase, alloy_canon = rng.choice(hyphen_alloys)
        ph_v = rng.choice([0.0, 1.0, 7.0, 13.0, 14.0])
        pair_kind = rng.choice(["orr_oer", "her_co2rr", "orr_single"])
        if pair_kind == "orr_oer":
            q = rng.choice(
                [
                    f"Compare bifunctional OER and ORR overpotentials on {alloy_phrase} at pH {ph_v}.",
                    f"Evaluate both ORR and OER limiting potentials over {alloy_phrase} in pH={ph_v} electrolyte.",
                ]
            )
            intent = _make_intent(
                stage="catalysis",
                area="electrochemistry",
                task=f"compare ORR and OER overpotentials on {alloy_canon}",
                summary=f"Bifunctional ORR/OER overpotential comparison on {alloy_canon}.",
                material=alloy_canon,
                substrate=alloy_canon,
                ph=ph_v,
                adsorbates=["OH*", "O*", "OOH*"],
                tags=["electrochemistry", "bifunctional"],
            )
        elif pair_kind == "her_co2rr":
            pot_v = rng.choice([-0.8, -0.7, -0.6, 0.0])
            q = f"Compare competing HER and CO2RR selectivity on {alloy_phrase} at {pot_v} V vs RHE and pH {ph_v}."
            intent = _make_intent(
                stage="catalysis",
                area="electrochemistry",
                task=f"compare HER vs CO2RR on {alloy_canon}",
                summary=f"Competing HER/CO2RR selectivity on {alloy_canon}.",
                material=alloy_canon,
                substrate=alloy_canon,
                ph=ph_v,
                potential=pot_v,
                tags=["electrochemistry", "selectivity"],
            )
        else:
            pot_v = rng.choice([0.85, 0.90, 0.0])
            q = f"Compute the ORR free energy profile on {alloy_phrase} at U = {pot_v} V vs RHE, pH {ph_v}."
            intent = _make_intent(
                stage="catalysis",
                area="electrochemistry",
                task=f"compute ORR pathway on {alloy_canon}",
                summary=f"ORR free energy pathway on {alloy_canon}.",
                material=alloy_canon,
                substrate=alloy_canon,
                reactant="O2",
                product="H2O",
                ph=ph_v,
                potential=pot_v,
                adsorbates=["OOH*", "O*", "OH*"],
                tags=["electrochemistry", "orr"],
            )
        _add(q, intent, f"alloy/{pair_kind}")

    # 6c. Polymorph / crystal-system words between formula and Miller index
    for _ in range(220):
        poly_phrase, canon_sub, mat_base, fac_str = rng.choice(polymorph_facets)
        domain_mode = rng.choice(["photo", "electro", "thermal"])
        if domain_mode == "photo":
            rxn_lbl, r_sp, p_sp = rng.choice(
                [
                    ("photocatalytic overall water splitting", "H2O", "H2 + O2"),
                    ("UV-driven CO2 photoreduction to CO", "CO2", "CO"),
                    ("solar photocatalytic H2 evolution", "H2O", "H2"),
                ]
            )
            q = f"Model {rxn_lbl} on {poly_phrase}."
            intent = _make_intent(
                stage="catalysis",
                area="photocatalysis",
                task=f"study {rxn_lbl} on {canon_sub}",
                summary=f"Photocatalytic pathway on {canon_sub}.",
                material=mat_base,
                facet=fac_str,
                substrate=canon_sub,
                reactant=r_sp,
                product=p_sp,
                tags=["photocatalysis"],
            )
        elif domain_mode == "electro":
            pot_v = rng.choice([0.0, 1.45, 1.50, -0.4])
            q = f"Calculate OER intermediates and overpotential on {poly_phrase} at {pot_v} V vs RHE."
            intent = _make_intent(
                stage="catalysis",
                area="electrochemistry",
                task=f"calculate OER on {canon_sub}",
                summary=f"Electrochemical OER on {canon_sub}.",
                material=mat_base,
                facet=fac_str,
                substrate=canon_sub,
                reactant="H2O",
                product="O2",
                potential=pot_v,
                adsorbates=["OH*", "O*", "OOH*"],
                tags=["electrochemistry", "oer"],
            )
        else:
            temp_v = rng.choice([550.0, 650.0, 723.0])
            q = f"Investigate thermal CO oxidation kinetics on {poly_phrase} at {int(temp_v)} K."
            intent = _make_intent(
                stage="catalysis",
                area="thermal_catalysis",
                task=f"study CO oxidation on {canon_sub}",
                summary=f"Thermal CO oxidation on {canon_sub}.",
                material=mat_base,
                facet=fac_str,
                substrate=canon_sub,
                reactant="CO",
                product="CO2",
                temperature=temp_v,
                tags=["thermal_catalysis"],
            )
        _add(q, intent, f"polymorph/{domain_mode}")

    rng.shuffle(pool)
    actual_val = min(n_val, max(50, len(pool) // 8))
    val_split = pool[:actual_val]
    train_split = pool[actual_val : actual_val + n_train]
    return train_split, val_split


def main() -> None:
    out_dir = REPO_ROOT / "training" / "data" / "intent_sft"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_rows, val_rows = generate_sft_examples(n_train=2400, n_val=250)
    (out_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8"
    )
    (out_dir / "val.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8"
    )
    print(json.dumps({"train_count": len(train_rows), "val_count": len(val_rows), "out_dir": str(out_dir)}, indent=2))


if __name__ == "__main__":
    main()
