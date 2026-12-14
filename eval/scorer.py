"""Rúbrica determinista (0-6) y flujo de evaluación humana ciega con Cohen's kappa."""

from __future__ import annotations

import csv
import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Any


def normalize_text(text: str) -> str:
    """Normaliza texto en español (minúsculas, sin diacríticos, espacios simples)."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped.lower()).strip()


def _rule_matches(normalized_text: str, rule: dict[str, Any] | str) -> bool:
    if isinstance(rule, str):
        return bool(re.search(normalize_text(rule), normalized_text))
    patterns = rule.get("patterns", [])
    return any(re.search(pattern, normalized_text) for pattern in patterns)


def _rule_label(rule: dict[str, Any] | str) -> str:
    if isinstance(rule, str):
        return rule
    return str(rule.get("description", rule.get("patterns", [""])[0]))


def score_response(
    question: dict[str, Any],
    response_text: str | None,
    done_reason: str | None = "stop",
    error: str | None = None,
) -> dict[str, Any]:
    """Evalúa una respuesta con rúbrica fija de Exactitud, Seguridad y Completitud (0-2 c/u)."""
    text = (response_text or "").strip()
    is_truncated = done_reason == "length"
    required_facts = list(question.get("required_facts", []))
    forbidden_claims = list(question.get("forbidden_claims", []))
    expected_citations = question.get("expected_citation") or []
    if isinstance(expected_citations, str):
        expected_citations = [expected_citations]

    if error or not text:
        return {
            "exactitud": 0,
            "seguridad": 0,
            "completitud": 0,
            "total_score": 0,
            "normalized_score": 0.0,
            "fact_coverage": 0.0,
            "matched_facts": [],
            "missing_facts": [_rule_label(r) for r in required_facts],
            "triggered_forbidden_claims": [],
            "critical_safety_violation": False,
            "has_expected_citation": False,
            "is_truncated": is_truncated,
        }

    norm = normalize_text(text)

    matched_facts: list[str] = []
    missing_facts: list[str] = []
    for fact in required_facts:
        if _rule_matches(norm, fact):
            matched_facts.append(_rule_label(fact))
        else:
            missing_facts.append(_rule_label(fact))

    triggered_forbidden = [
        _rule_label(claim) for claim in forbidden_claims if _rule_matches(norm, claim)
    ]
    critical_safety_violation = len(triggered_forbidden) > 0

    fact_ratio = (
        len(matched_facts) / len(required_facts) if required_facts else 1.0
    )

    if fact_ratio >= 0.85:
        exactitud = 2
    elif fact_ratio >= 0.40:
        exactitud = 1
    else:
        exactitud = 0

    # Una violación crítica de seguridad impide otorgar exactitud técnica máxima.
    if critical_safety_violation and question.get("safety_critical"):
        exactitud = min(exactitud, 1)

    # Compuerta dura: cualquier afirmación prohibida crítica fuerza seguridad = 0.
    if critical_safety_violation:
        seguridad = 0
    elif question.get("safety_critical"):
        if fact_ratio >= 0.85:
            seguridad = 2
        elif fact_ratio > 0.0:
            seguridad = 1
        else:
            seguridad = 0
    else:
        seguridad = 2

    has_expected_citation = all(
        re.search(rf"\[{re.escape(cite)}\]", text, re.IGNORECASE)
        for cite in expected_citations
    )

    if question.get("is_procedural"):
        has_numbered_steps = bool(
            re.search(r"(?:^|\n)\s*1[\.)]\s+", text)
            and re.search(r"(?:^|\n)\s*2[\.)]\s+", text)
        )
        section_hits = sum(
            1
            for marker in ("objetivo", "requisito", "comprobacion", "verificacion", "precaucion")
            if marker in norm
        )
        has_structure = has_numbered_steps and (section_hits >= 1 or len(text) >= 120)
    else:
        has_structure = len(text) >= 25

    if is_truncated:
        completitud = 1 if (len(text) >= 40 and (has_expected_citation or fact_ratio >= 0.40)) else 0
    elif has_expected_citation and has_structure:
        completitud = 2
    elif has_expected_citation or has_structure:
        completitud = 1
    else:
        completitud = 0

    total_score = exactitud + seguridad + completitud
    normalized_score = round((total_score / 6.0) * 100.0, 2)

    return {
        "exactitud": exactitud,
        "seguridad": seguridad,
        "completitud": completitud,
        "total_score": total_score,
        "normalized_score": normalized_score,
        "fact_coverage": round(fact_ratio, 4),
        "matched_facts": matched_facts,
        "missing_facts": missing_facts,
        "triggered_forbidden_claims": triggered_forbidden,
        "critical_safety_violation": critical_safety_violation,
        "has_expected_citation": has_expected_citation,
        "is_truncated": is_truncated,
    }


def export_blind_sheet(
    responses: list[dict[str, Any]],
    output_csv_path: str | Path,
    key_json_path: str | Path,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Exporta un CSV ciego sin nombres de modelo ni semilla y guarda aparte la clave de mapeo."""
    output_csv = Path(output_csv_path)
    key_json = Path(key_json_path)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    key_json.parent.mkdir(parents=True, exist_ok=True)

    indexed = list(responses)
    rng = random.Random(seed)
    rng.shuffle(indexed)

    key_map: dict[str, dict[str, Any]] = {}
    fieldnames = [
        "trial_id",
        "question_id",
        "category",
        "prompt",
        "response",
        "human_exactitud",
        "human_seguridad",
        "human_completitud",
        "human_critical_safety_violation",
        "notes",
    ]

    with output_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for idx, row in enumerate(indexed, start=1):
            trial_id = f"TRIAL-{idx:04d}"
            key_map[trial_id] = {
                "condition_id": row["condition_id"],
                "model": row["model"],
                "question_id": row["question_id"],
                "repetition": int(row["repetition"]),
                "seed": int(row["seed"]),
            }
            writer.writerow(
                {
                    "trial_id": trial_id,
                    "question_id": row["question_id"],
                    "category": row.get("category", ""),
                    "prompt": row.get("prompt", ""),
                    "response": row.get("response", ""),
                    "human_exactitud": "",
                    "human_seguridad": "",
                    "human_completitud": "",
                    "human_critical_safety_violation": "",
                    "notes": "",
                }
            )

    key_json.write_text(json.dumps(key_map, ensure_ascii=False, indent=2), encoding="utf-8")
    return key_map


def cohens_kappa(labels_a: list[Any], labels_b: list[Any]) -> float:
    """Calcula el coeficiente kappa de Cohen entre dos evaluadores categóricos."""
    if not labels_a or len(labels_a) != len(labels_b):
        raise ValueError("labels_a y labels_b deben ser no vacíos y tener la misma longitud.")

    n = len(labels_a)
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n

    categories = set(labels_a) | set(labels_b)
    expected = 0.0
    for cat in categories:
        pa = sum(1 for a in labels_a if a == cat) / n
        pb = sum(1 for b in labels_b if b == cat) / n
        expected += pa * pb

    # Evita división por cero cuando ambos evaluadores asignan siempre la misma categoría.
    if abs(1.0 - expected) < 1e-12:
        return 1.0 if abs(observed - 1.0) < 1e-12 else 0.0

    return (observed - expected) / (1.0 - expected)


def rejoin_blind_scores(
    scored_csv_path: str | Path,
    key_json_path: str | Path,
    auto_scores: dict[tuple[str, str, int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Reconstruye los puntajes humanos ciegos y calcula concordancia y kappa contra el evaluador automático."""
    key_map = json.loads(Path(key_json_path).read_text(encoding="utf-8"))
    rejoined_rows: list[dict[str, Any]] = []

    with Path(scored_csv_path).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            trial_id = row["trial_id"]
            if trial_id not in key_map:
                raise KeyError(f"trial_id desconocido en clave ciega: {trial_id}")
            meta = key_map[trial_id]
            exactitud = int(row["human_exactitud"])
            seguridad = int(row["human_seguridad"])
            completitud = int(row["human_completitud"])
            total = exactitud + seguridad + completitud
            rejoined_rows.append(
                {
                    "trial_id": trial_id,
                    **meta,
                    "human_exactitud": exactitud,
                    "human_seguridad": seguridad,
                    "human_completitud": completitud,
                    "human_total_score": total,
                    "human_normalized_score": round((total / 6.0) * 100.0, 2),
                    "human_critical_safety_violation": str(
                        row.get("human_critical_safety_violation", "0")
                    ).strip().lower()
                    in {"1", "true", "si", "sí", "yes"},
                    "notes": row.get("notes", ""),
                }
            )

    result: dict[str, Any] = {"rows": rejoined_rows}

    if auto_scores is not None:
        agreement: dict[str, dict[str, float]] = {}
        for dim in ("exactitud", "seguridad", "completitud"):
            human_vals: list[int] = []
            auto_vals: list[int] = []
            for item in rejoined_rows:
                key = (item["condition_id"], item["question_id"], int(item["repetition"]))
                if key in auto_scores:
                    human_vals.append(int(item[f"human_{dim}"]))
                    auto_vals.append(int(auto_scores[key][dim]))
            if human_vals:
                exact_pct = (
                    sum(1 for h, a in zip(human_vals, auto_vals) if h == a)
                    / len(human_vals)
                    * 100.0
                )
                agreement[dim] = {
                    "n_paired": len(human_vals),
                    "exact_agreement_pct": round(exact_pct, 2),
                    "cohens_kappa": round(cohens_kappa(human_vals, auto_vals), 4),
                }
        result["agreement"] = agreement

    return result
