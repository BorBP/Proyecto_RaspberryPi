"""Análisis estadístico no paramétrico sin dependencias externas para Tutor Raspberry Pi."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from eval import scorer

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUESTIONS_PATH = REPO_ROOT / "eval" / "questions.json"
DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_BOOTSTRAP_SEED = 20261214
Z_95 = 1.959963984540054


def _gamma_p_series(a: float, x: float) -> float:
    """Expansión en serie para la función gamma incompleta regularizada inferior P(a, x)."""
    if x <= 0.0:
        return 0.0
    gln = math.lgamma(a)
    ap = a
    term = 1.0 / a
    total = term
    for _ in range(300):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) < abs(total) * 1e-14:
            break
    return total * math.exp(-x + a * math.log(x) - gln)


def _gamma_q_cf(a: float, x: float) -> float:
    """Fracción continua de Lentz para la función gamma incompleta regularizada superior Q(a, x)."""
    gln = math.lgamma(a)
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if abs(b) > tiny else 1.0 / tiny
    h = d
    for i in range(1, 300):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi2_sf(x: float, df: int) -> float:
    """Calcula la cola superior P(Chi^2_df >= x) mediante gamma incompleta regularizada."""
    if df <= 0:
        raise ValueError("df debe ser un entero positivo.")
    if x <= 0.0:
        return 1.0
    a = df / 2.0
    half_x = x / 2.0
    if half_x < a + 1.0:
        return max(0.0, min(1.0, 1.0 - _gamma_p_series(a, half_x)))
    return max(0.0, min(1.0, _gamma_q_cf(a, half_x)))


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    weight = pos - lo
    return sorted_vals[lo] * (1.0 - weight) + sorted_vals[hi] * weight


def cluster_bootstrap_ci(
    question_values: list[float],
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    """Bootstrap determinista por conglomerado (pregunta) para IC 95% sin pseudorreplicación."""
    if not question_values:
        return (0.0, 0.0, 0.0)
    point = statistics.fmean(question_values)
    if len(question_values) == 1 or all(v == question_values[0] for v in question_values):
        return (point, point, point)

    rng = random.Random(seed)
    n = len(question_values)
    boot_means = [
        sum(question_values[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_resamples)
    ]
    boot_means.sort()
    return (point, _quantile(boot_means, 0.025), _quantile(boot_means, 0.975))


def wilson_ci(successes: int, total: int, z: float = Z_95) -> tuple[float, float, float]:
    """Intervalo de confianza de Wilson (95%) para proporciones en muestras pequeñas."""
    if total <= 0:
        return (0.0, 0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (p, max(0.0, center - margin), min(1.0, center + margin))


def _average_ranks(values: list[float]) -> tuple[list[float], list[int]]:
    """Asigna rangos promedio (1..k) y devuelve tamaños de grupos empatados."""
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    tie_sizes: list[int] = []
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and abs(indexed[j + 1][1] - indexed[i][1]) <= 1e-12:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        group_size = j - i + 1
        if group_size > 1:
            tie_sizes.append(group_size)
        for pos in range(i, j + 1):
            ranks[indexed[pos][0]] = avg_rank
        i = j + 1
    return ranks, tie_sizes


def friedman_test(matrix: list[list[float]]) -> tuple[float, int, float]:
    """Prueba ómnibus de Friedman con corrección por empates para k condiciones pareadas."""
    if not matrix or len(matrix[0]) < 2:
        raise ValueError("La matriz para Friedman requiere al menos 1 bloque y 2 condiciones.")
    n_blocks = len(matrix)
    k = len(matrix[0])
    rank_sums = [0.0] * k
    tie_term = 0.0

    for row in matrix:
        if len(row) != k:
            raise ValueError("Todas las filas de la matriz de Friedman deben tener igual longitud.")
        ranks, tie_sizes = _average_ranks(row)
        for j in range(k):
            rank_sums[j] += ranks[j]
        for t in tie_sizes:
            tie_term += t**3 - t

    denom = n_blocks * k * (k + 1) - (tie_term / (k - 1))
    df = k - 1
    if denom <= 1e-12:
        return (0.0, df, 1.0)

    mean_rank_sum = n_blocks * (k + 1) / 2.0
    ss = sum((rj - mean_rank_sum) ** 2 for rj in rank_sums)
    stat = (12.0 * ss) / denom
    return (stat, df, chi2_sf(stat, df))


def _wilcoxon_exact_two_sided(w_stat: int, n: int) -> float:
    """Calcula p-valor exacto bilateral para Wilcoxon sin empates mediante programación dinámica."""
    max_sum = n * (n + 1) // 2
    dp = [0] * (max_sum + 1)
    dp[0] = 1
    for rank in range(1, n + 1):
        for s in range(max_sum, rank - 1, -1):
            dp[s] += dp[s - rank]
    tail = sum(dp[: w_stat + 1])
    total = 1 << n
    return min(1.0, 2.0 * tail / total)


def wilcoxon_signed_rank(x: list[float], y: list[float]) -> tuple[float, float, int]:
    """Prueba pareada de rangos con signo de Wilcoxon (exacta sin empates; normal corregida con empates)."""
    if len(x) != len(y):
        raise ValueError("x e y deben tener la misma longitud.")

    diffs = [a - b for a, b in zip(x, y) if abs(a - b) > 1e-12]
    n = len(diffs)
    if n == 0:
        return (0.0, 1.0, 0)

    abs_diffs = [abs(d) for d in diffs]
    ranks, tie_sizes = _average_ranks(abs_diffs)
    w_plus = sum(r for d, r in zip(diffs, ranks) if d > 0)
    w_minus = sum(r for d, r in zip(diffs, ranks) if d < 0)
    w_stat = min(w_plus, w_minus)

    if not tie_sizes and n <= 20:
        return (w_stat, _wilcoxon_exact_two_sided(int(round(w_stat)), n), n)

    mean_w = n * (n + 1) / 4.0
    tie_adj = sum(t**3 - t for t in tie_sizes) / 48.0
    var_w = (n * (n + 1) * (2 * n + 1) / 24.0) - tie_adj

    # Cuando todas las diferencias no nulas empatan en magnitud, la prueba se reduce a la prueba del signo.
    if var_w <= 1e-12:
        k_min = min(sum(1 for d in diffs if d > 0), sum(1 for d in diffs if d < 0))
        tail_prob = sum(math.comb(n, i) for i in range(k_min + 1)) / (2**n)
        return (w_stat, min(1.0, 2.0 * tail_prob), n)

    z = max(0.0, abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w)
    p_val = math.erfc(z / math.sqrt(2.0))
    return (w_stat, max(0.0, min(1.0, p_val)), n)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Aplica corrección paso a paso de Holm-Bonferroni por comparaciones múltiples."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank_idx, (orig_idx, p_val) in enumerate(indexed):
        factor = m - rank_idx
        running_max = max(running_max, min(1.0, p_val * factor))
        adjusted[orig_idx] = running_max
    return adjusted


def cliffs_delta(x: list[float], y: list[float]) -> tuple[float, str]:
    """Tamaño del efecto no paramétrico delta de Cliff con umbrales de Romano et al. (2006)."""
    if not x or not y:
        return (0.0, "negligible")
    greater = 0
    less = 0
    for a in x:
        for b in y:
            if a > b + 1e-12:
                greater += 1
            elif a < b - 1e-12:
                less += 1
    delta = (greater - less) / (len(x) * len(y))
    mag = abs(delta)
    if mag < 0.147:
        label = "negligible"
    elif mag < 0.33:
        label = "small"
    elif mag < 0.474:
        label = "medium"
    else:
        label = "large"
    return (delta, label)


def hodges_lehmann_paired(x: list[float], y: list[float]) -> float:
    """Estimador de Hodges-Lehmann (pseudomediana de promedios de Walsh sobre diferencias pareadas)."""
    if len(x) != len(y) or not x:
        return 0.0
    diffs = [a - b for a, b in zip(x, y)]
    walsh = [
        (diffs[i] + diffs[j]) / 2.0
        for i in range(len(diffs))
        for j in range(i, len(diffs))
    ]
    return float(statistics.median(walsh))


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", scorer.normalize_text(text)))


def pairwise_jaccard_similarity(texts: list[str]) -> float:
    """Similitud Jaccard promedio entre pares de repeticiones para medir estabilidad léxica."""
    if len(texts) < 2:
        return 1.0
    token_sets = [_tokenize(t) for t in texts]
    sims: list[float] = []
    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            union = token_sets[i] | token_sets[j]
            if not union:
                sims.append(1.0)
            else:
                sims.append(len(token_sets[i] & token_sets[j]) / len(union))
    return statistics.fmean(sims)


def validate_dataset(
    raw_rows: list[dict[str, Any]],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ejecuta el checklist EDA (completitud, unicidad, validez y consistencia) antes de analizar."""
    seen_keys: set[tuple[str, str, int]] = set()
    duplicates = 0
    error_rows = 0
    missing_latency = 0
    simulated_rows = 0

    for row in raw_rows:
        key = (row["condition_id"], row["question_id"], int(row["repetition"]))
        if key in seen_keys:
            duplicates += 1
        seen_keys.add(key)
        if row.get("error"):
            error_rows += 1
        if row.get("net_inference_ms") is None:
            missing_latency += 1
        if row.get("simulated"):
            simulated_rows += 1

    is_dry_run = bool((metadata or {}).get("dry_run")) or simulated_rows > 0
    expected_trials = (metadata or {}).get("trial_count")
    return {
        "observed_rows": len(raw_rows),
        "expected_rows": expected_trials,
        "duplicate_keys": duplicates,
        "error_rows": error_rows,
        "missing_latency_rows": missing_latency,
        "is_dry_run": is_dry_run,
    }


def aggregate_by_question(
    scored_trials: list[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Agrega primero por (condition_id, question_id) para impedir pseudorreplicación."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for trial in scored_trials:
        grouped[(trial["condition_id"], trial["question_id"])].append(trial)

    aggregated: dict[tuple[str, str], dict[str, Any]] = {}
    for key, reps in grouped.items():
        scores = [float(r["normalized_score"]) for r in reps]
        latencies = [float(r["net_inference_ms"]) for r in reps if r.get("net_inference_ms") is not None]
        tok_rates = [float(r["decode_tok_s"]) for r in reps if r.get("decode_tok_s") is not None]
        texts = [str(r.get("response", "")) for r in reps]

        aggregated[key] = {
            "condition_id": key[0],
            "model": reps[0]["model"],
            "question_id": key[1],
            "n_reps": len(reps),
            "mean_score_pct": statistics.fmean(scores),
            "mean_total_score": statistics.fmean(float(r["total_score"]) for r in reps),
            "mean_exactitud": statistics.fmean(float(r["exactitud"]) for r in reps),
            "mean_seguridad": statistics.fmean(float(r["seguridad"]) for r in reps),
            "mean_completitud": statistics.fmean(float(r["completitud"]) for r in reps),
            "mean_net_inference_ms": statistics.fmean(latencies) if latencies else None,
            "mean_decode_tok_s": statistics.fmean(tok_rates) if tok_rates else None,
            "within_question_sd": statistics.stdev(scores) if len(scores) >= 2 else 0.0,
            "mean_jaccard": pairwise_jaccard_similarity(texts),
            "truncated_count": sum(1 for r in reps if r.get("truncated")),
            "safety_violation_count": sum(1 for r in reps if r.get("critical_safety_violation")),
        }

    return aggregated


def _run_pairwise_comparisons(
    baseline_id: str,
    condition_ids: list[str],
    question_ids: list[str],
    agg: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    if baseline_id not in condition_ids:
        return []
    base_scores = [agg[(baseline_id, qid)]["mean_score_pct"] for qid in question_ids]
    rows: list[dict[str, Any]] = []
    raw_ps: list[float] = []

    for cid in condition_ids:
        if cid == baseline_id:
            continue
        other_scores = [agg[(cid, qid)]["mean_score_pct"] for qid in question_ids]
        w_stat, p_val, n_nz = wilcoxon_signed_rank(other_scores, base_scores)
        delta, mag = cliffs_delta(other_scores, base_scores)
        hl_diff = hodges_lehmann_paired(other_scores, base_scores)
        raw_ps.append(p_val)
        rows.append(
            {
                "baseline": baseline_id,
                "variant": cid,
                "n_questions": len(question_ids),
                "n_nonzero_diffs": n_nz,
                "hodges_lehmann_diff_pct": round(hl_diff, 2),
                "cliffs_delta": round(delta, 4),
                "effect_magnitude": mag,
                "wilcoxon_w": round(w_stat, 3),
                "p_raw": p_val,
            }
        )

    adj_ps = holm_bonferroni(raw_ps)
    for row, p_adj in zip(rows, adj_ps):
        row["p_holm"] = p_adj
        row["significant_0_05"] = p_adj < 0.05

    return rows


def analyze_run(
    raw_rows: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    metadata: dict[str, Any] | None = None,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Ejecuta puntuación determinista, EDA, resúmenes con IC 95% y pruebas no paramétricas."""
    q_by_id = {q["id"]: q for q in questions}
    eda = validate_dataset(raw_rows, metadata)

    scored_trials: list[dict[str, Any]] = []
    for row in raw_rows:
        q = q_by_id[row["question_id"]]
        score = scorer.score_response(
            question=q,
            response_text=row.get("response"),
            done_reason=row.get("done_reason"),
            error=row.get("error"),
        )
        scored_trials.append({**row, **score})

    agg = aggregate_by_question(scored_trials)

    # Conserva el orden natural de las condiciones tal como aparecen en metadata o raw_rows.
    condition_ids: list[str] = []
    for entry in (metadata or {}).get("conditions", []):
        cid = entry["id"]
        if any(t["condition_id"] == cid for t in scored_trials) and cid not in condition_ids:
            condition_ids.append(cid)
    for t in scored_trials:
        if t["condition_id"] not in condition_ids:
            condition_ids.append(t["condition_id"])

    question_ids = [
        q["id"]
        for q in questions
        if all((cid, q["id"]) in agg for cid in condition_ids)
    ]

    summary_rows: list[dict[str, Any]] = []
    for idx, cid in enumerate(condition_ids):
        cond_trials = [t for t in scored_trials if t["condition_id"] == cid]
        q_items = [agg[(cid, qid)] for qid in question_ids]

        q_scores = [item["mean_score_pct"] for item in q_items]
        score_mean, score_lo, score_hi = cluster_bootstrap_ci(
            q_scores, n_resamples=n_bootstrap, seed=bootstrap_seed + idx * 17
        )

        q_latencies = [
            item["mean_net_inference_ms"]
            for item in q_items
            if item["mean_net_inference_ms"] is not None
        ]
        lat_mean, lat_lo, lat_hi = cluster_bootstrap_ci(
            q_latencies, n_resamples=n_bootstrap, seed=bootstrap_seed + 1000 + idx * 17
        )

        q_tok_s = [
            item["mean_decode_tok_s"]
            for item in q_items
            if item["mean_decode_tok_s"] is not None
        ]
        trunc_n = sum(1 for t in cond_trials if t.get("truncated"))
        trunc_rate, trunc_lo, trunc_hi = wilson_ci(trunc_n, len(cond_trials))

        safety_n = sum(1 for t in cond_trials if t.get("critical_safety_violation"))
        safety_rate, safety_lo, safety_hi = wilson_ci(safety_n, len(cond_trials))

        summary_rows.append(
            {
                "condition_id": cid,
                "model": cond_trials[0]["model"],
                "n_questions": len(question_ids),
                "n_trials": len(cond_trials),
                "score_mean_pct": round(score_mean, 2),
                "score_ci_low": round(score_lo, 2),
                "score_ci_high": round(score_hi, 2),
                "exactitud_mean": round(statistics.fmean(i["mean_exactitud"] for i in q_items), 3),
                "seguridad_mean": round(statistics.fmean(i["mean_seguridad"] for i in q_items), 3),
                "completitud_mean": round(statistics.fmean(i["mean_completitud"] for i in q_items), 3),
                "net_latency_ms_mean": round(lat_mean, 1),
                "net_latency_ci_low": round(lat_lo, 1),
                "net_latency_ci_high": round(lat_hi, 1),
                "decode_tok_s_mean": round(statistics.fmean(q_tok_s), 2) if q_tok_s else None,
                "truncation_rate": round(trunc_rate, 4),
                "truncation_ci_low": round(trunc_lo, 4),
                "truncation_ci_high": round(trunc_hi, 4),
                "safety_violation_rate": round(safety_rate, 4),
                "safety_ci_low": round(safety_lo, 4),
                "safety_ci_high": round(safety_hi, 4),
                "within_q_score_sd": round(
                    statistics.fmean(i["within_question_sd"] for i in q_items), 3
                ),
                "jaccard_stability": round(
                    statistics.fmean(i["mean_jaccard"] for i in q_items), 4
                ),
            }
        )

    friedman_result = None
    if len(condition_ids) >= 2 and question_ids:
        score_matrix = [
            [agg[(cid, qid)]["mean_score_pct"] for cid in condition_ids]
            for qid in question_ids
        ]
        f_stat, f_df, f_p = friedman_test(score_matrix)
        friedman_result = {
            "statistic": round(f_stat, 4),
            "df": f_df,
            "p_value": f_p,
            "n_questions": len(question_ids),
            "k_conditions": len(condition_ids),
        }

    vs_ref = _run_pairwise_comparisons("raspberrypi-a", condition_ids, question_ids, agg)
    vs_ctrl = _run_pairwise_comparisons("qwen-param-matched", condition_ids, question_ids, agg)

    return {
        "eda": eda,
        "summary": summary_rows,
        "friedman": friedman_result,
        "pairwise_vs_ref": vs_ref,
        "pairwise_vs_param_matched": vs_ctrl,
        "scored_trials": scored_trials,
    }


def render_markdown_report(analysis: dict[str, Any], metadata: dict[str, Any] | None = None) -> str:
    """Genera un informe Markdown listo para publicar o insertar en el README."""
    eda = analysis["eda"]
    summary = analysis["summary"]
    friedman = analysis["friedman"]
    lines: list[str] = ["# Informe de Evaluación Estadística — Tutor Raspberry Pi", ""]

    if eda["is_dry_run"]:
        lines.extend(
            [
                "> **AVISO: DATOS SIMULADOS (`--dry-run`) — NO REPRESENTAN MEDICIONES REALES EN HARDWARE.**",
                "> Este informe verifica de extremo a extremo el pipeline de puntuación y estadística.",
                "",
            ]
        )

    lines.extend(
        [
            "## Decisión que informa",
            "Determinar qué configuración de `Modelfile` (A–E) ofrece el mejor equilibrio entre calidad pedagógica, seguridad eléctrica en GPIO, estabilidad y latencia neta frente a `qwen3.5:2b` base y al control igualado en hiperparámetros.",
            "",
            "## Validación de datos (EDA)",
            f"- Ensayos observados: **{eda['observed_rows']}** (esperados: {eda['expected_rows']})",
            f"- Claves duplicadas `(condition_id, question_id, repetition)`: **{eda['duplicate_keys']}**",
            f"- Errores de llamada / filas sin latencia: **{eda['error_rows']}** / **{eda['missing_latency_rows']}**",
            f"- Muestra pareada por condición: **N = {summary[0]['n_questions'] if summary else 0} preguntas** (agregadas previamente por pregunta para evitar pseudorreplicación; muestra pequeña N < 30 → métodos no paramétricos).",
            "",
            "## Tabla resumen por condición (IC 95%)",
            "| Condición | Calidad % (IC 95% bootstrap) | Exac / Seg / Comp | Latencia neta ms (IC 95%) | Tok/s | Truncado (Wilson 95%) | Violación crítica (Wilson 95%) | SD intra-pregunta | Jaccard |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for row in summary:
        tok_str = f"{row['decode_tok_s_mean']:.1f}" if row["decode_tok_s_mean"] is not None else "n/a"
        lines.append(
            f"| `{row['condition_id']}` "
            f"| {row['score_mean_pct']:.1f}% [{row['score_ci_low']:.1f}, {row['score_ci_high']:.1f}] "
            f"| {row['exactitud_mean']:.2f} / {row['seguridad_mean']:.2f} / {row['completitud_mean']:.2f} "
            f"| {row['net_latency_ms_mean']:.0f} [{row['net_latency_ci_low']:.0f}, {row['net_latency_ci_high']:.0f}] "
            f"| {tok_str} "
            f"| {row['truncation_rate']*100:.1f}% [{row['truncation_ci_low']*100:.1f}, {row['truncation_ci_high']*100:.1f}] "
            f"| {row['safety_violation_rate']*100:.1f}% [{row['safety_ci_low']*100:.1f}, {row['safety_ci_high']*100:.1f}] "
            f"| {row['within_q_score_sd']:.2f} "
            f"| {row['jaccard_stability']:.3f} |"
        )

    lines.append("")
    if friedman:
        lines.extend(
            [
                "## Prueba ómnibus de Friedman",
                f"- Estadístico: **Q = {friedman['statistic']:.4f}**, **df = {friedman['df']}**, **p = {friedman['p_value']:.6g}** (N = {friedman['n_questions']} preguntas pareadas, k = {friedman['k_conditions']} condiciones).",
                "",
            ]
        )

    def _append_pairwise(title: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        lines.extend(
            [
                f"## {title}",
                "| Variante vs referencia | Dif. Hodges-Lehmann (pp) | Cliff's delta (magnitud) | Wilcoxon W (n≠0) | p crudo | p Holm-Bonferroni | Sig. (α=0.05) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for r in rows:
            sig = "Sí" if r["significant_0_05"] else "No"
            lines.append(
                f"| `{r['variant']}` vs `{r['baseline']}` "
                f"| {r['hodges_lehmann_diff_pct']:+.2f} "
                f"| {r['cliffs_delta']:+.3f} ({r['effect_magnitude']}) "
                f"| {r['wilcoxon_w']:.1f} ({r['n_nonzero_diffs']}) "
                f"| {r['p_raw']:.4g} "
                f"| {r['p_holm']:.4g} "
                f"| {sig} |"
            )
        lines.append("")

    _append_pairwise(
        "Comparaciones pareadas contra `raspberrypi-a` (Wilcoxon + Holm-Bonferroni)",
        analysis["pairwise_vs_ref"],
    )
    _append_pairwise(
        "Comparaciones pareadas contra control `qwen-param-matched` (efecto aislado de SYSTEM)",
        analysis["pairwise_vs_param_matched"],
    )

    if metadata:
        host = metadata.get("host", {})
        ollama = metadata.get("ollama", {})
        lines.extend(
            [
                "## Entorno y reproducibilidad",
                f"- Timestamp UTC: `{metadata.get('utc_timestamp', 'n/a')}` | Git SHA: `{metadata.get('git_sha', 'n/a')}`",
                f"- Equipo: {host.get('os', 'n/a')} {host.get('os_release', '')} ({host.get('machine', 'n/a')}), CPU cores: {host.get('cpu_count', 'n/a')}, RAM: {host.get('ram_gb', 'n/a')} GB, Python {host.get('python_version', 'n/a')}",
                f"- Ollama versión: `{ollama.get('version', 'n/a')}` | Semillas: `{metadata.get('seeds', [])}`",
                "",
            ]
        )

    lines.extend(
        [
            "## Límites metodológicos",
            "- Muestra pequeña (N = 15 preguntas estratificadas): los resultados son indicativos de las diferencias grandes (truncado, citas, seguridad) y tienen potencia limitada para efectos sutiles.",
            "- La rúbrica automática es determinista y reproducible, pero debe complementarse con validación ciega humana (`export_blind_sheet` + `rejoin_blind_scores` con κ de Cohen) para capturar matices semánticos.",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(
    analysis: dict[str, Any],
    out_dir: str | Path,
    metadata: dict[str, Any] | None = None,
) -> dict[str, str]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    scored_path = out_path / "scored_trials.jsonl"
    with scored_path.open("w", encoding="utf-8") as fh:
        for item in analysis["scored_trials"]:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    csv_path = out_path / "summary_metrics.csv"
    summary_rows = analysis["summary"]
    if summary_rows:
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    md_path = out_path / "comparison_report.md"
    md_path.write_text(render_markdown_report(analysis, metadata), encoding="utf-8")

    return {
        "scored_trials": str(scored_path),
        "summary_csv": str(csv_path),
        "report_md": str(md_path),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Puntúa raw_responses.jsonl y genera métricas no paramétricas y reporte Markdown."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Directorio que contiene raw_responses.jsonl y run_metadata.json.",
    )
    parser.add_argument(
        "--out",
        default="",
        help="Directorio de salida (por defecto el mismo que --input).",
    )
    parser.add_argument(
        "--questions",
        default=str(DEFAULT_QUESTIONS_PATH),
        help="Ruta a eval/questions.json.",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=DEFAULT_BOOTSTRAP_RESAMPLES,
        help="Número de remuestreos para cluster bootstrap (por defecto 10000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help="Semilla fija para cluster bootstrap.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    in_dir = Path(args.input)
    out_dir = Path(args.out) if args.out else in_dir

    raw_path = in_dir / "raw_responses.jsonl"
    meta_path = in_dir / "run_metadata.json"

    raw_rows = [
        json.loads(line)
        for line in raw_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    metadata = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    )
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))

    analysis = analyze_run(
        raw_rows=raw_rows,
        questions=questions,
        metadata=metadata,
        n_bootstrap=args.bootstrap,
        bootstrap_seed=args.seed,
    )
    paths = write_outputs(analysis, out_dir, metadata)
    print(f"Análisis completado: {paths['summary_csv']} y {paths['report_md']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
