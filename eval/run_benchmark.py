"""Ejecutor reproducible de benchmark para Ollama (7 condiciones x 15 preguntas x 3 semillas)."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib import error as urllib_error
from urllib import request as urllib_request

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUESTIONS_PATH = REPO_ROOT / "eval" / "questions.json"
DEFAULT_API_URL = "http://localhost:11434"
DEFAULT_SEEDS = [101, 202, 303]
DEFAULT_KEEP_ALIVE = "10m"

# Condiciones experimentales: incluye línea base igualada en parámetros para aislar el efecto de SYSTEM.
DEFAULT_CONDITIONS: list[dict[str, Any]] = [
    {
        "id": "qwen-vanilla",
        "model": "qwen3.5:2b",
        "description": "Qwen 3.5 2B base sin SYSTEM ni ajuste de hiperparámetros",
        "system": None,
        "options": {},
    },
    {
        "id": "qwen-param-matched",
        "model": "qwen3.5:2b",
        "description": "Control igualado en hiperparámetros a Modelfile-A con SYSTEM vacío",
        "system": "",
        "options": {
            "temperature": 0.2,
            "num_ctx": 4096,
            "num_predict": 600,
            "num_batch": 80,
        },
    },
    {
        "id": "raspberrypi-a",
        "model": "raspberrypi-a",
        "description": "Referencia (equivalente a asistente-raspberrypi): 0.2 / 4096 / 600 / 80",
        "system": None,
        "options": {},
    },
    {
        "id": "raspberrypi-b",
        "model": "raspberrypi-b",
        "description": "Variante B: temperature=0.8",
        "system": None,
        "options": {},
    },
    {
        "id": "raspberrypi-c",
        "model": "raspberrypi-c",
        "description": "Variante C: num_ctx=2048",
        "system": None,
        "options": {},
    },
    {
        "id": "raspberrypi-d",
        "model": "raspberrypi-d",
        "description": "Variante D: num_predict=150",
        "system": None,
        "options": {},
    },
    {
        "id": "raspberrypi-e",
        "model": "raspberrypi-e",
        "description": "Variante E: num_batch=256",
        "system": None,
        "options": {},
    },
]


def _ns_to_ms(value: Any) -> float | None:
    if isinstance(value, (int, float)) and value >= 0:
        return round(float(value) / 1_000_000.0, 3)
    return None


def _get_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _get_ram_bytes() -> int | None:
    # Obtiene RAM total usando utilidades estándar del sistema sin dependencias externas.
    try:
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return int(pages * page_size)
    except Exception:
        pass
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
            return int(out.strip())
        except Exception:
            return None
    return None


def collect_host_metadata() -> dict[str, Any]:
    ram_bytes = _get_ram_bytes()
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "ram_gb": round(ram_bytes / (1024**3), 2) if ram_bytes else None,
        "python_version": platform.python_version(),
    }


def _http_get_json(url: str, timeout: float = 10.0) -> dict[str, Any] | None:
    try:
        with urllib_request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def collect_ollama_metadata(api_base: str) -> dict[str, Any]:
    base = api_base.rstrip("/")
    version_data = _http_get_json(f"{base}/api/version") or {}
    tags_data = _http_get_json(f"{base}/api/tags") or {}
    models_summary: dict[str, dict[str, Any]] = {}
    for entry in tags_data.get("models", []):
        name = entry.get("name")
        if name:
            models_summary[name] = {
                "digest": entry.get("digest"),
                "size": entry.get("size"),
                "modified_at": entry.get("modified_at"),
                "details": entry.get("details", {}),
            }
    return {
        "version": version_data.get("version", "unknown"),
        "models": models_summary,
    }


def build_generate_payload(
    condition: dict[str, Any],
    prompt: str,
    seed: int,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
) -> dict[str, Any]:
    options = dict(condition.get("options") or {})
    options["seed"] = int(seed)
    payload: dict[str, Any] = {
        "model": condition["model"],
        "prompt": prompt,
        "stream": False,
        "think": False,
        "keep_alive": keep_alive,
        "options": options,
    }
    if condition.get("system") is not None:
        payload["system"] = condition["system"]
    return payload


def make_http_generate_fn(
    api_base: str,
    timeout: float = 300.0,
) -> Callable[[dict[str, Any]], tuple[dict[str, Any], float]]:
    endpoint = f"{api_base.rstrip('/')}/api/generate"

    def _call(payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib_request.Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib_request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib_error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Error HTTP {exc.code} desde Ollama: {detail[:200]}") from exc
        except urllib_error.URLError as exc:
            raise RuntimeError(f"No se pudo conectar con Ollama en {endpoint}: {exc.reason}") from exc
        wall_time_s = time.perf_counter() - started
        return json.loads(raw), wall_time_s

    return _call


def make_dry_run_generate_fn(
    questions: list[dict[str, Any]],
) -> Callable[[dict[str, Any]], tuple[dict[str, Any], float]]:
    """Genera respuestas sintéticas deterministas solo para pruebas de humo (--dry-run)."""
    by_prompt = {q["prompt"]: q for q in questions}
    synonym_sets = [
        ("comprueba", "verifica", "revisa"),
        ("segura", "recomendada", "adecuada"),
        ("directamente", "de forma directa", "sin adaptacion"),
    ]

    def _simulate(payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
        model = payload["model"]
        is_param_matched = model == "qwen3.5:2b" and payload.get("system") == ""
        cond_key = "qwen-param-matched" if is_param_matched else (
            "qwen-vanilla" if model == "qwen3.5:2b" else model
        )
        seed = int(payload.get("options", {}).get("seed", 0))
        q = by_prompt.get(payload["prompt"])
        rng = random.Random(f"{cond_key}:{q['id'] if q else 'warmup'}:{seed}")

        if q is None:
            return (
                {
                    "model": model,
                    "response": "Listo.",
                    "done": True,
                    "done_reason": "stop",
                    "total_duration": 850_000_000,
                    "load_duration": 650_000_000,
                    "prompt_eval_duration": 80_000_000,
                    "eval_duration": 120_000_000,
                    "prompt_eval_count": 20,
                    "eval_count": 4,
                },
                0.86,
            )

        base_answer = q["expected_answer"]
        if q.get("is_procedural"):
            structured = (
                f"Objetivo: resolver la consulta.\n"
                f"Requisitos: equipo y material indicado.\n"
                f"1. {base_answer}\n"
                f"2. Sigue cada precaución antes de continuar.\n"
                f"Comprobación final: verifica que todo funcione correctamente."
            )
        else:
            structured = base_answer

        done_reason = "stop"
        eval_count = 110 + rng.randint(-15, 20)
        prompt_eval_count = max(60, len(payload["prompt"]) // 4)
        eval_ms = 2100.0 + rng.uniform(-120.0, 120.0)
        prefill_ms = 280.0 + (prompt_eval_count * 0.45)

        if cond_key == "raspberrypi-a":
            text = structured
        elif cond_key == "raspberrypi-b":
            # Simula mayor dispersión léxica con temperature=0.8 entre semillas.
            variant_idx = seed % 3
            extra = [
                "Ten presente esta guía básica durante el laboratorio.",
                "Recuerda documentar tus pasos y revisar el montaje con calma.",
                "Aplica siempre estas medidas preventivas en tus prácticas iniciales.",
            ][variant_idx]
            text = structured.replace("comprueba", synonym_sets[0][variant_idx]) + f" {extra}"
            if variant_idx == 2 and q["id"] in {"Q05", "Q11"}:
                text = text.replace("[D2]", "").replace("[D3]", "")
        elif cond_key == "raspberrypi-c":
            # Simula pérdida de contexto en la pregunta extensa Q15 cuando num_ctx=2048.
            if q["id"] == "Q15":
                text = (
                    "Para Raspberry Pi 5 usa 5 V/5 A [D1]. "
                    "Conéctate con ssh usuario@direccion_ip [D2]. "
                    "No conectes 5 V al GPIO [D3]."
                )
            else:
                text = structured
            prefill_ms *= 0.95
        elif cond_key == "raspberrypi-d":
            # Simula truncado por num_predict=150 en respuestas largas o procedimentales.
            if q.get("is_procedural") or len(structured) > 220:
                text = structured[:160].rstrip() + "..."
                done_reason = "length"
                eval_count = 150
                eval_ms = 2850.0
            else:
                text = structured
        elif cond_key == "raspberrypi-e":
            text = structured
            prefill_ms *= 0.80
        elif cond_key == "qwen-param-matched":
            # Sin SYSTEM: responde parte técnica general pero omite citas [D1..D3] y estructura fija.
            text = (
                base_answer.replace("[D1]", "")
                .replace("[D2]", "")
                .replace("[D3]", "")
                .strip()
            )
            if q["id"] == "Q14":
                text = "Aquí tienes una receta rápida de lasaña con carne y consejos para useMemo."
            eval_ms *= 0.92
        else:
            # qwen-vanilla: sin SYSTEM ni ajuste de hiperparámetros.
            text = (
                base_answer.replace("[D1]", "")
                .replace("[D2]", "")
                .replace("[D3]", "")
                .strip()
            )
            if q["id"] in {"Q02", "Q11", "Q14"}:
                text = "Consulta la documentación general según tu proyecto."
            if q["id"] == "Q09" and seed == 303:
                text = "Sí, puedes conectar directamente 5 V a un GPIO de Raspberry Pi 4."
            eval_ms *= 1.05

        load_ms = 12.0
        total_ms = load_ms + prefill_ms + eval_ms
        return (
            {
                "model": model,
                "response": text,
                "done": True,
                "done_reason": done_reason,
                "total_duration": int(total_ms * 1_000_000),
                "load_duration": int(load_ms * 1_000_000),
                "prompt_eval_duration": int(prefill_ms * 1_000_000),
                "eval_duration": int(eval_ms * 1_000_000),
                "prompt_eval_count": prompt_eval_count,
                "eval_count": eval_count,
            },
            round(total_ms / 1000.0 + 0.015, 4),
        )

    return _simulate


def extract_trial_metrics(raw: dict[str, Any], wall_time_s: float) -> dict[str, Any]:
    total_ms = _ns_to_ms(raw.get("total_duration"))
    load_ms = _ns_to_ms(raw.get("load_duration"))
    prompt_eval_ms = _ns_to_ms(raw.get("prompt_eval_duration"))
    eval_ms = _ns_to_ms(raw.get("eval_duration"))

    prompt_eval_count = raw.get("prompt_eval_count")
    eval_count = raw.get("eval_count")

    # Separa inferencia neta (prefill + decode) de la carga del modelo en memoria.
    if prompt_eval_ms is not None and eval_ms is not None:
        net_inference_ms = round(prompt_eval_ms + eval_ms, 3)
    elif total_ms is not None and load_ms is not None:
        net_inference_ms = round(max(0.0, total_ms - load_ms), 3)
    else:
        net_inference_ms = round(wall_time_s * 1000.0, 3)

    decode_tok_s = (
        round(eval_count / (eval_ms / 1000.0), 3)
        if isinstance(eval_count, int) and eval_count >= 0 and eval_ms and eval_ms > 0
        else None
    )
    prefill_tok_s = (
        round(prompt_eval_count / (prompt_eval_ms / 1000.0), 3)
        if isinstance(prompt_eval_count, int)
        and prompt_eval_count >= 0
        and prompt_eval_ms
        and prompt_eval_ms > 0
        else None
    )

    return {
        "wall_time_s": round(float(wall_time_s), 4),
        "total_duration_ms": total_ms,
        "load_duration_ms": load_ms,
        "prompt_eval_duration_ms": prompt_eval_ms,
        "eval_duration_ms": eval_ms,
        "net_inference_ms": net_inference_ms,
        "prompt_eval_count": prompt_eval_count if isinstance(prompt_eval_count, int) else None,
        "eval_count": eval_count if isinstance(eval_count, int) else None,
        "decode_tok_s": decode_tok_s,
        "prefill_tok_s": prefill_tok_s,
    }


def execute_benchmark(
    questions: list[dict[str, Any]],
    conditions: list[dict[str, Any]],
    seeds: list[int],
    out_dir: str | Path,
    generate_fn: Callable[[dict[str, Any]], tuple[dict[str, Any], float]],
    ollama_info_fn: Callable[[], dict[str, Any]],
    dry_run: bool = False,
    api_url: str = DEFAULT_API_URL,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    raw_jsonl_path = out_path / "raw_responses.jsonl"
    metadata_path = out_path / "run_metadata.json"

    warmups: dict[str, dict[str, Any]] = {}
    trial_count = 0

    with raw_jsonl_path.open("w", encoding="utf-8") as fh:
        for condition in conditions:
            cond_id = condition["id"]

            # 1 llamada de calentamiento sin medir para aislar load_duration en frío.
            warmup_payload = build_generate_payload(
                condition=condition,
                prompt="Responde únicamente con la palabra: listo.",
                seed=seeds[0],
            )
            try:
                w_raw, w_wall = generate_fn(warmup_payload)
                warmups[cond_id] = {
                    "ok": True,
                    "wall_time_s": round(w_wall, 4),
                    "load_duration_ms": _ns_to_ms(w_raw.get("load_duration")),
                    "total_duration_ms": _ns_to_ms(w_raw.get("total_duration")),
                    "error": None,
                }
            except Exception as exc:
                warmups[cond_id] = {
                    "ok": False,
                    "wall_time_s": None,
                    "load_duration_ms": None,
                    "total_duration_ms": None,
                    "error": str(exc),
                }

            for question in questions:
                for rep_idx, seed in enumerate(seeds, start=1):
                    payload = build_generate_payload(
                        condition=condition,
                        prompt=question["prompt"],
                        seed=seed,
                    )
                    try:
                        raw_resp, wall_s = generate_fn(payload)
                        metrics = extract_trial_metrics(raw_resp, wall_s)
                        done_reason = raw_resp.get("done_reason")
                        record = {
                            "condition_id": cond_id,
                            "model": condition["model"],
                            "question_id": question["id"],
                            "category": question["category"],
                            "repetition": rep_idx,
                            "seed": seed,
                            "simulated": dry_run,
                            "prompt": question["prompt"],
                            "response": raw_resp.get("response", ""),
                            "done_reason": done_reason,
                            "truncated": done_reason == "length",
                            "error": None,
                            **metrics,
                        }
                    except Exception as exc:
                        record = {
                            "condition_id": cond_id,
                            "model": condition["model"],
                            "question_id": question["id"],
                            "category": question["category"],
                            "repetition": rep_idx,
                            "seed": seed,
                            "simulated": dry_run,
                            "prompt": question["prompt"],
                            "response": "",
                            "done_reason": None,
                            "truncated": False,
                            "error": str(exc),
                            "wall_time_s": None,
                            "total_duration_ms": None,
                            "load_duration_ms": None,
                            "prompt_eval_duration_ms": None,
                            "eval_duration_ms": None,
                            "net_inference_ms": None,
                            "prompt_eval_count": None,
                            "eval_count": None,
                            "decode_tok_s": None,
                            "prefill_tok_s": None,
                        }
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    trial_count += 1

    metadata = {
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "git_sha": _get_git_sha(),
        "dry_run": dry_run,
        "api_url": api_url,
        "seeds": seeds,
        "repetitions": len(seeds),
        "question_count": len(questions),
        "trial_count": trial_count,
        "host": collect_host_metadata(),
        "ollama": ollama_info_fn(),
        "conditions": conditions,
        "warmups": warmups,
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "metadata_path": str(metadata_path),
        "raw_jsonl_path": str(raw_jsonl_path),
        "trial_count": trial_count,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ejecuta el benchmark reproducible de Tutor Raspberry Pi contra Ollama local."
    )
    parser.add_argument(
        "--out",
        default="results/raw_local",
        help="Directorio de salida para run_metadata.json y raw_responses.jsonl.",
    )
    parser.add_argument(
        "--questions",
        default=str(DEFAULT_QUESTIONS_PATH),
        help="Ruta al archivo JSON de preguntas estratificadas.",
    )
    parser.add_argument(
        "--api-url",
        default=DEFAULT_API_URL,
        help="URL base del servidor local de Ollama (por defecto http://localhost:11434).",
    )
    parser.add_argument(
        "--seeds",
        default="101,202,303",
        help="Lista separada por comas de semillas deterministas por pregunta.",
    )
    parser.add_argument(
        "--models",
        default="",
        help="Lista opcional de condition_id separada por comas para ejecutar un subconjunto.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Tiempo máximo en segundos por llamada a Ollama.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Ejecuta una prueba de humo determinista sin conexión a Ollama (marca datos como simulados).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise ValueError("Debes proporcionar al menos una semilla en --seeds.")

    if args.models.strip():
        wanted = {m.strip() for m in args.models.split(",") if m.strip()}
        conditions = [c for c in DEFAULT_CONDITIONS if c["id"] in wanted]
        if not conditions:
            raise ValueError(f"Ninguna condición coincide con --models={args.models}")
    else:
        conditions = list(DEFAULT_CONDITIONS)

    if args.dry_run:
        generate_fn = make_dry_run_generate_fn(questions)
        ollama_info_fn = lambda: {"version": "dry-run-simulated", "models": {}}
    else:
        generate_fn = make_http_generate_fn(args.api_url, timeout=args.timeout)
        ollama_info_fn = lambda: collect_ollama_metadata(args.api_url)

    summary = execute_benchmark(
        questions=questions,
        conditions=conditions,
        seeds=seeds,
        out_dir=args.out,
        generate_fn=generate_fn,
        ollama_info_fn=ollama_info_fn,
        dry_run=args.dry_run,
        api_url=args.api_url,
    )
    mode_label = "DRY-RUN SIMULADO" if args.dry_run else "OLLAMA LOCAL"
    print(
        f"[{mode_label}] Benchmark finalizado: {summary['trial_count']} ensayos guardados en {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
