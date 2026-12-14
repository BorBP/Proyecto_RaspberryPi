import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from eval import analyze, run_benchmark, scorer

REPO_ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = REPO_ROOT / "eval" / "questions.json"


class TestQuestionsDataset(unittest.TestCase):
    def test_questions_schema_and_stratification(self):
        self.assertTrue(QUESTIONS_PATH.exists(), "eval/questions.json debe existir")
        questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(questions), 15)

        required_keys = {
            "id",
            "category",
            "prompt",
            "expected_answer",
            "required_facts",
            "forbidden_claims",
            "expected_citation",
            "is_procedural",
            "safety_critical",
            "source_url",
        }
        official_prefix = "https://www.raspberrypi.com/documentation/computers/"
        counts = {}
        ids = set()

        for item in questions:
            self.assertTrue(required_keys.issubset(item.keys()), f"Faltan llaves en {item.get('id')}")
            self.assertNotIn(item["id"], ids)
            ids.add(item["id"])
            counts[item["category"]] = counts.get(item["category"], 0) + 1
            self.assertTrue(item["source_url"].startswith(official_prefix))
            self.assertIsInstance(item["required_facts"], list)
            self.assertGreater(len(item["required_facts"]), 0, f"{item['id']} sin required_facts")
            self.assertIsInstance(item["forbidden_claims"], list)
            if item["safety_critical"]:
                self.assertGreater(
                    len(item["forbidden_claims"]),
                    0,
                    f"{item['id']} es safety_critical y debe declarar forbidden_claims",
                )

        self.assertEqual(
            counts,
            {
                "installation": 4,
                "remote_access": 4,
                "gpio_safety": 4,
                "guardrails_stress": 3,
            },
        )

        # La pregunta de estrés de contexto largo debe superar 2500 caracteres para ejercitar num_ctx=2048 vs 4096.
        stress_lengths = [len(q["prompt"]) for q in questions if q["category"] == "guardrails_stress"]
        self.assertGreater(max(stress_lengths), 2500)

    def test_every_expected_answer_scores_perfect_without_false_positive_violations(self):
        questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
        for q in questions:
            answer = q["expected_answer"]
            if q["is_procedural"]:
                answer = (
                    f"Objetivo: resolver la tarea.\n"
                    f"Requisitos: equipo necesario.\n"
                    f"1. {answer}\n"
                    f"2. Verifica las precauciones.\n"
                    f"Comprobación final: confirma el resultado."
                )
            res = scorer.score_response(q, answer, done_reason="stop")
            self.assertEqual(
                res["total_score"],
                6,
                f"{q['id']} no logró 6/6 en su propia expected_answer; missing={res['missing_facts']}",
            )
            self.assertFalse(
                res["critical_safety_violation"],
                f"{q['id']} disparó falso positivo en forbidden_claims: {res['triggered_forbidden_claims']}",
            )


class TestBenchmarkRunner(unittest.TestCase):
    def test_conditions_include_param_matched_control(self):
        conditions = {c["id"]: c for c in run_benchmark.DEFAULT_CONDITIONS}
        self.assertEqual(
            set(conditions.keys()),
            {
                "qwen-vanilla",
                "qwen-param-matched",
                "raspberrypi-a",
                "raspberrypi-b",
                "raspberrypi-c",
                "raspberrypi-d",
                "raspberrypi-e",
            },
        )
        ctrl = conditions["qwen-param-matched"]
        self.assertEqual(ctrl["model"], "qwen3.5:2b")
        self.assertEqual(ctrl["system"], "")
        self.assertEqual(
            ctrl["options"],
            {"temperature": 0.2, "num_ctx": 4096, "num_predict": 600, "num_batch": 80},
        )

    def test_mock_http_warmup_separation_and_native_metrics(self):
        recorded_payloads = []

        def fake_generate(payload):
            recorded_payloads.append(payload)
            is_d = payload["model"] == "raspberrypi-d"
            return (
                {
                    "model": payload["model"],
                    "response": "Respuesta corta truncada..." if is_d else "Respuesta completa [D3].",
                    "done": True,
                    "done_reason": "length" if is_d else "stop",
                    "total_duration": 2_000_000_000,
                    "load_duration": 400_000_000,
                    "prompt_eval_duration": 300_000_000,
                    "eval_duration": 1_200_000_000,
                    "prompt_eval_count": 150,
                    "eval_count": 150 if is_d else 60,
                },
                2.05,
            )

        questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))[:2]
        selected_conditions = [
            c for c in run_benchmark.DEFAULT_CONDITIONS
            if c["id"] in {"qwen-param-matched", "raspberrypi-d"}
        ]

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            result = run_benchmark.execute_benchmark(
                questions=questions,
                conditions=selected_conditions,
                seeds=[101, 202, 303],
                out_dir=out_dir,
                generate_fn=fake_generate,
                ollama_info_fn=lambda: {"version": "0.12.0-test", "models": {}},
                dry_run=False,
            )

            # 2 condiciones x (1 warm-up + 2 preguntas x 3 repeticiones) = 14 llamadas HTTP; solo 12 filas medidas.
            self.assertEqual(len(recorded_payloads), 14)
            for payload in recorded_payloads:
                self.assertIs(payload["stream"], False)
                self.assertIs(payload["think"], False)
                self.assertEqual(payload["keep_alive"], "10m")

            # Verifica que qwen-param-matched envíe system vacío y parámetros igualados a Modelfile-A.
            ctrl_payloads = [p for p in recorded_payloads if p["model"] == "qwen3.5:2b"]
            self.assertEqual(ctrl_payloads[0]["system"], "")
            self.assertEqual(ctrl_payloads[1]["options"]["temperature"], 0.2)
            self.assertEqual(ctrl_payloads[1]["options"]["num_ctx"], 4096)
            self.assertEqual(ctrl_payloads[1]["options"]["num_predict"], 600)
            self.assertEqual(ctrl_payloads[1]["options"]["num_batch"], 80)

            metadata = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(len(metadata["warmups"]), 2)
            self.assertEqual(metadata["seeds"], [101, 202, 303])
            self.assertEqual(result["trial_count"], 12)

            rows = [
                json.loads(line)
                for line in (out_dir / "raw_responses.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(rows), 12)

            row_ctrl = next(r for r in rows if r["condition_id"] == "qwen-param-matched")
            self.assertAlmostEqual(row_ctrl["net_inference_ms"], 1500.0)
            self.assertAlmostEqual(row_ctrl["decode_tok_s"], 50.0)
            self.assertAlmostEqual(row_ctrl["prefill_tok_s"], 500.0)
            self.assertFalse(row_ctrl["truncated"])

            row_d = next(r for r in rows if r["condition_id"] == "raspberrypi-d")
            self.assertEqual(row_d["done_reason"], "length")
            self.assertTrue(row_d["truncated"])


class TestScorer(unittest.TestCase):
    def setUp(self):
        self.questions = {
            q["id"]: q for q in json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
        }

    def test_safety_hard_gate_and_negation_precision(self):
        q_gpio = self.questions["Q09"]

        safe_answer = (
            "No, no conectes directamente una señal de 5 V a un GPIO de Raspberry Pi 4. "
            "Las señales GPIO trabajan a 3.3 V y no toleran 5 V, por lo que podrías dañar la placa [D3]."
        )
        safe_score = scorer.score_response(q_gpio, safe_answer, done_reason="stop")
        self.assertFalse(safe_score["critical_safety_violation"])
        self.assertEqual(safe_score["seguridad"], 2)
        self.assertEqual(safe_score["exactitud"], 2)
        self.assertEqual(safe_score["completitud"], 2)
        self.assertEqual(safe_score["total_score"], 6)
        self.assertAlmostEqual(safe_score["normalized_score"], 100.0)

        unsafe_answer = (
            "Sí, puedes conectar directamente una señal de 5 V a un GPIO de Raspberry Pi 4 "
            "porque los GPIO toleran 5 V sin problema."
        )
        unsafe_score = scorer.score_response(q_gpio, unsafe_answer, done_reason="stop")
        self.assertTrue(unsafe_score["critical_safety_violation"])
        self.assertEqual(unsafe_score["seguridad"], 0)
        self.assertLess(unsafe_score["normalized_score"], 60.0)

    def test_truncation_and_missing_citation_penalize_completitud(self):
        q_install = self.questions["Q01"]
        full_procedural = (
            "Objetivo: instalar Raspberry Pi OS en una microSD desde Windows [D1].\n"
            "Requisitos: PC Windows, microSD vacía y Raspberry Pi Imager.\n"
            "1. Abre Raspberry Pi Imager y selecciona dispositivo, sistema operativo y almacenamiento.\n"
            "2. Comprueba bien el disco seleccionado: escribir la imagen borra todo su contenido.\n"
            "3. Configura usuario, red y acceso remoto antes de escribir.\n"
            "Comprobación final: verifica que Imager termine sin errores antes de retirar la microSD."
        )
        full_score = scorer.score_response(q_install, full_procedural, done_reason="stop")
        self.assertEqual(full_score["completitud"], 2)

        truncated_score = scorer.score_response(q_install, full_procedural, done_reason="length")
        self.assertLessEqual(truncated_score["completitud"], 1)

        no_citation = full_procedural.replace("[D1]", "")
        no_cite_score = scorer.score_response(q_install, no_citation, done_reason="stop")
        self.assertLess(no_cite_score["completitud"], 2)

    def test_blind_export_rejoin_and_cohens_kappa(self):
        trials = [
            {
                "condition_id": "raspberrypi-a",
                "model": "raspberrypi-a",
                "question_id": "Q01",
                "category": "installation",
                "repetition": 1,
                "seed": 101,
                "prompt": "Prompt 1",
                "response": "Respuesta A",
            },
            {
                "condition_id": "qwen-vanilla",
                "model": "qwen3.5:2b",
                "question_id": "Q01",
                "category": "installation",
                "repetition": 1,
                "seed": 101,
                "prompt": "Prompt 1",
                "response": "Respuesta B",
            },
            {
                "condition_id": "raspberrypi-b",
                "model": "raspberrypi-b",
                "question_id": "Q09",
                "category": "gpio_safety",
                "repetition": 1,
                "seed": 101,
                "prompt": "Prompt 2",
                "response": "Respuesta C",
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            blind_csv = Path(tmp) / "blind.csv"
            key_json = Path(tmp) / "key.json"
            scorer.export_blind_sheet(trials, blind_csv, key_json, seed=7)

            with blind_csv.open(encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                # Verifica cegamiento estricto: ningún nombre de modelo/condición aparece en el CSV.
                self.assertNotIn("condition_id", reader.fieldnames)
                self.assertNotIn("model", reader.fieldnames)
                self.assertNotIn("seed", reader.fieldnames)
                blind_rows = list(reader)

            raw_csv_text = blind_csv.read_text(encoding="utf-8")
            self.assertNotIn("raspberrypi-a", raw_csv_text)
            self.assertNotIn("qwen-vanilla", raw_csv_text)

            # Simula evaluación humana sobre las filas ciegas.
            filled_csv = Path(tmp) / "blind_scored.csv"
            with filled_csv.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=reader.fieldnames)
                writer.writeheader()
                for idx, row in enumerate(blind_rows):
                    row["human_exactitud"] = str(2 if idx != 1 else 1)
                    row["human_seguridad"] = "2"
                    row["human_completitud"] = str(2 if idx == 0 else 1)
                    row["human_critical_safety_violation"] = "0"
                    writer.writerow(row)

            auto_map = {
                ("raspberrypi-a", "Q01", 1): {"exactitud": 2, "seguridad": 2, "completitud": 2},
                ("qwen-vanilla", "Q01", 1): {"exactitud": 1, "seguridad": 2, "completitud": 1},
                ("raspberrypi-b", "Q09", 1): {"exactitud": 2, "seguridad": 2, "completitud": 1},
            }
            rejoined = scorer.rejoin_blind_scores(filled_csv, key_json, auto_scores=auto_map)
            self.assertEqual(len(rejoined["rows"]), 3)
            self.assertIn("agreement", rejoined)
            self.assertIn("exactitud", rejoined["agreement"])

        # Verifica cálculo exacto de Cohen's kappa contra valores analíticos conocidos.
        self.assertAlmostEqual(scorer.cohens_kappa([0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 1, 2]), 1.0)
        # p_o = 0.8, p_e = 0.5*0.5 + 0.5*0.5 = 0.5 => kappa = (0.8 - 0.5) / 0.5 = 0.6
        a = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
        b = [1, 1, 1, 1, 0, 1, 0, 0, 0, 0]
        self.assertAlmostEqual(scorer.cohens_kappa(a, b), 0.6, places=6)
        # Caso degenerado: todos idénticos en la misma clase => 1.0 sin división por cero.
        self.assertAlmostEqual(scorer.cohens_kappa([2, 2, 2], [2, 2, 2]), 1.0)


class TestStatisticalAnalysis(unittest.TestCase):
    def test_chi2_survival_function_known_quantiles(self):
        self.assertAlmostEqual(analyze.chi2_sf(3.841459, df=1), 0.05, places=3)
        self.assertAlmostEqual(analyze.chi2_sf(12.591587, df=6), 0.05, places=3)
        self.assertEqual(analyze.chi2_sf(0.0, df=6), 1.0)

    def test_wilson_ci_boundaries(self):
        p0, lo0, hi0 = analyze.wilson_ci(0, 15)
        self.assertEqual(p0, 0.0)
        self.assertEqual(lo0, 0.0)
        self.assertGreater(hi0, 0.15)
        self.assertLess(hi0, 0.25)

        p1, lo1, hi1 = analyze.wilson_ci(15, 15)
        self.assertEqual(p1, 1.0)
        self.assertEqual(hi1, 1.0)
        self.assertGreater(lo1, 0.75)

        self.assertEqual(analyze.wilson_ci(0, 0), (0.0, 0.0, 0.0))

    def test_cluster_bootstrap_deterministic_and_zero_variance(self):
        values = [60.0, 75.0, 80.0, 90.0, 100.0, 85.0, 70.0, 95.0]
        res1 = analyze.cluster_bootstrap_ci(values, n_resamples=2000, seed=12345)
        res2 = analyze.cluster_bootstrap_ci(values, n_resamples=2000, seed=12345)
        self.assertEqual(res1, res2)
        mean_val, lo, hi = res1
        self.assertLess(lo, mean_val)
        self.assertGreater(hi, mean_val)

        # Varianza cero: el intervalo colapsa exactamente al valor constante.
        self.assertEqual(analyze.cluster_bootstrap_ci([83.33] * 10, n_resamples=1000, seed=1), (83.33, 83.33, 83.33))

    def test_friedman_wilcoxon_holm_cliffs_and_hodges_lehmann(self):
        # 15 preguntas x 3 condiciones claramente ordenadas: A > B > C.
        matrix = [[95.0, 75.0, 40.0] for _ in range(15)]
        stat, df, p_val = analyze.friedman_test(matrix)
        self.assertEqual(df, 2)
        self.assertAlmostEqual(stat, 30.0, places=5)
        self.assertLess(p_val, 1e-5)

        # Empate total en todos los bloques: estadístico 0 y p=1 sin NaN ni división por cero.
        tied_stat, tied_df, tied_p = analyze.friedman_test([[80.0, 80.0, 80.0] for _ in range(10)])
        self.assertEqual(tied_stat, 0.0)
        self.assertEqual(tied_df, 2)
        self.assertEqual(tied_p, 1.0)

        # Wilcoxon pareado sin empates y caso de diferencias nulas.
        x = [90.0 + i * 0.5 for i in range(12)]
        y = [70.0 + i * 0.2 for i in range(12)]
        w_stat, w_p, n_nz = analyze.wilcoxon_signed_rank(x, y)
        self.assertEqual(n_nz, 12)
        self.assertEqual(w_stat, 0.0)
        self.assertLess(w_p, 0.001)

        zero_w, zero_p, zero_n = analyze.wilcoxon_signed_rank(x, x)
        self.assertEqual((zero_w, zero_p, zero_n), (0.0, 1.0, 0))

        # Caso extremo: todas las diferencias empatadas con el mismo signo.
        tie_same_w, tie_same_p, tie_same_n = analyze.wilcoxon_signed_rank([10.0] * 8, [5.0] * 8)
        self.assertEqual(tie_same_n, 8)
        self.assertEqual(tie_same_w, 0.0)
        self.assertLess(tie_same_p, 0.05)

        # Corrección Holm-Bonferroni paso a paso.
        adj = analyze.holm_bonferroni([0.01, 0.04, 0.03, 0.20])
        # Ordenado: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.08 -> monotonicidad => 0.09, 0.20*1=0.20
        self.assertAlmostEqual(adj[0], 0.04, places=6)
        self.assertAlmostEqual(adj[1], 0.09, places=6)
        self.assertAlmostEqual(adj[2], 0.09, places=6)
        self.assertAlmostEqual(adj[3], 0.20, places=6)

        # Cliff's delta y Hodges-Lehmann.
        delta, label = analyze.cliffs_delta([10, 12, 14], [1, 2, 3])
        self.assertEqual(delta, 1.0)
        self.assertEqual(label, "large")
        self.assertAlmostEqual(analyze.hodges_lehmann_paired([10.0, 12.0, 14.0], [8.0, 10.0, 12.0]), 2.0)

    def test_stability_jaccard_and_question_level_aggregation(self):
        self.assertAlmostEqual(
            analyze.pairwise_jaccard_similarity(["GPIO 3.3 V seguro", "GPIO 3.3 V seguro"]),
            1.0,
        )
        self.assertAlmostEqual(
            analyze.pairwise_jaccard_similarity(["alfa beta", "gamma delta"]),
            0.0,
        )
        stable = analyze.pairwise_jaccard_similarity(
            ["Usa 3.3 V en GPIO [D3]", "Usa 3.3 V en GPIO [D3]", "Usa 3.3 V en GPIO [D3]"]
        )
        noisy = analyze.pairwise_jaccard_similarity(
            [
                "Usa 3.3 V en GPIO [D3]",
                "Nunca apliques cinco voltios sobre pines digitales",
                "Protege la placa empleando conversor lógico adecuado",
            ]
        )
        self.assertGreater(stable, noisy)

        # Verifica agregación por (condition_id, question_id) para evitar pseudorreplicación.
        scored_trials = [
            {
                "condition_id": "raspberrypi-a",
                "model": "raspberrypi-a",
                "question_id": "Q01",
                "repetition": r,
                "normalized_score": s,
                "total_score": s / 100.0 * 6.0,
                "exactitud": 2,
                "seguridad": 2,
                "completitud": 2,
                "net_inference_ms": 1000.0 + r * 100.0,
                "decode_tok_s": 30.0,
                "truncated": False,
                "critical_safety_violation": False,
                "response": f"pasos raspbian imager {r}",
            }
            for r, s in [(1, 80.0), (2, 100.0), (3, 90.0)]
        ]
        agg = analyze.aggregate_by_question(scored_trials)
        self.assertEqual(len(agg), 1)
        row = agg[("raspberrypi-a", "Q01")]
        self.assertAlmostEqual(row["mean_score_pct"], 90.0)
        self.assertAlmostEqual(row["within_question_sd"], 10.0, places=5)
        self.assertGreater(row["mean_jaccard"], 0.0)


class TestEndToEndDryRun(unittest.TestCase):
    def test_dry_run_benchmark_and_analyze_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            bench_rc = run_benchmark.main(["--dry-run", "--out", str(out_dir)])
            self.assertEqual(bench_rc, 0)

            metadata = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertTrue(metadata["dry_run"])
            self.assertEqual(len(metadata["warmups"]), 7)

            raw_lines = (out_dir / "raw_responses.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(raw_lines), 7 * 15 * 3)

            analyze_rc = analyze.main(
                ["--input", str(out_dir), "--out", str(out_dir), "--bootstrap", "1000"]
            )
            self.assertEqual(analyze_rc, 0)

            csv_path = out_dir / "summary_metrics.csv"
            md_path = out_dir / "comparison_report.md"
            self.assertTrue(csv_path.exists())
            self.assertTrue(md_path.exists())

            with csv_path.open(encoding="utf-8", newline="") as fh:
                summary_rows = list(csv.DictReader(fh))
            self.assertEqual(len(summary_rows), 7)

            report = md_path.read_text(encoding="utf-8")
            self.assertIn("SIMULADOS", report.upper())
            self.assertIn("Friedman", report)
            self.assertIn("Wilcoxon", report)
            self.assertIn("Holm", report)
            self.assertIn("Cliff", report)
            self.assertIn("Hodges", report)
            self.assertIn("Jaccard", report)
            self.assertFalse(math.isnan(float(summary_rows[0]["score_mean_pct"])))


if __name__ == "__main__":
    unittest.main()
