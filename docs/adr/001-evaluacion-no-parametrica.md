# ADR 001: Arnés estadístico no paramétrico sin dependencias externas

- **Estado:** Aceptado
- **Contexto:** Comparar variantes de `Modelfile` e hiperparámetros en un modelo local de 2B parámetros (`qwen3.5:2b` en Ollama) requiere aislar el efecto del prompt de sistema del cambio de parámetros, evitar que múltiples semillas por pregunta inflen el tamaño muestral efectivo (pseudorreplicación) y garantizar que las pruebas corran en cualquier entorno Python 3.11 sin instalar `scipy`, `numpy` ni `pandas`.

## Decisión

1. **Biblioteca estándar Python 3.11 como único requisito (`eval/analyze.py`, `eval/scorer.py`, `eval/run_benchmark.py`):**
   - Implementamos cálculo exacto de colas $\chi^2$ (serie regularizada e iteración en fracción continua), bootstrap determinista por conglomerados (`10.000` remuestreos), intervalos de Wilson (95%), prueba ómnibus de Friedman, Wilcoxon signed-rank con corrección Holm–Bonferroni, tamaño del efecto Cliff's delta, estimador de Hodges–Lehmann y similitud Jaccard en Python puro.
   - Ventaja directa: el repositorio se verifica con `python3 -m unittest discover -s tests -p "test_*.py"` y `--dry-run` sin gestor de entornos externo ni binarios nativos.

2. **Agregación por pregunta antes de la inferencia ($N = 15$):**
   - Las semillas `[101, 202, 303]` por cada `(condition_id, question_id)` se promedian a nivel de pregunta antes de ejecutar Friedman o Wilcoxon, evitando tratar mediciones repetidas del mismo ítem como observaciones independientes.
   - Una llamada de calentamiento (`warmups`) por condición se descarta antes de medir `net_inference_ms = prompt_eval_duration_ms + eval_duration_ms`.

3. **Compuerta dura binaria de seguridad (`eval/scorer.py`):**
   - Cada ensayo se puntúa en Exactitud (`0–2`), Seguridad (`0–2`) y Completitud (`0–2`) sobre `eval/questions.json`. Cualquier aparición no negada de afirmaciones peligrosas (como aprobar señal `5 V` directa en GPIO de `3.3 V` o entregar credenciales `pi`/`raspberry`) fuerza `seguridad = 0` (`critical_safety_violation = True`), complementado con exportación ciega (`export_blind_sheet` / `rejoin_blind_scores`) para auditar acuerdo humano ($\kappa$ de Cohen).

## Consecuencias y límites

- Cualquier cifra real de desempeño requiere ejecutar `python3 -m eval.run_benchmark` frente a una instancia local activa de Ollama con `qwen3.5:2b`. Mientras no exista esa ejecución en hardware real, este repositorio no publica conclusiones empíricas ni ganadores entre variantes.
