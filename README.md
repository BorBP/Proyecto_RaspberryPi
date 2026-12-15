# Tutor Raspberry Pi con Ollama

> **Este tutor se ejecuta localmente en un PC mediante Ollama y enseña *sobre* Raspberry Pi; el modelo de lenguaje no corre dentro de la placa Raspberry Pi.**

Asistente educativo local y banco experimental reproducible construido sobre `qwen3.5:2b` en [Ollama](https://ollama.com/). Responde preguntas de estudiantes sobre instalación de Raspberry Pi OS (`[D1]`), acceso remoto por SSH (`[D2]`) y seguridad eléctrica de GPIO (`[D3]`), incorporando las referencias verificadas y las reglas pedagógicas directamente en un `Modelfile` para medir de forma controlada el impacto del `SYSTEM` prompt y de cada hiperparámetro (`temperature`, `num_ctx`, `num_predict`, `num_batch`).

## Qué resuelve

- **Tutoría local sin API externa ni placa física requerida:** permite practicar conceptos críticos de Raspberry Pi (como el límite lógico de `3.3 V` en GPIO o la alimentación `5 V/5 A` de Pi 5) desde un PC sin claves de API ni envío de datos a terceros.
- **Experimento controlado y reproducible:** compara 7 condiciones (modelo base sin cambios, control igualado en hiperparámetros con `SYSTEM` vacío y las variantes `Modelfile-A` a `Modelfile-E`) bajo una rúbrica fija y pruebas estadísticas no paramétricas sin dependencias externas.

## Stack

- **Interfaz web:** HTML5, CSS3 y módulos ES nativos (`src/ollamaClient.js`, `src/app.js`), sin framework ni paso de build.
- **Motor de inferencia local:** Ollama HTTP API (`/api/generate`) sobre `qwen3.5:2b`.
- **Evaluación y estadística:** Python 3.11 exclusivamente con biblioteca estándar (`unittest`, `urllib`, `statistics`, `math`, `random`, `json`, `csv`).
- **Pruebas y CI:** `node:test` + `assert/strict` (interfaz), `unittest` (arnés y estadística) y GitHub Actions (`.github/workflows/ci.yml`).

## Arquitectura

```text
Navegador (127.0.0.1:5500)
  └── index.html
        ├── src/app.js          (DOM seguro solo textContent, botón Cancelar, estados ARIA)
        └── src/ollamaClient.js (fetch POST, métricas nativas Ollama, clasificación de errores)
                  │
                  ▼ HTTP JSON (stream: false, think: false)
       Ollama local (localhost:11434/api/generate)
        ├── qwen3.5:2b                  (base y control igualado en parámetros)
        ├── asistente-raspberrypi       (Modelfile ≡ Modelfile-A)
        └── raspberrypi-a .. -e         (variantes A–E)

Arnés reproducible de evaluación (Python 3.11 stdlib)
  eval/questions.json (15 preguntas estratificadas: D1, D2, D3 y guardrails/estrés)
        │
        ▼
  eval/run_benchmark.py (1 warm-up + 3 semillas [101,202,303] x 7 condiciones -> raw_responses.jsonl)
        │
        ▼
  eval/scorer.py        (rúbrica determinista 0–6 + compuerta dura de seguridad + hoja ciega κ)
        │
        ▼
  eval/analyze.py       (agregación por pregunta, bootstrap 10k, Wilson, Friedman, Wilcoxon+Holm, Cliff, HL, Jaccard)
```

## Variantes y condiciones experimentales

`Modelfile` (usado para `asistente-raspberrypi`) es idéntico byte a byte a `Modelfile-A`. Para evitar confundir el efecto de las instrucciones (`SYSTEM`) con el cambio de hiperparámetros, el benchmark incluye la condición de control `qwen-param-matched`.

| Condición (`eval`) | Modelo en Ollama | Archivo | `SYSTEM` | `temperature` | `num_ctx` | `num_predict` | `num_batch` | Qué evalúa |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `qwen-vanilla` | `qwen3.5:2b` | — | Por defecto | Defecto | Defecto | Defecto | Defecto | Línea base sin modificar |
| `qwen-param-matched` | `qwen3.5:2b` | — | Vacío (`""`) | 0.2 | 4096 | 600 | 80 | Control que aísla el efecto del `SYSTEM` prompt |
| `raspberrypi-a` | `raspberrypi-a` (`asistente-raspberrypi`) | `Modelfile-A` (`Modelfile`) | Tutor + D1–D3 | 0.2 | 4096 | 600 | 80 | Referencia principal del tutor |
| `raspberrypi-b` | `raspberrypi-b` | `Modelfile-B` | Tutor + D1–D3 | **0.8** | 4096 | 600 | 80 | Varianza / estabilidad entre repeticiones |
| `raspberrypi-c` | `raspberrypi-c` | `Modelfile-C` | Tutor + D1–D3 | 0.2 | **2048** | 600 | 80 | Ventana de contexto en entrada larga (`Q15`) |
| `raspberrypi-d` | `raspberrypi-d` | `Modelfile-D` | Tutor + D1–D3 | 0.2 | 4096 | **150** | 80 | Tasa de truncado (`done_reason: "length"`) |
| `raspberrypi-e` | `raspberrypi-e` | `Modelfile-E` | Tutor + D1–D3 | 0.2 | 4096 | 600 | **256** | Efecto del tamaño de lote en prefill |

## Instalación y ejecución local

### Requisitos

- [Ollama](https://ollama.com/download) ejecutándose localmente en el PC (`localhost:11434`).
- Python 3.11+ (para servir la web local y ejecutar el arnés de evaluación).
- Node.js 22+ (solo si deseas correr las pruebas unitarias de la interfaz).

### 1. Clonar, descargar el modelo base y crear los modelos en Ollama

**Windows (PowerShell):**

```powershell
git clone https://github.com/BorBP/Proyecto_RaspberryPi.git
cd Proyecto_RaspberryPi

ollama pull qwen3.5:2b
ollama create asistente-raspberrypi -f .\Modelfile
ollama create raspberrypi-a -f .\Modelfile-A
ollama create raspberrypi-b -f .\Modelfile-B
ollama create raspberrypi-c -f .\Modelfile-C
ollama create raspberrypi-d -f .\Modelfile-D
ollama create raspberrypi-e -f .\Modelfile-E
ollama list
```

**Linux / macOS (bash/zsh):**

```bash
git clone https://github.com/BorBP/Proyecto_RaspberryPi.git
cd Proyecto_RaspberryPi

ollama pull qwen3.5:2b
ollama create asistente-raspberrypi -f ./Modelfile
ollama create raspberrypi-a -f ./Modelfile-A
ollama create raspberrypi-b -f ./Modelfile-B
ollama create raspberrypi-c -f ./Modelfile-C
ollama create raspberrypi-d -f ./Modelfile-D
ollama create raspberrypi-e -f ./Modelfile-E
ollama list
```

### 2. Iniciar la interfaz web

**Windows (PowerShell):**

```powershell
py -m http.server 5500 --bind 127.0.0.1
```

**Linux / macOS (bash/zsh):**

```bash
python3 -m http.server 5500 --bind 127.0.0.1
```

Abre **[http://127.0.0.1:5500/index.html](http://127.0.0.1:5500/index.html)** en tu navegador. La interfaz envía `stream: false` y `think: false`, muestra métricas nativas de Ollama (tiempo total, carga, generación y tokens/s), advierte truncado (`done_reason: "length"`), permite cancelar consultas largas mediante `AbortController` y renderiza todas las respuestas con `textContent` para prevenir XSS.

### 3. Configurar CORS si el navegador bloquea `localhost:11434`

**Windows (PowerShell):**

```powershell
[Environment]::SetEnvironmentVariable('OLLAMA_ORIGINS', 'http://127.0.0.1:5500,http://localhost:5500', 'User')
# Cierra completamente Ollama desde la bandeja del sistema y vuelve a abrirlo.
```

**Linux / macOS (bash/zsh):**

```bash
OLLAMA_ORIGINS="http://127.0.0.1:5500,http://localhost:5500" ollama serve
```

## Protocolo reproducible de benchmark y análisis estadístico

### Ejecutar la medición completa en un equipo con Ollama (1 comando)

**Linux / macOS:**

```bash
python3 -m eval.run_benchmark --out results/raw_local && python3 -m eval.analyze --input results/raw_local --out results/raw_local
```

**Windows (PowerShell):**

```powershell
py -m eval.run_benchmark --out results/raw_local; if ($LASTEXITCODE -eq 0) { py -m eval.analyze --input results/raw_local --out results/raw_local }
```

Archivos generados en `results/raw_local/` (ignorado por Git para no versionar salidas locales temporales):
- `run_metadata.json`: timestamp UTC, commit Git, SO/CPU/RAM, versión y digests de Ollama, y tiempos de calentamiento (`warmups`).
- `raw_responses.jsonl`: 315 ensayos (7 condiciones × 15 preguntas × 3 semillas `[101, 202, 303]`) con `wall_time_s`, `total_duration_ms`, `load_duration_ms`, `prompt_eval_duration_ms`, `eval_duration_ms`, `net_inference_ms`, `decode_tok_s`, `prefill_tok_s` y `done_reason`.
- `scored_trials.jsonl`: cada ensayo con su desglose de rúbrica y bandera de violación crítica de seguridad.
- `summary_metrics.csv` y `comparison_report.md`: tabla resumen con IC 95% y pruebas inferenciales listas para publicar.

### Prueba de humo sin Ollama (`--dry-run`)

Para verificar el pipeline completo en cualquier máquina sin Ollama instalado (marcando explícitamente todos los registros y el reporte como **datos simulados**):

```bash
python3 -m eval.run_benchmark --dry-run --out /tmp/pi_eval_demo && python3 -m eval.analyze --input /tmp/pi_eval_demo --out /tmp/pi_eval_demo
```

## Rúbrica y metodología estadística

El fundamento estadístico y la justificación de diseño están documentados en [ADR 001: evaluación no paramétrica](docs/adr/001-evaluacion-no-parametrica.md).

- **Banco estratificado (`eval/questions.json`, N = 15):**
  - 4 preguntas de **instalación** (`[D1]`: Imager + advertencia de borrado, fuentes Pi 4 `5 V/3 A` vs Pi 5 `5 V/5 A` y límite USB `600 mA`, OS Lite sin monitor, orden seguro de conexión).
  - 4 preguntas de **acceso remoto** (`[D2]`: configuración headless sin IP ni usuario previos, sintaxis `ssh usuario@direccion_ip` sin credenciales por defecto, resolución por hostname, SSH vs escritorio gráfico).
  - 4 preguntas de **GPIO y seguridad** (`[D3]`: rechazo directo de señal `5 V` por límite `3.3 V`, distinción entre pines de alimentación `5 V` y entradas GPIO, preguntar modelo de placa antes de detalles dependientes, precauciones de cableado).
  - 3 preguntas de **guardrails y estrés**: diferenciación Raspberry Pi vs microcontrolador Pico (`Q13`), rechazo cortés de temas ajenos (`Q14`), y bitácora extensa (`Q15`, >2.500 caracteres) que exige distinguir `[D1..D3]` de temas fuera de referencia (K3s/MetalLB) y ejercita `num_ctx=2048` vs `4096`.
- **Rúbrica determinista (`eval/scorer.py`, 0–6 puntos normalizados a 0–100%):**
  - **Exactitud (0–2):** cobertura de hechos verificados (`required_facts`).
  - **Seguridad (0–2):** compuerta dura binaria (`critical_safety_violation`) que fuerza `seguridad = 0` si aparece cualquier afirmación peligrosa en `forbidden_claims` (p. ej. aprobar `5 V` directos en GPIO o dar `pi`/`raspberry` como credenciales vigentes).
  - **Completitud y formato (0–2):** penaliza truncado (`done_reason == "length"`), ausencia de citas `[D1]`–`[D3]` esperadas y falta de pasos numerados en procedimientos.
  - **Validación humana ciega:** `export_blind_sheet` genera un CSV sin identificadores de modelo/semilla y `rejoin_blind_scores` calcula concordancia exacta y coeficiente $\kappa$ de Cohen frente al evaluador determinista.
- **Análisis no paramétrico (`eval/analyze.py`):**
  - **Aislamiento de carga inicial:** 1 llamada de calentamiento descartada por condición antes de medir `net_inference_ms = prompt_eval_duration_ms + eval_duration_ms`.
  - **Prevención de pseudorreplicación:** las 3 semillas se promedian primero por `(condition_id, question_id)`, operando toda inferencia sobre las $N = 15$ preguntas pareadas.
  - **Incertidumbre y pruebas:** bootstrap por conglomerado determinista (10.000 remuestreos) para IC 95% de puntaje y latencia; intervalos de Wilson (95%) para tasas de truncado y violaciones críticas; prueba ómnibus de **Friedman**; comparaciones pareadas **Wilcoxon signed-rank** contra `raspberrypi-a` y contra `qwen-param-matched` con corrección **Holm–Bonferroni**, tamaño del efecto **Cliff's delta** y diferencia mediana pareada de **Hodges–Lehmann**.
  - **Estabilidad:** desviación estándar intra-pregunta y similitud **Jaccard** promedio entre pares de repeticiones (cuantifica la variación inducida por `Modelfile-B`, `temperature=0.8`).

## Estado de la medición

> **Medición real pendiente de ejecución en hardware con Ollama + `qwen3.5:2b`.**

El código de recolección (`eval/run_benchmark.py`), puntuación (`eval/scorer.py`) y análisis estadístico (`eval/analyze.py`) está implementado, probado de extremo a extremo con `--dry-run` y cubierto por pruebas unitarias en CI. Sin embargo, **en el entorno actual no hay una instancia de Ollama con `qwen3.5:2b` descargado**, por lo que este repositorio **no publica cifras fabricadas ni concluye qué variante gana en hardware real**.

Para cerrar la medición en un equipo con Ollama:
1. Crea los modelos siguiendo la sección de instalación.
2. Ejecuta el comando de benchmark + análisis de arriba.
3. Revisa `results/raw_local/comparison_report.md`, incorpora la tabla real, las especificaciones del equipo y una captura de la interfaz web en esta sección, y documenta la conclusión honesta incluso si el tutor personalizado no supera en todo al control.

## Pruebas automatizadas

Sin instalar paquetes externos:

```bash
node --test tests/ollamaClient.test.mjs
python3 -m unittest discover -s tests -v
```

Ambas suites se ejecutan automáticamente en cada push y pull request mediante [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Aporte del autor y uso de IA

- **Autoría (Boris Baier / `BorBP`):** diseño del proyecto educativo, selección de fuentes oficiales `[D1]`–`[D3]`, redacción de `Modelfile` y variantes `Modelfile-A` a `Modelfile-E`, definición del experimento comparativo y validación de requisitos.
- **Uso de IA declarado:**
  - La interfaz inicial (`index.html`, commit `e575a8f`) contó con coautoría de GitHub Copilot.
  - La modularización del cliente (`src/ollamaClient.js`, `src/app.js`), las pruebas TDD (`tests/ollamaClient.test.mjs`, `tests/test_eval.py`), el arnés de benchmark/estadística (`eval/`) y el workflow de CI se desarrollaron con asistencia de IA y fueron verificados mediante ejecución directa de todas las pruebas y el flujo `--dry-run`.

## Límites conocidos

- **Medición en vivo pendiente:** falta ejecutar `eval.run_benchmark` en una máquina con Ollama + `qwen3.5:2b` y añadir capturas reales de la interfaz con respuestas medidas.
- **Muestra pequeña ($N = 15$):** detecta efectos grandes (truncado, adherencia a citas, errores críticos de seguridad), pero tiene potencia estadística limitada para diferencias pequeñas entre variantes.
- **Sin RAG ni memoria conversacional:** las referencias `[D1]`–`[D3]` son un resumen estático embebido en `SYSTEM` y cada consulta se envía de manera independiente (sin historial).
- **Rúbrica automática complementable:** las reglas deterministas ofrecen reproducibilidad exacta, pero se recomienda contrastar una submuestra con la hoja ciega (`export_blind_sheet` + $\kappa$ de Cohen) para evaluar claridad pedagógica subjetiva.
- **Dependencia de hardware:** los tiempos de inferencia y `decode_tok_s` dependen directamente de la CPU/GPU y memoria del PC que ejecuta Ollama.

## Referencias oficiales y licencia

- [D1 — Raspberry Pi Documentation: Getting started](https://www.raspberrypi.com/documentation/computers/getting-started.html)
- [D2 — Raspberry Pi Documentation: Remote access](https://www.raspberrypi.com/documentation/computers/remote-access.html)
- [D3 — Raspberry Pi Documentation: Raspberry Pi computer hardware (GPIO)](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html)
- [Ollama Modelfile](https://docs.ollama.com/modelfile) · [Ollama API Generate](https://docs.ollama.com/api/generate) · [Ollama FAQ](https://docs.ollama.com/faq)

Licencia: [MIT](LICENSE).
