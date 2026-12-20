# Tutor Raspberry Pi con Ollama

Asistente educativo local sobre instalación, SSH y GPIO. Ollama se ejecuta en el PC; Raspberry Pi es la temática. Esta revisión utiliza `qwen3.5:9b` como base de todas las variantes y del tutor final. En el equipo del proyecto ya existía como `qwen3.5:latest` y se creó el alias `qwen3.5:9b` sin descargar de nuevo los pesos.

El modelo de 9B se seleccionó tras observar errores de instalación en 2B y respuestas más precisas en las pruebas de 9B, a costa de más memoria y tiempo de respuesta. La configuración no es universalmente óptima: las observaciones y la selección final deben sustentarse en [los resultados reales](RESULTADOS_REALES.md).

## Configuración actual

| Modelo | temperature | num_ctx | num_predict | num_batch |
| --- | ---: | ---: | ---: | ---: |
| `raspberrypi-a` | 0.7 | 4096 | 512 | 128 |
| `raspberrypi-b` | 1.1 | 4096 | 512 | 128 |
| `raspberrypi-c` | 0.7 | 2048 | 512 | 128 |
| `raspberrypi-d` | 0.7 | 4096 | 96 | 128 |
| `raspberrypi-e` | 0.7 | 4096 | 512 | 512 |

Todos usan el mismo `SYSTEM` y las constantes `seed 42`, `top_p 0.8`, `top_k 20`, `presence_penalty 1.5`, `repeat_penalty 1.0` y `min_p 0`. `Modelfile` define el tutor final; confirma sus valores con `ollama show --parameters asistente-raspberrypi`.

La personalización reúne instrucciones y referencias D1/D2/D3 en el mensaje de sistema. No entrena nuevos pesos ni implementa búsqueda automática de documentos.

## Instalar en Windows

1. Instala y abre [Ollama](https://ollama.com/download/windows). Instala Python 3 para servir la web y Git si vas a clonar el repositorio.
2. Abre PowerShell en la carpeta que contiene este README, `index.html` y los Modelfiles.
3. En otro PC descarga el modelo base y crea las configuraciones:

```powershell
ollama pull qwen3.5:9b
ollama create raspberrypi-a -f .\Modelfile-A
ollama create raspberrypi-b -f .\Modelfile-B
ollama create raspberrypi-c -f .\Modelfile-C
ollama create raspberrypi-d -f .\Modelfile-D
ollama create raspberrypi-e -f .\Modelfile-E
ollama create asistente-raspberrypi -f .\Modelfile
ollama list
ollama run asistente-raspberrypi
```

Escribe `/bye` para salir del chat de terminal. Si Ollama no está abierto como aplicación, ejecuta `ollama serve` y deja esa terminal abierta; no inicies un segundo servidor si ya hay uno funcionando.

## Abrir la web

Desde la carpeta del proyecto, en otra terminal:

```powershell
py -m http.server 5500 --bind 127.0.0.1
```

Si `py` no existe, usa `python -m http.server 5500 --bind 127.0.0.1`. Visita **http://127.0.0.1:5500/index.html**. El puerto 5500 sirve la interfaz; `localhost:11434` corresponde a Ollama.

La web permite cargar seis preguntas preparadas, pegar texto multilínea, fijar una semilla y exportar evidencia JSON. Cada mensaje conserva nombre, tiempo total y métricas disponibles. El tiempo total incluye carga; para rendimiento de entrada revisa `prompt_eval_duration`. El aviso inferior aparece cuando Ollama devuelve `done_reason: "length"`.

Las consultas son independientes y usan `think: false`. Limpiar oculta los mensajes pero conserva la evidencia de la sesión para exportarla; recargar la página pierde la sesión. Para comparar con el original selecciona **Qwen original (`qwen3.5:9b`)**, la misma base de los modelos personalizados. La web aplica al original los parámetros de A para aislar el efecto de SYSTEM; esto no modifica los pesos ni la configuración guardada del modelo base.

Las preguntas de contexto usan el mismo esquema JSON de dos campos en ambos modelos. El esquema controla la forma de la salida, no fija los valores correctos.

## Si aparece un error CORS

```powershell
[Environment]::SetEnvironmentVariable('OLLAMA_ORIGINS', 'http://127.0.0.1:5500,http://localhost:5500', 'User')
```

Cierra completamente Ollama desde la bandeja y vuelve a abrirlo. Si usas `ollama serve`, abre una terminal nueva antes de iniciarlo otra vez. Recarga la web. Si utilizas otro puerto, añade su origen completo. Para comprobar conexión ejecuta `Invoke-RestMethod http://localhost:11434/`; para modelos faltantes revisa `ollama list` y su comando `create`.

## Repetir la demostración

Sigue [la guía de grabación de la parte 3](GUIA_GRABACION.md). La casilla **Medición sin caché entre consultas** envía `keep_alive: 0`, que descarga el modelo al terminar. Antes de las muestras medidas realiza una consulta con esa casilla para descargar cualquier runner ya cargado. El tiempo global incluirá carga; compara por separado el procesamiento de entrada.

Al modificar un Modelfile vuelve a ejecutar su comando `ollama create`. El guion y PowerPoint anteriores describen la versión de 2B y sus parámetros antiguos: actualiza el modelo base, la tabla de variantes y las conclusiones antes de grabar.

## Referencias

- [D1 — Getting started](https://www.raspberrypi.com/documentation/computers/getting-started.html)
- [D2 — Remote access](https://www.raspberrypi.com/documentation/computers/remote-access.html)
- [D3 — Hardware y GPIO](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html)
- [Ollama Modelfile](https://docs.ollama.com/modelfile), [API Generate](https://docs.ollama.com/api/generate) y [variables de entorno](https://docs.ollama.com/faq).

## Medición automatizada reproducible

```powershell
py medir_variantes.py --grupo lote --repeticiones 3
```

El script usa solo la biblioteca estándar de Python, descarga el runner antes de cada muestra y guarda entradas, respuestas y métricas en `evidencia/`. Para lote limita la salida a 32 tokens en ambos modelos para reducir el coste de generación; compara el procesamiento de entrada. También admite `calidad`, `temperatura`, `contexto`, `salida` y `todos`. Los ensayos con 9B pueden tardar varios minutos.
