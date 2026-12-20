# Grabación silenciosa de la parte 3

Esta guía cubre únicamente la comparación de variantes ya creadas. Graba cuatro clips sin audio y añade después la narración. Usa captura de pantalla en OBS, silencia sus canales de audio y verifica con una grabación corta que se leen los nombres, respuestas y métricas. Abre http://127.0.0.1:5500/index.html.

Antes de cada clip limpia el chat, deja la semilla en **42** y carga las preguntas desde **Pregunta preparada para la comparación → Cargar pregunta**. No cambies el mensaje entre los modelos comparados. La pregunta de contexto es un caso simulado; no representa una placa configurada realmente. Conserva las respuestas incluso si son iguales o incorrectas.

## Clip 1 Temperatura A frente a B

1. Selecciona A y la pregunta **Actividades de redes**; pulsa **Cargar pregunta**.
2. Inicia OBS, envía y espera la respuesta. Muestra propuestas y tiempo.
3. Selecciona B, vuelve a cargar **Actividades de redes** y envía con la misma semilla 42.
4. Muestra ambas respuestas completas y detén la grabación.
5. Si quieres estudiar variación, repite por pares A/B con semillas 43 y 44; usa siempre la misma semilla dentro de cada par. Exporta la evidencia.

Explicación: cambia `temperature` de 0.7 a 1.1. Describe pertinencia, diversidad y coherencia observadas; una respuesta distinta no es automáticamente mejor. Las pruebas con una sola semilla son exploratorias.

## Clip 2 Salida A frente a D

1. Selecciona A y carga **Instalación y SSH**.
2. Inicia OBS, envía y muestra el principio, final y métricas de la respuesta.
3. Selecciona D, vuelve a cargar la misma pregunta y envía.
4. Muestra el final, cantidad de tokens y la nota de límite si aparece. Deja visible unos cinco segundos y detén OBS.

Explicación: cambia `num_predict` de 512 a 96. Compara si termina los ocho pasos y las precauciones. Lee `done_reason` de la evidencia: no afirmes truncamiento si no ocurrió. A también podría alcanzar su límite.

## Clip 3 Contexto A frente a C

1. Selecciona A y carga **Contexto corto del laboratorio**.
2. Inicia OBS, envía y muestra la respuesta. Repite la misma pregunta corta con C.
3. Ambos deben recuperar los valores `taller-rpi07` y `alumna07` en los campos JSON `hostname` y `usuario`; si alguno falla, conserva el fallo y no atribuyas todavía el problema al contexto.
4. Selecciona A, carga **Contexto largo del laboratorio** y envía el contenido completo.
5. Muestra respuesta y tokens de entrada. Repite exactamente la entrada larga con C.
6. Muestra ambas respuestas y métricas, exporta la evidencia y detén OBS.

Explicación: cambia `num_ctx` de 4096 a 2048. Ambos modelos reciben el mismo esquema JSON para controlar la forma, sin imponer los valores. La prueba corta es el control de lectura; la larga exige conservar datos anteriores. Usa [los resultados medidos](RESULTADOS_REALES.md) para describir lo ocurrido. Una respuesta incorrecta no prueba por sí sola truncamiento: comprueba tokens y registros del servidor. No prometas que A siempre acertará.

## Clip 4 Lote A frente a E

1. Activa **Medición sin caché entre consultas**. Envía una pregunta corta al modelo que estuviera cargado y espera a que termine; esta consulta previa descarga su runner y no se mide.
2. Limpia el chat e inicia OBS. Selecciona A, carga **Contexto largo del laboratorio** y envía.
3. Espera y muestra **Procesamiento de entrada**, tokens de entrada y carga.
4. Repite la misma entrada con E, conservando semilla 42 y la casilla activada.
5. Repite el par A/E dos veces más: deben quedar tres muestras medidas por variante. Exporta la evidencia y detén OBS.
6. Compara la mediana de `prompt_eval_duration` en segundos. Verifica que las entradas tengan la misma cantidad de tokens y, si la API lo informa, que no haya tokens cacheados en las muestras. Si la caché no puede descartarse, indícalo.

Explicación: cambia `num_batch` de 128 a 512. El tiempo total del navegador incluye carga y generación: no lo uses como única prueba del efecto del lote. Un lote mayor puede mejorar, empeorar o no cambiar el rendimiento en este equipo.

## Final de la parte 3

Muestra la tabla de parámetros y explica qué configuración eligieron, respaldada por las respuestas completas y [RESULTADOS_REALES.md](RESULTADOS_REALES.md). Exporta el JSON antes de recargar la página. Puedes recortar esperas durante la edición y marcarlas como «espera recortada»; conserva los mensajes y resultados reales. Actualiza la tabla y el modelo base del PowerPoint anterior para que coincidan con esta versión de 9B.

Para reproducir exactamente el benchmark de lote del informe, ejecuta `py medir_variantes.py --grupo lote --repeticiones 3`. Utiliza salida limitada a 32 tokens en ambos modelos. La demostración manual del navegador conserva los límites guardados de los modelos y puede tardar más al generar la respuesta.
