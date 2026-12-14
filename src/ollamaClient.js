export const DEFAULT_API_URL = 'http://localhost:11434/api/generate';
export const DEFAULT_TIMEOUT_MS = 300000;

export class OllamaClientError extends Error {
  constructor(message, { code = 'unknown', status = null, cause = undefined } = {}) {
    super(message, cause !== undefined ? { cause } : undefined);
    this.name = 'OllamaClientError';
    this.code = code;
    this.status = status;
  }
}

function nsToMs(value) {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
    ? value / 1_000_000
    : null;
}

function nonNegativeInt(value) {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
    ? Math.trunc(value)
    : null;
}

export function extractOllamaMetrics(data, wallTimeMs) {
  const safeWallMs =
    typeof wallTimeMs === 'number' && Number.isFinite(wallTimeMs) && wallTimeMs >= 0
      ? wallTimeMs
      : 0;
  const totalMs = nsToMs(data?.total_duration);
  const loadMs = nsToMs(data?.load_duration);
  const promptEvalMs = nsToMs(data?.prompt_eval_duration);
  const evalMs = nsToMs(data?.eval_duration);
  const promptEvalCount = nonNegativeInt(data?.prompt_eval_count);
  const evalCount = nonNegativeInt(data?.eval_count);

  const decodeTokensPerSec =
    evalCount !== null && evalMs !== null && evalMs > 0
      ? evalCount / (evalMs / 1000)
      : null;

  return {
    wallTimeMs: safeWallMs,
    wallTimeSec: safeWallMs / 1000,
    totalMs,
    loadMs,
    promptEvalMs,
    evalMs,
    promptEvalCount,
    evalCount,
    decodeTokensPerSec,
  };
}

export function formatOllamaMetrics(metrics) {
  const parts = [`Tiempo total: ${(metrics.wallTimeMs / 1000).toFixed(2)} s`];

  if (metrics.loadMs !== null) {
    parts.push(`carga: ${(metrics.loadMs / 1000).toFixed(2)} s`);
  }
  if (metrics.evalMs !== null) {
    parts.push(`generación: ${(metrics.evalMs / 1000).toFixed(2)} s`);
  }
  if (metrics.evalCount !== null) {
    if (metrics.decodeTokensPerSec !== null) {
      parts.push(
        `${metrics.evalCount} tokens (${metrics.decodeTokensPerSec.toFixed(1)} tok/s)`,
      );
    } else {
      parts.push(`${metrics.evalCount} tokens`);
    }
  }

  return parts.join(' | ');
}

export function classifyOllamaError(
  error,
  { timedOut = false, cancelled = false, timeoutMs = DEFAULT_TIMEOUT_MS } = {},
) {
  if (error instanceof OllamaClientError) {
    return error;
  }

  // Distingue cancelación manual de timeout para evitar mensajes confusos de espera agotada.
  if (cancelled && !timedOut) {
    return new OllamaClientError('Consulta cancelada por el usuario.', {
      code: 'aborted',
      cause: error,
    });
  }

  if (timedOut || error?.name === 'AbortError') {
    const minutes = Math.max(1, Math.round(timeoutMs / 60000));
    const waitText =
      timeoutMs >= 60000
        ? `La espera superó los ${minutes} minutos.`
        : 'Se agotó el tiempo de espera configurado.';
    return new OllamaClientError(
      `${waitText} Comprueba Ollama o prueba una pregunta más corta.`,
      { code: 'timeout', cause: error },
    );
  }

  if (error instanceof TypeError) {
    return new OllamaClientError(
      'No se pudo conectar con Ollama. Comprueba que esté abierto en localhost:11434 y abre esta página desde un servidor local. Si el navegador informa un error CORS, revisa OLLAMA_ORIGINS.',
      { code: 'network', cause: error },
    );
  }

  return new OllamaClientError(
    error?.message || 'Error inesperado al consultar Ollama.',
    { code: 'unknown', cause: error },
  );
}

// Lee texto primero para tolerar respuestas 502/HTML sin provocar SyntaxError antes de validar response.ok.
function safeParseJson(rawText) {
  if (typeof rawText !== 'string' || !rawText.trim()) {
    return { ok: false, value: null };
  }
  try {
    return { ok: true, value: JSON.parse(rawText) };
  } catch {
    return { ok: false, value: null };
  }
}

export async function sendPrompt({
  model,
  prompt,
  apiUrl = DEFAULT_API_URL,
  timeoutMs = DEFAULT_TIMEOUT_MS,
  signal = undefined,
  fetchImpl = globalThis.fetch,
  now = () => performance.now(),
}) {
  const controller = new AbortController();
  let timedOut = false;
  let cancelled = false;

  const onExternalAbort = () => {
    cancelled = true;
    controller.abort();
  };

  if (signal) {
    if (signal.aborted) {
      cancelled = true;
      controller.abort();
    } else {
      signal.addEventListener('abort', onExternalAbort, { once: true });
    }
  }

  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  const started = now();

  try {
    const response = await fetchImpl(apiUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify({ model, prompt, stream: false, think: false }),
    });

    const rawText = await response.text();
    const parsed = safeParseJson(rawText);
    const data =
      parsed.ok && parsed.value && typeof parsed.value === 'object' && !Array.isArray(parsed.value)
        ? parsed.value
        : null;

    if (!response.ok) {
      const serverError =
        typeof data?.error === 'string' && data.error.trim()
          ? data.error.trim()
          : `Error HTTP ${response.status}: respuesta no JSON o sin detalle desde Ollama.`;
      throw new OllamaClientError(serverError, {
        code: 'http',
        status: response.status,
      });
    }

    // Evita confundir una respuesta JSON literal "null" o malformada con un TypeError de red/CORS.
    if (!data) {
      throw new OllamaClientError(
        'Ollama devolvió una respuesta JSON inválida o inesperada.',
        { code: 'invalid_payload', status: response.status },
      );
    }

    if (typeof data.error === 'string' && data.error.trim()) {
      throw new OllamaClientError(data.error.trim(), {
        code: 'http',
        status: response.status,
      });
    }

    if (typeof data.response !== 'string' || !data.response.trim()) {
      throw new OllamaClientError(
        'El modelo no devolvió texto. Revisa su configuración y el límite num_predict.',
        { code: 'empty_response', status: response.status },
      );
    }

    const wallTimeMs = Math.max(0, now() - started);
    const metrics = extractOllamaMetrics(data, wallTimeMs);

    return {
      text: data.response,
      model: typeof data.model === 'string' ? data.model : model,
      doneReason: typeof data.done_reason === 'string' ? data.done_reason : null,
      truncated: data.done_reason === 'length',
      metrics,
    };
  } catch (error) {
    throw classifyOllamaError(error, { timedOut, cancelled, timeoutMs });
  } finally {
    clearTimeout(timer);
    if (signal) {
      signal.removeEventListener('abort', onExternalAbort);
    }
  }
}
