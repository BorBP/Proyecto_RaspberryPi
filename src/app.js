import {
  DEFAULT_API_URL,
  DEFAULT_TIMEOUT_MS,
  formatOllamaMetrics,
  sendPrompt,
} from './ollamaClient.js';

// Usa exclusivamente textContent para evitar ejecución de HTML o scripts (XSS).
export function renderMessage(
  doc,
  { type, author, text, metricsText = null, truncated = false },
) {
  const message = doc.createElement('div');
  message.className = `message ${type}`;

  const heading = doc.createElement('strong');
  heading.textContent = author;
  message.appendChild(heading);

  if (metricsText) {
    const timing = doc.createElement('small');
    timing.className = 'response-time';
    timing.textContent = metricsText;
    message.appendChild(timing);
  }

  const content = doc.createElement('p');
  content.textContent = text;
  message.appendChild(content);

  if (truncated) {
    const note = doc.createElement('small');
    note.className = 'response-note';
    note.textContent =
      'Nota: respuesta posiblemente incompleta. Se alcanzó el límite de generación (done_reason: "length").';
    message.appendChild(note);
  }

  return message;
}

export function initApp(
  doc = document,
  {
    apiUrl = DEFAULT_API_URL,
    timeoutMs = DEFAULT_TIMEOUT_MS,
    fetchImpl = globalThis.fetch,
    now = () => performance.now(),
  } = {},
) {
  const chat = doc.getElementById('chat');
  const input = doc.getElementById('userInput');
  const modelSelect = doc.getElementById('modelSelect');
  const sendButton = doc.getElementById('sendButton');
  const cancelButton = doc.getElementById('cancelButton');
  const clearButton = doc.getElementById('clearButton');
  const status = doc.getElementById('status');
  const form = doc.getElementById('chatForm');

  let busy = false;
  let activeController = null;

  function appendMessage(options) {
    const node = renderMessage(doc, options);
    chat.appendChild(node);
    chat.scrollTop = chat.scrollHeight;
  }

  function setBusy(value) {
    busy = value;
    input.disabled = value;
    modelSelect.disabled = value;
    sendButton.disabled = value;
    clearButton.disabled = value;
    sendButton.textContent = value ? 'Esperando…' : 'Enviar';
    if (cancelButton) {
      cancelButton.hidden = !value;
      cancelButton.disabled = !value;
    }
    chat.setAttribute('aria-busy', String(value));
  }

  function cancelActiveRequest() {
    if (activeController) {
      if (cancelButton) {
        cancelButton.disabled = true;
      }
      status.textContent = 'Cancelando consulta en curso…';
      activeController.abort();
    }
  }

  if (cancelButton) {
    cancelButton.addEventListener('click', cancelActiveRequest);
  }

  if (typeof doc.addEventListener === 'function') {
    doc.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && busy && activeController) {
        cancelActiveRequest();
      }
    });
  }

  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    const prompt = input.value.trim();
    if (!prompt || busy) return;

    const model = modelSelect.value;
    const selectedOption = modelSelect.options[modelSelect.selectedIndex];
    const modelLabel = selectedOption ? selectedOption.text : model;

    appendMessage({ type: 'user', author: 'Tú', text: prompt });
    input.value = '';
    setBusy(true);
    status.textContent = `${modelLabel} está respondiendo. La primera consulta puede tardar mientras carga el modelo.`;

    const controller = new AbortController();
    activeController = controller;

    try {
      const result = await sendPrompt({
        model,
        prompt,
        apiUrl,
        timeoutMs,
        signal: controller.signal,
        fetchImpl,
        now,
      });

      const metricsText = formatOllamaMetrics(result.metrics);
      appendMessage({
        type: 'bot',
        author: modelLabel,
        text: result.text,
        metricsText,
        truncated: result.truncated,
      });

      const seconds = (result.metrics.wallTimeMs / 1000).toFixed(2);
      status.textContent = `Respuesta recibida en ${seconds} segundos.`;
      if (result.truncated) {
        status.textContent +=
          ' Se alcanzó el límite de generación; la respuesta puede estar incompleta.';
      }
    } catch (error) {
      appendMessage({
        type: 'error',
        author: error?.code === 'aborted' ? 'Cancelado' : 'Error',
        text: error?.message || 'Error inesperado al consultar Ollama.',
      });
      status.textContent =
        error?.code === 'aborted'
          ? 'Consulta cancelada. Listo para una nueva pregunta.'
          : 'La consulta no se completó. Puedes volver a intentarlo.';
    } finally {
      activeController = null;
      setBusy(false);
      input.focus();
    }
  });

  clearButton.addEventListener('click', () => {
    chat.replaceChildren();
    status.textContent = 'Chat limpio. Listo para consultar.';
    input.focus();
  });

  return { setBusy };
}

// Solo inicia automáticamente en navegador cuando el DOM del chat está presente.
if (typeof document !== 'undefined' && document.getElementById('chatForm')) {
  initApp(document);
}
