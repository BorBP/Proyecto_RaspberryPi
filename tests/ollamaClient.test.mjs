import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

import {
  OllamaClientError,
  formatOllamaMetrics,
  sendPrompt,
} from '../src/ollamaClient.js';
import { initApp, renderMessage } from '../src/app.js';

const repoRoot = fileURLToPath(new URL('../', import.meta.url));

// Construye un objeto Response mínimo compatible con el cliente sin red real.
function createMockResponse({ ok = true, status = 200, body = '' } = {}) {
  const textBody = typeof body === 'string' ? body : JSON.stringify(body);
  return {
    ok,
    status,
    async text() {
      return textBody;
    },
  };
}

// Crea un DOM en memoria que falla si algún código intenta usar innerHTML.
function createFakeDocument() {
  class FakeElement {
    constructor(tagName) {
      this.tagName = tagName.toUpperCase();
      this.className = '';
      this.children = [];
      this.attributes = new Map();
      this.listeners = new Map();
      this.disabled = false;
      this.hidden = false;
      this.value = '';
      this.scrollTop = 0;
      this.scrollHeight = 120;
      this.focused = false;
      this.options = [];
      this.selectedIndex = 0;
      this._textContent = '';
    }

    get textContent() {
      return this._textContent;
    }

    set textContent(val) {
      this._textContent = String(val);
    }

    get innerHTML() {
      throw new Error('Acceso prohibido a innerHTML: usa textContent para evitar XSS.');
    }

    set innerHTML(_val) {
      throw new Error('Escritura prohibida en innerHTML: usa textContent para evitar XSS.');
    }

    appendChild(child) {
      this.children.push(child);
      return child;
    }

    replaceChildren(...nodes) {
      this.children = [...nodes];
    }

    setAttribute(name, value) {
      this.attributes.set(name, String(value));
    }

    getAttribute(name) {
      return this.attributes.get(name) ?? null;
    }

    addEventListener(type, handler) {
      const list = this.listeners.get(type) ?? [];
      list.push(handler);
      this.listeners.set(type, list);
    }

    async dispatch(type, event = {}) {
      const handlers = this.listeners.get(type) ?? [];
      for (const handler of handlers) {
        await handler(event);
      }
    }

    focus() {
      this.focused = true;
    }
  }

  const elements = new Map();
  const ids = [
    ['chat', 'div'],
    ['userInput', 'input'],
    ['modelSelect', 'select'],
    ['sendButton', 'button'],
    ['cancelButton', 'button'],
    ['clearButton', 'button'],
    ['status', 'p'],
    ['chatForm', 'form'],
  ];

  for (const [id, tag] of ids) {
    const el = new FakeElement(tag);
    el.id = id;
    elements.set(id, el);
  }

  const select = elements.get('modelSelect');
  select.options = [
    { value: 'asistente-raspberrypi', text: 'Tutor Raspberry Pi final' },
    { value: 'raspberrypi-d', text: 'Variante D — Salida máxima 150' },
  ];
  select.value = 'asistente-raspberrypi';
  select.selectedIndex = 0;

  elements.get('cancelButton').hidden = true;

  return {
    createElement(tag) {
      return new FakeElement(tag);
    },
    getElementById(id) {
      return elements.get(id) ?? null;
    },
  };
}

test('sendPrompt extrae texto, métricas nativas de Ollama y tiempo de pared en respuesta exitosa', async () => {
  let capturedUrl = null;
  let capturedOptions = null;
  let clockCalls = 0;
  const timestamps = [1000, 3450];

  const fetchImpl = async (url, options) => {
    capturedUrl = url;
    capturedOptions = options;
    return createMockResponse({
      ok: true,
      status: 200,
      body: {
        model: 'asistente-raspberrypi',
        response: 'Los GPIO de Raspberry Pi operan a 3.3 V [D3].',
        done: true,
        done_reason: 'stop',
        total_duration: 2_400_000_000,
        load_duration: 500_000_000,
        prompt_eval_duration: 400_000_000,
        eval_duration: 1_500_000_000,
        prompt_eval_count: 120,
        eval_count: 60,
      },
    });
  };

  const result = await sendPrompt({
    model: 'asistente-raspberrypi',
    prompt: '¿Qué voltaje toleran los GPIO?',
    fetchImpl,
    now: () => timestamps[clockCalls++],
  });

  assert.equal(capturedUrl, 'http://localhost:11434/api/generate');
  assert.equal(capturedOptions.method, 'POST');
  assert.deepEqual(JSON.parse(capturedOptions.body), {
    model: 'asistente-raspberrypi',
    prompt: '¿Qué voltaje toleran los GPIO?',
    stream: false,
    think: false,
  });

  assert.equal(result.text, 'Los GPIO de Raspberry Pi operan a 3.3 V [D3].');
  assert.equal(result.doneReason, 'stop');
  assert.equal(result.truncated, false);
  assert.equal(result.metrics.wallTimeMs, 2450);
  assert.equal(result.metrics.loadMs, 500);
  assert.equal(result.metrics.evalMs, 1500);
  assert.equal(result.metrics.evalCount, 60);
  assert.equal(result.metrics.decodeTokensPerSec, 40);

  const summary = formatOllamaMetrics(result.metrics);
  assert.match(summary, /2\.45 s/);
  assert.match(summary, /carga: 0\.50 s/);
  assert.match(summary, /generación: 1\.50 s/);
  assert.match(summary, /60 tokens \(40\.0 tok\/s\)/);
});

test('sendPrompt reporta el mensaje JSON en errores HTTP 400 y 500', async () => {
  for (const [status, errorText] of [
    [400, 'invalid prompt payload'],
    [500, 'ollama runner crashed unexpectedly'],
  ]) {
    const fetchImpl = async () =>
      createMockResponse({
        ok: false,
        status,
        body: { error: errorText },
      });

    await assert.rejects(
      () =>
        sendPrompt({
          model: 'asistente-raspberrypi',
          prompt: 'Hola',
          fetchImpl,
        }),
      (err) => {
        assert.ok(err instanceof OllamaClientError);
        assert.equal(err.code, 'http');
        assert.equal(err.status, status);
        assert.equal(err.message, errorText);
        return true;
      },
    );
  }
});

test('sendPrompt maneja error HTTP 502 con cuerpo HTML sin lanzar SyntaxError', async () => {
  const fetchImpl = async () =>
    createMockResponse({
      ok: false,
      status: 502,
      body: '<html><body><h1>502 Bad Gateway</h1></body></html>',
    });

  await assert.rejects(
    () =>
      sendPrompt({
        model: 'asistente-raspberrypi',
        prompt: 'Hola',
        fetchImpl,
      }),
    (err) => {
      assert.ok(err instanceof OllamaClientError);
      assert.equal(err.code, 'http');
      assert.equal(err.status, 502);
      assert.match(err.message, /502/);
      return true;
    },
  );
});

test('sendPrompt orienta sobre num_predict cuando Ollama devuelve texto vacío', async () => {
  const fetchImpl = async () =>
    createMockResponse({
      ok: true,
      status: 200,
      body: { response: '   ', done: true, done_reason: 'stop' },
    });

  await assert.rejects(
    () =>
      sendPrompt({
        model: 'raspberrypi-d',
        prompt: 'Explica SSH',
        fetchImpl,
      }),
    (err) => {
      assert.ok(err instanceof OllamaClientError);
      assert.equal(err.code, 'empty_response');
      assert.match(err.message, /num_predict/);
      return true;
    },
  );
});

test('sendPrompt informa timeout claro en español cuando expira el límite de espera', async () => {
  const fetchImpl = (_url, { signal }) =>
    new Promise((_resolve, reject) => {
      signal.addEventListener('abort', () => {
        const abortErr = new Error('The operation was aborted');
        abortErr.name = 'AbortError';
        reject(abortErr);
      });
    });

  await assert.rejects(
    () =>
      sendPrompt({
        model: 'asistente-raspberrypi',
        prompt: 'Pregunta larga',
        timeoutMs: 15,
        fetchImpl,
      }),
    (err) => {
      assert.ok(err instanceof OllamaClientError);
      assert.equal(err.code, 'timeout');
      assert.match(err.message, /tiempo de espera|espera/i);
      return true;
    },
  );
});

test('sendPrompt clasifica TypeError de fetch como fallo de red/CORS y lo distingue de payload null', async () => {
  const networkFetch = async () => {
    throw new TypeError('Failed to fetch');
  };

  await assert.rejects(
    () =>
      sendPrompt({
        model: 'asistente-raspberrypi',
        prompt: 'Hola',
        fetchImpl: networkFetch,
      }),
    (err) => {
      assert.ok(err instanceof OllamaClientError);
      assert.equal(err.code, 'network');
      assert.match(err.message, /OLLAMA_ORIGINS/);
      return true;
    },
  );

  // Un cuerpo JSON literal "null" debe reportarse como payload inválido, no como error de red/CORS.
  const nullPayloadFetch = async () =>
    createMockResponse({
      ok: true,
      status: 200,
      body: 'null',
    });

  await assert.rejects(
    () =>
      sendPrompt({
        model: 'asistente-raspberrypi',
        prompt: 'Hola',
        fetchImpl: nullPayloadFetch,
      }),
    (err) => {
      assert.ok(err instanceof OllamaClientError);
      assert.equal(err.code, 'invalid_payload');
      assert.doesNotMatch(err.message, /OLLAMA_ORIGINS/);
      return true;
    },
  );
});

test('sendPrompt marca truncated=true cuando done_reason es length', async () => {
  const fetchImpl = async () =>
    createMockResponse({
      ok: true,
      status: 200,
      body: {
        response: 'Paso 1: descarga Raspberry Pi Imager...',
        done: true,
        done_reason: 'length',
        eval_count: 150,
        eval_duration: 3_000_000_000,
      },
    });

  const result = await sendPrompt({
    model: 'raspberrypi-d',
    prompt: '¿Cómo instalo Raspberry Pi OS?',
    fetchImpl,
  });

  assert.equal(result.doneReason, 'length');
  assert.equal(result.truncated, true);
});

test('renderMessage renderiza texto plano sin innerHTML (protección XSS) y agrega aviso de truncado', () => {
  const doc = createFakeDocument();
  const payload = '<img src=x onerror="alert(1)"> & <b>GPIO</b>';

  const node = renderMessage(doc, {
    type: 'bot',
    author: 'Variante D — Salida máxima 150',
    text: payload,
    metricsText: 'Tiempo total: 1.50 s | 150 tokens (50.0 tok/s)',
    truncated: true,
  });

  assert.equal(node.className, 'message bot');
  const paragraph = node.children.find((el) => el.tagName === 'P');
  assert.equal(paragraph.textContent, payload);

  const note = node.children.find((el) => el.className === 'response-note');
  assert.ok(note, 'Debe renderizar nota visible cuando truncated=true');
  assert.match(note.textContent, /límite de generación/i);
});

test('initApp permite cancelar una consulta en curso mediante el botón Cancelar y AbortController', async () => {
  const doc = createFakeDocument();
  let aborted = false;
  let startedResolve;
  const fetchStarted = new Promise((resolve) => {
    startedResolve = resolve;
  });

  const fetchImpl = (_url, { signal }) =>
    new Promise((_resolve, reject) => {
      startedResolve();
      signal.addEventListener('abort', () => {
        aborted = true;
        const abortErr = new Error('Aborted by user');
        abortErr.name = 'AbortError';
        reject(abortErr);
      });
    });

  initApp(doc, { fetchImpl, timeoutMs: 60_000 });

  const input = doc.getElementById('userInput');
  const form = doc.getElementById('chatForm');
  const cancelButton = doc.getElementById('cancelButton');
  const status = doc.getElementById('status');
  const chat = doc.getElementById('chat');

  input.value = '¿Puedo conectar 5 V a un GPIO?';
  const submitPromise = form.dispatch('submit', { preventDefault() {} });

  await fetchStarted;
  assert.equal(cancelButton.hidden, false);
  assert.equal(cancelButton.disabled, false);
  assert.equal(chat.getAttribute('aria-busy'), 'true');

  await cancelButton.dispatch('click');
  await submitPromise;

  assert.equal(aborted, true);
  assert.equal(cancelButton.hidden, true);
  assert.equal(chat.getAttribute('aria-busy'), 'false');
  assert.match(status.textContent, /cancelada/i);
  const errorMsg = chat.children.find((el) => el.className === 'message error');
  assert.ok(errorMsg, 'Debe registrar el aviso de cancelación en el historial');
  assert.doesNotMatch(
    errorMsg.children.find((el) => el.tagName === 'P').textContent,
    /5 minutos/i,
  );
});

test('initApp muestra métricas, nota de truncado y actualiza estado ARIA en respuesta cortada', async () => {
  const doc = createFakeDocument();
  let tick = 0;
  const clocks = [100, 1600];

  const fetchImpl = async () =>
    createMockResponse({
      ok: true,
      status: 200,
      body: {
        response: 'Paso 1: descarga Raspberry Pi Imager [D1]...',
        done: true,
        done_reason: 'length',
        load_duration: 200_000_000,
        eval_duration: 1_000_000_000,
        eval_count: 150,
      },
    });

  initApp(doc, { fetchImpl, now: () => clocks[tick++] });

  const input = doc.getElementById('userInput');
  const form = doc.getElementById('chatForm');
  const chat = doc.getElementById('chat');
  const status = doc.getElementById('status');
  const clearButton = doc.getElementById('clearButton');

  input.value = '¿Cómo instalo Raspberry Pi OS?';
  await form.dispatch('submit', { preventDefault() {} });

  assert.equal(chat.children.length, 2);
  const botMsg = chat.children[1];
  assert.equal(botMsg.className, 'message bot');
  assert.ok(botMsg.children.find((el) => el.className === 'response-time'));
  assert.ok(botMsg.children.find((el) => el.className === 'response-note'));
  assert.match(status.textContent, /1\.50 segundos/);
  assert.match(status.textContent, /límite de generación/i);
  assert.equal(chat.getAttribute('aria-busy'), 'false');

  await clearButton.dispatch('click');
  assert.equal(chat.children.length, 0);
  assert.match(status.textContent, /Chat limpio/);
});

test('index.html incluye etiquetas explícitas, theme-color, foco visible y reglas móvil/movimiento', () => {
  const html = readFileSync(path.join(repoRoot, 'index.html'), 'utf8');
  assert.match(html, /<meta\s+name="theme-color"/);
  assert.match(html, /viewport-fit=cover/);
  assert.match(html, /<label[^>]+for="userInput"/);
  assert.match(html, /touch-action:\s*manipulation/);
  assert.match(html, /-webkit-tap-highlight-color:\s*transparent/);
  assert.match(html, /font-size:\s*16px/);
  assert.match(html, /font-variant-numeric:\s*tabular-nums/);
  assert.match(html, /@media \(hover: hover\) and \(pointer: fine\)/);
  assert.match(html, /@media \(prefers-reduced-motion: reduce\)/);
  assert.match(html, /:focus-visible/);
  assert.match(html, /scale\(0\.97\)/);
});

test('initApp permite cancelar consulta activa mediante tecla Escape', async () => {
  const doc = createFakeDocument();
  const docListeners = new Map();
  doc.addEventListener = (type, handler) => {
    const list = docListeners.get(type) ?? [];
    list.push(handler);
    docListeners.set(type, list);
  };
  doc.dispatch = async (type, event = {}) => {
    for (const handler of docListeners.get(type) ?? []) {
      await handler(event);
    }
  };

  let aborted = false;
  let startedResolve;
  const fetchStarted = new Promise((resolve) => {
    startedResolve = resolve;
  });

  const fetchImpl = (_url, { signal }) =>
    new Promise((_resolve, reject) => {
      startedResolve();
      signal.addEventListener('abort', () => {
        aborted = true;
        const abortErr = new Error('Aborted by Escape');
        abortErr.name = 'AbortError';
        reject(abortErr);
      });
    });

  initApp(doc, { fetchImpl, timeoutMs: 60_000 });

  doc.getElementById('userInput').value = '¿Qué es SSH?';
  const submitPromise = doc.getElementById('chatForm').dispatch('submit', { preventDefault() {} });
  await fetchStarted;

  await doc.dispatch('keydown', { key: 'Escape' });
  await submitPromise;

  assert.equal(aborted, true);
  assert.match(doc.getElementById('status').textContent, /cancelada/i);
});

