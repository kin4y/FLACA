// Shared page behavior: theme, easy/advanced mode, server calls, toasts, uploads.

const store = {
  get(k, d = null) { try { const v = localStorage.getItem(k); return v === null ? d : v; } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* private mode */ } },
};

// ---------------------------------------------------------------- theme

export function applyTheme(mode) {
  const root = document.documentElement;
  if (mode === 'light' || mode === 'dark') root.dataset.theme = mode;
  else delete root.dataset.theme;
  store.set('flaca-theme', mode);
  document.dispatchEvent(new CustomEvent('flaca:theme'));
}

function initTheme() {
  const btn = document.getElementById('theme-toggle');
  if (!btn) return;
  const label = () => {
    const mode = store.get('flaca-theme', 'system');
    btn.textContent = { system: 'Theme: auto', light: 'Theme: light', dark: 'Theme: dark' }[mode] || 'Theme: auto';
    btn.title = 'Switch between automatic, light and dark colors';
  };
  btn.addEventListener('click', () => {
    const next = { system: 'light', light: 'dark', dark: 'system' }[store.get('flaca-theme', 'system')] || 'system';
    applyTheme(next);
    label();
  });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => document.dispatchEvent(new CustomEvent('flaca:theme')));
  label();
}

// ---------------------------------------------------------------- advanced mode

export function isAdvanced() { return document.documentElement.classList.contains('advanced'); }

function initAdvanced() {
  const sw = document.getElementById('advanced-switch');
  if (!sw) return;
  sw.checked = isAdvanced();
  sw.addEventListener('change', () => {
    document.documentElement.classList.toggle('advanced', sw.checked);
    store.set('flaca-advanced', sw.checked ? '1' : '0');
    document.dispatchEvent(new CustomEvent('flaca:mode', { detail: { advanced: sw.checked } }));
  });
}

// ---------------------------------------------------------------- server calls

export class ApiError extends Error {
  constructor(message, code, status) { super(message); this.code = code; this.status = status; }
}

/** fetch() that returns parsed JSON and turns server errors into readable messages. */
export async function api(url, { method, json, form, signal } = {}) {
  const opts = { method: method || (json || form ? 'POST' : 'GET'), signal, headers: { Accept: 'application/json' } };
  if (json !== undefined) { opts.headers['Content-Type'] = 'application/json'; opts.body = JSON.stringify(json); }
  if (form !== undefined) opts.body = form;
  let res;
  try {
    res = await fetch(url, opts);
  } catch (e) {
    if (e.name === 'AbortError') throw e;
    throw new ApiError('The server could not be reached. Please check your connection and try again.', 'network', 0);
  }
  let data = null;
  try { data = await res.json(); } catch (e) { /* not JSON */ }
  if (!res.ok || (data && data.error)) {
    const msg = (data && data.message) || ({ 413: 'This file is too large.', 401: 'Access required: please open the link with your access token again.' }[res.status])
      || 'Something went wrong on the server. Please try again.';
    throw new ApiError(msg, data && data.error, res.status);
  }
  return data;
}

/** POST with upload progress (fetch has none). onProgress gets 0..1. */
export function upload(url, formData, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', url);
    xhr.setRequestHeader('Accept', 'application/json');
    xhr.upload.onprogress = e => { if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total); };
    xhr.onload = () => {
      let data = null;
      try { data = JSON.parse(xhr.responseText); } catch (e) { /* not JSON */ }
      if (xhr.status >= 200 && xhr.status < 300 && !(data && data.error)) resolve(data);
      else reject(new ApiError((data && data.message) || (xhr.status === 413 ? 'This file is too large.' : 'The upload failed. Please try again.'),
        data && data.error, xhr.status));
    };
    xhr.onerror = () => reject(new ApiError('The server could not be reached. Please check your connection and try again.', 'network', 0));
    xhr.send(formData);
  });
}

// ---------------------------------------------------------------- feedback

export function toast(message, kind = 'info', ms = 5000) {
  let box = document.querySelector('.toasts');
  if (!box) {
    box = document.createElement('div');
    box.className = 'toasts';
    box.setAttribute('role', 'status');
    box.setAttribute('aria-live', 'polite');
    document.body.appendChild(box);
  }
  const t = document.createElement('div');
  t.className = `toast ${kind}`;
  t.textContent = message;
  box.appendChild(t);
  setTimeout(() => t.remove(), ms);
}

/** Shows a busy overlay with a message on `el` until the returned function is called. */
export function busy(el, message = 'Working…') {
  const o = document.createElement('div');
  o.className = 'busy-overlay';
  o.innerHTML = '<span class="spinner large" aria-hidden="true"></span><span></span>';
  o.lastChild.textContent = message;
  o.setAttribute('role', 'status');
  el.style.position = el.style.position || 'relative';
  el.appendChild(o);
  return {
    say(msg) { o.lastChild.textContent = msg; },
    done() { o.remove(); },
  };
}

/** Disables a button and shows a spinner in it while `fn` runs. */
export async function withButton(btn, fn, label) {
  const old = btn.innerHTML;
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner" aria-hidden="true"></span> ${label || 'Working…'}`;
  try { return await fn(); } finally { btn.disabled = false; btn.innerHTML = old; }
}

// ---------------------------------------------------------------- uploads

/**
 * Turns a .dropzone element into a drag-and-drop file picker with a preview.
 * onFile(file) is called with the chosen file.
 */
export function dropzone(zone, onFile) {
  const input = zone.querySelector('input[type=file]');
  ['dragenter', 'dragover'].forEach(ev => zone.addEventListener(ev, e => { e.preventDefault(); zone.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(ev => zone.addEventListener(ev, e => { e.preventDefault(); zone.classList.remove('over'); }));
  zone.addEventListener('drop', e => { const f = e.dataTransfer.files[0]; if (f) onFile(f); });
  input.addEventListener('change', () => { if (input.files[0]) onFile(input.files[0]); });
}

export function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children) if (c !== null && c !== undefined) e.append(c);
  return e;
}

export const fmtPct = v => `${v.toFixed(v >= 10 ? 1 : 2)} %`;
export const fmtInt = v => Math.round(v).toLocaleString();

/** An area given in mm², in the unit that reads best (mm², cm² or m²). */
export function fmtArea(mm2) {
  if (mm2 >= 1e6) return `${(mm2 / 1e6).toFixed(mm2 >= 1e7 ? 2 : 3)} m²`;
  if (mm2 >= 100) return `${(mm2 / 100).toFixed(mm2 >= 1e4 ? 1 : 2)} cm²`;
  return `${mm2.toFixed(mm2 >= 10 ? 1 : 2)} mm²`;
}

export const capitalize = s => (s ? s[0].toUpperCase() + s.slice(1) : s);

initTheme();
initAdvanced();
