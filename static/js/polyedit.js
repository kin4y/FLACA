// A canvas polygon editor: draw outlines, drag/insert/delete points, zoom, pan, undo/redo.
// Coordinates are in "world" units = pixels of the original image.

const VERTEX_HIT = 8;   // screen px
const EDGE_HIT = 6;

function distToSegment(p, a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const len2 = dx * dx + dy * dy || 1e-9;
  let t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2;
  t = Math.max(0, Math.min(1, t));
  const q = [a[0] + t * dx, a[1] + t * dy];
  return [Math.hypot(p[0] - q[0], p[1] - q[1]), q];
}

function pointInPolygon(p, pts) {
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const [xi, yi] = pts[i], [xj, yj] = pts[j];
    if ((yi > p[1]) !== (yj > p[1]) && p[0] < ((xj - xi) * (p[1] - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

export class PolygonEditor {
  constructor(canvas, { onChange = () => {}, onStatus = () => {} } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.onChange = onChange;
    this.onStatus = onStatus;
    this.image = null;
    this.worldW = this.worldH = 0;
    this.polys = [];         // [{pts: [[x, y], ...], closed: bool}]
    this.selected = -1;
    this.undoStack = [];
    this.redoStack = [];
    this.scale = 1; this.ox = 0; this.oy = 0;
    this.drag = null;        // {poly, idx} | {pan: true, x, y, ox, oy}
    this.mouse = null;       // last world position (rubber band)
    this.startNew = false;   // the next click starts a new outline even inside another one
    this.space = false;
    this.colors = { fill: 'rgba(20, 184, 166, 0.22)', stroke: '#0d9488', sel: '#e11d74', open: '#ea580c' };
    this._bind();
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
  }

  // ---------------------------------------------------------------- setup

  setImage(image, worldW, worldH) {
    this.image = image;
    this.worldW = worldW;
    this.worldH = worldH;
    this.resize();
    this.fit();
  }

  resize() {
    const r = this.canvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    this.dpr = dpr;
    this.canvas.width = Math.max(1, Math.round(r.width * dpr));
    this.canvas.height = Math.max(1, Math.round(r.height * dpr));
    this.draw();
  }

  fit() {
    if (!this.image) return;
    const w = this.canvas.width, h = this.canvas.height, pad = 30 * this.dpr;
    this.scale = Math.min((w - 2 * pad) / this.worldW, (h - 2 * pad) / this.worldH);
    this.ox = (w - this.worldW * this.scale) / 2;
    this.oy = (h - this.worldH * this.scale) / 2;
    this.draw();
  }

  get zoomPercent() { return Math.round(this.scale * 100 * (this.worldW ? 1 : 0)); }

  // ---------------------------------------------------------------- polygons

  setPolygons(list) {
    this._commit();
    this.polys = (list || []).filter(p => p.length >= 3).map(p => ({ pts: p.map(q => [q[0], q[1]]), closed: true }));
    this.selected = this.polys.length ? 0 : -1;
    this._changed();
  }

  /** Closed outlines (an outline still being drawn counts once it has 3 points). */
  getPolygons() {
    return this.polys.filter(p => p.closed || p.pts.length >= 3).map(p => p.pts.map(q => [Math.round(q[0] * 10) / 10, Math.round(q[1] * 10) / 10]));
  }

  get drawing() { const p = this.polys[this.polys.length - 1]; return p && !p.closed ? p : null; }

  closeCurrent() {
    const p = this.drawing;
    if (!p) return false;
    if (p.pts.length < 3) { this.onStatus('An outline needs at least 3 points.'); return false; }
    this._commit();
    p.closed = true;
    this._changed();
    return true;
  }

  newOutline() {
    if (this.drawing && !this.closeCurrent()) return;
    this.startNew = true;
    this.onStatus('Click to place the first point of the new outline.');
  }

  deleteSelected() {
    if (this.selected < 0) return;
    this._commit();
    this.polys.splice(this.selected, 1);
    this.selected = Math.min(this.selected, this.polys.length - 1);
    this._changed();
  }

  clear() {
    if (!this.polys.length) return;
    this._commit();
    this.polys = [];
    this.selected = -1;
    this._changed();
  }

  cancelDrawing() {
    if (!this.drawing) return;
    this._commit();
    this.polys.pop();
    this._changed();
  }

  // ---------------------------------------------------------------- undo

  _snapshot() { return JSON.stringify({ polys: this.polys, selected: this.selected }); }
  _restore(s) { const o = JSON.parse(s); this.polys = o.polys; this.selected = o.selected; }
  _commit() { this.undoStack.push(this._snapshot()); if (this.undoStack.length > 200) this.undoStack.shift(); this.redoStack = []; }
  undo() { if (!this.undoStack.length) return; this.redoStack.push(this._snapshot()); this._restore(this.undoStack.pop()); this._changed(); }
  redo() { if (!this.redoStack.length) return; this.undoStack.push(this._snapshot()); this._restore(this.redoStack.pop()); this._changed(); }
  _changed() { this.draw(); this.onChange(this); }

  // ---------------------------------------------------------------- geometry

  toWorld(ev) {
    const r = this.canvas.getBoundingClientRect();
    const sx = (ev.clientX - r.left) * this.dpr, sy = (ev.clientY - r.top) * this.dpr;
    return [(sx - this.ox) / this.scale, (sy - this.oy) / this.scale];
  }

  hitVertex(w) {
    const tol = VERTEX_HIT * this.dpr / this.scale;
    let best = null, bd = tol;
    this.polys.forEach((p, pi) => p.pts.forEach((q, i) => {
      const d = Math.hypot(q[0] - w[0], q[1] - w[1]);
      if (d <= bd) { bd = d; best = { poly: pi, idx: i }; }
    }));
    return best;
  }

  hitEdge(w) {
    const tol = EDGE_HIT * this.dpr / this.scale;
    let best = null, bd = tol;
    this.polys.forEach((p, pi) => {
      if (!p.closed) return;
      for (let i = 0; i < p.pts.length; i++) {
        const [d, q] = distToSegment(w, p.pts[i], p.pts[(i + 1) % p.pts.length]);
        if (d <= bd) { bd = d; best = { poly: pi, idx: i + 1, at: q }; }
      }
    });
    return best;
  }

  // ---------------------------------------------------------------- events

  _bind() {
    const c = this.canvas;
    c.addEventListener('contextmenu', e => e.preventDefault());
    c.addEventListener('pointerdown', e => this._down(e));
    c.addEventListener('pointermove', e => this._move(e));
    c.addEventListener('pointerup', e => this._up(e));
    c.addEventListener('pointercancel', e => this._up(e));
    c.addEventListener('wheel', e => {
      if (!this.image) return;
      e.preventDefault();
      const r = c.getBoundingClientRect();
      const sx = (e.clientX - r.left) * this.dpr, sy = (e.clientY - r.top) * this.dpr;
      const wx = (sx - this.ox) / this.scale, wy = (sy - this.oy) / this.scale;
      const f = Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015));
      this.scale = Math.min(50, Math.max(0.01, this.scale * f));
      this.ox = sx - wx * this.scale;
      this.oy = sy - wy * this.scale;
      this.draw();
      this.onChange(this, true);
    }, { passive: false });
    window.addEventListener('keydown', e => this._key(e, true));
    window.addEventListener('keyup', e => { if (e.code === 'Space') { this.space = false; c.parentElement.classList.remove('panning'); } });
  }

  _down(e) {
    if (!this.image) return;
    this.canvas.focus();
    if (e.button === 1 || (e.button === 0 && this.space)) {
      this.drag = { pan: true, x: e.clientX, y: e.clientY, ox: this.ox, oy: this.oy };
      this.canvas.setPointerCapture(e.pointerId);
      this.canvas.parentElement.classList.add('panning');
      e.preventDefault();
      return;
    }
    const w = this.toWorld(e);
    if (e.button === 2) {
      const v = this.hitVertex(w);
      if (v) {
        this._commit();
        const p = this.polys[v.poly];
        p.pts.splice(v.idx, 1);
        if (p.pts.length < (p.closed ? 3 : 1)) { this.polys.splice(v.poly, 1); this.selected = -1; }
        this._changed();
      }
      return;
    }
    if (e.button !== 0) return;
    const cur = this.drawing;
    const v = this.hitVertex(w);
    if (cur && v && v.poly === this.polys.length - 1 && v.idx === 0 && cur.pts.length >= 3) { this.closeCurrent(); return; }
    if (v && !(cur && v.poly === this.polys.length - 1)) {
      this._commit();
      this.selected = v.poly;
      this.drag = { poly: v.poly, idx: v.idx };
      this.canvas.setPointerCapture(e.pointerId);
      this.draw();
      return;
    }
    if (!cur && !this.startNew) {
      const ed = this.hitEdge(w);
      if (ed) {
        this._commit();
        this.polys[ed.poly].pts.splice(ed.idx, 0, ed.at);
        this.selected = ed.poly;
        this.drag = { poly: ed.poly, idx: ed.idx };
        this.canvas.setPointerCapture(e.pointerId);
        this._changed();
        return;
      }
      const inside = this.polys.findIndex(p => p.closed && pointInPolygon(w, p.pts));
      if (inside >= 0) { this.selected = inside; this.draw(); this.onChange(this); return; }
    }
    this._commit();
    if (cur) cur.pts.push(w);
    else { this.polys.push({ pts: [w], closed: false }); this.selected = this.polys.length - 1; }
    this.startNew = false;
    this._changed();
  }

  _move(e) {
    if (!this.image) return;
    if (this.drag && this.drag.pan) {
      this.ox = this.drag.ox + (e.clientX - this.drag.x) * this.dpr;
      this.oy = this.drag.oy + (e.clientY - this.drag.y) * this.dpr;
      this.draw();
      return;
    }
    const w = this.toWorld(e);
    if (this.drag) {
      const x = Math.max(0, Math.min(this.worldW, w[0])), y = Math.max(0, Math.min(this.worldH, w[1]));
      this.polys[this.drag.poly].pts[this.drag.idx] = [x, y];
      this.draw();
      return;
    }
    this.mouse = w;
    const v = this.hitVertex(w);
    this.canvas.style.cursor = v ? 'move' : (!this.drawing && this.hitEdge(w) ? 'copy' : 'crosshair');
    if (this.drawing) this.draw();
  }

  _up(e) {
    if (!this.drag) return;
    const wasPan = this.drag.pan;
    this.drag = null;
    this.canvas.parentElement.classList.remove('panning');
    if (!wasPan) this._changed();
  }

  _key(e, down) {
    if (!this.image) return;
    const t = e.target;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT')) return;
    const mod = e.ctrlKey || e.metaKey;
    if (e.code === 'Space') { this.space = true; this.canvas.parentElement.classList.add('panning'); e.preventDefault(); return; }
    if (mod && e.key.toLowerCase() === 'z') { e.preventDefault(); e.shiftKey ? this.redo() : this.undo(); return; }
    if (mod && e.key.toLowerCase() === 'y') { e.preventDefault(); this.redo(); return; }
    if (mod) return;
    if (e.key.startsWith('Arrow') && t === this.canvas) {
      const step = 60 * this.dpr;
      this.ox += e.key === 'ArrowLeft' ? step : e.key === 'ArrowRight' ? -step : 0;
      this.oy += e.key === 'ArrowUp' ? step : e.key === 'ArrowDown' ? -step : 0;
      e.preventDefault();
      this.draw();
      return;
    }
    const k = e.key.toLowerCase();
    if (k === 'c' || e.key === 'Enter') this.closeCurrent();
    else if (k === 'n') this.newOutline();
    else if (k === 'z') this.undo();
    else if (k === 'f') this.fit();
    else if (e.key === 'Escape') this.cancelDrawing();
    else if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); this.deleteSelected(); }
  }

  // ---------------------------------------------------------------- drawing

  draw() {
    const ctx = this.ctx, c = this.canvas;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, c.width, c.height);
    if (!this.image) return;
    ctx.setTransform(this.scale, 0, 0, this.scale, this.ox, this.oy);
    ctx.imageSmoothingEnabled = this.scale < 2;
    ctx.drawImage(this.image, 0, 0, this.worldW, this.worldH);
    const lw = 2 * this.dpr / this.scale, r = 4.5 * this.dpr / this.scale;
    this.polys.forEach((p, pi) => {
      if (!p.pts.length) return;
      ctx.beginPath();
      p.pts.forEach((q, i) => (i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1])));
      if (p.closed) {
        ctx.closePath();
        ctx.fillStyle = this.colors.fill;
        ctx.fill();
      } else if (this.mouse) ctx.lineTo(this.mouse[0], this.mouse[1]);
      ctx.lineWidth = lw * (pi === this.selected ? 1.6 : 1);
      ctx.strokeStyle = !p.closed ? this.colors.open : (pi === this.selected ? this.colors.sel : this.colors.stroke);
      ctx.setLineDash(p.closed ? [] : [6 * this.dpr / this.scale, 4 * this.dpr / this.scale]);
      ctx.stroke();
      ctx.setLineDash([]);
      if (pi === this.selected || !p.closed) {
        p.pts.forEach((q, i) => {
          ctx.beginPath();
          ctx.arc(q[0], q[1], i === 0 && !p.closed ? r * 1.5 : r, 0, 2 * Math.PI);
          ctx.fillStyle = '#fff';
          ctx.fill();
          ctx.lineWidth = lw * 0.8;
          ctx.strokeStyle = !p.closed ? this.colors.open : this.colors.sel;
          ctx.stroke();
        });
      }
    });
  }
}
