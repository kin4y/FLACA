// Draws analysis views on a canvas from the photo and a label map.
//
// The label map is a grayscale PNG with one byte per pixel: the cluster index,
// or a code >= 250 for pixels that were not analyzed (see flaca/pipeline.py).
// Every view is computed here in the browser, so switching clusters or views
// never needs the server.

export const NOT_ANALYZED = 255;
// Codes 251-254: inside the object but left out on request (dark/grey, shadow, glare, edge band)
const EXCLUDED_MIN = 251, EXCLUDED_MAX = 254;
const HATCH = [255, 45, 149];

async function decode(url, raw) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not load ${url} (${res.status})`);
  // colorSpaceConversion 'none' keeps the label values exactly as stored
  const opts = raw ? { colorSpaceConversion: 'none', premultiplyAlpha: 'none' } : {};
  const bmp = await createImageBitmap(await res.blob(), opts);
  const c = document.createElement('canvas');
  c.width = bmp.width;
  c.height = bmp.height;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  return ctx.getImageData(0, 0, c.width, c.height);
}

export async function loadPhoto(url) {
  return decode(url, false);
}

export async function loadLabels(url) {
  const img = await decode(url, true);
  const n = img.width * img.height;
  const data = new Uint8Array(n);
  const src = img.data;
  for (let i = 0; i < n; i++) data[i] = src[i * 4];
  return { width: img.width, height: img.height, data };
}

export class LabelView {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {ImageData} photo  the preview image
   * @param {{width:number,height:number,data:Uint8Array}} labels  same size as photo
   * @param {Array<{rgb:number[]}>} palette  cluster colors by index
   */
  constructor(canvas, photo, labels, palette) {
    if (photo.width !== labels.width || photo.height !== labels.height) {
      throw new Error('Photo and label map sizes differ');
    }
    this.canvas = canvas;
    this.photo = photo;
    this.labels = labels;
    this.width = photo.width;
    this.height = photo.height;
    canvas.width = this.width;
    canvas.height = this.height;
    this.ctx = canvas.getContext('2d');
    this.out = this.ctx.createImageData(this.width, this.height);
    this.lut = new Uint8Array(256).map((_, i) => i); // label -> displayed cluster (merges)
    this.hidden = new Set();
    this.setPalette(palette);
    this.mode = 'highlight';
    this.selected = null;
  }

  setPalette(palette) {
    this.palette = palette.map(p => p.rgb);
  }

  /** Swaps in another label map of the same size (e.g. texture groups) and its palette. */
  setLabels(labels, palette) {
    if (labels.width !== this.width || labels.height !== this.height) throw new Error('Label map size differs');
    this.labels = labels;
    this.setPalette(palette);
    this.lut = new Uint8Array(256).map((_, i) => i);
    this.hidden = new Set();
  }

  /** Number of pixels per code in the current label map. */
  counts() {
    const c = new Float64Array(256);
    const d = this.labels.data;
    for (let i = 0; i < d.length; i++) c[d[i]]++;
    return c;
  }

  /** remap[i] = cluster that label i is shown as (used after merging clusters) */
  setRemap(remap) {
    this.lut = new Uint8Array(256).map((_, i) => i);
    Object.entries(remap || {}).forEach(([from, to]) => { this.lut[+from] = to; });
  }

  labelAt(x, y) {
    x = Math.floor(x); y = Math.floor(y);
    if (x < 0 || y < 0 || x >= this.width || y >= this.height) return null;
    const v = this.labels.data[y * this.width + x];
    return v >= 250 ? null : this.lut[v];
  }

  /** Converts a mouse event to label-map pixel coordinates. */
  eventToPixel(ev) {
    const r = this.canvas.getBoundingClientRect();
    return [(ev.clientX - r.left) * this.width / r.width, (ev.clientY - r.top) * this.height / r.height];
  }

  render(mode = this.mode, selected = this.selected) {
    this.mode = mode;
    this.selected = selected;
    const src = this.photo.data, lab = this.labels.data, out = this.out.data, lut = this.lut;
    const n = this.width * this.height;
    const hidden = this.hidden;
    const pal = this.palette;
    const sel = selected;

    if (mode === 'original') {
      out.set(src);
    } else if (mode === 'highlight') {
      for (let i = 0, j = 0; i < n; i++, j += 4) {
        const v = lab[i];
        const on = v < 250 && (sel === null ? !hidden.has(lut[v]) : lut[v] === sel);
        const f = on ? 1 : 0.15;
        out[j] = src[j] * f; out[j + 1] = src[j + 1] * f; out[j + 2] = src[j + 2] * f; out[j + 3] = 255;
      }
    } else if (mode === 'isolate') {
      for (let i = 0, j = 0; i < n; i++, j += 4) {
        const v = lab[i];
        const on = v < 250 && (sel === null ? !hidden.has(lut[v]) : lut[v] === sel);
        out[j] = src[j]; out[j + 1] = src[j + 1]; out[j + 2] = src[j + 2]; out[j + 3] = on ? 255 : 0;
      }
    } else if (mode === 'map') {
      for (let i = 0, j = 0; i < n; i++, j += 4) {
        const v = lab[i];
        if (v >= 250 || hidden.has(lut[v])) {
          out[j] = src[j] * 0.35; out[j + 1] = src[j + 1] * 0.35; out[j + 2] = src[j + 2] * 0.35; out[j + 3] = 255;
          continue;
        }
        const c = pal[lut[v]] || [255, 0, 255];
        const dim = sel !== null && lut[v] !== sel ? 0.35 : 1;
        out[j] = c[0] * dim; out[j + 1] = c[1] * dim; out[j + 2] = c[2] * dim; out[j + 3] = 255;
      }
    } else if (mode === 'outline') {
      out.set(src);
      const w = this.width, h = this.height;
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const i = y * w + x;
          const a = lab[i] < 250 ? lut[lab[i]] : 255;
          const r = x + 1 < w ? (lab[i + 1] < 250 ? lut[lab[i + 1]] : 255) : a;
          const d = y + 1 < h ? (lab[i + w] < 250 ? lut[lab[i + w]] : 255) : a;
          if (a === r && a === d) continue;
          if (sel !== null && a !== sel && r !== sel && d !== sel) continue;
          const j = i * 4;
          const lum = 0.299 * src[j] + 0.587 * src[j + 1] + 0.114 * src[j + 2];
          const v = lum < 128 ? 255 : 0; // always contrasts with the photo underneath
          out[j] = v; out[j + 1] = v; out[j + 2] = v;
        }
      }
    }
    if (mode !== 'original') this.hatchExcluded(out, lab);
    this.ctx.putImageData(this.out, 0, 0);
  }

  hatchExcluded(out, lab) {
    const w = this.width, n = w * this.height;
    for (let i = 0; i < n; i++) {
      const v = lab[i];
      if (v < EXCLUDED_MIN || v > EXCLUDED_MAX) continue;
      const x = i % w, y = (i - x) / w, j = i * 4;
      if ((x + y) % 6 < 2) { out[j] = HATCH[0]; out[j + 1] = HATCH[1]; out[j + 2] = HATCH[2]; out[j + 3] = 255; }
      else { out[j] *= 0.5; out[j + 1] *= 0.5; out[j + 2] *= 0.5; out[j + 3] = 255; }
    }
  }
}
