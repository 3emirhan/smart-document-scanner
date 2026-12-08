/*
 * Smart Document Scanner - JavaScript port of scanner/pipeline.py
 *
 * Same 5-stage pipeline as the Python version, written without libraries so
 * it runs instantly on a phone:
 *   1. Grayscale  2. Gaussian filter  3. Canny edges  4. Contours  5. Warp
 *
 * Works in the browser (window.DocScanner) and in Node (module.exports).
 * All images are plain typed arrays: gray = Uint8Array(w*h), rgba = Uint8ClampedArray(w*h*4).
 */
(function (root) {
  'use strict';

  const PROCESS_HEIGHT = 500;

  // ---------------------------------------------------------------- helpers
  function toGray(rgba, w, h) {
    const g = new Uint8Array(w * h);
    for (let i = 0, j = 0; i < g.length; i++, j += 4) {
      g[i] = (0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2] + 0.5) | 0;
    }
    return g;
  }

  // Area-averaging downscale (like cv2.INTER_AREA) of an RGBA image.
  function resizeArea(rgba, w, h, nw, nh) {
    const out = new Uint8ClampedArray(nw * nh * 4);
    const sx = w / nw, sy = h / nh;
    for (let y = 0; y < nh; y++) {
      const y0 = Math.floor(y * sy), y1 = Math.max(y0 + 1, Math.floor((y + 1) * sy));
      for (let x = 0; x < nw; x++) {
        const x0 = Math.floor(x * sx), x1 = Math.max(x0 + 1, Math.floor((x + 1) * sx));
        let r = 0, g = 0, b = 0, n = 0;
        for (let yy = y0; yy < y1 && yy < h; yy++) {
          let k = (yy * w + x0) * 4;
          for (let xx = x0; xx < x1 && xx < w; xx++, k += 4) {
            r += rgba[k]; g += rgba[k + 1]; b += rgba[k + 2]; n++;
          }
        }
        const o = (y * nw + x) * 4;
        out[o] = r / n; out[o + 1] = g / n; out[o + 2] = b / n; out[o + 3] = 255;
      }
    }
    return out;
  }

  function gaussianKernel(size, sigma) {
    if (!sigma || sigma <= 0) sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8; // OpenCV rule
    const k = new Float32Array(size), c = (size - 1) / 2;
    let s = 0;
    for (let i = 0; i < size; i++) { k[i] = Math.exp(-((i - c) ** 2) / (2 * sigma * sigma)); s += k[i]; }
    for (let i = 0; i < size; i++) k[i] /= s;
    return k;
  }

  // Separable Gaussian blur, reflect-101 border. Returns Float32Array if float=true.
  function gaussianBlur(src, w, h, size, sigma, float) {
    const k = gaussianKernel(size, sigma), r = (size - 1) / 2;
    const tmp = new Float32Array(w * h);
    const refl = (i, n) => (i < 0 ? -i : i >= n ? 2 * n - 2 - i : i);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        let s = 0;
        for (let i = -r; i <= r; i++) s += k[i + r] * src[row + refl(x + i, w)];
        tmp[row + x] = s;
      }
    }
    const out = float ? new Float32Array(w * h) : new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let s = 0;
        for (let i = -r; i <= r; i++) s += k[i + r] * tmp[refl(y + i, h) * w + x];
        out[y * w + x] = float ? s : Math.min(255, Math.max(0, Math.round(s)));
      }
    }
    return out;
  }

  // Canny edge detector (Sobel 3x3, L1 magnitude, 4-direction NMS, hysteresis).
  function canny(gray, w, h, low, high) {
    const mag = new Int32Array(w * h), dir = new Uint8Array(w * h);
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x;
        const gx = -gray[i - w - 1] - 2 * gray[i - 1] - gray[i + w - 1]
                 + gray[i - w + 1] + 2 * gray[i + 1] + gray[i + w + 1];
        const gy = -gray[i - w - 1] - 2 * gray[i - w] - gray[i - w + 1]
                 + gray[i + w - 1] + 2 * gray[i + w] + gray[i + w + 1];
        mag[i] = Math.abs(gx) + Math.abs(gy);
        const ax = Math.abs(gx), ay = Math.abs(gy);
        // 0: horizontal gradient, 1: 45deg, 2: vertical, 3: 135deg
        if (ay <= ax * 0.4142) dir[i] = 0;
        else if (ay >= ax * 2.4142) dir[i] = 2;
        else dir[i] = (gx > 0) === (gy > 0) ? 1 : 3;
      }
    }
    const state = new Uint8Array(w * h); // 0 none, 1 weak, 2 strong
    const stack = [];
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x, m = mag[i];
        if (m <= low) continue;
        let a, b;
        switch (dir[i]) {
          case 0: a = mag[i - 1]; b = mag[i + 1]; break;
          case 2: a = mag[i - w]; b = mag[i + w]; break;
          case 1: a = mag[i - w - 1]; b = mag[i + w + 1]; break;
          default: a = mag[i - w + 1]; b = mag[i + w - 1];
        }
        if (m > a && m >= b) {
          if (m > high) { state[i] = 2; stack.push(i); } else state[i] = 1;
        }
      }
    }
    while (stack.length) {
      const i = stack.pop();
      for (const d of [-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1]) {
        if (state[i + d] === 1) { state[i + d] = 2; stack.push(i + d); }
      }
    }
    const out = new Uint8Array(w * h);
    for (let i = 0; i < out.length; i++) out[i] = state[i] === 2 ? 255 : 0;
    return out;
  }

  function morph(src, w, h, k, dilate) {
    const r = (k - 1) >> 1;
    const tmp = new Uint8Array(w * h), out = new Uint8Array(w * h);
    const pick = dilate ? Math.max : Math.min;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let v = dilate ? 0 : 255;
      for (let i = -r; i <= r; i++) { const xx = x + i; if (xx >= 0 && xx < w) v = pick(v, src[y * w + xx]); }
      tmp[y * w + x] = v;
    }
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let v = dilate ? 0 : 255;
      for (let i = -r; i <= r; i++) { const yy = y + i; if (yy >= 0 && yy < h) v = pick(v, tmp[yy * w + x]); }
      out[y * w + x] = v;
    }
    return out;
  }

  function close(src, w, h, k, iterations) {
    let m = src;
    for (let i = 0; i < iterations; i++) m = morph(m, w, h, k, true);
    for (let i = 0; i < iterations; i++) m = morph(m, w, h, k, false);
    return m;
  }

  function otsu(gray) {
    const hist = new Float64Array(256);
    for (let i = 0; i < gray.length; i++) hist[gray[i]]++;
    const n = gray.length;
    let sum = 0; for (let t = 0; t < 256; t++) sum += t * hist[t];
    let sumB = 0, wB = 0, best = 0, thr = 0;
    for (let t = 0; t < 256; t++) {
      wB += hist[t]; if (!wB) continue;
      const wF = n - wB; if (!wF) break;
      sumB += t * hist[t];
      const mB = sumB / wB, mF = (sum - sumB) / wF;
      const between = wB * wF * (mB - mF) ** 2;
      if (between > best) { best = between; thr = t; }
    }
    return thr;
  }

  function threshold(gray, t) {
    const out = new Uint8Array(gray.length);
    for (let i = 0; i < gray.length; i++) out[i] = gray[i] > t ? 255 : 0;
    return out;
  }

  // CLAHE (contrast-limited adaptive histogram equalization), 8x8 tiles.
  function clahe(gray, w, h, clip = 3.0, tiles = 8) {
    const tw = Math.ceil(w / tiles), th = Math.ceil(h / tiles);
    const luts = [];
    for (let ty = 0; ty < tiles; ty++) for (let tx = 0; tx < tiles; tx++) {
      const hist = new Float64Array(256);
      let n = 0;
      for (let y = ty * th; y < Math.min(h, (ty + 1) * th); y++)
        for (let x = tx * tw; x < Math.min(w, (tx + 1) * tw); x++) { hist[gray[y * w + x]]++; n++; }
      const limit = Math.max(1, (clip * n) / 256);
      let excess = 0;
      for (let i = 0; i < 256; i++) if (hist[i] > limit) { excess += hist[i] - limit; hist[i] = limit; }
      for (let i = 0; i < 256; i++) hist[i] += excess / 256;
      const lut = new Uint8Array(256);
      let c = 0;
      for (let i = 0; i < 256; i++) { c += hist[i]; lut[i] = Math.min(255, Math.round((c * 255) / Math.max(1, n))); }
      luts.push(lut);
    }
    const out = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      const fy = (y + 0.5) / th - 0.5, y0 = Math.max(0, Math.floor(fy)), y1 = Math.min(tiles - 1, y0 + 1);
      const ay = Math.min(1, Math.max(0, fy - y0));
      for (let x = 0; x < w; x++) {
        const fx = (x + 0.5) / tw - 0.5, x0 = Math.max(0, Math.floor(fx)), x1 = Math.min(tiles - 1, x0 + 1);
        const ax = Math.min(1, Math.max(0, fx - x0));
        const v = gray[y * w + x];
        const top = luts[y0 * tiles + x0][v] * (1 - ax) + luts[y0 * tiles + x1][v] * ax;
        const bot = luts[y1 * tiles + x0][v] * (1 - ax) + luts[y1 * tiles + x1][v] * ax;
        out[y * w + x] = Math.round(top * (1 - ay) + bot * ay);
      }
    }
    return out;
  }

  // ------------------------------------------------------------ geometry
  function orderPoints(pts) {
    const s = pts.map(p => p[0] + p[1]), d = pts.map(p => p[1] - p[0]);
    const idx = (arr, f) => arr.indexOf(f(...arr));
    return [pts[idx(s, Math.min)], pts[idx(d, Math.min)], pts[idx(s, Math.max)], pts[idx(d, Math.max)]];
  }

  function polyArea(p) {
    let a = 0;
    for (let i = 0; i < p.length; i++) { const q = p[(i + 1) % p.length]; a += p[i][0] * q[1] - q[0] * p[i][1]; }
    return Math.abs(a) / 2;
  }

  function convexHull(points) {
    const pts = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    if (pts.length < 3) return pts;
    const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const lower = [], upper = [];
    for (const p of pts) { while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop(); lower.push(p); }
    for (let i = pts.length - 1; i >= 0; i--) { const p = pts[i]; while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop(); upper.push(p); }
    return lower.slice(0, -1).concat(upper.slice(0, -1));
  }

  function perimeter(p) {
    let s = 0;
    for (let i = 0; i < p.length; i++) { const q = p[(i + 1) % p.length]; s += Math.hypot(q[0] - p[i][0], q[1] - p[i][1]); }
    return s;
  }

  // Ramer-Douglas-Peucker on a closed polygon (like cv2.approxPolyDP).
  function approxPoly(poly, eps) {
    const n = poly.length;
    if (n <= 4) return poly.slice();
    const segDist = (p, a, b) => {
      const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy) || 1e-9;
      return Math.abs(dy * p[0] - dx * p[1] + b[0] * a[1] - b[1] * a[0]) / L;
    };
    const rdp = (pts) => {
      let dmax = 0, idx = 0;
      for (let i = 1; i < pts.length - 1; i++) { const d = segDist(pts[i], pts[0], pts[pts.length - 1]); if (d > dmax) { dmax = d; idx = i; } }
      if (dmax > eps) return rdp(pts.slice(0, idx + 1)).slice(0, -1).concat(rdp(pts.slice(idx)));
      return [pts[0], pts[pts.length - 1]];
    };
    // split at the two mutually farthest vertices
    let a = 0, b = 0, best = -1;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const d = (poly[i][0] - poly[j][0]) ** 2 + (poly[i][1] - poly[j][1]) ** 2;
      if (d > best) { best = d; a = i; b = j; }
    }
    const chain1 = [], chain2 = [];
    for (let i = a; i !== b; i = (i + 1) % n) chain1.push(poly[i]); chain1.push(poly[b]);
    for (let i = b; i !== a; i = (i + 1) % n) chain2.push(poly[i]); chain2.push(poly[a]);
    return rdp(chain1).slice(0, -1).concat(rdp(chain2).slice(0, -1));
  }

  // Connected components (8-neighbour) -> convex hull of each, largest first.
  // The hull of a component equals the hull of its outer contour.
  function componentHulls(bin, w, h, keep) {
    const label = new Int32Array(w * h);
    const comps = [];
    let next = 1;
    const stack = [];
    for (let s = 0; s < bin.length; s++) {
      if (!bin[s] || label[s]) continue;
      const minX = new Map(), maxX = new Map();
      label[s] = next; stack.push(s);
      let count = 0;
      while (stack.length) {
        const i = stack.pop(); count++;
        const x = i % w, y = (i - x) / w;
        if (!minX.has(y) || x < minX.get(y)) minX.set(y, x);
        if (!maxX.has(y) || x > maxX.get(y)) maxX.set(y, x);
        for (let dy = -1; dy <= 1; dy++) {
          const yy = y + dy; if (yy < 0 || yy >= h) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx; if (xx < 0 || xx >= w) continue;
            const j = yy * w + xx;
            if (bin[j] && !label[j]) { label[j] = next; stack.push(j); }
          }
        }
      }
      next++;
      if (count < 20) continue;
      const pts = [];
      for (const [y, x] of minX) { pts.push([x, y]); pts.push([maxX.get(y), y]); }
      const hull = convexHull(pts);
      comps.push({ hull, area: polyArea(hull) });
    }
    comps.sort((a, b) => b.area - a.area);
    return comps.slice(0, keep).map(c => c.hull);
  }

  // ------------------------------------------------------------ detector
  function edgeMaps(blurred, w, h) {
    const v = median(blurred), sigma = 0.33;
    const lo = Math.max(0, Math.floor((1 - sigma) * v)), hi = Math.min(255, Math.floor((1 + sigma) * v));
    const edges = (img, a, b) => close(canny(img, w, h, a, b), w, h, 3, 2);
    const maps = [
      edges(blurred, lo, hi),
      edges(blurred, 75, 200),
      edges(blurred, 20, 60),
      edges(clahe(blurred, w, h), 30, 90),
      close(threshold(blurred, otsu(blurred)), w, h, 7, 2),
    ];
    return maps;
  }

  function median(a) {
    const hist = new Uint32Array(256);
    for (let i = 0; i < a.length; i++) hist[a[i]]++;
    let c = 0;
    for (let t = 0; t < 256; t++) { c += hist[t]; if (c >= a.length / 2) return t; }
    return 255;
  }

  // Per side: mean brightness step (inside - outside), the fraction of samples
  // showing a real step, and whether the side lies on the image border.
  // A real paper edge steps along most of its length (even if slightly bent);
  // a line through the page next to some dark text does not.
  function sideSteps(rect, gray, w, h, offsets = [4, 8], borderFrac = 0.03) {
    const border = borderFrac * Math.min(w, h);
    const cx = (rect[0][0] + rect[1][0] + rect[2][0] + rect[3][0]) / 4;
    const cy = (rect[0][1] + rect[1][1] + rect[2][1] + rect[3][1]) / 4;
    const sample = (x, y) => gray[Math.min(h - 1, Math.max(0, Math.round(y))) * w + Math.min(w - 1, Math.max(0, Math.round(x)))];
    const means = [], fracs = [], onBorder = [];
    for (let i = 0; i < 4; i++) {
      const p = rect[i], q = rect[(i + 1) % 4];
      const xs = [p[0], q[0]], ys = [p[1], q[1]];
      onBorder.push(Math.max(...xs) <= border || Math.min(...xs) >= w - 1 - border ||
                    Math.max(...ys) <= border || Math.min(...ys) >= h - 1 - border);
      let nx = -(q[1] - p[1]), ny = q[0] - p[0];
      const L = Math.hypot(nx, ny) || 1e-9; nx /= L; ny /= L;
      if (((p[0] + q[0]) / 2 - cx) * nx + ((p[1] + q[1]) / 2 - cy) * ny < 0) { nx = -nx; ny = -ny; }
      let bestF = -1, bestM = 0;
      for (const off of offsets) {
        let sum = 0, pos = 0;
        for (let k = 0; k < 30; k++) {
          const t = 0.1 + (0.8 * k) / 29;
          const x = p[0] + (q[0] - p[0]) * t, y = p[1] + (q[1] - p[1]) * t;
          const d = sample(x - nx * off, y - ny * off) - sample(x + nx * off, y + ny * off);
          sum += d; if (d > 8) pos++;
        }
        const f = pos / 30, m = sum / 30;
        if (f > bestF || (f === bestF && m > bestM)) { bestF = f; bestM = m; }
      }
      fracs.push(bestF); means.push(bestM);
    }
    return { means, fracs, onBorder };
  }

  // Fraction of pixels along a thick line that are set in `bin`.
  function lineSupport(bin, w, h, p, q, half = 2) {
    let hit = 0, total = 0;
    const len = Math.max(1, Math.ceil(Math.hypot(q[0] - p[0], q[1] - p[1])));
    for (let k = 0; k <= len; k++) {
      const x = p[0] + ((q[0] - p[0]) * k) / len, y = p[1] + ((q[1] - p[1]) * k) / len;
      for (let dy = -half; dy <= half; dy++) for (let dx = -half; dx <= half; dx++) {
        const xx = Math.round(x + dx), yy = Math.round(y + dy);
        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
        total++; if (bin[yy * w + xx]) hit++;
      }
    }
    return [hit, total];
  }

  function scoreQuad(quad, support, gray, w, h, minArea = 0.10) {
    const areaRatio = polyArea(quad) / (w * h);
    if (areaRatio < minArea || areaRatio > 0.98) return -1;
    const rect = orderPoints(quad);
    for (let i = 0; i < 4; i++) {
      const a = rect[(i + 3) % 4], b = rect[i], c = rect[(i + 1) % 4];
      const v1 = [a[0] - b[0], a[1] - b[1]], v2 = [c[0] - b[0], c[1] - b[1]];
      const cos = Math.abs((v1[0] * v2[0] + v1[1] * v2[1]) / (Math.hypot(...v1) * Math.hypot(...v2) + 1e-9));
      if (cos > 0.7) return -1;
    }
    const { means, fracs, onBorder } = sideSteps(rect, gray, w, h);
    const im = means.filter((_, i) => !onBorder[i]), inf = fracs.filter((_, i) => !onBorder[i]);
    if (im.length < 2 || Math.min(...im) < 6 || Math.min(...inf) < 0.4) return -1;
    const contrast = Math.min(...im);
    let hit = 0, total = 0;
    for (let i = 0; i < 4; i++) {
      if (onBorder[i]) continue;
      const [a, b] = lineSupport(support, w, h, rect[i], rect[(i + 1) % 4]);
      hit += a; total += b;
    }
    const sup = total ? hit / total : 0;
    return sup * (Math.min(contrast, 40) / 40) * Math.sqrt(areaRatio);
  }

  function paperFillsFrame(blurred) {
    let mean = 0;
    for (let i = 0; i < blurred.length; i++) mean += blurred[i];
    mean /= blurred.length;
    let v = 0;
    for (let i = 0; i < blurred.length; i++) v += (blurred[i] - mean) ** 2;
    if (Math.sqrt(v / blurred.length) < 5) return false;
    const t = otsu(blurred);
    let n = 0, s = 0;
    for (let i = 0; i < blurred.length; i++) if (blurred[i] > t) { n++; s += blurred[i]; }
    return n / blurred.length >= 0.5 && s / n > 120;
  }

  /**
   * Detect the document in an RGBA image.
   * Returns { corners: [[x,y] x4 TL,TR,BR,BL] in full-res pixels | null,
   *           fullFrame, steps: { gray, blurred, edges, w, h, cornersSmall } }
   */
  function detect(rgba, W, H) {
    const scale = H / PROCESS_HEIGHT;
    const w = Math.max(1, Math.round(W / scale)), h = PROCESS_HEIGHT;
    const small = resizeArea(rgba, W, H, w, h);
    const gray = toGray(small, w, h);                      // 1. grayscale
    const blurred = gaussianBlur(gray, w, h, 5, 0);        // 2. Gaussian filter
    const maps = edgeMaps(blurred, w, h);                  // 3. Canny (+ variants)
    const support = morph(canny(blurred, w, h, 15, 45), w, h, 3, true);

    let best = null, bestScore = 0;                        // 4. contours -> quads
    for (const m of maps) {
      for (const hull of componentHulls(m, w, h, 8)) {
        const peri = perimeter(hull);
        for (const eps of [0.02, 0.03, 0.05, 0.08]) {
          const ap = approxPoly(hull, eps * peri);
          if (ap.length === 4) {
            // A loose approximation of a 5+ sided region (page corner cut off
            // by the frame) would crop part of the page: keep >= 90% of its area.
            if (polyArea(ap) >= 0.90 * polyArea(hull)) {
              const s = scoreQuad(ap, support, blurred, w, h);
              if (s > bestScore) { bestScore = s; best = ap; }
            }
            break;
          }
        }
      }
    }
    let fullFrame = false, quad = null;
    if (best && bestScore > 0.05) quad = orderPoints(best);
    else if (paperFillsFrame(blurred)) { fullFrame = true; quad = [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]; }

    const steps = { w, h, small, gray, blurred, edges: maps[0], cornersSmall: quad };
    if (!quad) return { corners: null, fullFrame, steps };
    const sx = W / w, sy = H / h;
    return { corners: quad.map(p => [p[0] * sx, p[1] * sy]), fullFrame, steps };
  }

  // -------------------------------------------------------------- warping
  // Solve for 3x3 homography H mapping src[i] -> dst[i] (Gaussian elimination).
  function homography(src, dst) {
    const A = [], b = [];
    for (let i = 0; i < 4; i++) {
      const [x, y] = src[i], [u, v] = dst[i];
      A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u);
      A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v);
    }
    for (let c = 0; c < 8; c++) {
      let p = c;
      for (let r = c + 1; r < 8; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
      [A[c], A[p]] = [A[p], A[c]]; [b[c], b[p]] = [b[p], b[c]];
      for (let r = 0; r < 8; r++) {
        if (r === c) continue;
        const f = A[r][c] / A[c][c];
        for (let k = c; k < 8; k++) A[r][k] -= f * A[c][k];
        b[r] -= f * b[c];
      }
    }
    const hm = b.map((v, i) => v / A[i][i]);
    return [hm[0], hm[1], hm[2], hm[3], hm[4], hm[5], hm[6], hm[7], 1];
  }

  /** Perspective-warp the quad `corners` (TL,TR,BR,BL) of an RGBA image to a flat rectangle. */
  function warp(rgba, W, H, corners, maxPixels = 4.5e6) {
    const [tl, tr, br, bl] = corners;
    const d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
    let ow = Math.max(d(br, bl), d(tr, tl)), oh = Math.max(d(tr, br), d(tl, bl));
    const k = Math.min(1, Math.sqrt(maxPixels / (ow * oh)));
    ow = Math.max(1, Math.round(ow * k)); oh = Math.max(1, Math.round(oh * k));
    // inverse mapping: output pixel -> source pixel
    const M = homography([[0, 0], [ow - 1, 0], [ow - 1, oh - 1], [0, oh - 1]], corners);
    const out = new Uint8ClampedArray(ow * oh * 4);
    for (let y = 0; y < oh; y++) {
      for (let x = 0; x < ow; x++) {
        const z = M[6] * x + M[7] * y + 1;
        const sx = (M[0] * x + M[1] * y + M[2]) / z, sy = (M[3] * x + M[4] * y + M[5]) / z;
        const x0 = Math.floor(sx), y0 = Math.floor(sy), fx = sx - x0, fy = sy - y0;
        const o = (y * ow + x) * 4;
        if (x0 < 0 || y0 < 0 || x0 >= W - 1 || y0 >= H - 1) {
          const cx = Math.min(W - 1, Math.max(0, Math.round(sx))), cy = Math.min(H - 1, Math.max(0, Math.round(sy)));
          const i = (cy * W + cx) * 4;
          out[o] = rgba[i]; out[o + 1] = rgba[i + 1]; out[o + 2] = rgba[i + 2]; out[o + 3] = 255;
          continue;
        }
        const i00 = (y0 * W + x0) * 4, i10 = i00 + 4, i01 = i00 + W * 4, i11 = i01 + 4;
        for (let c = 0; c < 3; c++) {
          out[o + c] = (rgba[i00 + c] * (1 - fx) + rgba[i10 + c] * fx) * (1 - fy) +
                       (rgba[i01 + c] * (1 - fx) + rgba[i11 + c] * fx) * fy;
        }
        out[o + 3] = 255;
      }
    }
    return { data: out, width: ow, height: oh };
  }

  /** "Scanner look": adaptive Gaussian threshold (block 21, C 10) -> RGBA black & white. */
  function scanEffect(rgba, w, h, block = 21, C = 10) {
    const gray = toGray(rgba, w, h);
    const mean = gaussianBlur(gray, w, h, block, 0, true);
    const out = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < gray.length; i++) {
      const v = gray[i] > mean[i] - C ? 255 : 0;
      out[i * 4] = out[i * 4 + 1] = out[i * 4 + 2] = v; out[i * 4 + 3] = 255;
    }
    return out;
  }

  /**
   * Color "scan": removes shadows and uneven light while keeping colors.
   * The paper's illumination is estimated at low resolution (a morphological
   * closing removes the dark text), then every pixel is divided by it.
   */
  function enhanceColor(rgba, w, h) {
    const f = Math.max(1, Math.round(Math.max(w, h) / 400));   // work at ~400 px
    const sw = Math.max(1, Math.round(w / f)), sh = Math.max(1, Math.round(h / f));
    const small = toGray(resizeArea(rgba, w, h, sw, sh), sw, sh);
    // closing (max then min filter) removes dark text but keeps the sharp edge
    // of a cast shadow, so no halo is left where the shadow ends
    const light = gaussianBlur(close(small, sw, sh, 5, 2), sw, sh, 5, 0, true);
    const out = new Uint8ClampedArray(rgba.length);
    for (let y = 0; y < h; y++) {
      const fy = Math.min(sh - 1, Math.max(0, (y + 0.5) / f - 0.5)), y0 = Math.floor(fy), y1 = Math.min(sh - 1, y0 + 1), ay = fy - y0;
      for (let x = 0; x < w; x++) {
        const fx = Math.min(sw - 1, Math.max(0, (x + 0.5) / f - 0.5)), x0 = Math.floor(fx), x1 = Math.min(sw - 1, x0 + 1), ax = fx - x0;
        const L = (light[y0 * sw + x0] * (1 - ax) + light[y0 * sw + x1] * ax) * (1 - ay) +
                  (light[y1 * sw + x0] * (1 - ax) + light[y1 * sw + x1] * ax) * ay;
        const k = 245 / Math.max(L, 30);
        const i = (y * w + x) * 4;
        for (let c = 0; c < 3; c++) {
          const v = rgba[i + c] * k;                       // flatten the light
          out[i + c] = v > 255 ? 255 : (v - 128) * 1.15 + 128;  // a little contrast
        }
        out[i + 3] = 255;
      }
    }
    return out;
  }

  const api = { edgeMaps, componentHulls, perimeter, approxPoly, polyArea, scoreQuad, sideSteps, resizeArea, toGray, gaussianBlur, canny, morph, detect, warp, scanEffect, enhanceColor, orderPoints, homography,
                _internals: { toGray, gaussianBlur, canny, close, otsu, clahe, convexHull, approxPoly } };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.DocScanner = api;
})(typeof self !== 'undefined' ? self : this);
