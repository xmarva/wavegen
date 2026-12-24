/* Wavegrid page: data in, map out. All numerics live in engine.js, run in a Worker. */
{
const E = WavegridEngine(), $ = id => document.getElementById(id), root = document.documentElement;
const still = matchMedia('(prefers-reduced-motion: reduce)');
const esc = s => String(s).replace(/[&<>"']/g, c => '&#' + c.charCodeAt(0) + ';');
const num = (v, d = 3) => !isFinite(v) ? '–' : (Math.abs(v) >= 1e5 || (v !== 0 && Math.abs(v) < 1e-3)) ? v.toExponential(2).replace('e', '·10^').replace('+', '') : v.toLocaleString('en', { maximumSignificantDigits: d, useGrouping: Math.abs(v) >= 1e4 }).replace('-', '−');
const pct = v => Math.round(v * 100) + '%';

/* ------------------------------------------------ demo datasets */
const SETS = {
  storm_wind: {
    name: 'Wind in Storm Ciarán', unit: 'm/s', dUnit: '10⁻⁵ s⁻¹', dk: 100, digits: 1,
    note: '353 airports, 2 November 2023, 06:00 UTC',
  },
  storm_pressure: { name: 'Pressure in the storm', unit: 'hPa', dUnit: 'hPa/100 km', dk: 100, note: '351 airports, sea-level pressure (QNH)' },
  alps_gps: { name: 'Alps moving, by GPS', unit: 'mm/yr', dUnit: '10⁻⁹/yr', dk: 1000, note: '186 stations relative to stable Eurasia' },
  bushveld_gravity: { name: 'Bushveld gravity', unit: 'mGal', dUnit: 'mGal/km', dk: 1, note: '3877 ground measurements, South Africa' },
};

/* ------------------------------------------------ state */
const S = { set: 'storm_wind', text: '', cols: null, layer: null, scheme: 'block', doc: 'methods', opts: { kernel: 'auto', trend: false, vectorMode: 'helmholtz' }, unit: '', names: null };
let run = null; // everything derived from the current fit
let worker = null, seq = 0; const waiting = new Map();

function startWorker() {
  if (worker) worker.terminate();
  for (const w of waiting.values()) w.no(new Error('CANCELLED')); waiting.clear();
  const body = () => {
    let M, data; const send = (id, m, t) => postMessage(Object.assign({ id }, m), t || []);
    onmessage = ({ data: q }) => {
      try {
        let r;
        if (q.cmd === 'fit') {
          const P = E.toPlane(q.table, q.geographic); data = P.data;
          M = E.fit(data, q.opts, v => send(q.id, { progress: v }));
          r = Object.assign({}, M); delete r.factor; r.blocks = M.blocks.map(b => Object.assign({}, b)); r.dual = M.factor.dual;
        } else if (q.cmd === 'sd') r = E.gridSd(M, q.op, q.grid);
        else if (q.cmd === 'resolution') r = E.resolution(M);
        else if (q.cmd === 'cv') r = E.crossValidate(M, data, q.scheme);
        else if (q.cmd === 'suggest') r = E.suggest(M, q.count);
        else if (q.cmd === 'export') r = q.ops.map(o => q.grid ? { mean: E.predict(M, o, q.X, q.Y, true).mean, sd: E.gridSd(M, o, q.grid) } : E.predict(M, o, q.X, q.Y));
        send(q.id, { done: r });
      } catch (e) { send(q.id, { error: e.message }); }
    };
  };
  worker = new Worker(URL.createObjectURL(new Blob([`const E=(${WavegridEngine.toString()})();(${body.toString()})()`], { type: 'text/javascript' })));
  worker.onmessage = ({ data: m }) => { const w = waiting.get(m.id); if (!w) return; if ('progress' in m) return w.tick && w.tick(m.progress); waiting.delete(m.id); m.error ? w.no(new Error(m.error)) : w.ok(m.done); };
}
const ask = (cmd, args, tick) => new Promise((ok, no) => { const id = ++seq; waiting.set(id, { ok, no, tick }); worker.postMessage(Object.assign({ id, cmd }, args)); });

/* ------------------------------------------------ layers */
function layersOf(M) {
  const u = run.unit, du = run.dUnit, k = run.dk;
  return M.vector ? [
    { id: 'speed', name: 'Speed', unit: u, kind: 'seq', note: 'Vector magnitude. The uncertainty is per component.' },
    { id: 'curl', name: 'Curl', unit: du, k, kind: 'div', sd: 'curl', note: 'Rotation of the field: red is counter-clockwise, blue clockwise. Pale areas are indistinguishable from zero.' },
    { id: 'div', name: 'Divergence', unit: du, k, kind: 'div', sd: 'div', note: 'Red spreads apart, blue converges. Pale areas are indistinguishable from zero.' },
    { id: 'strain', name: 'Strain rate', unit: du, k, kind: 'seq', note: 'Second invariant of the strain-rate tensor. Noise inflates it where data are sparse.' },
    { id: 'sd', name: 'Uncertainty', unit: u, kind: 'sd', note: 'Standard deviation of one component.' },
  ] : [
    { id: 'f', name: 'Value', unit: u, kind: 'seq', note: 'Contours are labelled in the units of the data.' },
    { id: 'grad', name: 'Gradient', unit: du, k, kind: 'seq', note: 'How steeply the field changes. An exact derivative, not a difference of neighbouring cells.' },
    { id: 'sd', name: 'Uncertainty', unit: u, kind: 'sd', note: 'Standard deviation of the field.' },
  ];
}
const dark = () => getComputedStyle(root).colorScheme === 'dark' || (getComputedStyle(root).colorScheme !== 'light' && matchMedia('(prefers-color-scheme: dark)').matches);
const RAMP = {
  seq: ['#e3f1f3', '#a6d6dd', '#5baec6', '#2a7dac', '#1d4e8a', '#1a2a58'], sd: ['#fcf5e8', '#f4d6a2', '#e4a05a', '#bb6430', '#71321f'],
  div: ['#17457f', '#4d8abf', '#b3cfe0', '#f1f1ee', '#ecbfb0', '#cf6350', '#8c1c22'],
};
const DARK = { seq: ['#152631', '#1a4560', '#226f98', '#3f9fbf', '#8bd0d8', '#e4f5f0'], sd: ['#231d18', '#5b3521', '#a35a2e', '#dd9a57', '#f8dcae'], div: ['#8fc4ee', '#3f86c2', '#27506f', '#262d33', '#6e3b34', '#cf6350', '#f7a996'] };
const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
function ramp(kind, isDark) { // 256-step table, linear light interpolation is close enough between these stops
  const c = (isDark ? DARK : RAMP)[kind].map(rgb), t = new Uint8Array(768);
  for (let i = 0; i < 256; i++) { const p = i / 255 * (c.length - 1), a = Math.min(c.length - 2, p | 0), f = p - a; for (let q = 0; q < 3; q++) t[i * 3 + q] = c[a][q] + f * (c[a + 1][q] - c[a][q]); }
  return t;
}
const css = n => { const s = document.createElement('span'); s.style.color = `var(--${n})`; document.body.append(s); const c = getComputedStyle(s).color; s.remove(); return c; };

/* ------------------------------------------------ view: plane <-> pixels */
function makeView(W, H, b) {
  const rx = Math.max((b[1] - b[0]) / 2, 1e-9), ry = Math.max((b[3] - b[2]) / 2, 1e-9), cx = (b[0] + b[1]) / 2, cy = (b[2] + b[3]) / 2;
  let kx = W / (2.14 * rx), ky = H / (2.14 * ry); if (!run.mixed) kx = ky = Math.min(kx, ky);
  return { W, H, kx, ky, cx, cy, px: (x, y) => [W / 2 + (x - cx) * kx, H / 2 - (y - cy) * ky], un: (X, Y) => [cx + (X - W / 2) / kx, cy - (Y - H / 2) / ky] };
}
function gridFor(V, M, n) { // the part of the view the model covers
  const [xa, xb, ya, yb] = M.bbox, a = V.un(0, V.H), b = V.un(V.W, 0);
  const x0 = Math.max(a[0], xa - 0.55 * M.pad[0]), x1 = Math.min(b[0], xb + 0.55 * M.pad[0]), y0 = Math.max(a[1], ya - 0.55 * M.pad[1]), y1 = Math.min(b[1], yb + 0.55 * M.pad[1]);
  const w = (x1 - x0) * V.kx, h = (y1 - y0) * V.ky, s = Math.max(w, h) / (n - 1), nx = Math.max(6, Math.round(w / s) + 1), ny = Math.max(6, Math.round(h / s) + 1);
  return { nx, ny, x0, y0, dx: (x1 - x0) / (nx - 1), dy: (y1 - y0) / (ny - 1) };
}
const planeGrid = ([x0, x1], [y0, y1], n) => { const w = x1 - x0, h = y1 - y0, s = run.mixed ? 0 : Math.max(w, h) / (n - 1), nx = s ? Math.max(4, Math.ceil(w / s) + 1) : n, ny = s ? Math.max(4, Math.ceil(h / s) + 1) : n; return { nx, ny, x0, y0, dx: w / (nx - 1), dy: h / (ny - 1) }; };
function bilinear(g, a, x, y) {
  const u = Math.min(g.nx - 1.001, Math.max(0, (x - g.x0) / g.dx)), v = Math.min(g.ny - 1.001, Math.max(0, (y - g.y0) / g.dy)), i = u | 0, j = v | 0, p = u - i, q = v - j, o = j * g.nx + i;
  return (1 - q) * ((1 - p) * a[o] + p * a[o + 1]) + q * ((1 - p) * a[o + g.nx] + p * a[o + g.nx + 1]);
}
const covers = (g, x, y) => x >= g.x0 && y >= g.y0 && x <= g.x0 + (g.nx - 1) * g.dx && y <= g.y0 + (g.ny - 1) * g.dy;

/* ------------------------------------------------ fields on the fine grid */
function compute(minWave) {
  const M = run.M, g = run.grid, f = {}, G = (o, k = 1) => { const a = E.gridMean(M, o, g, minWave); if (k !== 1) for (let i = 0; i < a.length; i++) a[i] *= k; return a; };
  if (M.vector) {
    f.u = G('u'); f.v = G('v'); f.speed = f.u.map((u, i) => Math.hypot(u, f.v[i])); f.curl = G('curl', run.dk); f.div = G('div', run.dk);
    const a = G('exx', run.dk), b = G('eyy', run.dk), c = G('exy', run.dk); f.strain = a.map((v, i) => Math.sqrt(v * v + b[i] * b[i] + 2 * c[i] * c[i]));
  } else { f.f = G('f'); const a = G('fx', run.dk), b = G('fy', run.dk); f.grad = a.map((v, i) => Math.hypot(v, b[i])); }
  return f;
}
const smooth = (a, b, v) => { const t = Math.min(1, Math.max(0, (v - a) / (b - a))); return t * t * (3 - 2 * t); };
function spread() { // posterior sd on the fine grid, and how much of the field is known there
  const g = run.grid, s = run.sd, n = g.nx * g.ny, up = a => { const o = new Float64Array(n); for (let r = 0; r < g.ny; r++) for (let i = 0; i < g.nx; i++) o[r * g.nx + i] = bilinear(run.coarse, a, g.x0 + i * g.dx, g.y0 + r * g.dy); return o; };
  run.fine = { sd: up(s.main) }; for (const k of ['curl', 'div']) if (s[k]) run.fine[k] = up(s[k]);
  // the model ends a little outside the data; where that edge is in view, fade towards it instead of cutting
  const V = run.view, a = V.un(0, V.H), b = V.un(V.W, 0), [fx, fy] = run.M.pad.map(p => 0.4 * p), x1 = g.x0 + (g.nx - 1) * g.dx, y1 = g.y0 + (g.ny - 1) * g.dy, eps = 1e-6 * (b[0] - a[0]), epsY = 1e-6 * (b[1] - a[1]);
  const edge = (p, lo, hi, w, l, h) => (l ? smooth(0, w, p - lo) : 1) * (h ? smooth(0, w, hi - p) : 1);
  run.known = run.fine.sd.map((v, o) => (1 - smooth(0.5, 0.92, v / run.M.report.signal)) * edge(g.x0 + (o % g.nx) * g.dx, g.x0, x1, fx, g.x0 > a[0] + eps, x1 < b[0] - eps) * edge(g.y0 + Math.floor(o / g.nx) * g.dy, g.y0, y1, fy, g.y0 > a[1] + epsY, y1 < b[1] - epsY));
}
function ranges() {
  const f = run.full, out = {};
  const take = (a, lo, hi) => { const v = []; for (let i = 0; i < a.length; i++) if (!run.known || run.known[i] > 0.5) v.push(a[i]); if (v.length < 20) v.push(...a); v.sort((p, q) => p - q); return [v[Math.floor(lo * (v.length - 1))], v[Math.floor(hi * (v.length - 1))]]; };
  for (const k in f) { if (k === 'u' || k === 'v') continue; if (k === 'curl' || k === 'div') { const m = Math.max(...take(f[k].map(Math.abs), 0, 0.98)); out[k] = [-m, m]; } else out[k] = k === 'f' ? take(f[k], 0.002, 0.998) : [0, take(f[k], 0, 0.995)[1]]; }
  if (run.fine) out.sd = [0, Math.max(...take(run.fine.sd, 0, 1))];
  run.range = out;
}

/* ------------------------------------------------ drawing */
let landPath = null;
const decode = s => { const o = []; let i = 0, x = 0, y = 0; const n = () => { let r = 0, m = 1, c; do { c = s.charCodeAt(i++) - 63; r += (c & 31) * m; m *= 32; } while (c >= 32); return r & 1 ? -(r + 1) / 2 : r / 2; }; while (i < s.length) { x += n(); y += n(); o.push([x / 50, y / 50]); } return o; };
function basemap(V) {
  if (!run.proj) return null;
  if (landPath && landPath.key === run.key && landPath.W === V.W && landPath.H === V.H) return landPath;
  const P = run.proj, land = new Path2D(), coast = new Path2D(), borders = new Path2D(), far = 40000, anti = [P.lon0 > 0 ? P.lon0 - 180 : P.lon0 + 180, -P.lat0];
  const pt = q => { const a = P.fwd(q[0], q[1]); return V.px(Math.max(-1e6, Math.min(1e6, a[0])), Math.max(-1e6, Math.min(1e6, a[1]))); };
  let flip = false;
  for (const s of WG_LAND) {
    const r = decode(s); let hit = false; const p = r.map(pt);
    for (let i = 0, j = r.length - 1; i < r.length; j = i++) if ((r[i][1] > anti[1]) !== (r[j][1] > anti[1]) && anti[0] < (r[j][0] - r[i][0]) * (anti[1] - r[i][1]) / (r[j][1] - r[i][1]) + r[i][0]) hit = !hit;
    if (hit) flip = !flip; // a ring around the antipode fills inside out
    p.forEach((q, i) => i ? land.lineTo(q[0], q[1]) : land.moveTo(q[0], q[1])); land.closePath();
    let on = false; p.forEach((q, i) => { const seam = Math.abs(r[i][0]) > 179.97 || r[i][1] < -89, near = Math.abs(q[0]) < far && Math.abs(q[1]) < far; if (seam || !near) { on = false; return; } on ? coast.lineTo(q[0], q[1]) : coast.moveTo(q[0], q[1]); on = true; });
  }
  if (flip) land.rect(-1e7, -1e7, 2e7, 2e7);
  for (const s of WG_BORDERS) decode(s).map(pt).forEach((q, i) => i ? borders.lineTo(q[0], q[1]) : borders.moveTo(q[0], q[1]));
  return landPath = { key: run.key, W: V.W, H: V.H, land, coast, borders };
}
const nice = (span, n) => { const r = span / n, p = 10 ** Math.floor(Math.log10(r)), m = r / p; return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p; };
function layerImage(isDark) {
  const l = run.layer, g = run.grid, n = g.nx * g.ny, a = l.id === 'sd' ? run.fine && run.fine.sd : run.now[l.id]; if (!a) return null;
  const [lo, hi] = run.range[l.id] || [0, 1], T = ramp(l.kind, isDark), c = document.createElement('canvas'); c.width = g.nx; c.height = g.ny;
  const x = c.getContext('2d'), I = x.createImageData(g.nx, g.ny), mask = $('showMask').checked, sd = l.sd && run.fine && run.fine[l.sd];
  for (let r = 0; r < g.ny; r++) for (let i = 0; i < g.nx; i++) {
    const s = r * g.nx + i, o = ((g.ny - 1 - r) * g.nx + i) * 4, t = Math.max(0, Math.min(255, Math.round((a[s] - lo) / (hi - lo || 1) * 255))) * 3;
    let q = 1; if (mask && run.known) { if (l.id !== 'sd') q = run.known[s]; if (sd) q *= 0.12 + 0.88 * smooth(1, 2.2, Math.abs(a[s]) / (sd[s] * run.dk)); }
    I.data[o] = T[t]; I.data[o + 1] = T[t + 1]; I.data[o + 2] = T[t + 2]; I.data[o + 3] = 255 * q;
  }
  x.putImageData(I, 0, 0); return c;
}
function contours(ctx, V, a, ink, halo) {
  const g = run.grid, [lo, hi] = run.range.f, step = nice(hi - lo, 11), labels = [], taken = [];
  ctx.strokeStyle = ink; ctx.lineWidth = 0.9; ctx.globalAlpha = 0.75; ctx.beginPath();
  const vis = o => !run.known || !$('showMask').checked || run.known[o] > 0.35;
  for (let lv = Math.ceil(lo / step) * step; lv <= hi; lv += step) for (let r = 0; r < g.ny - 1; r++) for (let i = 0; i < g.nx - 1; i++) {
    const o = r * g.nx + i, v = [a[o], a[o + 1], a[o + g.nx + 1], a[o + g.nx]], e = [];
    if (Math.min(...v) > lv || Math.max(...v) <= lv || !vis(o)) continue;
    const C = [[0, 0], [1, 0], [1, 1], [0, 1]];
    for (let k = 0; k < 4; k++) { const p = v[k], q = v[(k + 1) % 4]; if ((p > lv) !== (q > lv)) { const t = (lv - p) / (q - p), m = C[k], n = C[(k + 1) % 4]; e.push(V.px(g.x0 + (i + m[0] + t * (n[0] - m[0])) * g.dx, g.y0 + (r + m[1] + t * (n[1] - m[1])) * g.dy)); } }
    for (let k = 0; k + 1 < e.length; k += 2) {
      ctx.moveTo(e[k][0], e[k][1]); ctx.lineTo(e[k + 1][0], e[k + 1][1]);
      const m = [(e[k][0] + e[k + 1][0]) / 2, (e[k][1] + e[k + 1][1]) / 2]; if ((i * 7 + r * 13) % 5 === 0 && m[0] > 60 && m[0] < V.W - 40 && m[1] > 26 && m[1] < V.H - 40) labels.push([m[0], m[1], Math.atan2(e[k + 1][1] - e[k][1], e[k + 1][0] - e[k][0]), lv]);
    }
  }
  ctx.stroke(); ctx.globalAlpha = 1; ctx.font = '500 13px Geologica,system-ui,sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.lineJoin = 'round';
  for (const [x, y, t, lv] of labels) {
    if (taken.some(q => Math.hypot(q[0] - x, q[1] - y) < (q[2] === lv ? 230 : 62))) continue; taken.push([x, y, lv]);
    ctx.save(); ctx.translate(x, y); ctx.rotate(t > Math.PI / 2 ? t - Math.PI : t < -Math.PI / 2 ? t + Math.PI : t); ctx.lineWidth = 4; ctx.strokeStyle = halo; const s = num(+lv.toPrecision(10), 5); ctx.strokeText(s, 0, 0); ctx.fillStyle = ink; ctx.fillText(s, 0, 0); ctx.restore();
  }
}
function graticule(ctx, V, ink, halo) {
  ctx.font = '13px Geologica,system-ui,sans-serif'; ctx.lineJoin = 'round'; const text = (s, x, y, al, bl) => { ctx.textAlign = al; ctx.textBaseline = bl; ctx.lineWidth = 3.5; ctx.strokeStyle = halo; ctx.strokeText(s, x, y); ctx.fillStyle = ink; ctx.fillText(s, x, y); };
  ctx.strokeStyle = ink; const P = run.proj, lab = [];
  ctx.lineWidth = 0.6; ctx.globalAlpha = 0.28; ctx.beginPath();
  if (P) {
    const c = [[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0], [0.5, 1]].map(([a, b]) => { const p = V.un(a * V.W, b * V.H); return P.inv(p[0], p[1]); });
    let lo0 = Math.min(...c.map(p => p[0])), lo1 = Math.max(...c.map(p => p[0])); const la0 = Math.min(...c.map(p => p[1])), la1 = Math.max(...c.map(p => p[1])); if (lo1 - lo0 > 180) { lo0 = P.lon0 - 90; lo1 = P.lon0 + 90; }
    const pick = s => [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30].find(v => s / v <= 6) || 30, sx = pick(lo1 - lo0), sy = pick(la1 - la0), line = (f, n) => { for (let i = 0; i <= n; i++) { const g = f(i / n), q = P.fwd(g[0], g[1]), p = V.px(q[0], q[1]); i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); } };
    const deg = (v, a, b) => { v = ((v + 540) % 360) - 180; return num(Math.abs(+v.toFixed(2)), 4) + '°' + (Math.abs(v) < 1e-9 ? '' : v > 0 ? a : b); };
    for (let v = Math.ceil(lo0 / sx) * sx; v <= lo1; v += sx) { line(t => [v, la0 + t * (la1 - la0)], 24); let y = la0; for (let i = 0; i <= 60; i++) { const t = la0 + i / 60 * (la1 - la0), q = P.fwd(v, t), p = V.px(q[0], q[1]); if (p[1] <= V.H) { y = p; break; } } if (Array.isArray(y) && y[0] > 34 && y[0] < V.W - 24) lab.push([deg(v, '°E'.replace('°', ''), '°W'.replace('°', '')), y[0], V.H - 6, 'center', 'bottom']); }
    for (let v = Math.ceil(la0 / sy) * sy; v <= la1; v += sy) { line(t => [lo0 + t * (lo1 - lo0), v], 40); for (let i = 0; i <= 200; i++) { const q = P.fwd(lo0 + i / 200 * (lo1 - lo0), v), p = V.px(q[0], q[1]); if (p[0] >= 0) { if (p[1] > 16 && p[1] < V.H - 30) lab.push([num(Math.abs(+v.toFixed(2)), 4) + '°', 6, p[1], 'left', 'middle']); break; } } }
  } else {
    const a = V.un(0, V.H), b = V.un(V.W, 0), sx = nice(b[0] - a[0], 6), sy = nice(b[1] - a[1], 5);
    for (let v = Math.ceil(a[0] / sx) * sx; v <= b[0]; v += sx) { const p = V.px(v, 0)[0]; ctx.moveTo(p, 0); ctx.lineTo(p, V.H); if (p > 50 && p < V.W - 24) lab.push([num(+v.toPrecision(12), 6), p, V.H - 6, 'center', 'bottom']); }
    for (let v = Math.ceil(a[1] / sy) * sy; v <= b[1]; v += sy) { const p = V.px(0, v)[1]; ctx.moveTo(0, p); ctx.lineTo(V.W, p); if (p > 16 && p < V.H - 30) lab.push([num(+v.toPrecision(12), 6), 6, p, 'left', 'middle']); }
  }
  ctx.stroke(); ctx.globalAlpha = 1; lab.forEach(l => text(...l));
  if (P) { const s = nice(V.W / V.kx, 7), w = s * V.kx, x = V.W - 14 - w, y = 24; ctx.strokeStyle = halo; ctx.lineWidth = 5; ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + w, y); ctx.stroke(); ctx.strokeStyle = ink; ctx.lineWidth = 2; ctx.stroke(); text(num(s) + ' km', x + w / 2, y - 5, 'center', 'bottom'); }
}
const shade = (x, y) => { const s = run.range.speed; return bilinear(run.grid, run.now.speed, x, y) / (s ? s[1] : 1); };
function arrows(ctx, V, isDark) {
  const step = V.W < 500 ? 30 : 36, top = run.range.speed[1], g = run.grid;
  for (const pass of [0, 1]) {
    ctx.beginPath();
    for (let Y = step / 2; Y < V.H; Y += step) for (let X = step / 2; X < V.W; X += step) {
      const p = V.un(X, Y); if (!covers(g, p[0], p[1]) || (run.known && $('showMask').checked && bilinear(g, run.known, p[0], p[1]) < 0.4)) continue;
      const u = bilinear(g, run.now.u, p[0], p[1]), v = bilinear(g, run.now.v, p[0], p[1]), s = Math.hypot(u, v), k = Math.min(1.15, s / top) * step * 0.92 / (s || 1); if ((s / top > 0.55) !== !!pass) continue;
      const a = u * k / 2, b = -v * k / 2, n = Math.hypot(a, b), hx = a / n, hy = b / n, h = Math.min(6, n);
      ctx.moveTo(X - a, Y - b); ctx.lineTo(X + a, Y + b); ctx.moveTo(X + a - h * (hx * 0.9 + hy * 0.5), Y + b - h * (hy * 0.9 - hx * 0.5)); ctx.lineTo(X + a, Y + b); ctx.lineTo(X + a - h * (hx * 0.9 - hy * 0.5), Y + b - h * (hy * 0.9 + hx * 0.5));
    }
    const onSpeed = run.layer.id === 'speed'; ctx.strokeStyle = (onSpeed && !!pass !== isDark) || (!onSpeed && isDark) ? '#fff' : '#15202a'; ctx.lineWidth = 1.5; ctx.stroke();
  }
}
function paint(ctx, V, isDark, forExport) {
  const C = forExport ? { bg: '#fff', ink: '#15202a', land: '#f6e8bd' } : { bg: css('bg'), ink: css('ink'), land: css('land') }, B = basemap(V);
  ctx.fillStyle = C.bg; ctx.fillRect(0, 0, V.W, V.H);
  if (B) { ctx.fillStyle = C.land; ctx.fill(B.land, 'evenodd'); }
  if (run.now && run.layer) {
    const g = run.grid, im = layerImage(isDark);
    if (im && run.layer.id === 'sd') { const T = ramp('sd', isDark), t = 3 * Math.min(255, Math.round(run.M.report.signal / run.range.sd[1] * 255)); ctx.fillStyle = `rgb(${T[t]},${T[t + 1]},${T[t + 2]})`; ctx.fillRect(0, 0, V.W, V.H); } // past the model's edge nothing is known: the prior spread
    if (im) { const a = V.px(g.x0 - g.dx / 2, g.y0 + (g.ny - 0.5) * g.dy), b = V.px(g.x0 + (g.nx - 0.5) * g.dx, g.y0 - g.dy / 2); ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high'; ctx.drawImage(im, a[0], a[1], b[0] - a[0], b[1] - a[1]); }
    if (run.layer.id === 'f') contours(ctx, V, run.now.f, C.ink, isDark ? 'rgba(15,23,29,.75)' : 'rgba(255,255,255,.8)');
  }
  if (B) { ctx.strokeStyle = C.ink; ctx.lineWidth = 1; ctx.globalAlpha = 0.8; ctx.stroke(B.coast); ctx.lineWidth = 0.7; ctx.globalAlpha = 0.35; ctx.stroke(B.borders); ctx.globalAlpha = 1; }
  graticule(ctx, V, C.ink, C.bg);
}
function points(ctx, V, forExport) {
  const ink = forExport ? '#15202a' : css('ink'), bg = forExport ? '#fff' : css('bg'), mark = forExport ? '#b3127c' : css('mark');
  if ($('showPts').checked) { const r = run.X.length > 1500 ? 1.2 : 2.6; ctx.lineWidth = r > 2 ? 1.4 : 0; ctx.strokeStyle = bg; ctx.fillStyle = ink; for (let i = 0; i < run.X.length; i++) { const p = V.px(run.X[i], run.Y[i]); ctx.beginPath(); ctx.arc(p[0], p[1], r, 0, 7); if (r > 2) ctx.stroke(); ctx.fill(); } }
  if (run.odd) for (const o of run.odd) { const p = V.px(run.X[o.i], run.Y[o.i]); ctx.beginPath(); ctx.arc(p[0], p[1], 8, 0, 7); ctx.strokeStyle = bg; ctx.lineWidth = 4; ctx.stroke(); ctx.strokeStyle = ink; ctx.lineWidth = 1.6; ctx.stroke(); }
  if (run.next) { ctx.font = '600 14px Geologica,system-ui,sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; run.next.forEach((s, i) => { const p = V.px(s.x, s.y); ctx.beginPath(); ctx.arc(p[0], p[1], 13, 0, 7); ctx.fillStyle = mark; ctx.strokeStyle = bg; ctx.lineWidth = 2.5; ctx.fill(); ctx.stroke(); ctx.fillStyle = bg; ctx.fillText(i + 1, p[0], p[1] + 1); }); }
}
function size(c, W, H) { const d = Math.min(2, devicePixelRatio || 1); if (c.width !== Math.round(W * d) || c.height !== Math.round(H * d)) { c.width = Math.round(W * d); c.height = Math.round(H * d); } const x = c.getContext('2d'); x.setTransform(d, 0, 0, d, 0, 0); return x; }
function draw() {
  if (!run) return;
  const W = $('map').clientWidth, H = $('map').clientHeight; if (!W) return;
  run.view = makeView(W, H, run.bbox); paint(size($('base'), W, H), run.view, dark(), false); overlay(); legend();
}
function overlay() {
  const V = run.view, x = size($('over'), V.W, V.H); x.clearRect(0, 0, V.W, V.H);
  if (run.now && run.M.vector && !flowing()) arrows(x, V, dark());
  points(x, V, false);
  if (run.cursor) { const [X, Y] = run.cursor; x.strokeStyle = css('ink'); x.lineWidth = 1; x.beginPath(); x.moveTo(X - 12, Y); x.lineTo(X + 12, Y); x.moveTo(X, Y - 12); x.lineTo(X, Y + 12); x.stroke(); }
}
function legend() {
  const l = run.layer, c = $('ramp'), W = c.clientWidth; if (!l || !run.range || !run.range[l.id] || !W) { $('ticks').textContent = ''; $('caption').textContent = run.note || ''; c.width = c.width; return; }
  c.width = W; const x = c.getContext('2d'), T = ramp(l.kind, dark()), [lo, hi] = run.range[l.id];
  for (let i = 0; i < W; i++) { const t = Math.round(i / (W - 1) * 255) * 3; x.fillStyle = `rgb(${T[t]},${T[t + 1]},${T[t + 2]})`; x.fillRect(i, 0, 1, 14); }
  const s = nice(hi - lo, W < 500 ? 4 : 7), t = []; for (let v = Math.ceil(lo / s - 1e-9) * s; v <= hi + 1e-9 * s; v += s) { const p = (v - lo) / (hi - lo); if (p > 0.05 && p < 0.88) t.push(`<span style="left:${p * 100}%">${esc(num(+v.toPrecision(10), 5))}</span>`); }
  $('ticks').innerHTML = `<span style="left:0">${esc(num(lo))}</span>${t.join('')}<span style="left:100%">${esc(num(hi))} ${esc(l.unit)}</span>`;
  $('caption').textContent = `${run.note ? run.note + '. ' : ''}${l.note}`;
}

/* ------------------------------------------------ animated flow */
let parts = [], raf = 0;
const flowing = () => run && run.M && run.M.vector && $('showFlow').checked && !still.matches;
function flow() {
  cancelAnimationFrame(raf); const c = $('flow'), V = run && run.view; if (!V) return; const x = size(c, V.W, V.H); x.clearRect(0, 0, V.W, V.H);
  if (!flowing() || !run.now) return;
  const n = Math.min(1100, V.W * V.H / 520), born = () => { for (let k = 0; k < 12; k++) { const X = Math.random() * V.W, Y = Math.random() * V.H, p = V.un(X, Y); if (covers(run.grid, p[0], p[1]) && (!run.known || bilinear(run.grid, run.known, p[0], p[1]) > 0.3)) return [X, Y, 30 + Math.random() * 90]; } return [-9, -9, 5]; };
  parts = Array.from({ length: n }, born); let last = 0;
  const step = t => {
    raf = requestAnimationFrame(step); if (t - last < 30 || document.hidden) return; last = t;
    if (!run.now || run.view !== V) return;
    x.globalCompositeOperation = 'destination-in'; x.fillStyle = 'rgba(0,0,0,.93)'; x.fillRect(0, 0, V.W, V.H); x.globalCompositeOperation = 'source-over';
    const k = 3 / run.range.speed[1], isDark = dark(), a = new Path2D(), b = new Path2D(), onSpeed = run.layer.id === 'speed';
    for (let i = 0; i < parts.length; i++) {
      const p = parts[i], q = V.un(p[0], p[1]); if (--p[2] < 0 || !covers(run.grid, q[0], q[1]) || (run.known && $('showMask').checked && bilinear(run.grid, run.known, q[0], q[1]) < 0.15)) { parts[i] = born(); continue; }
      const u = bilinear(run.grid, run.now.u, q[0], q[1]) * k, v = -bilinear(run.grid, run.now.v, q[0], q[1]) * k, P = onSpeed && shade(q[0], q[1]) > 0.5 ? b : a;
      P.moveTo(p[0], p[1]); p[0] += u; p[1] += v; P.lineTo(p[0], p[1]);
    }
    x.lineWidth = 1.5; x.strokeStyle = isDark ? 'rgba(255,255,255,.6)' : 'rgba(21,32,42,.62)'; x.stroke(a); x.strokeStyle = isDark ? 'rgba(15,23,29,.75)' : 'rgba(255,255,255,.88)'; x.stroke(b);
  };
  raf = requestAnimationFrame(step);
}

/* ------------------------------------------------ reading values off the map */
function place(x, y) { if (run.proj) { const q = run.proj.inv(x, y); return `${num(Math.abs(q[1]), 4)}° ${q[1] >= 0 ? 'N' : 'S'}, ${num(Math.abs(q[0]), 4)}° ${q[0] >= 0 ? 'E' : 'W'}`; } return `${num(x, 5)}; ${num(y, 5)}`; }
function compass(x, y, u, v) { let e = u, n = v; if (run.proj) { const q = run.proj.inv(x, y), g = run.proj.north(q[0], q[1]); e = u * g[1] - v * g[0]; n = u * g[0] + v * g[1]; } return (Math.round(Math.atan2(e, n) * 180 / Math.PI) + 360) % 360; }
function probe(X, Y) {
  const tip = $('tip'), V = run && run.view; if (!V || !run.now) { tip.hidden = true; return; }
  let best = -1, d = 12; for (let i = 0; i < run.X.length; i++) { const p = V.px(run.X[i], run.Y[i]), q = Math.hypot(p[0] - X, p[1] - Y); if (q < d) { d = q; best = i; } }
  const [x, y] = best >= 0 ? [run.X[best], run.Y[best]] : V.un(X, Y), M = run.M, u = run.unit; let h = '';
  if (covers(run.grid, x, y)) {
    const g = run.grid, val = k => bilinear(g, run.now[k], x, y), sd = run.fine ? bilinear(g, run.fine.sd, x, y) : NaN, pm = isFinite(sd) ? ' ± ' + num(sd, 2) : '';
    if (M.vector) { const a = val('u'), b = val('v'); h = `<b>${esc(num(Math.hypot(a, b)))}${esc(pm)} ${esc(u)}</b><br>towards ${compass(x, y, a, b)}°`; } else h = `<b>${esc(num(val('f'), 4))}${esc(pm)} ${esc(u)}</b>`;
    const l = run.layer; if (!['speed', 'f', 'sd'].includes(l.id)) { const s = l.sd && run.fine && run.fine[l.sd]; h += `<br>${esc(l.name)}: ${esc(num(val(l.id)))}${s ? ' ± ' + esc(num(bilinear(g, s, x, y) * run.dk, 2)) : ''} ${esc(l.unit)}`; }
  } else h = 'Outside the data';
  if (best >= 0) { const T = run.table, o = M.vector ? num(Math.hypot(T.u[best], T.v[best])) : num(T.z[best], 4); h += `<br>${T.group ? esc(T.group[best]) + ': ' : ''}measured ${esc(o)}`; }
  tip.innerHTML = h + `<br>${esc(place(x, y))}`; tip.hidden = false; const w = tip.offsetWidth, k = tip.offsetHeight; tip.style.left = Math.max(4, Math.min(V.W - w - 4, X + 16 + w > V.W ? X - w - 16 : X + 16)) + 'px'; tip.style.top = Math.max(4, Math.min(V.H - k - 4, Y + 14)) + 'px';
}

/* ------------------------------------------------ panels */
const press = (box, items, on, fn) => { box.innerHTML = items.map(([id, n]) => `<button type="button" data-id="${esc(id)}" aria-pressed="${id === on}">${esc(n)}</button>`).join(''); box.onclick = e => { const b = e.target.closest('button'); if (b) fn(b.dataset.id); }; };
const KERNEL = () => ({ m32: 'Matérn 3/2, rough', m52: 'Matérn 5/2, smooth', se: 'Gaussian, very smooth' });
const dist = v => num(v, 2) + (run.proj ? ' km' : '');
function facts() {
  if (!run || !run.M) { $('facts').innerHTML = ''; $('headline').textContent = run ? 'Fitting the model' : ''; return; }
  const r = run.M.report, R = run.res, u = run.unit;
  $('headline').textContent = !R ? 'The field is ready' : R.resolved === null ? 'Too little data: most of the field stays unknown' : `The data resolve detail larger than ${dist(R.resolved)}`;
  const F = [['Points', num(run.M.n, 6)], ['Measurement noise', num(r.noise, 2) + ' ' + u], ['Field amplitude (σ)', num(r.signal, 2) + ' ' + u]];
  if (run.M.vector) { F.push(['Correlation length', dist(r.lpsi)]); if (run.M.hyper.mode !== 'divfree') F.push(['Divergent share', pct(r.divShare)]); }
  else F.push(['Correlation length', run.mixed ? `${num(r.lx, 2)} × ${num(r.ly, 2)}` : Math.abs(Math.log(r.lx / r.ly)) < 0.12 ? dist(Math.sqrt(r.lx * r.ly)) : `${num(r.lx, 2)} × ${dist(r.ly)}`]);
  if (r.errScale) F.push(['Actual to quoted error', '×' + num(r.errScale, 2)]);
  F.push(['Waves in the field', num(r.waves, 6)]);
  if (r.capped && r.unresolved > r.noise * 0.3) F.push(['Finer than the shortest wave', '±' + num(r.unresolved, 2) + ' ' + u]);
  $('facts').innerHTML = F.map(([a, b]) => `<div><dt>${esc(a)}</dt><dd>${esc(b)}</dd></div>`).join('');
}
const METHODS = () => [['wavegrid', 'Wavegrid'], ['tps', 'Thin-plate spline'], ['idw', 'Inverse distance'], ['nearest', 'Nearest neighbour']];
function check() {
  const items = [['block', 'Whole tiles'], ['random', 'Random points']]; if (run && run.table && run.table.group && new Set(run.table.group).size < run.table.group.length * 0.8) items.push(['group', 'Groups']); else if (S.scheme === 'group') S.scheme = 'block';
  press($('scheme'), items, S.scheme, id => { S.scheme = id; check(); validate(); });
  const v = run && run.cv && run.cv[S.scheme]; $('bars').style.opacity = v ? 1 : 0.35; if (!v) { $('cover').textContent = 'Computing…'; return; }
  const m = Math.max(...Object.values(v.rmse)); $('bars').innerHTML = METHODS().map(([k, n]) => `<div class="${k === 'wavegrid' ? 'us' : ''}"><span>${esc(n)}</span><span>${esc(num(v.rmse[k]))}</span><i style="width:${v.rmse[k] / m * 100}%"></i></div>`).join('');
  const rest = METHODS().slice(1).sort((a, b) => v.rmse[a[0]] - v.rmse[b[0]])[0], q = v.rmse.wavegrid / v.rmse[rest[0]] - 1, near = Math.abs(q) < 0.03;
  $('cover').textContent = `Root-mean-square error, ${run.unit.replace(/\.$/, '')}. ${near ? 'On par with the best simple method' : q < 0 ? `${pct(-q)} more accurate than the best simple method` : `The best simple method is ${pct(1 - 1 / (1 + q))} more accurate here but reports no uncertainty`}. The 90% interval covered ${pct(v.cover90)} of held-out points.`;
}
function suspects() {
  const v = run && run.cv && run.cv.random, box = $('odd'); if (!v) { box.textContent = 'Computing…'; return; }
  const per = run.M.vector ? 2 : 1, T = run.table, out = []; for (let i = 0; i < run.M.n; i++) { let z = 0; for (let c = 0; c < per; c++) { const o = i * per + c; z += (v.residual[o] / v.sd[o]) ** 2 || 0; } out.push({ i, z: Math.sqrt(z / per) }); }
  run.odd = out.filter(o => o.z > 3).sort((a, b) => b.z - a.z).slice(0, 6);
  if (!run.odd.length) { box.innerHTML = `<p>No point disagrees with its neighbours by more than 3σ.</p>`; return; }
  box.innerHTML = `<p>They disagree with the field built without them: a faulty sensor, or a real local feature. Circled on the map.</p><table><tr><th>Point</th><th>Measured</th><th>Expected</th><th>Off by</th></tr>` + run.odd.map(o => {
    const m = per === 2 ? Math.hypot(run.data.u[o.i], run.data.v[o.i]) : T.z[o.i], e = per === 2 ? Math.hypot(run.data.u[o.i] - v.residual[2 * o.i], run.data.v[o.i] - v.residual[2 * o.i + 1]) : T.z[o.i] - v.residual[o.i];
    return `<tr><td>${esc(T.group ? T.group[o.i] : place(run.X[o.i], run.Y[o.i]))}</td><td>${esc(num(m, 4))}</td><td>${esc(num(e, 4))}</td><td>${esc(num(o.z, 2))}σ</td></tr>`;
  }).join('') + '</table>';
}
function curve() {
  const s = $('curve'), W = s.clientWidth, H = 170, R = run && run.res; if (!W) return; if (!R) { s.innerHTML = ''; $('waveText').textContent = ''; return; }
  const b = R.bins, hi = Math.log(b[0].wave), lo = Math.log(run.M.waveMin), X = w => (hi - Math.log(w)) / (hi - lo) * (W - 16) + 8, Y = v => 22 + (1 - v) * (H - 48), cut = minWave(), p = b.map(q => `${X(q.wave).toFixed(1)},${Y(q.known).toFixed(1)}`).join(' L');
  const ticks = []; for (let e = -3; e < 7; e++) for (const m of [1, 2, 5]) { const w = m * 10 ** e; if (w < b[0].wave && w > run.M.waveMin && X(w) > 24 && X(w) < W - 40) ticks.push(w); }
  s.setAttribute('viewBox', `0 0 ${W} ${H}`); const T = 'font-size="13" fill="var(--soft)"';
  s.innerHTML = `<defs><clipPath id="cp"><rect x="0" y="0" width="${X(Math.max(cut, run.M.waveMin))}" height="${H}"/></clipPath></defs><path d="M${X(b[0].wave)},${Y(0)} L${p} L${W - 8},${Y(b[b.length - 1].known)} L${W - 8},${Y(0)}Z" fill="var(--line)"/><path clip-path="url(#cp)" d="M${X(b[0].wave)},${Y(0)} L${p} L${W - 8},${Y(b[b.length - 1].known)} L${W - 8},${Y(0)}Z" fill="var(--sea)"/>
<line x1="8" x2="${W - 8}" y1="${Y(0)}" y2="${Y(0)}" stroke="var(--ink)"/>${ticks.map(w => `<text x="${X(w)}" y="${H - 8}" text-anchor="middle" ${T}>${esc(num(w))}</text>`).join('')}<text x="8" y="13" ${T}>How much the data know about detail finer than this${run.proj ? ', km' : ''}</text>
${R.resolved ? `<line x1="${X(R.resolved)}" x2="${X(R.resolved)}" y1="22" y2="${Y(0)}" stroke="var(--mark)" stroke-width="2"/><text x="${X(R.resolved) + (X(R.resolved) > W - 90 ? -7 : 7)}" y="36" text-anchor="${X(R.resolved) > W - 90 ? 'end' : 'start'}" font-size="14" font-weight="600" fill="var(--mark)">50%</text>` : ''}`;
  const all = cut <= run.M.waveMin * 1.0001, near = b.reduce((m, q) => Math.abs(Math.log(q.wave / cut)) < Math.abs(Math.log(m.wave / cut)) ? q : m);
  $('waveText').textContent = all ? `The map shows every wave, down to ${dist(run.M.waveMin)}. Move the slider left to separate large structure from small.` : `The map shows only waves longer than ${dist(cut)}. Of anything finer, the data know ${pct(near.known)}.`;
}
const minWave = () => { const v = +$('cut').value / 1000, M = run.M; return v >= 1 ? 0 : Math.exp(Math.log(M.waveMax) + v * (Math.log(M.waveMin) - Math.log(M.waveMax))); };
function recut() { if (!run || !run.M) return; const w = minWave(); run.now = w ? compute(w) : run.full; draw(); if (run.res) curve(); }
let playing = 0;
function play() {
  clearInterval(playing); if (still.matches) { $('cut').value = +$('cut').value > 400 ? 200 : 1000; recut(); return; }
  let v = 0; playing = setInterval(() => { v += 12; $('cut').value = Math.min(1000, v); recut(); if (v >= 1000) clearInterval(playing); }, 50);
}
function nextTable() {
  const n = run && run.next; if (!n) { $('next').innerHTML = `<p>Places where new measurements would cut the uncertainty of the whole map the most.</p>`; return; }
  $('next').innerHTML = `<table><tr><th>Place</th><th>σ now</th></tr>${n.map((s, i) => `<tr><td><b>${i + 1}</b>&ensp;${esc(place(s.x, s.y))}</td><td>${esc(num(s.sd, 2))}</td></tr>`).join('')}</table><p>Together they cut the mean variance of the map by ${pct(1 - n[n.length - 1].left)}.</p>`;
}
function settings() {
  const vec = run && run.table && run.table.u, K = KERNEL(), sel = (id, label, o, v) => `<label for="${id}">${esc(label)}<select id="${id}">${o.map(([k, n]) => `<option value="${k}"${k === v ? ' selected' : ''}>${esc(n)}</option>`).join('')}</select></label>`, won = run && run.M && S.opts.kernel === 'auto' ? K[run.M.report.kernel] : '';
  $('opts').innerHTML = sel('kernel', 'Smoothness', [['auto', 'Choose for me' + (won ? `: ${won}` : '')], ...Object.entries(K).filter(([k]) => !vec || k !== 'm32')], S.opts.kernel)
    + (vec ? sel('vmode', 'Flow physics', [['helmholtz', 'Any flow (Helmholtz)'], ['divfree', 'Incompressible flow']], S.opts.vectorMode) : sel('trend', 'Overall trend', [['0', 'Constant'], ['1', 'Linear']], S.opts.trend ? '1' : '0'));
  $('kernel').onchange = e => { S.opts.kernel = e.target.value; go(); };
  if ($('vmode')) $('vmode').onchange = e => { S.opts.vectorMode = e.target.value; go(); }; if ($('trend')) $('trend').onchange = e => { S.opts.trend = e.target.value === '1'; go(); };
}

/* ------------------------------------------------ text for papers */
const REFS = [['Solin, Särkkä 2020', 'https://doi.org/10.1007/s11222-019-09886-w'], ['Riutort-Mayol et al. 2023', 'https://doi.org/10.1007/s11222-022-10167-2'], ['Berlinghieri et al. 2023', 'https://arxiv.org/abs/2302.10364'], ['Roberts et al. 2017', 'https://doi.org/10.1111/ecog.02881']];
const BIB = `@article{solin2020hilbert,
  title   = {Hilbert space methods for reduced-rank {Gaussian} process regression},
  author  = {Solin, Arno and S{\\"a}rkk{\\"a}, Simo},
  journal = {Statistics and Computing}, volume = {30}, pages = {419--446}, year = {2020},
  doi     = {10.1007/s11222-019-09886-w}
}
@article{riutortmayol2023practical,
  title   = {Practical {Hilbert} space approximate {Bayesian} {Gaussian} processes for probabilistic programming},
  author  = {Riutort-Mayol, Gabriel and B{\\"u}rkner, Paul-Christian and Andersen, Michael R. and Solin, Arno and Vehtari, Aki},
  journal = {Statistics and Computing}, volume = {33}, year = {2023},
  doi     = {10.1007/s11222-022-10167-2}
}
@article{berlinghieri2023helmholtz,
  title   = {{Gaussian} processes at the {Helm(holtz)}: A more fluid model for ocean currents},
  author  = {Berlinghieri, Renato and Trippe, Brian L. and Burt, David R. and Giordano, Ryan and Srinivasan, Kaushik and {\\"O}zg{\\"o}kmen, Tamay and Xia, Junfei and Broderick, Tamara},
  journal = {arXiv:2302.10364}, year = {2023}
}
@article{roberts2017crossvalidation,
  title   = {Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure},
  author  = {Roberts, David R. and Bahn, Volker and Ciuti, Simone and others},
  journal = {Ecography}, volume = {40}, pages = {913--929}, year = {2017},
  doi     = {10.1111/ecog.02881}
}`;
function methods() {
  const M = run.M, r = M.report, v = run.cv.block, u = run.unit, k = { m32: 'Matérn (ν = 3/2)', m52: 'Matérn (ν = 5/2)', se: 'squared-exponential' }[r.kernel], N = v => num(v, 3), free = M.hyper.mode === 'divfree';
  const len = M.vector ? free ? `stream-function correlation length ${dist(r.lpsi)}` : `correlation lengths ${dist(r.lpsi)} (stream function) and ${dist(r.lphi)} (potential), divergent share of variance ${pct(r.divShare)}` : `correlation lengths ${num(r.lx)} × ${dist(r.ly)}`;
  return `The ${M.vector ? 'vector field' : 'field'} was reconstructed from ${M.n} points with a Hilbert-space reduced-rank Gaussian process (Solin and Särkkä 2020) with a ${k} covariance and ${r.waves} basis functions.${M.vector ? free ? ' The field derives from a stream function and is therefore divergence-free.' : ' The field was represented by a Helmholtz decomposition into a stream function and a potential (Berlinghieri et al. 2023).' : ''} Hyperparameters were estimated by maximising the ${r.exact ? 'marginal likelihood' : 'composite marginal likelihood over blocks of the data'}: ${len}, signal s.d. ${N(r.signal)} ${u}, noise s.d. ${N(r.noise)} ${u}.${r.errScale ? ` Quoted errors were used as relative weights, with an estimated common factor of ${N(r.errScale)}.` : ''}${run.proj ? ` Computations used a stereographic projection centred at ${num(run.proj.lat0, 4)}°, ${num(run.proj.lon0, 4)}°.` : ''}${v ? ` Skill was assessed by ${v.folds}-fold spatial block cross-validation (Roberts et al. 2017) with hyperparameters held fixed: RMSE ${N(v.rmse.wavegrid)} ${u} (thin-plate spline ${N(v.rmse.tps)}, inverse distance ${N(v.rmse.idw)}); nominal 90% intervals covered ${pct(v.cover90)} of observations.` : ''}`;
}
function python() {
  const c = run.columns, comma = run.sep !== ',' && /\d,\d/.test(S.set === 'own' ? S.text.slice(0, 5000) : ''), q = s => JSON.stringify(s), H = run.header, need = (c.vector ? [c.x, c.y, c.u, c.v] : [c.x, c.y, c.z]).map(i => q(H[i])).join(', '), o = S.opts, x = q(H[c.x]), y = q(H[c.y]), vec = c.vector, e = vec ? c.eu : c.err, extra = [run.proj ? 'geographic=True' : '', o.kernel !== 'auto' ? `kernel=${q(o.kernel)}` : '', !vec && o.trend ? 'trend=True' : '', vec && o.vectorMode === 'divfree' ? 'vector_mode="divfree"' : '', e >= 0 ? `err=d[${q(H[e])}]` : '', vec && c.ev >= 0 ? `err_v=d[${q(H[c.ev])}]` : ''].filter(Boolean).map(s => ', ' + s).join('');
  return `import pandas as pd
import wavegrid as wg          # pip install ./python

d = pd.read_csv(${q(S.set === 'own' ? 'data.csv' : `data/${S.set}.csv`)}${run.sep === ';' || run.sep === '\t' ? `, sep=${q(run.sep)}` : ''}${comma ? ', decimal=","' : ''}).dropna(subset=[${need}])
field = wg.fit(d[${x}], d[${y}], ${vec ? `u=d[${q(H[c.u])}], v=d[${q(H[c.v])}]` : `d[${q(H[c.z])}]`}${extra})
print(field.report)
print(field.cross_validate("block"))

mean, sd = field.predict(d[${x}], d[${y}])${vec ? `
curl, curl_sd = field.predict(d[${x}], d[${y}], "curl")` : `
gx, gx_sd = field.predict(d[${x}], d[${y}], "fx")`}`;
}
function papers() {
  press($('docs'), [['methods', 'Methods paragraph'], ['python', 'Python'], ['bib', 'BibTeX']], S.doc, id => { S.doc = id; papers(); });
  $('doc').textContent = S.doc === 'bib' ? BIB : !run || !run.M ? '' : S.doc === 'python' ? python() : methods();
}

/* ------------------------------------------------ saving */
async function save(filename, data, type) {
  const say = t => { $('saved').textContent = t; };
  try {
    const d = window.claude && window.claude.use ? await window.claude.use('downloads') : null, blob = data instanceof Blob ? data : new Blob([data], { type });
    if (d) await d.save({ filename, data: blob }); else if (window.claude && window.claude.use) { say('Downloads are not available here. Open the local version.'); return; }
    else { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = filename; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); }
    say('Saved: ' + filename);
  } catch { say('The file was not saved'); }
}
const cell = v => typeof v === 'number' ? (isFinite(v) ? String(+v.toPrecision(7)) : '') : /[",\n]/.test(v) ? '"' + String(v).replace(/"/g, '""') + '"' : v;
async function exportGrid() {
  const M = run.M, n = M.dual ? 90 : 70, T = run.table, ext = a => [a.reduce((p, q) => Math.min(p, q)), a.reduce((p, q) => Math.max(p, q))], lon = run.proj ? Array.from(run.X, (x, i) => run.proj.inv(x, run.Y[i])[0]) : T.x, [xa, xb] = ext(lon), [ya, yb] = ext(T.y), one = Math.max(xb - xa, yb - ya) / n, sx = run.mixed ? (xb - xa) / n : one, sy = run.mixed ? (yb - ya) / n : one, P = [];
  for (let y = ya; y <= yb + sy * 0.01; y += sy) for (let x = xa; x <= xb + sx * 0.01; x += sx) P.push([x, y]);
  const Q = P.map(p => run.proj ? run.proj.fwd(p[0], p[1]) : p), ops = M.vector ? ['u', 'v', 'div', 'curl'] : ['f', 'fx', 'fy']; $('saved').textContent = 'Computing the grid…';
  // Values are exact at every node. Up to about 1700 observations, standard deviations are read off a fine plane grid
  // (within 2%, see tests/export.test.js); beyond that they are exact too, on a slightly coarser output grid.
  const ex = ext(Q.map(p => p[0])), ey = ext(Q.map(p => p[1])), g = M.dual ? planeGrid(ex, ey, 100) : null, R = await ask('export', { ops, X: Q.map(p => p[0]), Y: Q.map(p => p[1]), grid: g }), H = run.header, c = run.columns, per = run.proj ? '_per_km' : '';
  const names = M.vector ? [H[c.u], H[c.v], 'divergence' + per, 'curl' + per] : [H[c.z], 'd_dx' + per, 'd_dy' + per], out = [[H[c.x], H[c.y], ...names.flatMap(k => [k, k + '_sd'])]];
  P.forEach((p, i) => { const v = R.map(r => [r.mean[i], g ? bilinear(g, r.sd, Q[i][0], Q[i][1]) : r.sd[i]]); if (run.proj) { const g = run.proj.north(p[0], p[1]), a = M.vector ? 0 : 1, U = v[a][0], W = v[a + 1][0], su = v[a][1] ** 2, sw = v[a + 1][1] ** 2; v[a] = [U * g[1] - W * g[0], Math.sqrt(su * g[1] ** 2 + sw * g[0] ** 2)]; v[a + 1] = [U * g[0] + W * g[1], Math.sqrt(su * g[0] ** 2 + sw * g[1] ** 2)]; } out.push([...p, ...v.flat()]); });
  save('wavegrid_grid.csv', out.map(r => r.map(cell).join(',')).join('\n') + '\n', 'text/csv');
}
function exportPoints() {
  const v = run.cv && run.cv.block; if (!v) return; const M = run.M, per = M.vector ? 2 : 1, T = run.table, H = run.header, c = run.columns, sfx = per === 2 ? ['_mapx', '_mapy'] : [''];
  const out = [[...(T.group ? [H[c.group]] : []), H[c.x], H[c.y], ...sfx.flatMap(s => ['observed' + s, 'predicted' + s, 'sd' + s])]], comp = per === 2 ? [run.data.u, run.data.v] : [T.z];
  for (let i = 0; i < M.n; i++) out.push([...(T.group ? [T.group[i]] : []), T.x[i], T.y[i], ...comp.flatMap((a, q) => [a[i], a[i] - v.residual[i * per + q], v.sd[i * per + q]])]);
  save('wavegrid_heldout.csv', out.map(r => r.map(cell).join(',')).join('\n') + '\n', 'text/csv');
}
function exportPng() {
  const V = run.view, k = 2.5, foot = 74, c = document.createElement('canvas'); c.width = V.W * k; c.height = (V.H + foot) * k; const x = c.getContext('2d'); x.scale(k, k); x.fillStyle = '#fff'; x.fillRect(0, 0, V.W, V.H + foot);
  x.save(); x.beginPath(); x.rect(0, 0, V.W, V.H); x.clip(); paint(x, V, false, true); if (run.M.vector) arrows(x, V, false); points(x, V, true); x.restore(); x.strokeStyle = '#15202a'; x.lineWidth = 1; x.strokeRect(0.5, 0.5, V.W - 1, V.H - 1);
  const l = run.layer, T = ramp(l.kind, false), [lo, hi] = run.range[l.id], w = Math.min(340, V.W * 0.45); for (let i = 0; i < w; i++) { const t = Math.round(i / (w - 1) * 255) * 3; x.fillStyle = `rgb(${T[t]},${T[t + 1]},${T[t + 2]})`; x.fillRect(12 + i, V.H + 16, 1.2, 12); }
  x.fillStyle = '#15202a'; x.font = '13px Geologica,system-ui,sans-serif'; x.textBaseline = 'top'; x.textAlign = 'left'; x.fillText(num(lo), 12, V.H + 34); x.textAlign = 'right'; x.fillText(num(hi), 12 + w, V.H + 34); x.textAlign = 'left'; x.fillText(`${l.name}, ${l.unit}`, 28 + w, V.H + 15); x.fillStyle = '#55626d'; x.fillText(run.note || '', 12, V.H + 54, V.W - 24);
  c.toBlob(b => save(`wavegrid_${l.id}.png`, b, 'image/png'), 'image/png');
}

/* ------------------------------------------------ running a fit */
const WHY = { TOO_FEW: 'At least 8 points with numbers in every chosen column are needed.', NO_EXTENT: 'All points lie on one line along an axis. Both coordinates must vary.', CONSTANT: 'All values are the same, there is nothing to map.', NUMERIC: 'The computation did not converge. Try another smoothness.', TOO_MANY: 'Too many points: the limit is 50,000 for values and 6,000 for vectors.' };
function busy(text, v, bad) { const b = $('busy'); b.hidden = text === null; b.className = bad ? 'bad' : ''; if (text === null) return; b.firstChild.textContent = text; b.querySelector('b').style.width = v * 100 + '%'; }
// demos open with the stored result of the same search; any changed setting runs the search again
const preset = own => !own && S.opts.kernel === 'auto' && !S.opts.trend && S.opts.vectorMode === 'helmholtz' ? Object.assign({ hyper: WG_PRESETS[S.set] }, S.opts) : S.opts;
async function go() {
  clearInterval(playing); cancelAnimationFrame(raf); $('tip').hidden = true;
  const own = S.set === 'own', T = E.parseTable(own ? S.text : WG_DATA[S.set]), c = own ? S.cols : E.guessColumns(T), R = E.readColumns(T, c), t = R.table, D = SETS[S.set], me = run = { key: S.set + Math.random(), table: t, columns: c, header: T.header, sep: T.sep, cv: {}, unit: own ? S.unit || 'units' : D.unit, dk: own ? 1 : D.dk, note: own ? '' : D.note };
  me.dUnit = own ? (c.geographic ? me.unit + '/km' : me.unit + ' per unit length') : D.dUnit;
  $('cut').value = 1000; $('work').hidden = false;
  try {
    if (t.x.length < 8) throw new Error('TOO_FEW'); if (t.x.length > (c.vector ? 6000 : 50000)) throw new Error('TOO_MANY');
    const P = E.toPlane(t, c.geographic); me.data = P.data; me.proj = P.proj; me.X = Float64Array.from(P.data.x); me.Y = Float64Array.from(P.data.y);
    const mm = a => a.reduce((p, v) => [Math.min(p[0], v), Math.max(p[1], v)], [Infinity, -Infinity]), bx = mm(me.X), by = mm(me.Y); me.bbox = [...bx, ...by]; me.mixed = !c.vector && !(Math.max(bx[1] - bx[0], by[1] - by[0]) / Math.min(bx[1] - bx[0], by[1] - by[0]) <= 20);
    panels(); draw(); busy('Fitting the model', 0.02); startWorker();
    me.M = await ask('fit', { table: t, geographic: c.geographic, opts: preset(own) }, v => me === run && busy(v < 0.66 ? 'Finding correlation length and noise' : 'Adding up the waves', v));
    if (me !== run) return;
    me.grid = gridFor(me.view, me.M, 190); me.coarse = gridFor(me.view, me.M, 36); me.full = me.now = compute(0); ranges();
    me.layers = layersOf(me.M); me.layer = me.layers.find(l => l.id === S.layer) || me.layers[0]; panels(); draw(); flow();
    busy('Computing uncertainty', 0.92); await uncertainty(me); if (me !== run) return; busy(null); draw(); flow();
    me.res = await ask('resolution', {}); if (me !== run) return; facts(); curve();
    await validate(); if (me !== run) return; if (!me.cv.random) me.cv.random = await ask('cv', { scheme: 'random' }); if (me !== run) return; if (!me.cv.block) me.cv.block = await ask('cv', { scheme: 'block' }); if (me !== run) return;
    suspects(); papers(); check(); overlay(); keep();
  } catch (e) { if (me !== run || e.message === 'CANCELLED') return; const w = WHY[e.message]; busy(w || 'Something failed: ' + e.message, 0, true); $('headline').textContent = 'No map yet'; }
}
async function uncertainty(me) {
  const g = me.coarse, sd = op => ask('sd', { op, grid: g });
  if (me.M.vector) { const u = await sd('u'), v = await sd('v'); me.sd = { main: u.map((a, i) => Math.sqrt((a * a + v[i] * v[i]) / 2)), curl: await sd('curl'), div: await sd('div') }; } else me.sd = { main: await sd('f') };
  if (me === run) { spread(); ranges(); }
}
async function validate() { const me = run, s = S.scheme; if (!me || !me.M) return; if (!me.cv[s]) { try { me.cv[s] = await ask('cv', { scheme: s }); } catch { return; } } if (me === run) { check(); papers(); } }
function pickLayer(id) { S.layer = id; run.layer = run.layers.find(l => l.id === id); press($('layers'), run.layers.map(l => [l.id, l.name]), id, pickLayer); draw(); flow(); keep(); }
function panels() {
  press($('sets'), [...Object.entries(SETS).map(([k, v]) => [k, v.name]), ['own', 'Your data']], S.set, choose);
  if (run && run.layers) { run.layers = layersOf(run.M); run.layer = run.layers.find(l => l.id === run.layer.id); press($('layers'), run.layers.map(l => [l.id, l.name]), run.layer.id, pickLayer); } else $('layers').innerHTML = '';
  $('flowBox').hidden = !(run && run.table && run.table.u) || still.matches; facts(); check(); suspects(); curve(); nextTable(); settings(); papers();
  $('suggest').disabled = $('saveGrid').disabled = $('savePts').disabled = $('savePng').disabled = $('play').disabled = $('cut').disabled = !(run && run.M);
}
function choose(id) {
  S.set = id; $('own').hidden = id !== 'own'; if (id !== 'own') { S.opts = { kernel: 'auto', trend: false, vectorMode: 'helmholtz' }; go(); return; }
  press($('sets'), [...Object.entries(SETS).map(([k, v]) => [k, v.name]), ['own', 'Your data']], id, choose); columns(); if (S.cols && S.text) go(); else $('text').focus();
}

/* ------------------------------------------------ own data */
function columns(guess) {
  const T = E.parseTable(S.text), n = T.rows.length; if (guess || (!S.cols && n)) S.cols = E.guessColumns(T);
  const c = S.cols; $('cols').hidden = !n; $('build').disabled = !n; if (!n) { $('parsed').textContent = ''; return; }
  const R = E.readColumns(T, c); $('parsed').textContent = `Points read: ${num(R.table.x.length, 7)}` + (R.dropped ? `, rows without numbers skipped: ${R.dropped}` : '') + (R.repeated ? `, repeated locations: ${R.repeated}` : '');
  const sel = (k, name, none) => `<label for="c-${k}">${esc(name)}<select id="c-${k}" data-k="${k}">${none ? `<option value="-1">none</option>` : ''}${T.header.map((h, i) => `<option value="${i}"${c[k] === i ? ' selected' : ''}>${esc(h)}</option>`).join('')}</select></label>`;
  $('cols').innerHTML = `<label for="c-kind">What was measured<select id="c-kind"><option value="0">A value</option><option value="1"${c.vector ? ' selected' : ''}>A vector (wind, current)</option></select></label>` + sel('x', c.geographic ? 'Longitude' : 'X') + sel('y', c.geographic ? 'Latitude' : 'Y')
    + (c.vector ? sel('u', 'East (u)') + sel('v', 'North (v)') + sel('eu', 'Error of u', 1) + sel('ev', 'Error of v', 1) : sel('z', 'Value') + sel('err', 'Measurement error', 1)) + sel('group', 'Station or group', 1)
    + `<label for="c-unit">Units<input type="text" id="c-unit" value="${esc(S.unit)}" autocomplete="off"></label><label class="tick" for="c-geo"><input type="checkbox" id="c-geo"${c.geographic ? ' checked' : ''}>Longitude and latitude</label>`;
}
$('cols').addEventListener('change', e => {
  const c = S.cols, t = e.target; if (t.id === 'c-unit') { S.unit = t.value.trim().slice(0, 24); return; }
  if (t.id === 'c-kind') { c.vector = t.value === '1'; const T = E.parseTable(S.text), free = T.header.map((_, i) => i).filter(i => i !== c.x && i !== c.y); if (c.vector) { if (c.u < 0) c.u = free[0] ?? 0; if (c.v < 0 || c.v === c.u) c.v = free.find(i => i !== c.u) ?? 0; } else if (c.z < 0) c.z = free[0] ?? 0; } else if (t.id === 'c-geo') c.geographic = t.checked; else c[t.dataset.k] = +t.value;
  columns(); const f = $(t.id); if (f) f.focus();
});
$('cols').addEventListener('input', e => { if (e.target.id === 'c-unit') { S.unit = e.target.value.trim().slice(0, 24); keep(); } });
$('text').addEventListener('input', () => { S.text = $('text').value; columns(true); keep(); });
$('build').onclick = go;
async function readFile(f) { if (!f) return; S.text = await f.text(); $('text').value = S.text.length > 200000 ? S.text.slice(0, 200000) + '\n…' : S.text; S.set = 'own'; $('own').hidden = false; columns(true); go(); }
$('file').onchange = e => readFile(e.target.files[0]);
addEventListener('dragover', e => { e.preventDefault(); root.classList.add('drop'); }); addEventListener('dragleave', e => { if (!e.relatedTarget) root.classList.remove('drop'); });
addEventListener('drop', e => { e.preventDefault(); root.classList.remove('drop'); readFile(e.dataTransfer.files[0]); });

/* ------------------------------------------------ controls */
const map = $('map'), move = e => { const r = map.getBoundingClientRect(); probe(e.clientX - r.left - 1, e.clientY - r.top - 1); };
map.addEventListener('pointermove', move); map.addEventListener('pointerdown', move); map.addEventListener('pointerleave', () => { if (!(run && run.cursor)) $('tip').hidden = true; });
map.addEventListener('keydown', e => { const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key]; if (!run || !run.view) return; if (e.key === 'Escape') { run.cursor = null; $('tip').hidden = true; overlay(); return; } if (!d) return; e.preventDefault(); const V = run.view, c = run.cursor || [V.W / 2, V.H / 2], k = e.shiftKey ? 40 : 10; run.cursor = [Math.max(0, Math.min(V.W, c[0] + d[0] * k)), Math.max(0, Math.min(V.H, c[1] + d[1] * k))]; overlay(); probe(...run.cursor); });
map.addEventListener('blur', () => { if (run && run.cursor) { run.cursor = null; $('tip').hidden = true; overlay(); } });
$('showPts').onchange = () => run && run.view && overlay(); $('showFlow').onchange = () => { if (run && run.view) { overlay(); flow(); } }; $('showMask').onchange = () => { draw(); flow(); };
$('cut').oninput = () => { clearInterval(playing); recut(); }; $('play').onclick = play;
$('suggest').onclick = async () => { const me = run; $('suggest').disabled = true; try { const n = await ask('suggest', { count: 5 }); if (me === run) { me.next = n; nextTable(); overlay(); } } catch { /* a new fit replaced this one */ } finally { if (me === run) $('suggest').disabled = false; } };
$('saveGrid').onclick = () => exportGrid().catch(() => { $('saved').textContent = 'Failed'; }); $('savePts').onclick = exportPoints; $('savePng').onclick = exportPng;
$('copy').onclick = async () => { const b = $('copy'); try { await navigator.clipboard.writeText($('doc').textContent); b.textContent = 'Copied'; } catch { const r = document.createRange(); r.selectNodeContents($('doc')); getSelection().removeAllRanges(); getSelection().addRange(r); b.textContent = 'Selected'; } setTimeout(() => { b.textContent = 'Copy'; }, 1600); };
function fill() {
  $('map').setAttribute('aria-label', 'Field map. Move the crosshair with the arrow keys to read values.');
  $('refs').innerHTML = REFS.map(([n, u]) => `<a href="${u}">${esc(n)}</a>`).join(', ');
  $('credits').innerHTML = 'Data: METAR reports from the <a href="https://mesonet.agron.iastate.edu/">Iowa Environmental Mesonet</a>; GPS from <a href="https://doi.org/10.1594/PANGAEA.886889">Sánchez et al. 2018</a>, CC BY; NOAA NCEI gravity processed by <a href="https://doi.org/10.5281/zenodo.6511942">Fatiando</a>, CC BY; map from Natural Earth. Source code: <a href="https://github.com/xmarva/wavegen">xmarva/wavegen</a>.';
  panels(); if (S.set === 'own') columns(); if (run && run.view) { draw(); }
}

/* ------------------------------------------------ redraw on resize, theme change; keep work across updates */
let wide = 0; const resized = new ResizeObserver(() => { const w = map.clientWidth + map.clientHeight * 1e4; if (w === wide || !run || !run.bbox) return; wide = w; draw(); if (run.M && run.view) { const need = gridFor(run.view, run.M, 190); if (need.nx !== run.grid.nx || need.ny !== run.grid.ny || need.x0 !== run.grid.x0) { run.grid = need; run.full = compute(0); run.now = minWave() ? compute(minWave()) : run.full; const me = run; me.coarse = gridFor(me.view, me.M, 36); me.known = me.fine = null; uncertainty(me).then(() => { if (me === run) { draw(); flow(); } }).catch(() => {}); } ranges(); draw(); flow(); } curve(); }); resized.observe(map);
const themed = new MutationObserver(() => { draw(); flow(); }); themed.observe(root, { attributes: true, attributeFilter: ['data-theme'] }); matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { draw(); flow(); }); still.addEventListener('change', () => { panels(); draw(); flow(); });
if (document.fonts) document.fonts.ready.then(() => { if (run && run.view) draw(); });
const hot = window.claude && window.claude.hot; function keep() { if (hot && hot.snapshot) hot.snapshot(() => ({ S })); }
function boot(d) { if (d && d.S) { Object.assign(S, d.S); $('text').value = S.text; } fill(); if (S.set === 'own') { $('own').hidden = false; columns(); if (!S.cols || !S.text) { S.set = 'storm_wind'; $('own').hidden = true; } } go(); }
if (hot && hot.ready) hot.ready(boot); else boot(hot && hot.data);
}
