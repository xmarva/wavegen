// node --test tests/
const { test } = require('node:test'), assert = require('node:assert/strict'), fs = require('fs'), path = require('path');
const E = require('../app/engine.js'), I = E._;
const near = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg || ''} ${a} vs ${b} (tol ${tol})`);
const load = name => { const T = E.parseTable(fs.readFileSync(path.join(__dirname, '../data', name + '.csv'), 'utf8')), c = E.guessColumns(T); return E.toPlane(E.readColumns(T, c).table, c.geographic); };
function sample(n, seed, noise) { // a smooth known field, noisy samples
  const r = I.rng(seed), g = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()), f = (x, y) => Math.sin(2.1 * x) * Math.cos(1.7 * y) + 0.5 * x * y;
  const x = [], y = [], z = []; for (let i = 0; i < n; i++) { x.push(3 * r() - 1.5); y.push(2 * r() - 1); z.push(f(x[i], y[i]) + noise * g()); }
  return { d: { x, y, z }, f, r };
}
const H = { kernel: 'm52', lx: 0.5, ly: 0.35, rho: 0.01, sf2: 1.3 }, HV = { kernel: 'm52', lpsi: 0.6, lphi: 0.4, share: 0.3, rho: 0.02, sf2: 0.9 };

test('Cholesky and triangular solves reproduce A x = b', () => {
  const n = 23, r = I.rng(1), G = Array.from({ length: n * n }, () => r() - 0.5), A = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { let s = i === j ? 1 : 0; for (let k = 0; k < n; k++) s += G[i * n + k] * G[j * n + k]; A[i * n + j] = s; }
  const L = Float64Array.from(A), b = Float64Array.from({ length: n }, () => r()), x = Float64Array.from(b);
  I.chol(L, n); I.solveRows(L, n, x, 1); I.backSolve(L, n, x);
  for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < n; j++) s += A[i * n + j] * x[j]; near(s, b[i], 1e-10); }
});

for (const kernel of ['m32', 'm52', 'se']) test(`waves add up to the exact ${kernel} covariance`, () => {
  const { d } = sample(40, 2, 0), M = E.fit(d, { hyper: { ...H, kernel, rho: 1e-4 }, maxWaves: 6000 }), D = M.factor.D, R = I.rows(M, 'f', D.x, D.y);
  const K = I.exactCov(D, [...Array(40).keys()], kernel, { ...H, rho: 0 });
  const tol = 0.005 + 2 * I.KERNELS[kernel].k(3.5); // the box edge sits 1.75 l beyond the data, so its mirror image is 3.5 l away
  for (let i = 0; i < 40; i++) for (let j = 0; j <= i; j++) { let s = 0; for (let k = 0; k < M.p; k++) s += R[i * M.p + k] * R[j * M.p + k]; near(s / H.sf2, K[i * 40 + j], tol, `(${i},${j})`); }
});

test('waves add up to the exact Helmholtz covariance of (u, v)', () => {
  const { d } = sample(24, 3, 0); const M = E.fit({ x: d.x, y: d.y, u: d.z, v: d.z.map((v, i) => v * d.x[i]) }, { hyper: { ...HV, rho: 1e-4 }, maxWaves: 12000 }), D = M.factor.D, n = 24;
  const R = new Float64Array(2 * n * M.p); I.rows(M, 'u', D.x, D.y, R, 2, 0); I.rows(M, 'v', D.x, D.y, R, 2, 1);
  const K = I.exactCov(D, [...Array(n).keys()], 'm52', { ...HV, rho: 0 });
  for (let i = 0; i < 2 * n; i++) for (let j = 0; j <= i; j++) { let s = 0; for (let k = 0; k < M.p; k++) s += R[i * M.p + k] * R[j * M.p + k]; near(s / HV.sf2, K[i * 2 * n + j], 0.02, `(${i},${j})`); }
});

test('derivatives, divergence, curl and strain match finite differences', () => {
  const { d } = sample(60, 4, 0.05), S = E.fit(d, { hyper: H }), V = E.fit({ x: d.x, y: d.y, u: d.z, v: d.z.map((v, i) => v - d.y[i]) }, { hyper: HV }), h = 1e-4, x = 0.31, y = -0.22;
  const p = (M, op, a, b) => E.predict(M, op, [a], [b]).mean[0], dx = (M, op) => (p(M, op, x + h, y) - p(M, op, x - h, y)) / (2 * h), dy = (M, op) => (p(M, op, x, y + h) - p(M, op, x, y - h)) / (2 * h);
  near(p(S, 'fx', x, y), dx(S, 'f'), 1e-5); near(p(S, 'fy', x, y), dy(S, 'f'), 1e-5);
  near(p(V, 'div', x, y), dx(V, 'u') + dy(V, 'v'), 1e-5); near(p(V, 'curl', x, y), dx(V, 'v') - dy(V, 'u'), 1e-5);
  near(p(V, 'exx', x, y), dx(V, 'u'), 1e-5); near(p(V, 'eyy', x, y), dy(V, 'v'), 1e-5); near(p(V, 'exy', x, y), (dy(V, 'u') + dx(V, 'v')) / 2, 1e-5);
});

test('grid evaluation equals point evaluation', () => {
  const { d } = sample(50, 5, 0.05), M = E.fit(d, { hyper: H, trend: true }), g = { nx: 7, ny: 5, x0: -1, y0: -0.8, dx: 0.3, dy: 0.35 };
  for (const op of ['f', 'fx', 'fy']) { const G = E.gridMean(M, op, g, 0); for (let r = 0; r < 5; r++) for (let i = 0; i < 7; i++) near(G[r * 7 + i], E.predict(M, op, [-1 + 0.3 * i], [-0.8 + 0.35 * r]).mean[0], 1e-9); }
});

test('fast grid of standard deviations equals point evaluation', () => {
  const { d } = sample(50, 5, 0.05), g = { nx: 6, ny: 5, x0: -1, y0: -0.8, dx: 0.35, dy: 0.35 }, V = E.fit({ x: d.x, y: d.y, u: d.z, v: d.z.map((v, i) => v - d.y[i]) }, { hyper: HV });
  for (const [M, ops] of [[E.fit(d, { hyper: H, trend: true }), ['f', 'fx']], [V, ['u', 'v', 'div', 'curl']]]) for (const op of ops) { const G = E.gridSd(M, op, g); for (let r = 0; r < 5; r++) for (let i = 0; i < 6; i++) near(G[r * 6 + i], E.predict(M, op, [-1 + 0.35 * i], [-0.8 + 0.35 * r]).sd[0], 1e-6, op); }
});

test('function-space and weight-space solutions agree, mean and sd', () => {
  const { d } = sample(220, 6, 0.1), a = E.fit(d, { hyper: { ...H, rho: 0.01 }, maxWaves: 900 }), b = E.fit(d, { hyper: { ...H, rho: 0.01 }, maxWaves: 190 }), c = E.fit(d, { hyper: { ...H, rho: 0.01 }, maxWaves: 190, trend: true });
  assert.equal(a.factor.dual, true); assert.equal(b.factor.dual, false);
  for (const M of [a, b, c]) { // brute force in weight space
    const p = M.p, D = M.factor.D, R = I.rows(M, 'f', D.x, D.y), B = new Float64Array(p * p), w = new Float64Array(p);
    for (let i = 0; i < 220; i++) { const g = M.factor.noiseAt[i]; for (let j = 0; j < p; j++) { w[j] += R[i * p + j] * D.t[i] / g / g; for (let k = 0; k <= j; k++) B[j * p + k] += R[i * p + j] * R[i * p + k] / g / g; } }
    for (let j = 0; j < p; j++) B[j * p + j] += 1; I.chol(B, p); I.solveRows(B, p, w, 1); I.backSolve(B, p, w);
    for (let j = 0; j < p; j++) near(M.w[j], w[j], 1e-8);
    const q = I.rows(M, 'f', [0.2], [0.1]); I.solveRows(B, p, q, 1); let v = 0; for (const t of q) v += t * t;
    near(E.predict(M, 'f', [0.2 * M.sx + M.cx], [0.1 * M.sy + M.cy]).sd[0], Math.sqrt(v) * M.sd, 1e-8);
  }
});

test('closed-form cross-validation equals refitting without the fold', () => {
  const { d } = sample(70, 7, 0.1), hyper = { ...H, rho: 0.05 }, M = E.fit(d, { hyper }), cv = E.crossValidate(M, d, 'random'), fold = I.makeFolds(d, 'random');
  // same box and scaling: hold points out by giving them no weight
  const p = M.p, D = M.factor.D, R = I.rows(M, 'f', D.x, D.y), B = new Float64Array(p * p), w = new Float64Array(p);
  for (let i = 0; i < 70; i++) if (fold[i] !== 2) { const g = M.factor.noiseAt[i]; for (let j = 0; j < p; j++) { w[j] += R[i * p + j] * D.t[i] / g / g; for (let k = 0; k <= j; k++) B[j * p + k] += R[i * p + j] * R[i * p + k] / g / g; } }
  for (let j = 0; j < p; j++) B[j * p + j] += 1; I.chol(B, p); I.solveRows(B, p, w, 1); I.backSolve(B, p, w);
  for (let i = 0; i < 70; i++) if (fold[i] === 2) { let m = 0; for (let j = 0; j < p; j++) m += R[i * p + j] * w[j]; near(cv.residual[i], (D.t[i] - m) * M.sd, 1e-7); }
});

test('refit and closed-form cross-validation agree', () => {
  const { d } = sample(300, 8, 0.1), hyper = { ...H, rho: 0.01 }, a = E.fit(d, { hyper, maxWaves: 900 }), b = E.fit(d, { hyper, maxWaves: 300 });
  assert.equal(a.factor.dual, true); assert.equal(b.factor.dual, false);
  const ca = E.crossValidate(a, d, 'block'), cb = E.crossValidate(b, d, 'block');
  near(ca.rmse.wavegrid, cb.rmse.wavegrid, 0.02); near(ca.cover90, cb.cover90, 0.04); assert.deepEqual(ca.rmse.tps, cb.rmse.tps);
});

test('recovers a known field and its noise, with calibrated intervals', () => {
  const { d, f, r } = sample(250, 9, 0.15), M = E.fit(d); near(M.report.noise, 0.15, 0.03, 'noise');
  let se = 0, hit = 0; const X = [], Y = []; for (let i = 0; i < 400; i++) { X.push(2.8 * r() - 1.4); Y.push(1.8 * r() - 0.9); }
  const q = E.predict(M, 'f', X, Y); X.forEach((x, i) => { const e = q.mean[i] - f(x, Y[i]); se += e * e; if (Math.abs(e) < 1.645 * q.sd[i]) hit++; });
  assert.ok(Math.sqrt(se / 400) < 0.07, 'rmse ' + Math.sqrt(se / 400)); assert.ok(hit / 400 > 0.8, 'coverage ' + hit / 400);
});

test('promised gain of a suggested point equals the gain after adding it', () => {
  const { d } = sample(60, 10, 0.1), hyper = { ...H, rho: 0.05 }, M = E.fit(d, { hyper }), s = E.suggest(M, 1)[0], before = E.predict(M, 'f', [s.x], [s.y]).sd[0];
  near(s.sd, before, 1e-9); const v0 = before ** 2, n2 = (M.noise ** 2 + M.missing * H.sf2) * M.sd ** 2, after = Math.sqrt(v0 * n2 / (v0 + n2));
  const M2 = E.fit({ x: d.x.concat(s.x), y: d.y.concat(s.y), z: d.z.concat(E.predict(M, 'f', [s.x], [s.y]).mean[0]) }, { hyper });
  near(E.predict(M2, 'f', [s.x], [s.y]).sd[0] / after, M2.sd / M.sd, 0.02); assert.ok(s.left < 1);
});

test('map projection: round trip, conformal, vectors keep length and turn north to north', () => {
  const P = E.projection(10, 50); for (const [a, b] of [[10, 50], [-5, 44], [25, 61], [10, 40]]) { const q = P.fwd(a, b), r = P.inv(q[0], q[1]); near(r[0], a, 1e-9); near(r[1], b, 1e-9); }
  near(P.fwd(10, 51)[1], 111.195, 0.02); const t = E.toPlane({ x: [0, 20, 10], y: [50, 50, 45], u: [0, 3, 1], v: [2, 4, 0] }, true);
  near(Math.hypot(t.data.u[1], t.data.v[1]), 5, 1e-9); const n = t.proj.north(0, 50); near(t.data.u[0], 2 * n[0], 1e-12); near(t.data.v[0], 2 * n[1], 1e-12);
  const w = E.toPlane({ x: [179, -179, 180], y: [0, 1, 2], z: [1, 2, 3] }, true); assert.ok(Math.max(...w.data.x) - Math.min(...w.data.x) < 300, 'antimeridian');
});

test('tables: separators, decimal comma, BOM, comments, missing values, no header', () => {
  const a = E.parseTable('\uFEFF# note\nдолгота;широта;темп\n1,5;50,25;3,1\n2,5;51;\n3;52;4\n'), c = E.guessColumns(a), r = E.readColumns(a, c);
  assert.equal(c.geographic, true); assert.deepEqual(r.table.x, [1.5, 3]); assert.deepEqual(r.table.z, [3.1, 4]); assert.equal(r.dropped, 1);
  const b = E.parseTable('1 2 3\n4 5 6\n'); assert.deepEqual(b.header, ['col1', 'col2', 'col3']); assert.equal(b.rows.length, 2);
  const d = E.guessColumns(E.parseTable('station,lon,lat,ve_mm_yr,vn_mm_yr,ve_err,vn_err\nA,1,2,3,4,.1,.2\n')); assert.deepEqual([d.u, d.v, d.eu, d.ev, d.group, d.vector], [3, 4, 5, 6, 0, true]);
  const q = E.parseTable('name,x,y,z\n"a, ""b""",1,2,3\n'); assert.equal(q.rows[0][0], 'a, "b"'); assert.equal(E.guessColumns(q).z, 3);
});

test('bad input is refused with a named reason', () => {
  assert.throws(() => E.fit({ x: [1, 2], y: [1, 2], z: [1, 2] }), /TOO_FEW/); const n = 10, s = [...Array(n).keys()];
  assert.throws(() => E.fit({ x: s, y: s.map(() => 1), z: s }), /NO_EXTENT/); assert.throws(() => E.fit({ x: s, y: s.map(v => v * v), z: s.map(() => 4) }), /CONSTANT/);
});
