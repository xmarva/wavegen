/* Wavegrid engine: scattered measurements -> continuous field, as a Bayesian sum of sine waves.
 *
 * Method: Hilbert-space reduced-rank Gaussian process (Solin & Sarkka 2020). The basis is
 * sin(pi j (x+L) / 2L) sin(pi k (y+L) / 2L); each wave has a prior variance given by the
 * spectral density of a stationary covariance. Vector fields use a Helmholtz decomposition
 * (stream function + potential, cf. Berlinghieri et al. 2023), so divergence and curl are exact.
 *
 * One self-contained function: runs in the page, in a Worker (via toString) and in Node.
 */
function WavegridEngine() {
  'use strict';
  const PI = Math.PI, BETA = 10; // BETA: prior variance of the mean term, in units of signal variance

  /* ------------------------------------------------ linear algebra, row-major */
  function dot(a, i, b, j, n) {
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0, k = 0;
    for (const m = n - 3; k < m; k += 4) {
      s0 += a[i + k] * b[j + k]; s1 += a[i + k + 1] * b[j + k + 1];
      s2 += a[i + k + 2] * b[j + k + 2]; s3 += a[i + k + 3] * b[j + k + 3];
    }
    for (; k < n; k++) s0 += a[i + k] * b[j + k];
    return s0 + s1 + s2 + s3;
  }
  /** In-place lower Cholesky. Returns log|A|, or NaN if A is not positive definite. */
  function chol(A, n) {
    let logdet = 0;
    for (let i = 0; i < n; i++) {
      const ri = i * n;
      for (let j = 0; j < i; j++) A[ri + j] = (A[ri + j] - dot(A, ri, A, j * n, j)) / A[j * n + j];
      const d = A[ri + i] - dot(A, ri, A, ri, i);
      if (!(d > 0)) return NaN;
      A[ri + i] = Math.sqrt(d); logdet += Math.log(d);
    }
    return logdet;
  }
  /** Solve L r = b for every row b of R (m rows of length n), in place, four rows at a time. */
  function solveRows(L, n, R, m) {
    let q = 0;
    for (; q + 3 < m; q += 4) {
      const a = q * n, b = a + n, c = b + n, d = c + n;
      for (let i = 0; i < n; i++) {
        const ri = i * n; let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (let k = 0; k < i; k++) {
          const l = L[ri + k];
          s0 += l * R[a + k]; s1 += l * R[b + k]; s2 += l * R[c + k]; s3 += l * R[d + k];
        }
        const v = 1 / L[ri + i];
        R[a + i] = (R[a + i] - s0) * v; R[b + i] = (R[b + i] - s1) * v;
        R[c + i] = (R[c + i] - s2) * v; R[d + i] = (R[d + i] - s3) * v;
      }
    }
    for (; q < m; q++) {
      const a = q * n;
      for (let i = 0; i < n; i++) R[a + i] = (R[a + i] - dot(L, i * n, R, a, i)) / L[i * n + i];
    }
    return R;
  }
  function backSolve(L, n, b) { // L^T x = b, in place
    for (let i = n - 1; i >= 0; i--) {
      const x = b[i] /= L[i * n + i], ri = i * n;
      for (let k = 0; k < i; k++) b[k] -= L[ri + k] * x;
    }
    return b;
  }
  function gram(Z, n, p) { // lower triangle of Z^T Z
    const B = new Float64Array(p * p);
    let r = 0;
    for (; r + 3 < n; r += 4) {
      const a = r * p, b = a + p, c = b + p, d = c + p;
      for (let i = 0; i < p; i++) {
        const x = Z[a + i], y = Z[b + i], z = Z[c + i], w = Z[d + i], ri = i * p;
        for (let j = 0; j <= i; j++) B[ri + j] += x * Z[a + j] + y * Z[b + j] + z * Z[c + j] + w * Z[d + j];
      }
    }
    for (; r < n; r++) for (let i = 0; i < p; i++) {
      const x = Z[r * p + i], ri = i * p;
      for (let j = 0; j <= i; j++) B[ri + j] += x * Z[r * p + j];
    }
    return B;
  }
  /** Z^T Z for the scalar sine basis. sin*sin = half a difference of cosines, so every entry is read from one
   *  (2mx+1) x (2my+1) table (Toeplitz + Hankel structure): O(n p) work in place of O(n p^2). */
  function sineGram(M, X, Y, g, use) {
    const B = M.blocks[0], w = B.amp.length, p = M.p, a = 2 * B.mx + 1, b = 2 * B.my + 1, T = new Float64Array(a * b), G = new Float64Array(p * p);
    const cx = new Float64Array(a), cy = new Float64Array(b), one = 512; let R = null, C = [];
    const flush = () => { if (!C.length) return; R = rows(M, 'f', C.map(i => X[i]), C.map(i => Y[i])); C.forEach((i, r) => { const v = 1 / (g[i] * g[i]); for (let q = 0; q < M.q; q++) { const t = v * R[r * p + w + q]; for (let j = 0; j <= w + q; j++) G[(w + q) * p + j] += t * R[r * p + j]; } }); C = []; };
    for (const i of use) {
      const u = PI * (X[i] + B.Lx) / (2 * B.Lx), v = PI * (Y[i] + B.Ly) / (2 * B.Ly), h = 0.25 / (g[i] * g[i]);
      for (let k = 0; k < a; k++) cx[k] = h * Math.cos(k * u); for (let k = 0; k < b; k++) cy[k] = Math.cos(k * v);
      for (let k = 0; k < a; k++) { const c = cx[k], r = k * b; for (let l = 0; l < b; l++) T[r + l] += c * cy[l]; }
      C.push(i); if (C.length === one) flush();
    }
    flush();
    for (let i = 0; i < w; i++) for (let j = 0; j <= i; j++) {
      const m = Math.abs(B.jx[i] - B.jx[j]) * b, q = (B.jx[i] + B.jx[j]) * b, e = Math.abs(B.ky[i] - B.ky[j]), f = B.ky[i] + B.ky[j];
      G[i * p + j] = B.amp[i] * B.amp[j] * (T[m + e] - T[m + f] - T[q + e] + T[q + f]);
    }
    return G;
  }
  function outer(Z, n, p) { // lower triangle of Z Z^T
    const K = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) K[i * n + j] = dot(Z, i * p, Z, j * p, p);
    return K;
  }
  function rng(seed) { // mulberry32, so every run and every port gives the same subsets
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function shuffled(n, rand) {
    const a = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); const t = a[i]; a[i] = a[j]; a[j] = t; }
    return a;
  }

  /* ------------------------------------------------ covariances and their spectra */
  // k(r), and -d2k/dxidxj = a*delta_ij - b*xi*xj for the derivative (vector) model; r in units of l
  const KERNELS = {
    m32: { nu: 1.5, k: r => { const s = Math.sqrt(3) * r; return (1 + s) * Math.exp(-s); } },
    m52: {
      nu: 2.5, k: r => { const s = Math.sqrt(5) * r; return (1 + s + s * s / 3) * Math.exp(-s); },
      a: r => { const s = Math.sqrt(5) * r; return 5 / 3 * (1 + s) * Math.exp(-s); },
      b: r => 25 / 3 * Math.exp(-Math.sqrt(5) * r), a0: 5 / 3,
    },
    se: { nu: Infinity, k: r => Math.exp(-r * r / 2), a: r => Math.exp(-r * r / 2), b: r => Math.exp(-r * r / 2), a0: 1 },
  };
  /** 2-D spectral density of a unit-variance covariance; q = |l*omega|^2. */
  function spectrum(kernel, q, lx, ly) {
    const nu = KERNELS[kernel].nu;
    return nu === Infinity ? 2 * PI * lx * ly * Math.exp(-q / 2)
      : 4 * PI * nu * Math.pow(2 * nu, nu) * lx * ly * Math.pow(2 * nu + q, -(nu + 1));
  }
  /** Share of prior variance carried by waves beyond scaled frequency W. */
  function tailShare(kernel, vector, W) {
    const q = W * W, nu = KERNELS[kernel].nu;
    if (nu === Infinity) return (vector ? 1 + q / 2 : 1) * Math.exp(-q / 2);
    if (!vector) return Math.pow(2 * nu / (2 * nu + q), nu);
    const g = u => Math.pow(u, 1 - nu) / (nu - 1) - 2 * nu * Math.pow(u, -nu) / nu;
    return g(2 * nu + q) / g(2 * nu);
  }
  function cutoff(kernel, vector, share) {
    let lo = 0, hi = 60;
    for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2; if (tailShare(kernel, vector, m) > share) lo = m; else hi = m; }
    return hi;
  }

  /* ------------------------------------------------ hyperparameters: exact marginal likelihood */
  function nelderMead(f, x0, step, maxEval, tol) {
    const n = x0.length; let evals = 0;
    const ev = x => { evals++; return f(x); };
    let S = [{ x: x0.slice(), f: ev(x0) }];
    for (let i = 0; i < n; i++) { const x = x0.slice(); x[i] += step; S.push({ x, f: ev(x) }); }
    const by = (a, b) => a.f - b.f;
    S.sort(by);
    while (evals < maxEval && S[n].f - S[0].f > tol) {
      const c = Array.from({ length: n }, (_, i) => S.slice(0, n).reduce((s, p) => s + p.x[i], 0) / n);
      const at = t => c.map((v, i) => v + t * (S[n].x[i] - v));
      let x = at(-1), y = ev(x);
      if (y < S[0].f) { const x2 = at(-2), y2 = ev(x2); if (y2 < y) { x = x2; y = y2; } S[n] = { x, f: y }; }
      else if (y < S[n - 1].f) S[n] = { x, f: y };
      else {
        const x2 = at(y < S[n].f ? -0.5 : 0.5), y2 = ev(x2);
        if (y2 < Math.min(y, S[n].f)) S[n] = { x: x2, f: y2 };
        else for (let i = 1; i <= n; i++) { const z = S[i].x.map((v, d) => S[0].x[d] + 0.5 * (v - S[0].x[d])); S[i] = { x: z, f: ev(z) }; }
      }
      S.sort(by);
    }
    return S[0];
  }
  // parameter vector <-> named hyperparameters (all lengths in scaled units)
  function unpack(t, mode) {
    if (mode === 'scalar') return { lx: Math.exp(t[0]), ly: Math.exp(t[1]), rho: Math.exp(t[2]) };
    if (mode === 'iso') return { lx: Math.exp(t[0]), ly: Math.exp(t[0]), rho: Math.exp(t[1]) };
    if (mode === 'divfree') return { lpsi: Math.exp(t[0]), lphi: 1, share: 0, rho: Math.exp(t[1]) };
    return { lpsi: Math.exp(t[0]), lphi: Math.exp(t[1]), share: 1 / (1 + Math.exp(-t[2])), rho: Math.exp(t[3]) };
  }
  /** Exact covariance (unit signal variance, noise ratio rho) of the observations at the given points. */
  function exactCov(D, pts, kernel, h) {
    const K = KERNELS[kernel], vec = D.vector, n = pts.length, N = vec ? 2 * n : n, A = new Float64Array(N * N);
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
      const p = pts[i], q = pts[j], dx = D.x[p] - D.x[q], dy = D.y[p] - D.y[q];
      if (!vec) {
        let c = K.k(Math.hypot(dx / h.lx, dy / h.ly)) + BETA;
        if (D.trend) c += BETA * (D.x[p] * D.x[q] + D.y[p] * D.y[q]);
        A[i * N + j] = c;
      } else {
        const r = Math.hypot(dx, dy), s1 = (1 - h.share) / K.a0, s2 = h.share / K.a0;
        const a1 = s1 * K.a(r / h.lpsi), b1 = s1 * K.b(r / h.lpsi) / (h.lpsi * h.lpsi);
        const a2 = s2 ? s2 * K.a(r / h.lphi) : 0, b2 = s2 ? s2 * K.b(r / h.lphi) / (h.lphi * h.lphi) : 0;
        const uv = (b1 - b2) * dx * dy, I = 2 * i * N, J = 2 * j;
        A[I + J] = a1 - b1 * dy * dy + a2 - b2 * dx * dx + BETA;
        A[I + J + 1] = uv; A[I + N + J] = uv;
        A[I + N + J + 1] = a1 - b1 * dx * dx + a2 - b2 * dy * dy + BETA;
      }
    }
    for (let i = 0; i < n; i++) {
      if (!vec) A[i * N + i] += h.rho * D.rel[pts[i]] ** 2 + 1e-9;
      else for (let c = 0; c < 2; c++) { const o = 2 * i + c; A[o * N + o] += h.rho * D.rel[2 * pts[i] + c] ** 2 + 1e-9; }
    }
    return A;
  }
  function likelihood(D, blocks, kernel, h) { // -log p(y), signal variance profiled out; blocks pooled
    let Q = 0, ld = 0, n = 0;
    for (const pts of blocks) {
      const A = exactCov(D, pts, kernel, h), N = D.vector ? 2 * pts.length : pts.length;
      const l = chol(A, N); if (!(l === l)) return { f: 1e12, sf2: 1 };
      const b = new Float64Array(N);
      for (let i = 0; i < pts.length; i++) if (D.vector) { b[2 * i] = D.t[2 * pts[i]]; b[2 * i + 1] = D.t[2 * pts[i] + 1]; } else b[i] = D.t[pts[i]];
      solveRows(A, N, b, 1);
      Q += dot(b, 0, b, 0, N); ld += l; n += N;
    }
    const sf2 = Math.max(Q / n, 1e-12);
    return { f: 0.5 * (n * Math.log(sf2) + ld + n * (1 + Math.log(2 * PI))), sf2 };
  }
  function objective(D, blocks, kernel, mode) {
    return t => {
      const h = unpack(t, mode); let pen = 0;
      const L = mode === 'helmholtz' ? [t[0], t[1]] : mode === 'scalar' ? [t[0], t[1]] : [t[0]];
      for (const v of L) { // wide log-normal prior on correlation length, hard walls outside the usable range
        pen += 0.5 * ((v - Math.log(0.4)) / 1.5) ** 2;
        pen += 50 * Math.max(0, v - Math.log(3)) ** 2 + 50 * Math.max(0, Math.log(D.lmin) - v) ** 2;
      }
      const r = Math.log(h.rho);
      pen += 50 * Math.max(0, r - Math.log(50)) ** 2 + 50 * Math.max(0, Math.log(1e-5) - r) ** 2;
      if (mode === 'helmholtz') pen += 0.5 * (t[2] / 2) ** 2;
      return likelihood(D, blocks, kernel, h).f + pen;
    };
  }
  function nearest(D, c, k) {
    const d = Array.from(D.x, (v, i) => [(v - D.x[c]) ** 2 + (D.y[i] - D.y[c]) ** 2, i]);
    d.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    return d.slice(0, k).map(v => v[1]);
  }
  /** Up to `exactMax` observations: exact likelihood. Beyond: pooled likelihood of 2 domain-wide and 4 local blocks. */
  function makeBlocks(D, exactMax, size) {
    const n = D.x.length, per = D.vector ? 2 : 1;
    if (n * per <= exactMax) return [Array.from({ length: n }, (_, i) => i)];
    const k = Math.floor(size / per), s = shuffled(n, rng(7));
    const out = [s.slice(0, k), s.slice(k, Math.min(n, 2 * k))];
    for (let c = 0; c < 4; c++) out.push(nearest(D, s[Math.floor(n * (c + 0.5) / 4)], Math.min(n, k)));
    return out;
  }
  function optimise(D, opts, tick) {
    const n = D.x.length, per = D.vector ? 2 : 1, mode = D.vector ? opts.vectorMode : opts.isotropic ? 'iso' : 'scalar';
    const kinds = opts.kernel !== 'auto' ? [opts.kernel] : D.vector ? ['m52', 'se'] : ['m32', 'm52', 'se'];
    const small = [shuffled(n, rng(3)).slice(0, Math.floor(160 / per))], full = makeBlocks(D, 500, 240);
    const start = l => {
      const a = Math.log(l), r = Math.log(0.1);
      return mode === 'scalar' ? [a, a, r] : mode === 'iso' || mode === 'divfree' ? [a, r] : [a, a, 0, r];
    };
    let best = null; const tried = [];
    kinds.forEach((kernel, ki) => {
      const f = objective(D, small, kernel, mode); let b = null;
      for (const l of [0.12, 0.35, 0.9]) { const s = nelderMead(f, start(l), 0.6, 70, 0.02); if (!b || s.f < b.f) b = s; }
      const F = objective(D, full, kernel, mode)(b.x);
      tried.push({ kernel, f: F }); if (!best || F < best.f) best = { kernel, x: b.x, f: F };
      tick(0.05 + 0.2 * (ki + 1) / kinds.length);
    });
    let calls = 0; const F = objective(D, full, best.kernel, mode);
    const s = nelderMead(t => { tick(0.25 + 0.4 * Math.min(1, ++calls / 70)); return F(t); }, best.x, 0.25, 70, 0.01);
    const h = unpack(s.x, mode), l = likelihood(D, full, best.kernel, h);
    return Object.assign(h, { kernel: best.kernel, sf2: l.sf2, nll: l.f, mode, exact: full.length === 1, tried });
  }

  /* ------------------------------------------------ the wave basis */
  // operators as [coefficient, order in x, order in y] per potential
  const OPS = {
    f: { b: [[[1, 0, 0]]], t: (x, y) => [1, x, y], d: 0 }, fx: { b: [[[1, 1, 0]]], t: () => [0, 1, 0], d: 1 }, fy: { b: [[[1, 0, 1]]], t: () => [0, 0, 1], d: 2 },
    u: { b: [[[-1, 0, 1]], [[1, 1, 0]]], t: () => [1, 0], d: 0 }, v: { b: [[[1, 1, 0]], [[1, 0, 1]]], t: () => [0, 1], d: 0 },
    div: { b: [[], [[1, 2, 0], [1, 0, 2]]], t: () => [0, 0], d: 1 }, curl: { b: [[[1, 2, 0], [1, 0, 2]], []], t: () => [0, 0], d: 1 },
    exx: { b: [[[-1, 1, 1]], [[1, 2, 0]]], t: () => [0, 0], d: 1 }, eyy: { b: [[[1, 1, 1]], [[1, 0, 2]]], t: () => [0, 0], d: 1 },
    exy: { b: [[[0.5, 2, 0], [-0.5, 0, 2]], [[1, 1, 1]]], t: () => [0, 0], d: 1 },
  };
  /** Waves are kept until the variance left out is small against the noise (a tenth of it) or the cap is hit. */
  function makeBlock(kernel, vector, lx, ly, variance, S, maxWaves, rho) {
    const Lx = S[0] + Math.max(0.1 * S[0], 1.75 * lx), Ly = S[1] + Math.max(0.1 * S[1], 1.75 * ly);
    const want = cutoff(kernel, vector, Math.min(0.01, Math.max(1e-5, 0.1 * rho)));
    const W = Math.min(want, Math.sqrt(maxWaves * PI * lx * ly / (Lx * Ly)));
    const jx = [], ky = [], amp = [];
    for (let j = 1; j * PI * lx / (2 * Lx) <= W; j++) for (let k = 1; ; k++) {
      const wx = j * PI / (2 * Lx), wy = k * PI / (2 * Ly), q = (wx * lx) ** 2 + (wy * ly) ** 2;
      if (q > W * W) break;
      jx.push(j); ky.push(k); amp.push(Math.sqrt(variance * spectrum(kernel, q, lx, ly) / (Lx * Ly)));
    }
    if (!jx.length) { jx.push(1); ky.push(1); amp.push(0); }
    return { Lx, Ly, jx, ky, amp, mx: Math.max(...jx), my: Math.max(...ky), kept: 1 - tailShare(kernel, vector, W), capped: W < want };
  }
  function trig(L, m, x) { // tab[order][j] for derivatives 0,1,2 of sin(w(x+L))
    const s = new Float64Array(m + 1), c = new Float64Array(m + 1), d = new Float64Array(m + 1);
    for (let j = 1; j <= m; j++) { const w = j * PI / (2 * L), a = w * (x + L), t = Math.sin(a); s[j] = t; c[j] = w * Math.cos(a); d[j] = -w * w * t; }
    return [s, c, d];
  }
  /** Rows of prior-scaled features for one operator. Points in scaled units. */
  function rows(M, op, X, Y, out, stride, start) {
    const n = X.length, p = M.p, O = OPS[op]; stride = stride || 1; start = start || 0;
    out = out || new Float64Array(n * p);
    for (let i = 0; i < n; i++) {
      const o = (i * stride + start) * p; let off = 0;
      M.blocks.forEach((B, bi) => {
        const T = O.b[bi];
        if (T.length) {
          const tx = trig(B.Lx, B.mx, X[i]), ty = trig(B.Ly, B.my, Y[i]);
          for (const [c, dx, dy] of T) { const a = tx[dx], b = ty[dy]; for (let j = 0; j < B.amp.length; j++) out[o + off + j] += c * B.amp[j] * a[B.jx[j]] * b[B.ky[j]]; }
        }
        off += B.amp.length;
      });
      const t = O.t(X[i], Y[i]);
      for (let j = 0; j < M.q; j++) out[o + off + j] = t[j] * M.tAmp;
    }
    return out;
  }
  function unit(M, op) { const d = OPS[op].d; return M.sd / (d === 0 ? 1 : d === 1 ? M.sx : M.sy); }

  /** Mean of an operator on a regular grid; waves longer than minWave only. Separable, fast enough for a slider. */
  function gridMean(M, op, grid, minWave) {
    const { nx, ny, x0, y0, dx, dy } = grid, out = new Float64Array(nx * ny), O = OPS[op], k = unit(M, op);
    let off = 0;
    const wmax = minWave > 0 ? 2 * PI / minWave : Infinity;
    M.blocks.forEach((B, bi) => {
      for (const [c, ox, oy] of O.b[bi]) {
        const tmp = new Float64Array((B.mx + 1) * ny), ty = [];
        for (let i = 0; i < ny; i++) ty.push(trig(B.Ly, B.my, (y0 + i * dy - M.cy) / M.sy)[oy]);
        for (let j = 0; j < B.amp.length; j++) {
          if (Math.hypot(B.jx[j] * PI / (2 * B.Lx * M.sx), B.ky[j] * PI / (2 * B.Ly * M.sy)) > wmax * (1 + 1e-9)) continue;
          const a = c * B.amp[j] * M.w[off + j] * k, r = B.jx[j] * ny, q = B.ky[j];
          for (let i = 0; i < ny; i++) tmp[r + i] += a * ty[i][q];
        }
        for (let i = 0; i < nx; i++) {
          const tx = trig(B.Lx, B.mx, (x0 + i * dx - M.cx) / M.sx)[ox];
          for (let j = 1; j <= B.mx; j++) { const a = tx[j]; if (a) for (let r = 0; r < ny; r++) out[r * nx + i] += a * tmp[j * ny + r]; }
        }
      }
      off += B.amp.length;
    });
    for (let r = 0; r < ny; r++) for (let i = 0; i < nx; i++) {
      const t = O.t((x0 + i * dx - M.cx) / M.sx, (y0 + r * dy - M.cy) / M.sy); let s = 0;
      for (let j = 0; j < M.q; j++) s += t[j] * M.tAmp * M.w[off + j];
      out[r * nx + i] += s * k + (op === 'f' ? M.mean[0] : op === 'u' ? M.mean[0] : op === 'v' ? M.mean[1] : 0);
    }
    return out;
  }

  /* ------------------------------------------------ fit */
  const DEFAULTS = { kernel: 'auto', trend: false, isotropic: false, vectorMode: 'helmholtz', maxWaves: 0 };
  /** data: {x, y, z} or {x, y, u, v}, optional err (or eu, ev) and group. Coordinates in any planar unit. */
  function fit(data, options, progress) {
    const opts = Object.assign({}, DEFAULTS, options), tick = progress || (() => {});
    const vector = !!data.u, n = data.x.length, per = vector ? 2 : 1;
    if (n < 8) throw new Error('TOO_FEW');
    const ext = a => { let lo = Infinity, hi = -Infinity; for (const v of a) { if (v < lo) lo = v; if (v > hi) hi = v; } return [lo, hi]; };
    const [xa, xb] = ext(data.x), [ya, yb] = ext(data.y), rx = (xb - xa) / 2, ry = (yb - ya) / 2;
    if (!(rx > 0) || !(ry > 0)) throw new Error('NO_EXTENT');
    // one scale for both axes, unless their ranges show they are different quantities
    const mixed = !vector && Math.max(rx, ry) / Math.min(rx, ry) > 20, big = Math.max(rx, ry);
    const M = { vector, n, cx: (xa + xb) / 2, cy: (ya + yb) / 2, sx: mixed ? rx : big, sy: mixed ? ry : big, mixed, bbox: [xa, xb, ya, yb] };
    const mean = a => a.reduce((s, v) => s + v, 0) / a.length, comps = vector ? [data.u, data.v] : [data.z];
    M.mean = comps.map(c => mean(Array.from(c)));
    M.sd = Math.sqrt(comps.reduce((s, c, i) => s + c.reduce((q, v) => q + (v - M.mean[i]) ** 2, 0), 0) / (n * per));
    if (!(M.sd > 0)) throw new Error('CONSTANT');
    const D = { vector, trend: opts.trend && !vector, x: Float64Array.from(data.x, v => (v - M.cx) / M.sx), y: Float64Array.from(data.y, v => (v - M.cy) / M.sy), t: new Float64Array(n * per), rel: new Float64Array(n * per).fill(1) };
    for (let c = 0; c < per; c++) for (let i = 0; i < n; i++) D.t[i * per + c] = (comps[c][i] - M.mean[c]) / M.sd;
    const errs = vector ? [data.eu || data.err, data.ev || data.err] : [data.err];
    if (errs[0]) { // quoted errors set relative weights; their common factor is estimated
      const all = []; errs.forEach(e => { for (const v of e) if (v > 0) all.push(v); });
      const ref = all.length ? Math.sqrt(mean(all.map(v => v * v))) : 1, floor = 0.05;
      for (let c = 0; c < per; c++) for (let i = 0; i < n; i++) { const e = errs[c][i]; D.rel[i * per + c] = e > 0 ? Math.max(floor, e / ref) : 1; }
      M.errRef = ref;
    }
    const nn = []; // typical spacing bounds the shortest usable correlation length
    for (let i = 0; i < n; i += Math.ceil(n / 300)) { let b = Infinity; for (let j = 0; j < n; j++) if (j !== i) { const d = (D.x[i] - D.x[j]) ** 2 + (D.y[i] - D.y[j]) ** 2; if (d > 1e-12 && d < b) b = d; } nn.push(Math.sqrt(b)); }
    nn.sort((a, b) => a - b); D.lmin = Math.min(0.3, Math.max(0.005, nn[nn.length >> 1] * 0.5));

    const h = opts.hyper ? Object.assign({ mode: vector ? opts.vectorMode : 'scalar', exact: true, tried: [] }, opts.hyper) : optimise(D, opts, tick);
    M.hyper = h; M.trend = D.trend;
    const S = [rx / M.sx, ry / M.sy], K = KERNELS[h.kernel], cap = opts.maxWaves || (n * per <= 1000 ? 2000 : vector ? 1000 : 1500);
    M.blocks = vector
      ? [makeBlock(h.kernel, true, h.lpsi, h.lpsi, h.sf2 * (1 - h.share) / K.a0, S, cap / 2, h.rho)].concat(h.mode === 'divfree' ? [] : [makeBlock(h.kernel, true, h.lphi, h.lphi, h.sf2 * h.share / K.a0, S, cap / 2, h.rho)])
      : [makeBlock(h.kernel, false, h.lx, h.ly, h.sf2, S, cap, h.rho)];
    if (vector) { // potentials are in units of velocity * length
      M.blocks[0].amp = M.blocks[0].amp.map(a => a * h.lpsi);
      if (M.blocks[1]) M.blocks[1].amp = M.blocks[1].amp.map(a => a * h.lphi);
      if (!M.blocks[1]) M.blocks.push({ Lx: 1, Ly: 1, jx: [], ky: [], amp: [], mx: 0, my: 0, kept: 1, capped: false });
    }
    M.waves = M.blocks.reduce((s, b) => s + b.amp.length, 0);
    M.q = vector ? 2 : D.trend ? 3 : 1; M.p = M.waves + M.q; M.tAmp = Math.sqrt(BETA * h.sf2);
    M.noise = Math.sqrt(h.rho * h.sf2); // scaled units, for relative error 1
    // variance of the waves left out joins the noise, so intervals stay honest when the cap is hit
    M.missing = M.blocks.reduce((s, b, i) => s + (b.amp.length ? (vector ? (i ? h.share : 1 - h.share) : 1) * (1 - b.kept) : 0), 0);
    const noiseAt = Float64Array.from(D.rel, r => Math.sqrt(M.noise ** 2 * r * r + M.missing * h.sf2));
    tick(0.68);

    // whitened regression: y = Z w + e, w ~ N(0, I), e ~ N(0, I)
    const N = n * per, p = M.p, y = new Float64Array(N), F = { dual: N <= p, N, p, noiseAt, D, y };
    for (let i = 0; i < N; i++) y[i] = D.t[i] / noiseAt[i];
    M.factor = F;
    if (F.dual) {
      const Z = F.Z = designRows(M), A = outer(Z, N, p); for (let i = 0; i < N; i++) A[i * N + i] += 1;
      if (isNaN(chol(A, N))) throw new Error('NUMERIC');
      F.L = A; F.m = N;
      const a = Float64Array.from(y); solveRows(A, N, a, 1); backSolve(A, N, a);
      M.w = new Float64Array(p); for (let i = 0; i < N; i++) for (let j = 0; j < p; j++) M.w[j] += Z[i * p + j] * a[i];
      F.e = a;
    } else { F.m = p; Object.assign(F, primal(M, null, F)); M.w = F.w; }
    const lam = []; M.blocks.forEach(b => { for (let j = 0; j < b.amp.length; j++) lam.push(2 * PI / Math.hypot(b.jx[j] * PI / (2 * b.Lx * M.sx), b.ky[j] * PI / (2 * b.Ly * M.sy))); });
    M.waveMax = Math.max(...lam); M.waveMin = Math.min(...lam); F.lam = lam;
    M.pad = [0, 1].map(d => Math.min(...M.blocks.filter(b => b.amp.length).map(b => (d ? b.Ly - S[1] : b.Lx - S[0]) * (d ? M.sy : M.sx))));
    M.report = describe(M);
    tick(0.88);
    return M;
  }
  /** Whitened design rows for the given points (all by default). */
  function designRows(M, idx) {
    const { D, noiseAt } = M.factor, per = M.vector ? 2 : 1, p = M.p, m = idx ? idx.length : M.n, X = new Float64Array(m), Y = new Float64Array(m), Z = new Float64Array(m * per * p);
    for (let i = 0; i < m; i++) { const q = idx ? idx[i] : i; X[i] = D.x[q]; Y[i] = D.y[q]; }
    if (M.vector) { rows(M, 'u', X, Y, Z, 2, 0); rows(M, 'v', X, Y, Z, 2, 1); } else rows(M, 'f', X, Y, Z);
    for (let i = 0; i < m; i++) for (let c = 0; c < per; c++) { const g = 1 / noiseAt[(idx ? idx[i] : i) * per + c], o = (i * per + c) * p; for (let j = 0; j < p; j++) Z[o + j] *= g; }
    return Z;
  }
  /** Weight-space solution from all points, or from those with keep[i] true. */
  function primal(M, keep, F) {
    const p = M.p, per = M.vector ? 2 : 1, use = []; for (let i = 0; i < M.n; i++) if (!keep || keep[i]) use.push(i);
    const w = new Float64Array(p); let B = M.vector ? new Float64Array(p * p) : sineGram(M, F.D.x, F.D.y, F.noiseAt, use);
    for (let s = 0; s < use.length; s += 512) {
      const idx = use.slice(s, s + 512), Z = designRows(M, idx);
      if (M.vector) { const G = gram(Z, idx.length * per, p); for (let i = 0; i < p * p; i++) B[i] += G[i]; }
      for (let i = 0; i < idx.length; i++) for (let c = 0; c < per; c++) { const t = F.y[idx[i] * per + c], o = (i * per + c) * p; for (let j = 0; j < p; j++) w[j] += Z[o + j] * t; }
    }
    for (let i = 0; i < p; i++) B[i * p + i] += 1;
    if (isNaN(chol(B, p))) throw new Error('NUMERIC');
    solveRows(B, p, w, 1); backSolve(B, p, w);
    return { L: B, w };
  }
  function describe(M) { // hyperparameters in the units of the data
    const h = M.hyper, r = { kernel: h.kernel, waves: M.waves, kept: Math.min(...M.blocks.filter(b => b.amp.length).map(b => b.kept)), capped: M.blocks.some(b => b.capped), signal: M.sd * Math.sqrt(h.sf2), noise: M.noise * M.sd, unresolved: M.sd * Math.sqrt(M.missing * h.sf2), exact: h.exact };
    if (M.vector) Object.assign(r, { lpsi: h.lpsi * M.sx, lphi: h.lphi * M.sx, divShare: h.share }); else Object.assign(r, { lx: h.lx * M.sx, ly: h.ly * M.sy });
    if (M.errRef) r.errScale = r.noise / M.errRef;
    return r;
  }

  /* ------------------------------------------------ posterior */
  /** Half-solved rows V so that posterior covariance = V V^T (primal) or R R^T - V V^T (dual). */
  function half(M, R, m) {
    const F = M.factor, p = F.p;
    if (!F.dual) return solveRows(F.L, p, Float64Array.from(R), m);
    const V = new Float64Array(m * F.N);
    for (let i = 0; i < m; i++) for (let j = 0; j < F.N; j++) V[i * F.N + j] = dot(R, i * p, F.Z, j * p, p);
    return solveRows(F.L, F.N, V, m);
  }
  function variances(M, R, m) {
    const F = M.factor, V = half(M, R, m), k = F.m, out = new Float64Array(m);
    for (let i = 0; i < m; i++) { const v = dot(V, i * k, V, i * k, k); out[i] = Math.max(0, F.dual ? dot(R, i * F.p, R, i * F.p, F.p) - v : v); }
    return out;
  }
  /** Mean and standard deviation of any operator at any points. */
  function predict(M, op, X, Y, meanOnly) {
    const n = X.length, mean = new Float64Array(n), sd = new Float64Array(n), k = unit(M, op), step = 512;
    const shift = op === 'f' || op === 'u' ? M.mean[0] : op === 'v' ? M.mean[1] : 0;
    for (let s = 0; s < n; s += step) {
      const m = Math.min(step, n - s), x = new Float64Array(m), y = new Float64Array(m);
      for (let i = 0; i < m; i++) { x[i] = (X[s + i] - M.cx) / M.sx; y[i] = (Y[s + i] - M.cy) / M.sy; }
      const R = rows(M, op, x, y), v = meanOnly ? null : variances(M, R, m);
      for (let i = 0; i < m; i++) { mean[s + i] = dot(R, i * M.p, M.w, 0, M.p) * k + shift; sd[s + i] = v ? Math.sqrt(v[i]) * k : NaN; }
    }
    return { mean, sd };
  }

  /** Standard deviation of an operator on a regular grid. In function space the cross-covariance with every
   *  observation is itself a separable sum of waves, which makes this some 10x faster than predict(). */
  function gridSd(M, op, grid) {
    const { nx, ny, x0, y0, dx, dy } = grid, m = nx * ny, F = M.factor, X = new Float64Array(m), Y = new Float64Array(m);
    for (let r = 0; r < ny; r++) for (let i = 0; i < nx; i++) { X[r * nx + i] = x0 + i * dx; Y[r * nx + i] = y0 + r * dy; }
    if (!F.dual) return predict(M, op, X, Y).sd;
    const N = F.N, p = M.p, k = unit(M, op), V = new Float64Array(m * N), P = Object.assign({}, M, { mean: [0, 0] }), out = new Float64Array(m);
    for (let j = 0; j < N; j++) { P.w = F.Z.subarray(j * p, (j + 1) * p); const c = gridMean(P, op, grid, 0); for (let i = 0; i < m; i++) V[i * N + j] = c[i] / k; }
    solveRows(F.L, N, V, m);
    for (let s = 0; s < m; s += 512) {
      const e = Math.min(m, s + 512), R = rows(M, op, X.slice(s, e).map(v => (v - M.cx) / M.sx), Y.slice(s, e).map(v => (v - M.cy) / M.sy));
      for (let i = s; i < e; i++) out[i] = k * Math.sqrt(Math.max(0, dot(R, (i - s) * p, R, (i - s) * p, p) - dot(V, i * N, V, i * N, N)));
    }
    return out;
  }

  /* ------------------------------------------------ cross-validation against standard interpolators */
  function makeFolds(data, scheme, seed) {
    const n = data.x.length, rand = rng(seed || 11), id = new Int32Array(n);
    if (scheme === 'group' && data.group) {
      const g = [...new Set(data.group)], o = shuffled(g.length, rand), k = Math.min(10, g.length), at = new Map(g.map((v, i) => [v, o[i] % k]));
      return Int32Array.from(data.group, v => at.get(v));
    }
    if (scheme === 'block') { // 6 x 6 tiles, whole tiles held out together
      let xa = Infinity, xb = -Infinity, ya = Infinity, yb = -Infinity;
      for (let i = 0; i < n; i++) { xa = Math.min(xa, data.x[i]); xb = Math.max(xb, data.x[i]); ya = Math.min(ya, data.y[i]); yb = Math.max(yb, data.y[i]); }
      const cell = i => Math.min(5, Math.floor(6 * (data.x[i] - xa) / (xb - xa))) * 6 + Math.min(5, Math.floor(6 * (data.y[i] - ya) / (yb - ya)));
      const used = [...new Set(Array.from({ length: n }, (_, i) => cell(i)))].sort((a, b) => a - b), o = shuffled(used.length, rand), at = new Map(used.map((c, i) => [c, o[i] % 5]));
      for (let i = 0; i < n; i++) id[i] = at.get(cell(i));
      return id;
    }
    shuffled(n, rand).forEach((v, i) => { id[v] = i % 5; });
    return id;
  }
  function solveLU(A, n, b, m) { // partial pivoting, b is n x m
    for (let c = 0; c < n; c++) {
      let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r * n + c]) > Math.abs(A[p * n + c])) p = r;
      if (p !== c) { for (let k = c; k < n; k++) { const t = A[c * n + k]; A[c * n + k] = A[p * n + k]; A[p * n + k] = t; } for (let k = 0; k < m; k++) { const t = b[c * m + k]; b[c * m + k] = b[p * m + k]; b[p * m + k] = t; } }
      const d = A[c * n + c] || 1e-300;
      for (let r = c + 1; r < n; r++) { const f = A[r * n + c] / d; if (!f) continue; for (let k = c + 1; k < n; k++) A[r * n + k] -= f * A[c * n + k]; for (let k = 0; k < m; k++) b[r * m + k] -= f * b[c * m + k]; }
    }
    for (let r = n - 1; r >= 0; r--) for (let k = 0; k < m; k++) { let s = b[r * m + k]; for (let c = r + 1; c < n; c++) s -= A[r * n + c] * b[c * m + k]; b[r * m + k] = s / (A[r * n + r] || 1e-300); }
    return b;
  }
  /** Nearest neighbour, inverse distance (p=2, 12 neighbours) and thin-plate spline (40 neighbours) at held-out points. */
  function baselines(D, comps, fold, test) {
    const n = D.x.length, C = comps.length, out = { nearest: [], idw: [], tps: [] }, K = 40;
    for (const k in out) for (let c = 0; c < C; c++) out[k].push(new Float64Array(n));
    const bd = new Float64Array(K), bi = new Int32Array(K);
    for (const i of test) {
      let have = 0; // K nearest by bounded insertion
      for (let j = 0; j < n; j++) {
        if (fold[j] === fold[i]) continue;
        const d = (D.x[i] - D.x[j]) ** 2 + (D.y[i] - D.y[j]) ** 2;
        if (have === K && d >= bd[K - 1]) continue;
        let q = have < K ? have++ : K - 1; while (q > 0 && bd[q - 1] > d) { bd[q] = bd[q - 1]; bi[q] = bi[q - 1]; q--; } bd[q] = d; bi[q] = j;
      }
      const nb = Array.from({ length: have }, (_, q) => [bd[q], bi[q]]), m = nb.length, sc = Math.sqrt(nb[m - 1][0]) || 1;
      let W = 0; const acc = new Array(C).fill(0);
      for (const [d, j] of nb.slice(0, 12)) { const w = 1 / (d + 1e-12); W += w; for (let c = 0; c < C; c++) acc[c] += w * comps[c][j]; }
      const s = m + 3, A = new Float64Array(s * s), b = new Float64Array(s * C), phi = d2 => d2 > 0 ? 0.5 * d2 * Math.log(d2) : 0;
      for (let a = 0; a < m; a++) {
        const p = nb[a][1];
        for (let q = 0; q < a; q++) { const r = nb[q][1], v = phi(((D.x[p] - D.x[r]) ** 2 + (D.y[p] - D.y[r]) ** 2) / (sc * sc)); A[a * s + q] = v; A[q * s + a] = v; }
        A[a * s + a] = 1e-8; const px = [1, (D.x[p] - D.x[i]) / sc, (D.y[p] - D.y[i]) / sc];
        for (let q = 0; q < 3; q++) { A[a * s + m + q] = px[q]; A[(m + q) * s + a] = px[q]; }
        for (let c = 0; c < C; c++) b[a * C + c] = comps[c][p];
      }
      solveLU(A, s, b, C);
      for (let c = 0; c < C; c++) {
        out.nearest[c][i] = comps[c][nb[0][1]]; out.idw[c][i] = acc[c] / W;
        let v = b[m * C + c]; for (let a = 0; a < m; a++) v += b[a * C + c] * phi(nb[a][0] / (sc * sc)); out.tps[c][i] = v;
      }
    }
    return out;
  }
  /** Hold out whole folds, refit the waves on the rest, predict the held-out points. Hyperparameters stay fixed.
   *  Small data: closed form, residual = (K^-1_FF)^-1 (K^-1 y)_F. Large data: one refit per fold. */
  function crossValidate(M, data, scheme) {
    const F = M.factor, per = M.vector ? 2 : 1, n = M.n, fold = makeFolds(data, scheme), k = Math.max(...fold) + 1, N = F.N;
    if (k < 2) throw new Error('ONE_FOLD');
    const res = new Float64Array(N).fill(NaN), sd = new Float64Array(N).fill(NaN), scored = n > 4000 ? shuffled(n, rng(5)).slice(0, 4000) : Array.from({ length: n }, (_, i) => i);
    if (F.dual) {
      const V = new Float64Array(N * N); for (let i = 0; i < N; i++) V[i * N + i] = 1; solveRows(F.L, N, V, N);
      for (let f = 0; f < k; f++) {
        const idx = []; for (let i = 0; i < n; i++) if (fold[i] === f) for (let c = 0; c < per; c++) idx.push(i * per + c);
        const m = idx.length; if (!m) continue;
        // K^-1 = L^-T L^-1: its (a, b) entry is the product of columns a and b of L^-1, and V holds L^-1 by columns
        const A = new Float64Array(m * m); for (let a = 0; a < m; a++) for (let b = 0; b <= a; b++) A[a * m + b] = dot(V, idx[a] * N, V, idx[b] * N, N);
        chol(A, m);
        const r = new Float64Array(m); for (let a = 0; a < m; a++) r[a] = F.e[idx[a]];
        solveRows(A, m, r, 1); backSolve(A, m, r);
        const I = new Float64Array(m * m); for (let a = 0; a < m; a++) I[a * m + a] = 1;
        solveRows(A, m, I, m);
        for (let a = 0; a < m; a++) { const o = idx[a], g = F.noiseAt[o] * M.sd; res[o] = r[a] * g; sd[o] = Math.sqrt(dot(I, a * m, I, a * m, m)) * g; }
      }
    } else {
      const checked = new Set(shuffled(scored.length, rng(9)).slice(0, 800).map(i => scored[i])); // intervals from up to 800 points
      for (let f = 0; f < k; f++) {
        const keep = Array.from(fold, v => v !== f), idx = scored.filter(i => fold[i] === f); if (!idx.length) continue;
        const R = primal(M, keep, F), Z = designRows(M, idx), p = M.p, own = idx.map((v, i) => [v, i]).filter(v => checked.has(v[0])), Q = new Float64Array(own.length * per * p);
        idx.forEach((i, r) => { for (let c = 0; c < per; c++) res[i * per + c] = (F.y[i * per + c] - dot(Z, (r * per + c) * p, R.w, 0, p)) * F.noiseAt[i * per + c] * M.sd; });
        own.forEach(([, r], q) => Q.set(Z.subarray(r * per * p, (r + 1) * per * p), q * per * p));
        solveRows(R.L, p, Q, own.length * per);
        own.forEach(([i], q) => { for (let c = 0; c < per; c++) { const o = (q * per + c) * p; sd[i * per + c] = Math.sqrt(1 + dot(Q, o, Q, o, p)) * F.noiseAt[i * per + c] * M.sd; } });
      }
    }
    const comps = M.vector ? [data.u, data.v] : [data.z], base = baselines(F.D, comps, fold, scored), T = scored.length * per;
    const rms = g => { let s = 0; for (const i of scored) for (let c = 0; c < per; c++) s += g(i, c) ** 2; return Math.sqrt(s / T); }, of = P => rms((i, c) => comps[c][i] - P[c][i]);
    let in90 = 0, in50 = 0, seen = 0;
    for (let o = 0; o < N; o++) if (sd[o] > 0) { const z = Math.abs(res[o]) / sd[o]; seen++; if (z < 1.6449) in90++; if (z < 0.6745) in50++; }
    return { scheme, folds: k, points: scored.length, rmse: { wavegrid: rms((i, c) => res[i * per + c]), tps: of(base.tps), idw: of(base.idw), nearest: of(base.nearest) }, spread: rms((i, c) => comps[c][i] - M.mean[c]), cover90: in90 / seen, cover50: in50 / seen, residual: res, sd };
  }

  /* ------------------------------------------------ what the data resolve, and where to measure next */
  function hull(X, Y) {
    const P = Array.from(X, (x, i) => [x, Y[i]]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const half = pts => { const h = []; for (const p of pts) { while (h.length > 1 && (h[h.length - 1][0] - h[h.length - 2][0]) * (p[1] - h[h.length - 2][1]) - (h[h.length - 1][1] - h[h.length - 2][1]) * (p[0] - h[h.length - 2][0]) <= 0) h.pop(); h.push(p); } h.pop(); return h; };
    return half(P).concat(half(P.reverse()));
  }
  function inside(H, x, y) { for (let i = 0; i < H.length; i++) { const a = H[i], b = H[(i + 1) % H.length]; if ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) < 0) return false; } return true; }
  function lattice(M, want) { // points of a regular lattice inside the convex hull of the data
    const D = M.factor.D, H = hull(D.x, D.y); let area = 0;
    for (let i = 0; i < H.length; i++) { const a = H[i], b = H[(i + 1) % H.length]; area += (a[0] * b[1] - a[1] * b[0]) / 2; }
    const s = Math.sqrt(Math.max(area, 1e-9) / want), X = [], Y = [], x1 = Math.max(...H.map(p => p[0])), y1 = Math.max(...H.map(p => p[1]));
    for (let y = Math.min(...H.map(p => p[1])) + s / 2; y < y1; y += s) for (let x = Math.min(...H.map(p => p[0])) + s / 2; x < x1; x += s) if (inside(H, x, y)) { X.push(x); Y.push(y); }
    return { X, Y };
  }
  /** For each wavelength: how much of the field's detail FINER than it the data determine (share of prior variance
   *  removed, averaged over the surveyed area). `resolved` is where that share falls to one half. */
  function resolution(M, bins) {
    bins = bins || 18;
    const { X, Y } = lattice(M, 40), F = M.factor, p = M.p, lo = Math.log(M.waveMin), hi = Math.log(M.waveMax), out = [];
    const ops = M.vector ? ['u', 'v'] : ['f'], R = ops.map(o => rows(M, o, X, Y)), m = X.length;
    for (let b = 0; b < bins; b++) {
      const wave = Math.exp(hi - (hi - lo) * b / bins); let prior = 0, post = 0;
      for (const r of R) {
        const B = new Float64Array(m * p); for (let j = 0; j < F.lam.length; j++) if (F.lam[j] <= wave * (1 + 1e-9)) for (let i = 0; i < m; i++) B[i * p + j] = r[i * p + j];
        const v = variances(M, B, m); for (let i = 0; i < m; i++) { post += v[i]; prior += dot(B, i * p, B, i * p, p); }
      }
      out.push({ wave, known: prior > 0 ? Math.max(0, 1 - post / prior) : 0, detail: Math.sqrt(prior / (m * ops.length)) * M.sd });
    }
    let resolved = null;
    for (let b = 0; b < bins; b++) if (out[b].known < 0.5) { if (b) { const a = out[b - 1], c = out[b], t = (a.known - 0.5) / (a.known - c.known); resolved = Math.exp(Math.log(a.wave) + t * (Math.log(c.wave) - Math.log(a.wave))); } break; }
    if (resolved === null && out[bins - 1].known >= 0.5) resolved = M.waveMin;
    return { bins: out, resolved };
  }
  /** Greedy design: each new point minimises the mean posterior variance over the surveyed area. */
  function suggest(M, count) {
    const per = M.vector ? 2 : 1, { X, Y } = lattice(M, M.vector ? 240 : 420), m = X.length, r = m * per, p = M.p, F = M.factor;
    const R = new Float64Array(r * p);
    if (M.vector) { rows(M, 'u', X, Y, R, 2, 0); rows(M, 'v', X, Y, R, 2, 1); } else rows(M, 'f', X, Y, R);
    const V = half(M, R, r), C = new Float64Array(r * r), w = F.m;
    for (let i = 0; i < r; i++) for (let j = 0; j <= i; j++) { const v = dot(V, i * w, V, j * w, w); C[i * r + j] = C[j * r + i] = F.dual ? dot(R, i * p, R, j * p, p) - v : v; }
    const s2 = M.noise ** 2 + M.missing * M.hyper.sf2, trace = () => { let t = 0; for (let i = 0; i < r; i++) t += C[i * r + i]; return t; }, T0 = trace(), out = [];
    for (let c = 0; c < count; c++) {
      let best = -1, gain = -1;
      for (let i = 0; i < m; i++) {
        let g;
        if (per === 1) g = dot(C, i * r, C, i * r, r) / (C[i * r + i] + s2);
        else {
          const a = 2 * i, b = a + 1, aa = C[a * r + a] + s2, bb = C[b * r + b] + s2, ab = C[a * r + b], det = aa * bb - ab * ab;
          g = (bb * dot(C, a * r, C, a * r, r) + aa * dot(C, b * r, C, b * r, r) - 2 * ab * dot(C, a * r, C, b * r, r)) / det;
        }
        if (g > gain) { gain = g; best = i; }
      }
      const sdHere = Math.sqrt((C[best * per * r + best * per] + (per === 2 ? C[(2 * best + 1) * r + 2 * best + 1] : C[best * r + best])) / 2) * M.sd;
      for (let q = 0; q < per; q++) { const a = best * per + q, d = 1 / (C[a * r + a] + s2), row = C.slice(a * r, a * r + r); for (let i = 0; i < r; i++) { const f = row[i] * d; for (let j = 0; j < r; j++) C[i * r + j] -= f * row[j]; } }
      out.push({ x: X[best] * M.sx + M.cx, y: Y[best] * M.sy + M.cy, sd: sdHere, left: trace() / T0 });
    }
    return out;
  }

  /* ------------------------------------------------ geography: oblique stereographic, conformal */
  const EARTH = 6371.0088, RAD = PI / 180;
  function projection(lon0, lat0) {
    const s0 = Math.sin(lat0 * RAD), c0 = Math.cos(lat0 * RAD);
    const fwd = (lon, lat) => { const l = (lon - lon0) * RAD, s = Math.sin(lat * RAD), c = Math.cos(lat * RAD), k = 2 * EARTH / (1 + s0 * s + c0 * c * Math.cos(l)); return [k * c * Math.sin(l), k * (c0 * s - s0 * c * Math.cos(l))]; };
    const inv = (x, y) => { const r = Math.hypot(x, y); if (r < 1e-9) return [lon0, lat0]; const c = 2 * Math.atan(r / (2 * EARTH)), sc = Math.sin(c), cc = Math.cos(c); return [lon0 + Math.atan2(x * sc, r * c0 * cc - y * s0 * sc) / RAD, Math.asin(cc * s0 + y * sc * c0 / r) / RAD]; };
    const north = (lon, lat) => { const a = fwd(lon, lat - 0.01), b = fwd(lon, lat + 0.01), h = Math.hypot(b[0] - a[0], b[1] - a[1]); return [(b[0] - a[0]) / h, (b[1] - a[1]) / h]; };
    return { lon0, lat0, fwd, inv, north };
  }
  function centre(lon, lat) { // mean direction on the sphere, so the antimeridian is not special
    let x = 0, y = 0, z = 0; for (let i = 0; i < lon.length; i++) { const c = Math.cos(lat[i] * RAD); x += c * Math.cos(lon[i] * RAD); y += c * Math.sin(lon[i] * RAD); z += Math.sin(lat[i] * RAD); }
    return [Math.atan2(y, x) / RAD, Math.atan2(z, Math.hypot(x, y)) / RAD];
  }
  /** Table columns -> planar data for fit(). Geographic vectors (east, north) are rotated onto the map plane. */
  function toPlane(t, geographic) {
    if (!geographic) return { data: t, proj: null };
    const [a, b] = centre(t.x, t.y), P = projection(Math.round(a * 100) / 100, Math.round(b * 100) / 100), n = t.x.length, d = Object.assign({}, t, { x: new Float64Array(n), y: new Float64Array(n) });
    if (t.u) { d.u = new Float64Array(n); d.v = new Float64Array(n); }
    for (let i = 0; i < n; i++) {
      const q = P.fwd(t.x[i], t.y[i]); d.x[i] = q[0]; d.y[i] = q[1];
      if (t.u) { const g = P.north(t.x[i], t.y[i]); d.u[i] = t.u[i] * g[1] + t.v[i] * g[0]; d.v[i] = -t.u[i] * g[0] + t.v[i] * g[1]; }
    }
    return { data: d, proj: P };
  }

  /* ------------------------------------------------ tables */
  function parseTable(text) {
    const lines = text.replace(/^\uFEFF/, '').split(/\r\n|\n|\r/).filter(l => l.trim() && !/^\s*#/.test(l));
    if (!lines.length) return { header: [], rows: [] };
    const count = (l, c) => l.split(c).length - 1, first = lines[0];
    const sep = count(first, '\t') ? '\t' : count(first, ';') ? ';' : count(first, ',') ? ',' : null;
    const cut = l => {
      if (!sep) return l.trim().split(/\s+/);
      const out = []; let cur = '', q = false;
      for (let i = 0; i < l.length; i++) { const c = l[i]; if (c === '"') { if (q && l[i + 1] === '"') { cur += '"'; i++; } else q = !q; } else if (c === sep && !q) { out.push(cur.trim()); cur = ''; } else cur += c; }
      out.push(cur.trim()); return out;
    };
    const R = lines.map(cut), isNum = s => s !== '' && !isNaN(number(s, sep)), head = !R[0].some(isNum);
    const header = head ? R.shift() : R[0].map((_, i) => 'col' + (i + 1));
    return { header, rows: R, sep };
  }
  function number(s, sep) { if (s === undefined || s === '') return NaN; if (sep !== ',' && /^[-+]?\d+,\d+(e[-+]?\d+)?$/i.test(s)) s = s.replace(',', '.'); return Number(s); }
  function guessColumns(T) {
    const H = T.header.map(h => h.toLowerCase()), num = H.map((_, i) => { const s = T.rows.slice(0, 50); return s.length > 0 && s.filter(r => !isNaN(number(r[i], T.sep))).length >= 0.6 * s.length; });
    const isErr = /(err|sigma|std|uncert|_sd$|^sd$|погреш)/;
    const find = (...rs) => { for (const r of rs) { const i = H.findIndex((h, j) => num[j] && !isErr.test(h) && r.test(h)); if (i >= 0) return i; } return -1; };
    const lon = find(/^(lon|long|longitude|lng)$/, /^lon/, /долгот/), lat = find(/^(lat|latitude)$/, /^lat/, /широт/);
    const geo = lon >= 0 && lat >= 0; let x = geo ? lon : find(/^(x|east|easting|x_.*|x \(.*)$/), y = geo ? lat : find(/^(y|north|northing|y_.*|y \(.*)$/);
    const free = () => H.findIndex((_, i) => num[i] && i !== x && i !== y);
    if (x < 0) x = H.findIndex((_, i) => num[i] && i !== y); if (y < 0) y = free();
    const u = find(/^(u|ve|vx|ue|u10|east_?vel)([_ (\[].*)?$/, /^(velocity_east|v_?east)/), v = find(/^(v|vn|vy|un|v10|north_?vel)([_ (\[].*)?$/, /^(velocity_north|v_?north)/);
    const skip = i => i === x || i === y || isErr.test(H[i]);
    const z = H.findIndex((_, i) => num[i] && !skip(i) && !/^(id|station|time|date|fid|index)$/.test(H[i])), err = H.findIndex((h, i) => num[i] && isErr.test(h) && i !== x && i !== y);
    const errs = H.map((h, i) => i).filter(i => num[i] && isErr.test(H[i])), ev = errs.find(i => /north|^vn|^v_|^vy|_v$|_n$|sigma_?v|sigma_?n/.test(H[i])) ?? -1, eu = errs.find(i => i !== ev && /east|^ve|^u|^vx|_u$|_e$|sigma_?u|sigma_?e/.test(H[i])) ?? -1;
    const group = H.findIndex(h => /^(id$|station|site|well|sample|name$|group|track|drifter|platform|cruise|line|profile|станц|точка|скваж|проба|групп|профил|назв)/.test(h));
    const vector = u >= 0 && v >= 0 && u !== v;
    return { x, y, z, u, v, err: vector ? -1 : err, eu: vector ? eu : -1, ev: vector ? ev : -1, group, vector, geographic: geo };
  }
  function readColumns(T, c) {
    const need = c.vector ? ['x', 'y', 'u', 'v'] : ['x', 'y', 'z'], extra = c.vector ? ['eu', 'ev'] : ['err'], use = need.concat(extra.filter(k => c[k] >= 0));
    const out = {}, seen = new Map(); use.forEach(k => out[k] = []); if (c.group >= 0) out.group = [];
    let dropped = 0, merged = 0;
    for (const r of T.rows) {
      const v = {}; let ok = true; for (const k of need) { v[k] = number(r[c[k]], T.sep); if (!isFinite(v[k])) ok = false; }
      if (ok && c.geographic && (Math.abs(v.y) > 90 || Math.abs(v.x) > 360)) ok = false;
      if (!ok) { dropped++; continue; }
      const key = v.x + '|' + v.y; if (seen.has(key)) merged++; seen.set(key, 1);
      need.forEach(k => out[k].push(v[k])); use.slice(need.length).forEach(k => out[k].push(number(r[c[k]], T.sep)));
      if (out.group) out.group.push(r[c.group]);
    }
    return { table: out, dropped, repeated: merged };
  }

  return { fit, predict, gridMean, gridSd, crossValidate, resolution, suggest, projection, toPlane, parseTable, guessColumns, readColumns, hull, OPS, _: { chol, solveRows, backSolve, exactCov, likelihood, rng, spectrum, tailShare, rows, makeFolds, KERNELS, number } };
}
if (typeof module !== 'undefined') module.exports = WavegridEngine();
