// The grid export interpolates standard deviations from a 100-node plane grid. That must stay close to the exact values.
const { test } = require('node:test'), assert = require('node:assert/strict'), fs = require('fs'), path = require('path'), E = require('../app/engine.js'), P = require('../app/presets.js');
test('interpolated standard deviations stay within 2% of exact ones', () => {
  const T = E.parseTable(fs.readFileSync(path.join(__dirname, '../data/alps_gps.csv'), 'utf8')), c = E.guessColumns(T), M = E.fit(E.toPlane(E.readColumns(T, c).table, true).data, { hyper: P.alps_gps });
  const [xa, xb, ya, yb] = M.bbox, s = Math.max(xb - xa, yb - ya) / 99, g = { nx: Math.ceil((xb - xa) / s) + 1, ny: Math.ceil((yb - ya) / s) + 1, x0: xa, y0: ya }; g.dx = (xb - xa) / (g.nx - 1); g.dy = (yb - ya) / (g.ny - 1);
  const r = E._.rng(4), X = [], Y = []; for (let i = 0; i < 200; i++) { X.push(xa + r() * (xb - xa)); Y.push(ya + r() * (yb - ya)); }
  for (const op of ['u', 'curl']) {
    const G = E.gridSd(M, op, g), e = E.predict(M, op, X, Y).sd;
    const d = X.map((x, i) => { const u = (x - g.x0) / g.dx, v = (Y[i] - g.y0) / g.dy, a = Math.min(g.nx - 2, u | 0), b = Math.min(g.ny - 2, v | 0), p = u - a, q = v - b, o = b * g.nx + a; return Math.abs(((1 - q) * ((1 - p) * G[o] + p * G[o + 1]) + q * ((1 - p) * G[o + g.nx] + p * G[o + g.nx + 1])) / e[i] - 1); }).sort((a, b) => a - b);
    assert.ok(d[190] < 0.02, `${op}: 95th percentile ${d[190]}`);
  }
});
