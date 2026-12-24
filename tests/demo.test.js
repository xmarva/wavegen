// Held-out accuracy and calibration on the four real datasets. Each file run: node --test tests/demo.test.js
const { test } = require('node:test'), assert = require('node:assert/strict'), fs = require('fs'), path = require('path'), E = require('../app/engine.js');
const only = process.env.DATASET;
for (const [name, vector] of [['storm_wind', true], ['storm_pressure', false], ['alps_gps', true], ['bushveld_gravity', false]]) if (!only || only === name) test(name, () => {
  const T = E.parseTable(fs.readFileSync(path.join(__dirname, '../data', name + '.csv'), 'utf8')), c = E.guessColumns(T), { data } = E.toPlane(E.readColumns(T, c).table, c.geographic);
  assert.equal(c.vector, vector); assert.equal(c.geographic, true);
  const M = E.fit(data), P = require('../app/presets.js')[name];
  assert.equal(M.hyper.kernel, P.kernel); for (const k of ['lx', 'ly', 'lpsi', 'lphi', 'share', 'rho', 'sf2']) if (k in P) assert.ok(Math.abs(M.hyper[k] / P[k] - 1) < 1e-6, 'stale preset ' + k);
  for (const s of ['random', 'block']) {
    const v = E.crossValidate(M, data, s), r = v.rmse; console.log(name, s, Object.entries(r).map(([k, x]) => k + ' ' + x.toFixed(3)).join('  '), 'cover90', v.cover90.toFixed(3));
    assert.ok(v.cover90 > 0.84 && v.cover90 < 0.96, 'coverage ' + v.cover90); assert.ok(r.wavegrid < r.nearest && r.wavegrid < 1.15 * Math.min(r.tps, r.idw), JSON.stringify(r));
  }
});
