// Stores the fitted hyperparameters of the demo datasets, so the demos open without repeating the search.
// node scripts/make_presets.js   (tests/demo.test.js checks that a fresh fit gives the same values)
const fs = require('fs'), path = require('path'), E = require('../app/engine.js'), out = {};
for (const name of ['storm_wind', 'storm_pressure', 'alps_gps', 'bushveld_gravity']) {
  const T = E.parseTable(fs.readFileSync(path.join(__dirname, '../data', name + '.csv'), 'utf8')), c = E.guessColumns(T);
  out[name] = E.fit(E.toPlane(E.readColumns(T, c).table, c.geographic).data).hyper;
}
fs.writeFileSync(path.join(__dirname, '../app/presets.js'), '// Built by scripts/make_presets.js\nconst WG_PRESETS = ' + JSON.stringify(out, null, 1) + ';\nif (typeof module !== "undefined") module.exports = WG_PRESETS;\n');
