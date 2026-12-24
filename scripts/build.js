// Inlines app/ into one self-contained wavegrid.html that opens anywhere: node scripts/build.js
const fs = require('fs'), path = require('path'), app = path.join(__dirname, '../app'), read = f => fs.readFileSync(path.join(app, f), 'utf8');
const html = read('index.html').replace('<link rel="stylesheet" href="style.css">', () => `<style>\n${read('style.css')}</style>`)
  .replace(/<script src="([\w.]+)"><\/script>/g, (_, f) => { const s = read(f); new Function(s); if (/<\/script/i.test(s)) throw new Error(f + ' contains a closing script tag'); return `<script>\n${s}</script>`; });
fs.writeFileSync(path.join(__dirname, '../wavegrid.html'), html);
console.log('wavegrid.html', Math.round(html.length / 1024) + ' KB');
