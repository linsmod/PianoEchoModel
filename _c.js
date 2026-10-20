const fs = require('fs'), vm = require('vm');
let bad = 0;
for (const f of ['static/piano.html']) {
  const html = fs.readFileSync(f, 'utf8');
  const re = /<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/gi;
  let m;
  while ((m = re.exec(html)) !== null) {
    try { new vm.Script(m[1], { filename: f }); console.log('  [ok] ' + f + ' 语法通过'); }
    catch (e) { bad++; console.log('  [FAIL] ' + f + ': ' + e.message); }
  }
}
const p = fs.readFileSync('static/piano.html', 'utf8');
for (const s of ['midiOpenedSlots', "localStorage.setItem(cfg.lsIdx", 'doMidiOpen(slot', "post('/api/midi/open', { index: +idx, slot })"]) {
  const ok = p.includes(s);
  if (!ok) bad++;
  console.log('  [' + (ok ? 'ok' : 'FAIL') + '] piano 含 ' + s);
}
console.log(bad ? 'FAILED' : 'OK');
process.exit(bad ? 1 : 0);
