const fs = require('fs');
const html = fs.readFileSync('static/piano.html', 'utf-8');
const start = html.indexOf('// ---------------- MIDI 时间线（键盘上方的卷轴窗）');
const end = html.indexOf('// ---------------- 发音 ----------------');
const mod = html.slice(start, end);
let NOW = 1000000;
Date.now = () => NOW;
const saves = [];
function post(path, body) { saves.push({ path, body }); return Promise.resolve({ ok: true, path: 'r.mid' }); }
function $(id) {
  if (id === 'roll') return { getContext: () => new Proxy({}, { get: () => () => {} }),
    addEventListener: () => {}, getBoundingClientRect: () => ({ width: 800, height: 148 }), width: 0, height: 0 };
  return { classList: { add() {}, remove() {}, contains: () => false }, style: {}, textContent: '', title: '' };
}
const keyRange = [36, 96]; const noteName = n => 'N' + n; let netDown = false;
const window = { addEventListener: () => {}, devicePixelRatio: 1 };
const factory = new Function('$', 'post', 'keyRange', 'noteName', 'netDown', 'window',
  mod + '\nreturn {rollRects, rollPhrase, rollLogEvent, rollUpdate, rollEats, ' +
  'rollPrediction, rollEchoOn, rollSaveQ, get active(){return rollActive}, ' +
  'get idle(){return rollIdleSince}, get now(){return rollNow}, ' +
  'get state(){return $("roll-state").textContent}, ' +
  'get lastUser(){return rollLastUserT}, get commitT(){return rollLastCommitT}};');
const R = factory($, post, keyRange, noteName, netDown, window);
const flush = () => new Promise(r => setTimeout(r, 5));
const ev = (tMs, note, on, port, vel, seq) =>
  ({ t: tMs / 1000, note, on, velocity: vel || 0, port, channel: 0, seq });

(async () => {
  [ev(1000000, 60, true, 2, 100, 1), ev(1000030, 60, false, 2, 0, 2),
   ev(1001130, 60, true, 2, 100, 3), ev(1001160, 60, false, 2, 0, 4),
  ].forEach(e => R.rollLogEvent(e));
  [ev(1002000, 64, true, 1, 90, 5), ev(1002000, 67, true, 2, 100, 6),
   ev(1002400, 64, false, 1, 0, 7), ev(1002400, 67, false, 2, 0, 8),
  ].forEach(e => R.rollLogEvent(e));
  console.log('rects=', R.rollRects.length, 'phrase=', R.rollPhrase.length,
              'phraseT1s=', R.rollPhrase.map(r => r.t1).join(','), 'idle=', R.idle, 'NOW=', NOW);
  saves.length = 0;
  NOW += 3000;
  console.log('NOW=', NOW, 'idle=', R.idle, 'delta=', NOW - R.idle);
  R.rollUpdate(NOW);
  console.log('after update: saves=', saves.length, 'q=', R.rollSaveQ.length, 'phrase=', R.rollPhrase.length);
  await flush();
  console.log('after flush: saves=', saves.length);
})();
