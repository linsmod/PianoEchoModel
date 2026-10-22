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
  mod + '\nreturn {rollRects, rollPhrase, rollLogEvent, rollUpdate, rollSweep, rollEats, ' +
  'rollPrediction, rollEchoOn, rollSaveQ, rollOpen, get active(){return rollActive}, ' +
  'get idle(){return rollIdleSince}, get now(){return rollNow}, ' +
  'get lastUser(){return rollLastUserT}, get commitT(){return rollLastCommitT}};');
const R = factory($, post, keyRange, noteName, netDown, window);
const flush = () => new Promise(r => setTimeout(r, 5));
const ev = (tMs, note, on, port, vel, seq) =>
  ({ t: tMs / 1000, note, on, velocity: vel || 0, port, channel: 0, seq });
function frames(ms, step = 60) {
  for (let t = 0; t < ms; t += step) { NOW += step; R.rollUpdate(NOW); R.rollSweep(NOW); }
}

(async () => {
  // 直接构造 F 场景：先来一个用户音并结束（E 的残留），归档掉
  R.rollLogEvent(ev(NOW, 74, true, 1, 88, 1));
  R.rollLogEvent(ev(NOW + 300, 74, false, 1, 0, 2));
  frames(5000); await flush();
  console.log('phrase1 saves =', saves.length);
  saves.length = 0;
  const pt0 = NOW;
  console.log('pt0 =', pt0, 'idle =', R.idle);
  R.rollPrediction({ last: { t: pt0 / 1000, seconds: 5, infer_ms: 100,
    play_t0: pt0 / 1000 + 0.15,
    events: [{ status: 'note_on', note: 72, velocity: 95, t_sec: 0.2 },
             { status: 'note_off', note: 72, velocity: 0, t_sec: 0.9 }] } });
  console.log('after pred: phrase =', R.rollPhrase.length,
              'pred rect =', JSON.stringify(R.rollPhrase[0]));
  R.rollLogEvent(ev(pt0 + 350, 72, true, 3, 95, 600));
  console.log('after echo on: phrase =', R.rollPhrase.length,
              'rect0 =', JSON.stringify(R.rollPhrase[0]), 'open 72|echo =', R.rollOpen.has('72|echo'));
  R.rollLogEvent(ev(pt0 + 1050, 72, false, 3, 0, 601));
  console.log('after echo off: phrase =', R.rollPhrase.length,
              'rect0 =', JSON.stringify(R.rollPhrase[0]), 'open size =', R.rollOpen.size);
  frames(5000); await flush();
  console.log('after frames: saves =', saves.length, 'q =', R.rollSaveQ.length,
              'phrase =', R.rollPhrase.length, 'idle =', R.idle, 'NOW =', NOW);
  if (saves.length) console.log('saved notes =', JSON.stringify(saves[0].body.notes));
})();
