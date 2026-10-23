// temp: roll logic check — single log entry + flush-without-stop transport
const fs = require('fs');
const html = fs.readFileSync('static/piano.html', 'utf-8');
const start = html.indexOf('// ---------------- MIDI 时间线（键盘上方的卷轴窗）');
const end = html.indexOf('// ---------------- 发音 ----------------');
if (start < 0 || end < 0) throw new Error('module markers not found');
const mod = html.slice(start, end);

let NOW = 1000000;
Date.now = () => NOW;

const saves = [];
function post(path, body) { saves.push({ path, body }); return Promise.resolve({ ok: true, path: 'r.mid' }); }
function $(id) {
  if (id === 'roll') return {
    getContext: () => new Proxy({}, { get: () => () => {} }),
    addEventListener: () => {},
    getBoundingClientRect: () => ({ width: 800, height: 148 }),
    width: 0, height: 0,
  };
  return { classList: { add() {}, remove() {}, contains: () => false },
           style: {}, textContent: '', title: '' };
}
const keyRange = [36, 96];
function noteName(n) { return 'N' + n; }
let netDown = false;
const window = { addEventListener: () => {}, devicePixelRatio: 1 };

const factory = new Function('$', 'post', 'keyRange', 'noteName', 'netDown', 'window',
  mod + '\nreturn {rollRects, rollPhrase, rollLogEvent, rollUpdate, rollSweep, rollEats, ' +
  'rollPrediction, rollEchoOn, rollSaveQ, rollOpen, get active(){return rollActive}, ' +
  'get idle(){return rollIdleSince}, get now(){return rollNow}, ' +
  'get state(){return $("roll-state").textContent}, ' +
  'get lastUser(){return rollLastUserT}, get commitT(){return rollLastCommitT}};');
const R = factory($, post, keyRange, noteName, netDown, window);

const flush = () => new Promise(r => setTimeout(r, 5));
const ev = (tMs, note, on, port, vel, seq) =>
  ({ t: tMs / 1000, note, on, velocity: vel || 0, port, channel: 0, seq });
// 模拟 rAF 逐帧（真实页面每帧：rollUpdate 管边界，rollSweep 收出窗旧音）
function frames(ms, step = 60, inst = R) {
  for (let t = 0; t < ms; t += step) {
    NOW += step;
    inst.rollUpdate(NOW);
    inst.rollSweep(NOW);
  }
}

(async () => {
  // ============ A：唯一入口 + 同音反复无副本 ============
  [ev(1000000, 60, true, 2, 100, 1), ev(1000030, 60, false, 2, 0, 2),
   ev(1001130, 60, true, 2, 100, 3), ev(1001160, 60, false, 2, 0, 4),
  ].forEach(e => R.rollLogEvent(e));
  if (R.rollRects.filter(r => r.note === 60).length !== 2) {
    throw new Error('A FAIL: 同音反复副本');
  }

  // ============ A2：port1/port2 同入口同时基 ============
  [ev(1002000, 64, true, 1, 90, 5), ev(1002000, 67, true, 2, 100, 6),
   ev(1002400, 64, false, 1, 0, 7), ev(1002400, 67, false, 2, 0, 8),
  ].forEach(e => R.rollLogEvent(e));
  const m = R.rollRects.find(r => r.note === 64);
  const w = R.rollRects.find(r => r.note === 67);
  if (!m || m.src !== 'midi' || m.t0 !== 1002000 || m.t1 !== 1002400) throw new Error('A2 FAIL port1');
  if (!w || w.src !== 'local' || w.t0 !== 1002000 || w.t1 !== 1002400) throw new Error('A2 FAIL port2');
  console.log('A/A2 ok: 单一入口、port1/port2 同入口同时基、同音反复无副本');

  // ============ B：边界只归档，不停带不清屏 ============
  saves.length = 0;
  frames(3600); await flush();                 // 逐帧刚越过 1.5s 边界（last_on+1.5s）
  if (saves.length !== 1) throw new Error('B FAIL: 边界没归档 ' + saves.length);
  if (!R.active) throw new Error('B FAIL: 归档把走带停了');
  if (R.rollRects.length !== 4) throw new Error('B FAIL: 归档清屏了 ' + R.rollRects.length);
  if (R.rollPhrase.length !== 0) throw new Error('B FAIL: 归档缓冲没清');
  if (saves[0].body.notes.length !== 4 || saves[0].body.notes[0].note !== 60) {
    throw new Error('B FAIL: 存档内容不对');
  }
  console.log('B ok: 边界归档 1 次（4 音），走带继续、屏幕不清');

  // 归档后继续走：旧音符自然出窗，不重复归档
  const before = R.rollRects.length;
  frames(20000);
  if (!R.active) throw new Error('B FAIL: 空闲中走带停了');
  if (R.rollRects.length >= before) throw new Error('B FAIL: 旧音符没被左窗收掉');
  if (saves.length !== 1) throw new Error('B FAIL: 空闲中又归档了');
  console.log('B ok: 空闲继续走带，旧音自然出窗，不重复归档');

  // ============ C：新一句（迟到旧事件场景）============
  saves.length = 0;
  for (let i = 0; i < 6; i++) {                // 停手很久后迟到 1.2s 的一批 MIDI 音
    NOW += 120;
    R.rollLogEvent(ev(NOW - 1200, 70 + i, true, 1, 90, 100 + i));
    frames(0);
  }
  for (let i = 0; i < 6; i++) R.rollLogEvent(ev(NOW - 800, 70 + i, false, 1, 0, 200 + i));
  frames(5000); await flush();
  if (saves.length !== 1) throw new Error('C FAIL: 迟到批没归成一句 ' + saves.length);
  if (saves[0].body.notes.length !== 6) throw new Error('C FAIL: 迟到批音符数不对');
  if (!R.active) throw new Error('C FAIL: 走带停了');
  console.log('C ok: 迟到的旧批只归一句（不连珠），走带不停');

  // >2s 旧事件：传输没启动过（= 页面加载拉历史）时丢弃；启动后照常画（真音），
  // 并作为自己的一句归档
  saves.length = 0;
  NOW += 5000;
  R.rollLogEvent(ev(NOW - 4000, 80, true, 1, 90, 300));
  R.rollLogEvent(ev(NOW - 3900, 80, false, 1, 0, 301));
  frames(3000); await flush();
  if (saves.length !== 1 || saves[0].body.notes.length !== 1 ||
      saves[0].body.notes[0].note !== 80) throw new Error('C FAIL: 旧事件归档不对');
  console.log('C ok: 传输启动后旧事件照常入画并单独归档');

  // ============ D：乱序 off 不掐错条 ============
  frames(5000);
  R.rollLogEvent(ev(NOW, 67, true, 2, 100, 400));
  const t0 = NOW;
  NOW += 200;
  R.rollLogEvent(ev(t0 - 900, 67, false, 2, 0, 401));
  if (!R.rollRects.find(r => r.note === 67 && r.src === 'local' && r.t1 === null)) {
    throw new Error('D FAIL: 乱序 off 掐断当前音');
  }
  R.rollLogEvent(ev(NOW + 100, 67, false, 2, 0, 402));   // 正常松开（否则这句到不了边界）
  console.log('D ok: 乱序 off 不误掐');

  // ============ E：预料REC区 / commit ============
  frames(5000);
  const tUser = NOW + 400;
  R.rollLogEvent(ev(tUser, 74, true, 1, 88, 500));
  if (Math.abs(R.lastUser - tUser) > 1) throw new Error('E FAIL: lastUser 没更新');
  const beforeU = R.lastUser;
  R.rollPrediction({ last: { t: NOW / 1000, seconds: 5, infer_ms: 200,
    play_t0: NOW / 1000 + 0.15, events: [] } });
  if (Math.abs(R.lastUser - beforeU) > 1) throw new Error('E FAIL: 模型事件改了 lastUser');
  if (Math.abs(R.commitT - NOW) > 1) throw new Error('E FAIL: commit 时刻没记上');
  if (R.rollEats.length !== 1 ||
      Math.abs(R.rollEats[0].t1 - (NOW - 200)) > 1) throw new Error('E FAIL: REC区终点不对');
  R.rollLogEvent(ev(tUser + 300, 74, false, 1, 0, 501));   // 松开，这句才能到边界
  console.log('E ok: commit 时刻/实体REC框/用户弹奏时刻');

  // ============ F：预测进归档缓冲（flush 时收尾入档）============
  frames(5000); await flush();          // E 那句先归档掉
  saves.length = 0;                     // 从零开始只计 F 这句
  const pt0 = NOW;
  R.rollPrediction({ last: { t: pt0 / 1000, seconds: 5, infer_ms: 100,
    play_t0: pt0 / 1000 + 0.15,
    events: [{ status: 'note_on', note: 72, velocity: 95, t_sec: 0.2 },
             { status: 'note_off', note: 72, velocity: 0, t_sec: 0.9 }] } });
  R.rollLogEvent(ev(pt0 + 350, 72, true, 3, 95, 600));       // 模型实际发声（确认预测）
  R.rollLogEvent(ev(pt0 + 1050, 72, false, 3, 0, 601));
  frames(5000); await flush();
  if (saves.length !== 1) throw new Error('F FAIL: 预测句没归档');
  const fnotes = saves[0].body.notes;
  if (fnotes.length !== 1 || fnotes[0].note !== 72 || fnotes[0].src !== 'echo') {
    throw new Error('F FAIL: 预测归档内容不对 ' + JSON.stringify(fnotes));
  }
  if (fnotes[0].t1 <= fnotes[0].t0) throw new Error('F FAIL: 预测时长不对');
  console.log('F ok: 模型预测句归档（echo 通道）');

  // ============ G：全新实例（= 页面加载）时 >2s 的历史事件被丢弃 ============
  const R2 = factory($, post, keyRange, noteName, netDown, window);
  saves.length = 0;
  NOW += 10000;
  R2.rollLogEvent(ev(NOW - 8000, 60, true, 2, 100, 900));   // 8s 前的历史
  R2.rollLogEvent(ev(NOW - 1000, 62, true, 2, 100, 901));   // 1s 前：新鲜，要画
  R2.rollLogEvent(ev(NOW - 700, 62, false, 2, 0, 902));     // 松开（否则到不了边界）
  if (R2.rollRects.length !== 1) throw new Error('G FAIL: 旧历史没被丢弃');
  if (R2.rollRects[0].note !== 62) throw new Error('G FAIL: 新事件没画上');
  frames(5000, 60, R2); await flush();
  if (saves.length !== 1 || saves[0].body.notes.length !== 1 ||
      saves[0].body.notes[0].note !== 62) throw new Error('G FAIL: 加载后归档不对');
  console.log('G ok: 页面加载只画近 2s 的历史，旧的丢弃');

  console.log('ALL ROLL LOGIC CHECKS PASSED');
})().catch(e => { console.error(e.message); process.exit(1); });
