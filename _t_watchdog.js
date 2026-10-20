// 临时校验：看门狗“瞬间响应”（帧间隔判定）与 onerror 立刻弹
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(__dirname + '/static/piano.html', 'utf8');
const a = html.indexOf('let netDown = false');
const b = html.indexOf('function dbPos(');

const els = {
  netmask: { shown: false, classList: { add() { els.netmask.shown = true; }, remove() { els.netmask.shown = false; } } },
  netmsg: { textContent: '' },
  'btn-retry': { onclick: null, focus() {} },
};
class FakeES { constructor(u) { this.url = u; this.readyState = 0; FakeES.last = this; } }
FakeES.CLOSED = 2;

let now = 1000;
const sandbox = {
  $: id => els[id], EventSource: FakeES,
  performance: { now: () => now },
  setTimeout: () => 0, clearTimeout: () => {},
  setInterval: fn => (sandbox.__wd = fn, 0),
  location: { reload() {} }, console,
  lastState: null,           // 页面全局：最近一次快照（看门狗用它选阈值）
  panic() {}, applySnapshot() {}, syncNotesFromServer() {},
};
vm.createContext(sandbox);
vm.runInContext(html.slice(a, b) + '\nthis.connectSSE = connectSSE;', sandbox);

let bad = 0;
const check = (d, got, want) => {
  const ok = got === want;
  if (!ok) bad++;
  console.log(`  [${ok ? 'ok' : 'FAIL'}] ${d}  got=${JSON.stringify(got)}`);
};
const tick = () => sandbox.__wd();
const msg = o => ({ data: JSON.stringify(o) });

tick();
check('没连之前不误报', els.netmask.shown, false);

sandbox.connectSSE();
const es = FakeES.last;
es.onopen();
sandbox.lastState = { state: 'running' };      // 引擎在跑：11ms 一帧
now += 11; es.onmessage(msg({ rms: [0, 0], out_peak: [0, 0], notes: [] }));

now += 300; tick();
check('跑着时断 0.3s：先不弹', els.netmask.shown, false);
now += 200; tick();
check('跑着时断 0.5s -> 立刻弹', els.netmask.shown, true);

now += 11; es.onmessage(msg({ rms: [0, 0], out_peak: [0, 0], notes: [] }));
check('来一帧 -> 自动撤', els.netmask.shown, false);

// 引擎空闲：靠 0.5s 的 ping 帧，1.2s 没帧才判死
sandbox.lastState = { state: 'open' };
now += 500; es.onmessage(msg({ kind: 'ping' }));
now += 500; tick(); es.onmessage(msg({ kind: 'ping' }));
now += 500; tick(); es.onmessage(msg({ kind: 'ping' }));
check('空闲 ping 正常 -> 不弹', els.netmask.shown, false);
now += 1500; tick();
check('空闲 1.5s 没帧 -> 弹', els.netmask.shown, true);
now += 500; es.onmessage(msg({ kind: 'ping' }));
check('ping 回来 -> 撤', els.netmask.shown, false);

// 浏览器 onerror：立刻弹（不设宽限期）
es.readyState = FakeES.CLOSED;
es.onerror();
check('onerror(CLOSED) -> 立刻弹', els.netmask.shown, true);

// 会话被回收：粘住，自动重连也不撤
es.readyState = 1;
now += 500; es.onmessage(msg({ session: 'A' }));
check('同会话首帧 -> 撤', els.netmask.shown, false);
now += 500; es.onmessage(msg({ session: 'B' }));
check('会话变了 -> 弹', els.netmask.shown, true);
now += 500; es.onmessage(msg({ kind: 'ping' }));
check('会话作废后 ping 也不撤', els.netmask.shown, true);

console.log(bad ? 'FAILED' : 'ALL WATCHDOG TESTS PASSED');
process.exit(bad ? 1 : 0);
