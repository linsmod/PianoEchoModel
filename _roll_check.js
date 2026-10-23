
const $ = id => document.getElementById(id);
const LS = { dev: 'piano_dev', vst: 'piano_vst', oct: 'piano_octave',
             vel: 'piano_velocity', prog: 'piano_prog_', midi: 'piano_midi',
             midiname: 'piano_midi_name', size: 'piano_keysize',
             midi2: 'piano_midi2', midi2name: 'piano_midi2_name',
             model: 'piano_model' };
// 两路 MIDI 输入的槽位配置：slot 是服务端引擎槽位（0/1），各自记住偏好
const MIDI_SLOTS = [
  { slot: 0, sel: 'midilist',  lsIdx: LS.midi,  lsName: LS.midiname,   card: 'midi'  },
  { slot: 1, sel: 'midilist2', lsIdx: LS.midi2, lsName: LS.midi2name,  card: 'midi2' },
];
const NOTE_NAMES = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'];
// 琴键数量 -> [最低音, 最高音]（MIDI 号，取真实键盘音域）
//   25: C3-C5   37: C3-C6   49: C2-C6   61: C2-C7   76: E1-G7   88: A0-C8
const KEY_SIZES = {
  25: [48, 72], 37: [48, 84], 49: [36, 84],
  61: [36, 96], 76: [28, 103], 88: [21, 108],
};
let keySize = 61;
let keyRange = KEY_SIZES[keySize];
let engineState = 'closed';
let vstLoaded = false;          // 服务端当前是否已加载 VST
let wantVst = '';               // 用户期望的音源路径（'' = 不要音源）
let midiBusy = false;           // MIDI 切换进行中（此时不要把下拉框重置掉）
let midiLostNotified = false;   // “MIDI 被接管/释放”只记一次
// 本页成功接入过 MIDI 的槽位（0/1）：快照据此判断“该槽位是不是被释放/被接管”，
// 按槽位记账 —— 重试期间两路是先后接入的，单一布尔会把后接的一路误清
const midiOpenedSlots = new Set();
let latest = null, lastState = null;
let outHold = [0, 0];   // 峰值标记的位置（0~1，dB 刻度），新峰值直接顶上去
let outVel = [0, 0];    // 峰值标记的下落速度（刻度/秒）
let pointerNote = null;
const heldKeys = new Map();   // e.code -> note
const activeNotes = new Set();

// 计算机键盘映射（e.code -> 相对基准 C 的半音数），与常见虚拟钢琴一致
const KEYMAP = {
  KeyZ: 0, KeyS: 1, KeyX: 2, KeyD: 3, KeyC: 4, KeyV: 5, KeyG: 6, KeyB: 7,
  KeyH: 8, KeyN: 9, KeyJ: 10, KeyM: 11, Comma: 12,
  KeyQ: 12, Digit2: 13, KeyW: 14, Digit3: 15, KeyE: 16, KeyR: 17, Digit5: 18,
  KeyT: 19, Digit6: 20, KeyY: 21, Digit7: 22, KeyU: 23, KeyI: 24,
};
const KEY_LABEL = { KeyZ:'Z', KeyS:'S', KeyX:'X', KeyD:'D', KeyC:'C', KeyV:'V', KeyG:'G',
  KeyB:'B', KeyH:'H', KeyN:'N', KeyJ:'J', KeyM:'M', Comma:',', KeyQ:'Q', Digit2:'2',
  KeyW:'W', Digit3:'3', KeyE:'E', KeyR:'R', Digit5:'5', KeyT:'T', Digit6:'6', KeyY:'Y',
  Digit7:'7', KeyU:'U', KeyI:'I' };

// 卡片状态：idle(灰) / busy(蓝闪) / ok(绿) / err(红)。
// 不再输出文字提示——弹奏的反馈是琴键高亮，连接/音源/MIDI 的状态看各自的灯。
//
// detail 语义（出错原因不能丢：状态帧每来一帧都会走一遍 updateCards）：
//   非空字符串 = 写一条新文本
//   ''/undefined = 这次没有新信息，**保留**原有文本（不清空、不冲掉）
//   null        = 显式清除文本（确实恢复正常、旧原因已不成立时用）
const CARD_TEXT = new Map();   // 卡片名 -> 当前文本（写进 title 的第二行）
const CARD_ERR = new Set();    // 文本来自“出错”：状态刷新的通用描述不许把它冲掉

function setCard(name, state, detail) {
  const el = $('c-' + name);
  if (!el) return;
  if (state) el.dataset.state = state;
  const hint = el.dataset.hint || '';   // 悬停提示：状态详情 + 该卡片的点击说明
  const show = d => { el.title = hint ? d + '\n' + hint : d; };
  if (detail === null) {
    CARD_TEXT.delete(name);
    CARD_ERR.delete(name);
    el.title = hint;
    return;
  }
  if (detail) {
    CARD_TEXT.set(name, detail);
    if (state === 'err') CARD_ERR.add(name);
    else CARD_ERR.delete(name);
    show(detail);
    return;
  }
  const keep = CARD_TEXT.get(name);     // 没新信息：把旧文本留住
  if (keep) show(keep);
}
// 状态快照刷新专用：只按快照更新灯/描述，但**不覆盖**还没解决的出错原因。
// 灯一旦变绿（确实好了），才用快照里的描述把原因换掉。
function refreshCard(name, state, detail) {
  if (CARD_ERR.has(name)) {
    if (state !== 'ok') { setCard(name, state); return; }   // 只动灯，原因留着
    if (!detail) { setCard(name, state, null); return; }    // 确实好了：旧原因作废
  }
  setCard(name, state, detail);
}
// 出错时只把灯变红：详细原因写进 title（悬停可看）与控制台，界面不出现文字
function cardErr(name, detail) {
  setCard(name, 'err', detail);
  if (detail) console.warn('[%s] %s', name, detail);
}
// 重试/重连时复位三张卡片：上一轮的错误原因（CARD_ERR 会被 refreshCard 特意
// 保留、不被通用描述冲掉）已不代表当前状态，必须连同文本与灯一起清掉，
// 否则这一轮哪怕正常，悬停提示里仍是上轮的旧错误，直到变绿才被覆盖
function resetCards() {
  for (const name of ['driver', 'vst', 'midi', 'midi2', 'echo']) {
    CARD_TEXT.delete(name);
    CARD_ERR.delete(name);
    const el = $('c-' + name);
    if (el) { el.dataset.state = 'idle'; el.title = el.dataset.hint || ''; }
  }
}
function lsGet(k, d) { const v = localStorage.getItem(k); return v === null ? d : v; }

// 音源偏好：记住上次选的插件路径；'' = 从未选过（首次自动挑一个）
// 没有「不使用音源」这个选项 —— 不接音源就没法弹，列表为空才允许空着
function vstPref() { return lsGet(LS.vst, ''); }
// 纯决策：记住的插件还在就用它；不在了（或从未选过）自动选第一个
function pickVst(pref, plugins) {
  if (pref && plugins.some(p => p.path === pref)) return pref;
  return plugins.length ? plugins[0].path : '';
}

// 纯决策：MIDI 设备索引会随插拔变化，所以「名称优先、索引其次」，
// 都对不上（首次使用 / 换了设备）就自动接第一个 —— 打开页面即可弹。
// 没有「不接入」选项（不接 MIDI 键盘没法弹）；设备列表为空才允许空着。
function pickMidi(pref, prefName, devices) {
  if (!devices || !devices.length) return '';           // 没有任何 MIDI 输入设备
  const byName = prefName && devices.find(d => d.name === prefName);
  if (byName) return String(byName.index);              // 同一台设备（索引可能变了）
  const byIdx = pref !== '' && devices.find(d => String(d.index) === pref);
  if (byIdx) return String(byIdx.index);
  return String(devices[0].index);                      // 首次使用 / 设备已换：自动接入
}

async function get(path) {
  const r = await fetch(path);
  return r.json();
}
async function post(path, body) {
  const r = await fetch(path, { method: 'POST', headers: {'Content-Type': 'application/json'},
                                body: JSON.stringify(body || {}) });
  return r.json();
}

function baseNote() { return 12 * (parseInt($('octave').textContent, 10) + 1); }
function noteName(n) { return NOTE_NAMES[n % 12] + (Math.floor(n / 12) - 1); }
function db(v) { return v > 0 ? 20 * Math.log10(v) : -Infinity; }

// ---------------- 键盘渲染 ----------------
function buildKeyboard() {
  const kb = $('keyboard');
  kb.innerHTML = '';
  kb.classList.toggle('dense', keySize >= 76);   // 键多时隐藏音名列，避免拥挤
  const base = baseNote();
  const whites = [];
  for (let n = keyRange[0]; n <= keyRange[1]; n++) {
    if (![1, 3, 6, 8, 10].includes(n % 12)) whites.push(n);
  }
  const ww = 100 / whites.length;
  whites.forEach((n, i) => {
    const k = document.createElement('div');
    k.className = 'wkey';
    k.dataset.note = n;
    k.style.left = (i * ww) + '%';
    k.style.width = ww + '%';
    const label = Object.keys(KEYMAP).find(c => KEYMAP[c] === n - base);
    k.innerHTML = `<span class="kk">${label ? KEY_LABEL[label] : ''}</span>` +
                  `<span class="nn">${noteName(n)}</span>`;
    kb.appendChild(k);
  });
  // 黑键：位于 C-D、D-E、F-G、G-A、A-B 之间（即白键 i 与 i+1 的边界）
  const bw = ww * 0.62;
  for (let i = 0; i < whites.length - 1; i++) {
    const n = whites[i];
    if ([1, 3, 6, 8, 10].includes((n + 1) % 12) === false) continue;
    if (![0, 2, 5, 7, 9].includes(n % 12)) continue;
    const bn = n + 1;
    const k = document.createElement('div');
    k.className = 'bkey';
    k.dataset.note = bn;
    k.style.left = 'calc(' + ((i + 1) * ww) + '% - ' + (bw / 2) + '%)';
    k.style.width = bw + '%';
    const label = Object.keys(KEYMAP).find(c => KEYMAP[c] === bn - base);
    k.innerHTML = `<span class="kk">${label ? KEY_LABEL[label] : ''}</span>` +
                  `<span class="nn">${noteName(bn)}</span>`;
    kb.appendChild(k);
  }
}

function applyActive() {
  const held = new Set(heldKeys.values());
  if (pointerNote !== null) held.add(pointerNote);
  document.querySelectorAll('.key, .wkey, .bkey').forEach(el => {
    const n = parseInt(el.dataset.note, 10);
    const on = activeNotes.has(n);
    el.classList.toggle('active', on);
    // remote = 不是本机鼠标/电脑键盘按下的（即 MIDI 输入或别的页面弹的）
    el.classList.toggle('remote', on && !held.has(n));
  });
}

// ---------------- MIDI 时间线（键盘上方的卷轴窗） ----------------
// 布局：渲染位置（now）居中；左半 = 已渲染，右半 = 模型预测（空心=待播）。
// 走带：出现音符才开始走，之后一直走（实时）。一句的边界 = 所有音播完 +
// 停手 ROLL_IDLE_MS，边界只把这一句写成 recordings/roll_*.mid（通道区分归属，
// 见 server.write_roll_mid）——**归档不停走带、不清屏**，音符继续左移出窗。
// 绘制入口只有一个——/api/notes/log（引擎按键日志增量：墙钟 + 力度 + port）。
// WebUI（port 2）和用户 MIDI 设备（port 1）走同一条路、同一个时间基准（引擎
// 样本级时钟），不在 press()/release() 里本地补画：补画会多出一条浏览器时钟
// 的路，两边起点/精度不一致，还得靠去重兜底，正是“同音出现多个随流副本”的根。
// 模型预测走 /api/echo/state 的 last.events（t_sec 相对回弹起点 play_t0）：
// 被实际发声确认后空心转实心，预测了没播的一直空心（模型缺陷直接可见）。
const ROLL_IDLE_MS = 1500;       // 全部播完到停止的宽限
const ROLL_LEFT_MS = 4000;       // 渲染位置左侧窗口（已渲染）
const ROLL_DUE_MS = 300;         // 预测到点未发声算“预测未播”的容差
const ROLL_MISS_MAX_MS = 60000;  // 挂音强制收尾（防 off 丢失永远挂在渲染线上）
const ROLL_MATCH_MS = 1500;      // 预测与实际发声配对的最大时间差
const ROLL_SRC_NAME = { local: 'MIDI2 · WebUI（本页）', midi: 'MIDI1 · 用户设备',
                        echo: 'MIDI3 · PianoModel' };
const ROLL_PRED_STATE = { pending: '预测待播', missed: '预测未播',
                          live: '回弹中', done: '已回弹' };
const rollCv = $('roll');
const rollCtx = rollCv.getContext('2d');
const rollTip = $('roll-tip');
let rollW = 0, rollH = 0;
let rollLo = 36, rollHi = 96;            // 音域：跟随琴键，越界音自动外扩
let rollRightMs = 5500;                  // 右侧窗口：REC窗 + 0.5s 余量
const rollRects = [];                    // 本句所有音 {note,t0,t1,vel,src,pred,state}
const rollEats = [];                     // 本句“模型REC”区间 {t0,t1}（虚线框选）
const rollOpen = new Map();              // "note|src" -> 在响的那条
let rollActive = false;                  // 传输是否在走
let rollNow = 0;                         // 渲染位置（墙钟 ms；停止时冻结）
let rollIdleSince = 0;                   // 最后一次“还有音在播/待播”的时刻
let rollPhraseStart = 0;                 // 本句起点（存档 meta 用）
const rollPhrase = [];                   // 本句的音符（归档缓冲；显示用 rollRects）
let rollSinceSeq = 0;                    // /api/notes/log 游标（记账序号 seq）
let rollLastEchoT = 0;                   // 已见过的 last.t（预测只取新的一批）
let rollLastUserT = 0;                   // 最后一次用户弹奏（MIDI1/MIDI2）的墙钟
let rollEchoAuto = false;                // 复述是否 auto 模式（决定画不画预料框）
let rollAutoGapMs = 700;                 // 停手多久算一句（cfg.auto_gap）
let rollCooldownMs = 1000;               // 两次复述最小间隔（cfg.cooldown）
let rollLastCommitT = 0;                 // 最近一次复述触发时刻（预料框避开冷却）
const rollSaveQ = [];                    // 保存中的句子排队（payload 在入队时抓好）
let rollSaving = false;
let rollPollStarted = false;

function rollUpdateRight() {
  rollRightMs = (parseFloat($('echo-sec').value) + 0.5) * 1000;
}
function rollResetRange() { rollLo = keyRange[0]; rollHi = keyRange[1]; }
function rollEnsureRange(n) {
  if (n < rollLo) rollLo = Math.max(0, n);
  else if (n > rollHi) rollHi = Math.min(127, n);
}

// ---- 传输状态机：出现音符才走，之后一直走 ----
// 一句的边界 = 所有音播完 + 停手 ROLL_IDLE_MS。边界只做“归档”（这一句写盘），
// **不停走带、不清屏、不改任何播放状态**——保存不应该影响走带。音符继续随
// 时间左移，滑出左窗即被 rollSweep 收掉，卷轴是一条连续时间线。
function rollStartTransport(now) {
  rollActive = true;
  // 迟到的旧事件（轮询卡顿后带回过去的 t）不开“远古句”：时间锚点至少
  // 拉到 ROLL_IDLE_MS 以内
  rollNow = Math.max(now, Date.now() - ROLL_IDLE_MS);
}
function rollNewPhrase(now) {       // 新起一句（仅换归档缓冲，不动显示）
  rollPhrase.length = 0;
  rollPhraseStart = now;
  $('roll-state').textContent = '演奏中…';
}
function rollTouch(now) {           // 有新活动
  if (!rollActive) {
    rollStartTransport(now);
    rollNewPhrase(now);
  } else if (rollIdleSince && now - rollIdleSince > ROLL_IDLE_MS && !rollAlive(now)) {
    // 距上句最后一个音已超过一个边界、且确实一个音都不响了：上句归档
    // （兜底——正常由 rollUpdate 在边界那一刻做；这里覆盖 rAF 被节流/轮询
    // 卡顿的情况），再开新句。还有音在响（后台标签页刚回来）时不算新句，
    // 接着这一句——否则会把还按着的音截断入档
    rollFlush();
    rollNewPhrase(now);
  }
  rollIdleSince = Math.max(rollIdleSince, now);   // 陈旧事件不倒抽空闲计时
}
// 是否还有音在播/待播（在响的音，或还没到点的预测）
function rollAlive(now) {
  if (rollOpen.size > 0) return true;
  for (const r of rollRects) {
    if (r.pred && r.state === 'pending' && r.t0 > now + ROLL_DUE_MS) return true;
  }
  return false;
}
function rollUpdate(now) {
  if (!rollActive) return;
  if (rollAlive(now)) rollIdleSince = Math.max(rollIdleSince, now);
  else if (rollIdleSince && now - rollIdleSince > ROLL_IDLE_MS) rollFlush();
}
// 一句的边界：归档这一句。不停走带、不清屏、不碰 rollActive/rollNow
function rollFlush() {
  if (!rollPhrase.length) return;              // 没有音符的一句（只有预料/REC框）
  const now = rollActive ? Date.now() : rollNow;
  for (const r of rollPhrase) {
    if (r.state === 'pending') {               // 理论上不会残留（待播会吊着传输）
      r.state = 'missed';
      r.t1 = r.predEnd !== null ? r.predEnd : r.t0 + 150;
    } else if (r.t1 === null) {                // 防御：边界上还开着的音（节流时）
      r.t1 = Math.min(now, r.t0 + ROLL_MISS_MAX_MS);
      r.state = 'done';
      rollOpen.delete(r.note + '|' + r.src);
    }
  }
  const closed = rollPhrase.filter(r => r.t1 !== null);
  if (!closed.length) {
    rollPhrase.length = 0;
    $('roll-state').textContent = '（本句无音符，未存档）';
    return;
  }
  // payload 在这里抓好（下一刻可能就开新句）
  rollSaveQ.push({
    notes: closed.map(r => ({ note: r.note, t0: r.t0, t1: r.t1,
                              velocity: r.vel, src: r.src })),
    runStart: rollPhraseStart,
  });
  rollPhrase.length = 0;
  rollSave();
}
// 保存排队：上一句还没POST完时又来一句，不能丢（旧实现直接 return，
// 快速连弹时整句 silently 不落盘）
async function rollSave() {
  if (rollSaving) return;
  rollSaving = true;
  const st = $('roll-state');
  try {
    while (rollSaveQ.length) {
      const p = rollSaveQ.shift();
      const cnt = { local: 0, midi: 0, echo: 0 };
      p.notes.forEach(n => { cnt[n.src] = (cnt[n.src] || 0) + 1; });
      try {
        const j = await post('/api/roll/save', {
          notes: p.notes,
          meta: 'web piano roll · ' + new Date(p.runStart).toLocaleString() +
                ' · ch0 WebUI(MIDI2) ' + cnt.local + ' / ch1 用户设备(MIDI1) ' +
                cnt.midi + ' / ch2 PianoModel(MIDI3) ' + cnt.echo,
        });
        if (j && j.ok) {
          st.textContent = '已存 ' + j.path + ' · ' + p.notes.length + ' 音（本页 ' +
            cnt.local + ' / MIDI ' + cnt.midi + ' / 模型 ' + cnt.echo + '）';
          st.title = st.textContent;
        } else {
          st.textContent = '保存失败: ' + ((j && j.error) || '');
        }
      } catch (e) {
        st.textContent = '保存失败: ' + e;
      }
    }
  } finally {
    rollSaving = false;
  }
}

// ---- 音符进出 ----
function rollOpenNote(r) {
  const key = r.note + '|' + r.src;
  if (rollOpen.has(key)) return;      // 同源同音已开着（服务端活动音也是集合）
  rollOpen.set(key, r);
  rollPush(r);
}
// 新音符同时进显示列表（rollRects，滑出左窗被收）和本句归档缓冲（rollPhrase）
function rollPush(r) {
  rollRects.push(r);
  rollPhrase.push(r);
}
// 按键日志事件（实际发声）——卷轴唯一的绘制入口。
// WebUI 与用户设备不再有各自的路：都由引擎的按键日志驱动，时间基准是样本级
// 时钟（t0 统一），归属由引擎定死（port/channel），页面不猜也不补画：
//   port 1 = MIDI1 用户设备（绿）  port 2 = MIDI2 WebUI 本页（蓝）
//   port 3 = MIDI3 PianoModel 模型回弹（橙，单独配预测）
function rollLogEvent(e) {
  const t = e.t * 1000, note = e.note;
  rollEnsureRange(note);
  // 停止状态下迟到的旧事件不开新句：它所属的那一句已经存过了（页面加载时
  // 会一次性拉回最近 10s 历史，不做“加载即存档”的意外行为）
  if (!rollActive && t < Date.now() - (ROLL_IDLE_MS + 500)) return;
  if (e.on) {
    if (e.port === 3) {
      rollEchoOn(note, t, e.velocity);
      return;
    }
    if (e.port === 1 || e.port === 2) {
      rollLastUserT = Math.max(rollLastUserT, t);   // 用户弹奏（预料REC区用）
    }
    rollTouch(t);
    rollOpenNote({ note, t0: t, t1: null, vel: e.velocity,
                   src: e.port === 2 ? 'local' : 'midi',
                   pred: false, state: 'live' });
  } else {
    rollOff(note, e.port, t);
  }
}
// 模型实际发声：配到最早的、时间接近的待确认预测（空心转实心），配不到就新开一条
function rollEchoOn(note, t, vel) {
  rollTouch(t);
  let best = null;
  for (const r of rollRects) {
    if (r.src !== 'echo' || !r.pred || r.state !== 'pending' || r.note !== note) continue;
    if (Math.abs(r.t0 - t) > ROLL_MATCH_MS) continue;
    if (!best || r.t0 < best.t0) best = r;
  }
  if (best) {
    best.state = 'live';
    best.t0 = t;
    if (vel) best.vel = vel;
    rollOpen.set(note + '|echo', best);
  } else {
    rollOpenNote({ note, t0: t, t1: null, vel, src: 'echo', pred: false, state: 'live' });
  }
}
// 止音：按 port 直接关对应来源那条。归属引擎定死，连 All-Notes-Off/panic/
// 会话回收的补 off 都按各音自己的 port 记账（见 asio_engine），所以这里不再
// 需要“关不到就顺手关 echo”的兜底
function rollOff(note, port, t) {
  const src = port === 3 ? 'echo' : (port === 2 ? 'local' : 'midi');
  const r = rollOpen.get(note + '|' + src);
  if (!r) return;
  // 迟到的 off（比对应的 on 还早）是上一轮同一个音的，别把当前这条掐短：
  // 快速反复同音 + 轮询卡顿时会乱序到达
  if (r.t0 > t + 50) return;
  r.t1 = t;
  r.state = 'done';
  rollOpen.delete(note + '|' + src);
}
// 一次复述结果：把模型吃进去的音频区间记成虚线框选，再把预测排到渲染位置右侧
function rollPrediction(st) {
  const last = st && st.last;
  if (!last || !last.t || last.t <= rollLastEchoT) return;   // 见过：不重复加
  rollLastEchoT = last.t;
  rollLastCommitT = Math.max(rollLastCommitT, last.t * 1000);   // 预料框避开冷却
  // 模型REC区间：trigger 取最近 seconds 秒插件输出当推理输入（取样发生在推理
  // 之前，终点按 infer_ms 从结果时刻回退）。停下很久后手动复述也能靠它开一句，
  // 否则虚线框会画到冻结的渲染位置的“未来”一侧去。
  if (last.seconds) {
    const endT = (last.t - (last.infer_ms || 0) / 1000) * 1000;
    rollTouch(endT);
    rollEats.push({ t0: endT - last.seconds * 1000, t1: endT });
  }
  if (!last.events || !last.events.length || !last.play_t0) return;
  const base = last.play_t0 * 1000;
  const pend = new Map();                       // note -> 待配 off 的预测条
  for (const e of last.events) {
    const t = base + (e.t_sec || 0) * 1000;
    rollEnsureRange(e.note);
    if (e.status === 'note_on') {
      rollTouch(t);
      let r = null;
      // 竞态：实际发声比预测先到（两条轮询时序不同）——把那条已在中线的实音
      // 转成预测条（同一条，空心/实心共用），否则它会被误判成“预测未播”
      const live = rollRects.find(x => x.src === 'echo' && !x.pred &&
        x.note === e.note && x.state === 'live' && Math.abs(x.t0 - t) <= ROLL_MATCH_MS);
      if (live) {
        live.pred = true;
        live.predT0 = t;
        r = live;
      } else {
        r = { note: e.note, t0: t, t1: null, vel: e.velocity || 100, src: 'echo',
              pred: true, predT0: t, predEnd: null, state: 'pending' };
        rollPush(r);          // 预测也进归档缓冲（flush 时按 predEnd/实际 off 收尾）
      }
      if (!pend.has(e.note)) pend.set(e.note, []);
      pend.get(e.note).push(r);
    } else if (e.status === 'note_off') {
      let r = (pend.get(e.note) || []).find(x => x.predEnd === null);
      if (!r) {
        // 跨窗迟来的 off：配到本句里同音、还没配到终点的预测条
        r = rollRects.find(x => x.src === 'echo' && x.pred && x.note === e.note &&
                                x.predEnd === null && x.state !== 'done');
      }
      if (r) r.predEnd = t;
    }
  }
}

// ---- 几何 / 绘制 ----
function rollGeom(now) {
  return {
    xL: t => (t - (now - ROLL_LEFT_MS)) / ROLL_LEFT_MS * (rollW / 2),
    xR: t => rollW / 2 + (t - now) / rollRightMs * (rollW / 2),
    rowH: rollH / (rollHi - rollLo + 1),
  };
}
function rollEnd(r, now) {
  if (r.t1 !== null) return r.t1;
  if (r.pred && r.state !== 'live') return r.predEnd !== null ? r.predEnd : r.t0 + 400;
  return now;                                   // 在响：右端抵着渲染位置
}
function rollBox(r, g, now) {
  const end = rollEnd(r, now);
  return {
    x0: r.t0 <= now ? g.xL(r.t0) : g.xR(r.t0),
    x1: end <= now ? g.xL(end) : g.xR(end),
    y: (rollHi - r.note) * g.rowH,
    h: Math.max(1.6, g.rowH - Math.min(1.2, g.rowH * 0.3)),
  };
}
function rollSweep(now) {
  for (let i = rollRects.length - 1; i >= 0; i--) {
    const r = rollRects[i];
    if (r.state === 'pending') {
      if (r.t0 + ROLL_DUE_MS < now) {           // 到点没发声：预测未播
        r.state = 'missed';
        r.t1 = r.predEnd !== null ? r.predEnd : r.t0 + 150;
      }
      continue;
    }
    if (r.state === 'live') {
      if (now - r.t0 > ROLL_MISS_MAX_MS) {      // 挂音强制收尾（防 off 丢失）
        r.t1 = now;
        r.state = 'done';
        rollOpen.delete(r.note + '|' + r.src);
      }
      continue;
    }
    if (r.t1 !== null && r.t1 < now - ROLL_LEFT_MS - 500) rollRects.splice(i, 1);
  }
  for (let i = rollEats.length - 1; i >= 0; i--) {
    if (rollEats[i].t1 < now - ROLL_LEFT_MS - 500) rollEats.splice(i, 1);
  }
}
function drawRoll() {
  if (!rollW || !rollH) return;
  const ctx = rollCtx;
  const now = rollActive ? Date.now() : rollNow;
  if (rollActive) { rollNow = now; rollSweep(now); rollUpdate(now); }
  const g = rollGeom(now);
  ctx.clearRect(0, 0, rollW, rollH);
  // 音高行：黑键行加深，C 行略亮
  for (let n = rollLo; n <= rollHi; n++) {
    const pc = n % 12;
    if (pc === 1 || pc === 3 || pc === 6 || pc === 8 || pc === 10) ctx.fillStyle = 'rgba(255,255,255,.030)';
    else if (pc === 0) ctx.fillStyle = 'rgba(255,255,255,.055)';
    else continue;
    ctx.fillRect(0, (rollHi - n) * g.rowH, rollW, g.rowH);
  }
  // 右侧预测区淡淡的橙色底
  ctx.fillStyle = 'rgba(255,170,60,.035)';
  ctx.fillRect(rollW / 2, 0, rollW / 2, rollH);
  // 时间网格（整秒）
  ctx.strokeStyle = 'rgba(255,255,255,.07)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let k = 1; k * 1000 <= ROLL_LEFT_MS; k++) {
    const x = Math.round(g.xL(now - k * 1000)) + .5;
    ctx.moveTo(x, 0); ctx.lineTo(x, rollH);
  }
  for (let k = 1; k * 1000 <= rollRightMs; k++) {
    const x = Math.round(g.xR(now + k * 1000)) + .5;
    ctx.moveTo(x, 0); ctx.lineTo(x, rollH);
  }
  ctx.stroke();
  // 预料中的模型REC区：触发条件是「游标之后有新用户键 + 停手 auto_gap」，
  // 所以窗口终点能提前算出来（最后一次用户弹奏 + auto_gap，并避开复述冷却）。
  // 先画淡虚线框，复述真正触发（结果回来）再换成下面的实体REC框。
  if (rollEchoAuto && rollLastUserT > 0) {
    const endT = Math.max(rollLastUserT + rollAutoGapMs,
                          rollLastCommitT + rollCooldownMs);
    if (endT + 600 >= now) {                 // 到点还没触发：条件没满足，预料失效
      const t0 = endT - (rollRightMs - 500); // REC窗 = echo-sec（右侧窗口减余量）
      const px0 = Math.max(0, t0 <= now ? g.xL(t0) : g.xR(t0));
      const px1 = Math.min(rollW, endT <= now ? g.xL(endT) : g.xR(endT));
      if (px1 - px0 >= 1) {
        ctx.strokeStyle = 'rgba(255,170,60,.35)';
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.strokeRect(px0 + .5, .5, px1 - px0 - 1, rollH - 1);
        ctx.setLineDash([]);
      }
    }
  }
  // 模型REC区间（这次复述的推理输入）：虚线框选 + 极淡底色，见图例
  for (const w of rollEats) {
    if (w.t1 < now - ROLL_LEFT_MS - 300 || w.t0 > now + rollRightMs + 300) continue;
    const x0 = Math.max(0, w.t0 <= now ? g.xL(w.t0) : g.xR(w.t0));
    const x1 = Math.min(rollW, w.t1 <= now ? g.xL(w.t1) : g.xR(w.t1));
    if (x1 - x0 < 1) continue;
    ctx.fillStyle = 'rgba(255,170,60,.06)';
    ctx.fillRect(x0, 0, x1 - x0, rollH);
    ctx.strokeStyle = 'rgba(255,170,60,.55)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);
    ctx.strokeRect(x0 + .5, .5, x1 - x0 - 1, rollH - 1);
    ctx.setLineDash([]);
  }
  // 时间刻度
  ctx.font = '9px "Segoe UI", sans-serif';
  ctx.fillStyle = 'rgba(255,255,255,.30)';
  ctx.textBaseline = 'alphabetic';
  for (let k = 1; k * 1000 <= ROLL_LEFT_MS; k++) {
    ctx.textAlign = 'left';
    ctx.fillText('-' + k + 's', g.xL(now - k * 1000) + 2, rollH - 3);
  }
  const step = rollRightMs > 5500 ? 2 : 1;
  for (let k = step; k * 1000 <= rollRightMs; k += step) {
    ctx.textAlign = 'right';
    ctx.fillText('+' + k + 's', g.xR(now + k * 1000) - 2, rollH - 3);
  }
  // 音名（只标 C）
  if (g.rowH >= 9) {
    ctx.fillStyle = 'rgba(255,255,255,.35)';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    for (let n = rollLo; n <= rollHi; n++) {
      if (n % 12 !== 0) continue;
      ctx.fillText(noteName(n), 3, (rollHi - n) * g.rowH + g.rowH / 2);
    }
    ctx.textBaseline = 'alphabetic';
  }
  // 音符
  for (const r of rollRects) {
    const end = rollEnd(r, now);
    if (end < now - ROLL_LEFT_MS - 300 || r.t0 > now + rollRightMs + 300) continue;
    const b = rollBox(r, g, now);
    const cx0 = Math.max(0, b.x0), cx1 = Math.min(rollW, b.x1);
    if (cx1 - cx0 < 0.8) continue;
    const vel = (r.vel || 100) / 127;
    let fill = null, stroke = null, dash = false;
    if (r.src === 'local') fill = 'rgba(79,140,255,' + (0.40 + 0.45 * vel).toFixed(3) + ')';
    else if (r.src === 'midi') fill = 'rgba(62,207,142,' + (0.40 + 0.40 * vel).toFixed(3) + ')';
    else if (r.pred && r.state !== 'live' && r.state !== 'done') {
      stroke = r.state === 'missed' ? 'rgba(255,170,60,.32)' : 'rgba(255,170,60,.85)';
      dash = r.state === 'missed';
    } else fill = 'rgba(255,170,60,' + (0.45 + 0.45 * vel).toFixed(3) + ')';
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(cx0, b.y, cx1 - cx0, b.h, Math.min(2, b.h / 2));
    else ctx.rect(cx0, b.y, cx1 - cx0, b.h);
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1;
      ctx.setLineDash(dash ? [2, 2] : []);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (r.state === 'live' && r.t1 === null) {    // 在响：右端亮帽
      ctx.fillStyle = 'rgba(255,255,255,.85)';
      ctx.fillRect(Math.min(cx1, rollW) - 1.5, b.y, 1.5, b.h);
    }
  }
  // 渲染位置（now）：居中亮线 + 两侧渐隐
  const glow = ctx.createLinearGradient(rollW / 2 - 18, 0, rollW / 2 + 18, 0);
  glow.addColorStop(0, 'rgba(120,170,255,0)');
  glow.addColorStop(.5, 'rgba(120,170,255,.14)');
  glow.addColorStop(1, 'rgba(120,170,255,0)');
  ctx.fillStyle = glow;
  ctx.fillRect(rollW / 2 - 18, 0, 36, rollH);
  ctx.fillStyle = 'rgba(255,255,255,.92)';
  ctx.fillRect(rollW / 2 - .75, 0, 1.5, rollH);
}

// ---- 悬停信息（确认每个音的归属） ----
function rollHit(mx, my, now) {
  const g = rollGeom(now);
  for (let i = rollRects.length - 1; i >= 0; i--) {
    const r = rollRects[i];
    if (rollEnd(r, now) < now - ROLL_LEFT_MS || r.t0 > now + rollRightMs) continue;
    const b = rollBox(r, g, now);
    if (mx >= b.x0 && mx <= b.x1 && my >= b.y && my <= b.y + b.h) return r;
  }
  return null;
}
rollCv.addEventListener('mousemove', e => {
  const rect = rollCv.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const now = rollActive ? Date.now() : rollNow;
  const r = rollHit(mx, my, now);
  if (!r) { rollTip.classList.remove('show'); return; }
  const rel = ms => (ms >= 0 ? '+' : '') + (ms / 1000).toFixed(2) + 's';
  const st = r.pred ? (ROLL_PRED_STATE[r.state] || r.state)
                    : (r.state === 'live' ? '在响' : '已渲染');
  let html = '<b>' + noteName(r.note) + '</b>（' + r.note + '）· 力度 ' +
             (r.vel ? r.vel : '-') + ' · ' + (ROLL_SRC_NAME[r.src] || r.src) +
             '<br><span class="d">起 ' + rel(r.t0 - now) + ' · 止 ' +
             (r.t1 !== null ? rel(r.t1 - now) : '进行中') + ' · ' + st + '</span>';
  if (r.pred && r.state === 'live' && r.predT0 !== undefined &&
      Math.abs(r.t0 - r.predT0) > 20) {
    html += '<br><span class="d">预测 ' + rel(r.predT0 - now) + '（实际偏差 ' +
            ((r.t0 - r.predT0) / 1000).toFixed(3) + 's）</span>';
  }
  rollTip.innerHTML = html;
  rollTip.classList.add('show');
  const tw = rollTip.offsetWidth, th = rollTip.offsetHeight;
  rollTip.style.left = Math.max(4, Math.min(mx + 12, rollW - tw - 4)) + 'px';
  rollTip.style.top = Math.max(4, my - th - 10) + 'px';
});
rollCv.addEventListener('mouseleave', () => rollTip.classList.remove('show'));

// ---- 数据轮询 ----
// 实际发声的音：100ms 增量（游标是 seq；断线时停询，重连后归零重来）
async function rollLogPoll() {
  if (!netDown) {
    try {
      const j = await get('/api/notes/log?since_seq=' + rollSinceSeq);
      if (j && j.ok) {
        if (j.max_seq !== undefined) rollSinceSeq = j.max_seq;
        for (const e of (j.events || [])) rollLogEvent(e);
      }
    } catch (e) { /* 断线时忽略 */ }
  }
  setTimeout(rollLogPoll, netDown ? 400 : 100);
}

function rollResize() {
  const rect = rollCv.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  rollW = Math.max(1, Math.round(rect.width));
  rollH = Math.max(1, Math.round(rect.height));
  rollCv.width = Math.round(rollW * dpr);
  rollCv.height = Math.round(rollH * dpr);
  rollCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
window.addEventListener('resize', rollResize);
rollUpdateRight();
rollResetRange();
rollResize();

// ---------------- 发音 ----------------
const noteAt = new Map();   // note -> 本地按下时刻（等服务器回声期间防抖）

async function press(note, source) {
  note = Math.max(0, Math.min(127, note));
  if (netDown) return;            // 断流遮罩挂着：先重连，别往死连接里塞请求
  if (activeNotes.has(note)) return;
  activeNotes.add(note);
  noteAt.set(note, performance.now());
  applyActive();
  // MIDI 时间线不在这里画：卷轴统一由 /api/notes/log 绘制（引擎样本级时钟 +
  // port 归属），WebUI 与用户设备同一个入口、同一个时间基准，零差别
  const j = await post('/api/note', { note, velocity: +$('velocity').value, on: true });
  if (!j.ok) {
    // 切换/启动过程中按下的键会被服务端拒掉（防爆音），这属于正常情况：只记日志。
    // 真没音源时 VST 卡片的灯本来就是红的，不做任何自动补救。
    if (String(j.error).indexOf('尚未加载') >= 0) cardErr('vst', j.error);
    else console.warn('note on 被忽略:', j.error);
  }
}

async function release(note) {
  if (!activeNotes.has(note)) return;
  activeNotes.delete(note);
  noteAt.delete(note);
  applyActive();
  await post('/api/note', { note, on: false });
}

function panic() {
  activeNotes.clear();
  noteAt.clear();
  heldKeys.clear();
  pointerNote = null;
  applyActive();
  // 卷轴侧不本地收尾：/api/notes/off 会让引擎按各音自己的 port 补 off
  // （_panic_notes），日志到了自然闭上，时间戳还是引擎的
  post('/api/notes/off', {});
}

// 服务端上报的当前活动音（含 MIDI 输入）→ 驱动琴键高亮。
// 本地刚按下、服务器还没回声的音保留一小段，避免高亮闪烁。
function syncNotesFromServer(list) {
  const srv = new Set(list);
  const held = new Set(heldKeys.values());
  if (pointerNote !== null) held.add(pointerNote);
  let changed = false;
  for (const n of Array.from(activeNotes)) {
    if (srv.has(n)) { noteAt.delete(n); continue; }     // 服务端已确认
    if (held.has(n)) continue;                           // 本地正按着
    const t = noteAt.get(n);
    if (t !== undefined && performance.now() - t < 250) continue;
    activeNotes.delete(n);
    noteAt.delete(n);
    changed = true;
  }
  for (const n of srv) {
    if (!activeNotes.has(n)) { activeNotes.add(n); changed = true; }
  }
  if (changed) applyActive();
}

// 鼠标 / 触摸
const kb = $('keyboard');
kb.addEventListener('pointerdown', e => {
  const key = e.target.closest('.wkey, .bkey');
  if (!key) return;
  e.preventDefault();
  kb.setPointerCapture(e.pointerId);
  pointerNote = parseInt(key.dataset.note, 10);
  press(pointerNote);
});
kb.addEventListener('pointermove', e => {
  if (pointerNote === null) return;
  const el = document.elementFromPoint(e.clientX, e.clientY);
  const key = el && el.closest ? el.closest('.wkey, .bkey') : null;
  const n = key ? parseInt(key.dataset.note, 10) : null;
  if (n !== pointerNote) {
    const old = pointerNote;
    pointerNote = n;
    release(old);
    if (n !== null) press(n);
  }
});
window.addEventListener('pointerup', () => {
  if (pointerNote !== null) { release(pointerNote); pointerNote = null; }
});
window.addEventListener('pointercancel', () => {
  if (pointerNote !== null) { release(pointerNote); pointerNote = null; }
});

// 计算机键盘
window.addEventListener('keydown', e => {
  if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  const off = KEYMAP[e.code];
  if (off === undefined) return;
  e.preventDefault();
  if (heldKeys.has(e.code)) return;
  const note = baseNote() + off;
  heldKeys.set(e.code, note);
  press(note);
});
window.addEventListener('keyup', e => {
  const note = heldKeys.get(e.code);
  if (note === undefined) return;
  e.preventDefault();
  heldKeys.delete(e.code);
  release(note);
});

// 八度
function setOctave(v) {
  // 电脑键盘映射跨 2 个八度（0..24 半音），八度必须让整段落在当前琴键范围内，
  // 否则按下的键在琴键上找不到对应位置（没有字母标签）
  const loOct = Math.ceil(keyRange[0] / 12) - 1;          // base >= low
  const hiOct = Math.floor((keyRange[1] - 24) / 12) - 1;  // base+24 <= high
  const nv = Math.max(Math.max(0, loOct), Math.min(8, Math.min(hiOct, v)));
  if (nv === +$('octave').textContent) return;
  // 先放掉当前按住的音（基准变了，旧音符必须显式 off）
  heldKeys.forEach(n => release(n));
  heldKeys.clear();
  if (pointerNote !== null) { release(pointerNote); pointerNote = null; }
  $('octave').textContent = nv;
  localStorage.setItem(LS.oct, String(nv));
  buildKeyboard();
  applyActive();
}
$('oct-down').onclick = () => setOctave(+$('octave').textContent - 1);
$('oct-up').onclick = () => setOctave(+$('octave').textContent + 1);

// 琴键数量：按真实键盘音域重排（电脑键盘八度若跑到音域外，自动拉回中间）
function applyKeySize(size, quiet) {
  keySize = KEY_SIZES[size] ? +size : 61;
  keyRange = KEY_SIZES[keySize];
  $('keysize').value = String(keySize);
  localStorage.setItem(LS.size, String(keySize));
  // 电脑键盘八度若落在音域外，拉回中间，避免按键一个标签都没有
  const base = baseNote();
  if (base < keyRange[0] || base + 24 > keyRange[1]) {
    const nv = Math.max(0, Math.min(8,
      Math.floor((keyRange[0] + keyRange[1]) / 2 / 12) - 1));
    $('octave').textContent = nv;
    localStorage.setItem(LS.oct, String(nv));
  }
  buildKeyboard();
  applyActive();
  rollResetRange();     // 时间线音域跟随琴键
}
$('keysize').onchange = () => {
  heldKeys.forEach(n => release(n));
  heldKeys.clear();
  if (pointerNote !== null) { release(pointerNote); pointerNote = null; }
  applyKeySize(+$('keysize').value, false);
};

// 力度
$('velocity').oninput = e => {
  $('velocity-val').textContent = e.target.value;
  localStorage.setItem(LS.vel, e.target.value);
};

// ---------------- 设备 / 采集 ----------------
async function refreshDevices() {
  const j = await get('/api/devices');
  const sel = $('devices');
  sel.innerHTML = '';
  (j.devices || []).forEach((d, i) => {
    const o = document.createElement('option');
    o.value = i;
    o.textContent = `${i}: ${d.name}`;
    sel.appendChild(o);
  });
  const last = lsGet(LS.dev, '');
  if (last !== '' && sel.querySelector(`option[value="${last}"]`)) sel.value = last;
}

// 状态快照 -> 界面。服务端推送（SSE）与首次拉取共用这一条路径，页面不再轮询 /api/state
function applySnapshot(j) {
  lastState = j;
  engineState = j.state;
  if (j.driver && j.driver.name) {
    $('i-driver').textContent = j.driver.name;
    $('i-sr').textContent = j.driver.sample_rate + ' Hz / ' + j.driver.buffer_size;
  } else {
    $('i-driver').textContent = '-';
    $('i-sr').textContent = '-';
  }
  if (j.vst && j.vst.name) {
    $('i-vst').textContent = j.vst.name + (j.vst.is_synth ? ' (VSTi)' : '');
    ensurePrograms(j.vst);   // 会话复用/随设备加载的音源：这里才第一次拿到 programs
  } else {
    $('i-vst').textContent = '-';
    $('i-program').textContent = '';    // 没音源了，音色小字也清掉
    if (programsFor !== null) {         // 音源没了：音色下拉框归位
      programsFor = null;
      const sel = $('programs');
      sel.innerHTML = '<option value="">（音色）</option>';
      sel.dataset.prev = '';
    }
  }
  vstLoaded = !!(j.vst && j.vst.name);   // 切换设备时用于决定是否恢复音源
  // MIDI 绑定在会话+槽位上：服务端已无某路 MIDI（会话过期）或已换成别的设备
  // （被其他页面抢占）时，那一路的下拉框归位，避免界面显示与实际持有者不符
  if (!midiBusy) {
    for (const { slot, sel, card } of MIDI_SLOTS) {
      const srvInfo = slot === 0 ? j.midi : j.midi2;
      const srvIdx = (srvInfo && srvInfo.index !== undefined) ? String(srvInfo.index) : '';
      const mine = $(sel).value;
      // 首次接入成功前不下结论：那时服务端本来就可能还没有 MIDI
      if (midiOpenedSlots.has(slot) && mine !== '' && srvIdx !== mine) {
        $(sel).value = '';
        if (!midiLostNotified) {
          midiLostNotified = true;
          setCard(card, srvIdx === '' ? 'idle' : 'err',
                  srvIdx === '' ? 'MIDI 已被释放' : 'MIDI 已被其他页面接管');
        }
      } else if (mine !== '' && srvIdx === mine) {
        midiLostNotified = false;
      }
    }
  }
  $('i-midi').textContent = (j.midi && j.midi.name) ? j.midi.name : '-';
  $('i-midi2').textContent = (j.midi2 && j.midi2.name) ? j.midi2.name : '-';
  // 服务端 active_notes 兜底校正（SSE 每帧已在同步，这里防丢帧/防 stuck）
  syncNotesFromServer(j.active_notes || []);
  updateCards();   // 每张卡片的状态灯都按真实快照刷新
  return j;
}

// 依据最新快照刷新所有卡片的状态灯（灰=未就绪，蓝闪=进行中，绿=就绪，红=有问题）
function updateCards() {
  const j = lastState || {};
  const st = j.state || engineState;
  const err = j.last_error || '';
  refreshCard('driver', st === 'running' ? 'ok' : (st === 'open' ? 'busy' : (err ? 'err' : 'idle')), err);
  const vname = (j.vst && j.vst.name) || '';
  refreshCard('vst', vname ? (j.vst.error ? 'err' : 'ok') : (wantVst ? 'err' : 'idle'),
              vname ? vname : (wantVst ? '音源未加载' : '未选择音源'));
  // 两路 MIDI 各自对账、各刷各的卡片：选中且服务端持有 = 就绪；服务端持有
  // 但与本页选择不符 = 被接管；本页选了却没持有 = 未接入（加载阶段正常，遮罩盖着）
  for (const { slot, sel, card } of MIDI_SLOTS) {
    const srvInfo = (slot === 0 ? j.midi : j.midi2) || {};
    const srvIdx = srvInfo.index !== undefined ? String(srvInfo.index) : '';
    const mine = $(sel).value;
    let mstate = 'idle', mdetail = '未接入 MIDI';
    if (midiBusy) {
      mstate = 'busy'; mdetail = 'MIDI 切换中';
    } else if (srvIdx !== '' && srvIdx === mine) {
      mstate = 'ok'; mdetail = srvInfo.name || ('设备 ' + srvIdx);
    } else if (srvIdx !== '') {
      mstate = 'err'; mdetail = '被其他页面占用: ' + (srvInfo.name || srvIdx);
    } else if (mine !== '') {
      mstate = 'err'; mdetail = 'MIDI 未接入';
    }
    refreshCard(card, mstate, mdetail);
  }
}

// 完整快照（含 programs/params）：只在页面加载时拉一次，之后靠 SSE 推送
async function refreshState() {
  return applySnapshot(await get('/api/state'));
}

// 连接/切换设备：只做用户要求的动作，失败就停下来（不做任何自动重试/自愈）
async function doConnect() {
  const i = +$('devices').value;
  // 服务端 open 只拆驱动：音源实例与 MIDI 都保留（不会 effClose）
  const restorePath = wantVst;
  const j = await post('/api/open', { index: i });
  if (!j.ok) { cardErr('driver', '连接失败: ' + j.error); return false; }
  localStorage.setItem(LS.dev, String(i));
  setCard('driver', 'ok', '已连接 ' + j.driver.name);
  await refreshState();
  // 注意：这里只 open 不 start —— 用户还没确认进入，别占着驱动开流；
  // /api/start 挪到了 enterApp()（确认进入后才启动音频流）
  // 正常情况下音源随设备切换原地保留（服务端只造 mains off + 按新参数重启），
  // 这里只在确实缺失时补加载（vst_load 在 running 时会自动 start）
  if (restorePath && !vstLoaded) {
    setCard('vst', 'busy', '正在加载音源');
    const v = await post('/api/vst/load', { path: restorePath });
    if (v.ok) {
      setCard('vst', 'ok', '已加载音源: ' + v.vst.name);
      buildPrograms(v.vst);
    } else {
      cardErr('vst', '音源加载失败: ' + v.error);
    }
    await refreshState();
  }
  return true;
}

// ---------------- 卡片点击 ----------------
// 驱动/采样率 -> ASIO 面板；VST/音色 -> 插件界面（Kontakt 在这里加载音色库）；
// MIDI -> 重新枚举并接一次。设备/音源/MIDI 的选择本身会记住，
// 插件内部的配置（库/乐器/输出映射）由服务端在卸载/切换/退出时自动存成 chunk。
async function runCardAction(act) {
  if (act === 'panel') {
    const j = await post('/api/panel');
    if (!j.ok) console.warn('打开 ASIO 面板失败:', j.error);
  } else if (act === 'editor') {
    const j = await post('/api/vst/editor');
    if (!j.ok) cardErr('vst', '插件界面: ' + j.error);
  } else if (act === 'midi' || act === 'midi2') {
    // 点哪张卡就重新接入哪一路（列表本身两路共用，一起重扫）
    const slot = act === 'midi2' ? 1 : 0;
    await refreshMidiList();
    if ($(MIDI_SLOTS[slot].sel).value !== '') await doMidiOpen(slot, true);  // 服务端幂等
  } else if (act === 'echo') {
    // 复述卡：点击启动/停止（启动即自动模式，停手约 0.7s 自动复述一句）
    await echoSet(!echoOn);
  }
}
document.querySelectorAll('.info .cell[data-act]').forEach(el => {
  el.addEventListener('click', () => { runCardAction(el.dataset.act); });
});

// ---------------- VST ----------------
async function refreshVstList() {
  const j = await get('/api/vst');
  const sel = $('vstlist');
  sel.innerHTML = '';
  (j.plugins || []).forEach(p => {
    const o = document.createElement('option');
    o.value = p.path;
    o.textContent = p.name;
    sel.appendChild(o);
  });
  if (!(j.plugins || []).length) {
    const o = document.createElement('option');
    o.value = '';
    o.textContent = '（未找到 VST 目录/插件）';
    sel.appendChild(o);
  }
  // 首次使用（没记住任何选择）默认选中第一个插件并真正加载，
  // 而不是“跳过加载还显示绿勾”
  const choice = pickVst(lsGet(LS.vst, ''), j.plugins || []);
  if (choice && sel.querySelector(`option[value="${CSS.escape(choice)}"]`)) {
    sel.value = choice;
  }
}

async function doVstLoad() {
  const path = $('vstlist').value;
  if (!path) { cardErr('vst', '未选择 VST 插件'); return false; }
  setCard('vst', 'busy', '正在加载 VST');
  const j = await post('/api/vst/load', { path });
  if (!j.ok) { cardErr('vst', 'VST 加载失败: ' + j.error); return false; }
  localStorage.setItem(LS.vst, path);
  wantVst = path;                 // 记住音源选择（切设备后按它补加载）
  const v = j.vst;
  setCard('vst', v.error ? 'err' : 'ok',
          'VST: ' + v.name + (v.error ? '（' + v.error + '）' : ''));
  buildPrograms(v);
  await refreshState();
  return true;
}
// ---------------- MIDI 输入设备（两路：MIDI_SLOTS 定义槽位） ----------------
async function refreshMidiList() {
  const j = await get('/api/midi/devices');
  const devs = j.devices || [];
  for (const cfg of MIDI_SLOTS) {
    const sel = $(cfg.sel);
    sel.innerHTML = '';
    devs.forEach(d => {
      const o = document.createElement('option');
      o.value = d.index;
      o.textContent = `${d.index}: ${d.name}`;
      sel.appendChild(o);
    });
    if (!devs.length) {
      const o = document.createElement('option');
      o.value = '';
      o.textContent = '（未检测到 MIDI 输入设备）';
      sel.appendChild(o);
    }
    // 没记住过 / 记住的设备已拔掉 -> 自动选第一个（选中即在 trackE 里真正接入）
    const pick = pickMidi(lsGet(cfg.lsIdx, ''), lsGet(cfg.lsName, ''), devs);
    if (pick !== '' && sel.querySelector(`option[value="${pick}"]`)) sel.value = pick;
  }
}

async function doMidiOpen(slot, auto) {
  const cfg = MIDI_SLOTS[slot];
  const idx = $(cfg.sel).value;
  if (idx === '') { if (!auto) cardErr(cfg.card, '未选择 MIDI 输入设备'); return false; }
  setCard(cfg.card, 'busy', 'MIDI 接入中');
  const j = await post('/api/midi/open', { index: +idx, slot });
  if (!j.ok) { cardErr(cfg.card, 'MIDI 接入失败: ' + j.error); return false; }
  localStorage.setItem(cfg.lsIdx, idx);                   // 记住选择，刷新后自动恢复
  localStorage.setItem(cfg.lsName, j.midi.name || '');    // 名称优先：插拔后索引会变
  midiOpenedSlots.add(slot);  // 接入成功后才允许该槽位“被释放/被接管”的判定
  setCard(cfg.card, 'ok', 'MIDI: ' + j.midi.name);
  refreshState();
  return true;
}

// ---------------- 下拉选项即操作：“关旧的、开新的” ----------------
// 设备：换设备 -> 服务端 open 内部先 close 旧驱动 -> 开新驱动+启动+恢复音源
$('devices').onchange = async () => {
  const v = $('devices').value;
  localStorage.setItem(LS.dev, v);
  if (v === '') return;
  panic();                        // 先息音，避免旧驱动上留残音
  const opt = $('devices').selectedOptions[0];
  setCard('driver', 'busy', '正在切换到设备 ' + (opt ? opt.textContent : v));
  await doConnect();
};

// 音源：换插件 -> /api/vst/load 内部先 effClose 旧实例
$('vstlist').onchange = async () => {
  const path = $('vstlist').value;
  if (!path) return;              // （未找到插件）占位：没有可加载的
  localStorage.setItem(LS.vst, path);
  panic();
  await doVstLoad();
};

// MIDI：先断开该路旧设备，再接入新选的设备（只动这一路，另一路不受影响）
MIDI_SLOTS.forEach(({ slot, sel, lsIdx }) => {
  $(sel).onchange = async () => {
    const idx = $(sel).value;
    if (idx === '') return;         // （未检测到设备）占位
    localStorage.setItem(lsIdx, idx);
    panic();
    midiBusy = true;          // 期间刷新状态不要把下拉框重置掉
    try {
      const c = await post('/api/midi/close', { slot });
      if (!c.ok) { cardErr('midi', '断开旧 MIDI 失败: ' + c.error); return; }
      await doMidiOpen(slot, true);
    } finally {
      midiBusy = false;
      await refreshState();
    }
  };
});

let programsFor = null;   // 音色下拉框是为哪个插件建的（path）；null = 还没建

// 快照里发现“已加载的音源”（会话复用 / 随设备连接加载，本页没走过 doVstLoad）：
// 只有完整快照（/api/state）才带 programs 列表，SSE 状态帧没有，所以这里
// 自然只会在拿到列表的那一帧建一次，不会每帧重建。
function ensurePrograms(v) {
  if (!v || !v.programs || !v.programs.length) return;
  const key = v.path || v.name || '';
  if (programsFor === key) return;      // 已建过：别把用户正选着的下拉框重置掉
  buildPrograms(v);
}

function buildPrograms(v) {
  const sel = $('programs');
  sel.innerHTML = '<option value="">（音色）</option>';
  (v.programs || []).forEach((name, i) => {
    const o = document.createElement('option');
    o.value = i;
    o.textContent = `${i}: ${name}`;
    sel.appendChild(o);
  });
  const key = LS.prog + v.path;
  const last = lsGet(key, '');
  if (last !== '' && sel.querySelector(`option[value="${last}"]`)) sel.value = last;
  // 音色不单独占卡片：插件支持音色时，把当前选中的名字并进 VST 卡片小字
  const cur = sel.selectedOptions && sel.selectedOptions[0];
  $('i-program').textContent = (v.programs || []).length && cur ? cur.textContent : '';
  sel.dataset.prev = sel.value;
  programsFor = v.path || v.name || '';
}
$('programs').onchange = async e => {
  const sel = e.target, idx = sel.value, prev = sel.dataset.prev || '';
  if (idx === '') { sel.value = prev; return; }
  const j = await post('/api/vst/program', { index: +idx });
  if (j.ok) {
    localStorage.setItem(LS.prog + (lsGet(LS.vst, '')), idx);
    const o = sel.selectedOptions && sel.selectedOptions[0];
    $('i-program').textContent = o ? o.textContent : '';
  } else {
    sel.value = prev;                    // 切换失败：弹回原音色
    console.warn('切换音色失败:', j.error);
  }
  sel.dataset.prev = sel.value;
};

// ---------------- 电平（SSE） ----------------
// 断流遮罩：电平/状态全靠 /api/stream 推，断了页面会“看着正常但什么都不动”，
// 用户还在弹却没声。所以一旦判定断开就：主动关掉 EventSource（不让浏览器偷偷
// 自动重连）、盖遮罩、只等用户点“重新连接”（整页重来，会话/音源会自动恢复）。
let netDown = false;     // 已判定断开：遮罩挂着的期间不做任何自动重连/探测
let netES = null;        // 当前 EventSource（断了要 close，浏览器才会停止 retry）
let srvSid = '';         // 服务端下发的会话标识（首帧带）
let streamStarted = false;  // 本条流是否已收到过帧（看门狗只在收到帧后才计时判死）

function showNetMask(msg) {
  if (msg && $('netmsg').textContent !== msg) $('netmsg').textContent = msg;
  if (netDown) return;
  netDown = true;
  // 关掉自动重连：EventSource 默认会一直 retry，这里必须掐掉——
  // 否则用户没点之前它自己连上了，遮罩撤掉，页面却还是半死的旧状态。
  if (netES) {
    try { netES.close(); } catch (e) { /* ignore */ }
    netES = null;
  }
  $('netmask').classList.add('show');
  $('btn-retry').focus();
  panic();          // 断线瞬间可能还挂着音：本地先清掉高亮，服务端收到 off 也会收尾
}
$('btn-retry').onclick = () => reconnect();   // 重走加载流程，不刷新页面

// 心跳看门狗：不等浏览器自己的 onerror（半开连接/网络黑洞要等 TCP 超时，
// 几十秒都可能毫无反应）。判据就是帧间隔：
//   引擎在跑 -> 电平帧约 11ms 一帧，>400ms 没帧 = 已经死了（约 35 帧的量，不会误判）
//   引擎空闲 -> 服务端每 0.5s 推一个 ping 数据帧，>1.2s 没帧 = 已经死了
const FRAME_GAP_RUNNING = 400, FRAME_GAP_IDLE = 1200;
let lastFrameAt = 0;
setInterval(() => {
  // 后台标签页不判定：浏览器会节流/冻结后台页，帧间隔没有意义；回来时重新起算
  if (!streamStarted || !lastFrameAt || netDown || document.hidden) return;
  const gap = performance.now() - lastFrameAt;
  const limit = (lastState && lastState.state === 'running') ? FRAME_GAP_RUNNING : FRAME_GAP_IDLE;
  if (gap > limit) showNetMask('SSE disconnected.');
}, 100);
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) lastFrameAt = performance.now();   // 回到前台重新计时
});

function connectSSE() {
  if (netES) {                         // 重连时先把上一条收掉，别留两个流
    try { netES.close(); } catch (e) { /* ignore */ }
    netES = null;
  }
  lastFrameAt = performance.now();     // 从“开始连”算起，超时同样算挂
  const es = netES = new EventSource('/api/stream');
  es.onopen = () => { lastFrameAt = performance.now(); };
  es.onmessage = e => {
    streamStarted = true;
    const f = JSON.parse(e.data);
    lastFrameAt = performance.now();   // 任何一帧（含 ping）都算“流还活着”
    if (f.session !== undefined) {      // 首帧带会话标识：换了 = 旧会话已被回收
      if (srvSid && f.session !== srvSid) {
        showNetMask('会话已结束（或服务已重启），请重新连接。');
        return;
      }
      srvSid = f.session;
    }
    revealIfConnected();         // 流真的出数据了，才把加载遮罩撤掉
    if (netDown) return;         // 已断开：别再用旧数据刷新界面
    // 状态帧（kind === 'state'）：服务端在所有状态变更点主动推，前端不轮询 /api/state
    if (f.kind === 'state') { applySnapshot(f); return; }
    // 电平帧（约 11ms）同时带当前活动音：MIDI 输入的琴键高亮接近零延迟
    if (Array.isArray(f.notes)) syncNotesFromServer(f.notes);
    if (f.rms || f.out_peak) latest = f;
  };
  es.onerror = () => {
    streamStarted = false;
    // 任何 error 都直接判定断开（不再让浏览器悄悄重连），交给用户点按钮。
    showNetMask(es.readyState === EventSource.CLOSED
      ? '与服务的实时连接已断开（服务没起来或端口不通）。'
      : '实时连接中断。');
  };
}
function dbPos(v) { return v > 0 ? Math.max(0, Math.min(1, (20 * Math.log10(v) + 60) / 60)) : 0; }
let ticking = false;      // 电平动画只跑一个 rAF 循环（重连会再走一遍 bootstrap）
const FALL_G = 1.8;       // 峰值标记的自由落体加速度（刻度/秒²，满刻度 = 1）
let lastTickAt = 0;

function tick(ts) {
  const now = ts || performance.now();
  const dt = lastTickAt ? Math.min(0.1, (now - lastTickAt) / 1000) : 0;  // 后台切回来别让 dt 爆掉
  lastTickAt = now;
  if (latest) {
    for (let i = 0; i < 2; i++) {
      const pk = (latest.out_peak && latest.out_peak[i]) || 0;
      const pos = dbPos(pk);      // 条和数字都直接吃实时值：不做保持、不做平滑
      if (pos >= outHold[i]) {    // 新高：标记顶到峰值，速度清零
        outHold[i] = pos;
        outVel[i] = 0;
      } else {                    // 自由落体：v += g·dt，位置 -= v·dt（越落越快）
        outVel[i] += FALL_G * dt;
        outHold[i] = Math.max(pos, outHold[i] - outVel[i] * dt);
      }
      $('of' + i).style.clipPath =
        'inset(0 ' + (100 - pos * 100).toFixed(1) + '% 0 0)';   // 裁右边，染色固定在轨道上
      $('op' + i).style.left = 'calc(' + (outHold[i] * 100).toFixed(1) + '% - 2px)';
      const d = db(pk);
      $('od' + i).textContent = isFinite(d) ? d.toFixed(1) + ' dB' : '-inf dB';
    }
  }
  drawRoll();       // MIDI 时间线（渲染位置居中，随传输推进）
  requestAnimationFrame(tick);
}

// ---------------- 加载遮罩 ----------------
const LOAD_STEPS = [
  ['devices', '枚举音频设备'],
  ['connect', '连接设备并启动输出'],
  ['vst', '加载 VST 音源'],
  ['midi', '接入 MIDI 输入'],
  ['echo', '加载 LLM 复述模型'],
];
// 可选步骤：失败不阻挡进入（比如用没装 torch 的 Python 启动 server）
const OPTIONAL_STEPS = new Set(['echo']);
function renderSteps() {
  $('steps').innerHTML = LOAD_STEPS.map(([id, txt]) =>
    `<div class="step" id="step-${id}"><span class="ico"></span>` +
    `<span class="txt">${txt}</span><span class="note"></span></div>`).join('');
}
function setStep(id, state, note) {
  const el = $('step-' + id);
  if (!el) return;
  el.className = 'step ' + (state || '');
  if (note !== undefined) el.querySelector('.note').textContent = note;
}
let finishTimer = 0;
function finishLoading() {
  document.body.classList.add('ready');
  clearTimeout(finishTimer);
  finishTimer = setTimeout(() => { $('loader').style.display = 'none'; }, 500);
}
// 重新进入加载态（断线重连时用）：步骤清空重来，进度照常显示
function showLoader() {
  clearTimeout(finishTimer);
  document.body.classList.remove('ready');
  $('loader').style.display = 'flex';
  renderSteps();
  $('load-warn').classList.remove('show');
  $('load-actions').classList.remove('show');
}
// 连上实时流之前一直盖着遮罩：先露出主界面、再被断线遮罩盖回去，画面会闪一下
let awaitingStream = false;
function holdUntilConnected() { awaitingStream = true; }
function revealIfConnected() {
  if (!awaitingStream) return;
  awaitingStream = false;
  finishLoading();
}
$('btn-enter').onclick = () => enterApp();        // 初始化没全绿时的确认按钮
$('btn-retry-load').onclick = () => reconnect();  // 重试 = 整条加载流程重跑

// ---------------- 启动 ----------------
// 阶段 1（并行）：只做只读枚举 —— 设备列表 / VST 列表 / MIDI 列表。
// 阶段 2（串行）：连接设备并启动输出。
//   /api/open 内部会先 close 旧驱动，而 close 会顺带卸载 VST、关掉 MIDI，
//   所以「加载音源 / 接入 MIDI」必须排在它后面，否则刚加载完就被踢掉
//   —— 这正是「加载全绿、进去却看到红字（音源未加载/MIDI 已释放）」的原因。
// 阶段 3（并行）：加载音源 + 接入 MIDI。
async function bootstrap() {
  renderSteps();
  $('octave').textContent = lsGet(LS.oct, '4');
  $('velocity').value = lsGet(LS.vel, '100');
  $('velocity-val').textContent = $('velocity').value;
  applyKeySize(lsGet(LS.size, '61'), true);   // 恢复上次琴键数量（内部会 buildKeyboard）

  // 用户期望的音源先就位：doConnect 切驱动后要靠它恢复音源
  wantVst = vstPref();

  // 初始状态：供后续判断是否已加载（避免重复装载）
  let st0 = null;
  try { st0 = await refreshState(); } catch (e) { /* 忽略，按未加载处理 */ }

  const trackA = (async () => {
    let st = null;
    try {
      setStep('devices', 'active');
      await refreshDevices();
      st = await refreshState();
      setStep('devices', 'done', st.driver && st.driver.name ? st.driver.name : '');
    } catch (e) {
      setStep('devices', 'warn', String(e));
    }
    try {
      if (st && (st.state === 'running' || st.state === 'open')) {
        // 引擎三态 closed/open/running。open = 驱动已开、流未启动（上次加载到
        // 一半就断线重试就是这种）：设备其实还开着，不能掉进 else 误报「未选择设备」
        setStep('connect', 'done',
          st.state === 'running' ? '已在运行'
            : (st.driver && st.driver.name ? '已连接 ' + st.driver.name : '已连接'));
      } else if (st && st.state === 'closed' && $('devices').value !== '') {
        setStep('connect', 'active');
        const ok = await doConnect();
        setStep('connect', ok ? 'done' : 'warn', ok ? '' : '连接失败');
      } else if (st) {
        setStep('connect', 'warn',
          $('devices').options.length ? '未选择设备' : '未发现 ASIO 设备');
      } else {
        setStep('connect', 'warn', '状态获取失败');
      }
    } catch (e) {
      setStep('connect', 'warn', String(e));
    }
  })();

  const trackB = (async () => {
    try {
      setStep('vst', 'active');
      await refreshVstList();
      if (st0 && st0.vst && st0.vst.name) setStep('vst', 'done', st0.vst.name);
    } catch (e) {
      setStep('vst', 'warn', String(e));
    }
  })();

  const trackC = (async () => {
    try {
      setStep('midi', 'active');
      await refreshMidiList();
    } catch (e) {
      setStep('midi', 'warn', String(e));
    }
  })();

  // LLM 复述模型：和设备/音源/MIDI 并行加载（服务端后台线程，不阻塞这一步）
  // 模型选择和其他选项一样记在 localStorage：有客户端偏好就直接装它，
  // 偏好失效（文件被删/契约不符/装不上）时清掉偏好、落回服务端默认
  const savedModel = lsGet(LS.model, '');
  const trackF = (async () => {
    setStep('echo', 'active');
    const waitReady = async (path, t0) => {
      while (performance.now() - t0 < 40000) {
        await new Promise(res => setTimeout(res, 400));
        const j = await get('/api/echo/state');
        const st = (j && j.state) || {};
        const m = st.model || {};
        if (st.service_ok && (!path || m.ckpt === path)) {
          setStep('echo', 'done', (m.device || 'cuda') + ' · ' +
            (m.load_sec ? m.load_sec + 's' : Math.round(performance.now() - t0) + 'ms'));
          return st;
        }
        if (m.error) { setStep('echo', 'warn', m.error); return null; }
        setStep('echo', 'active', ((performance.now() - t0) / 1000).toFixed(1) + 's');
      }
      setStep('echo', 'warn', '加载超时');
      return null;
    };
    try {
      const t0 = performance.now();
      if (savedModel) {
        const j0 = await get('/api/echo/state');
        const cur = (((j0 || {}).state || {}).model) || {};
        if (cur.ckpt !== savedModel) {
          const r = await post('/api/echo/model',
                               { action: 'load', path: savedModel });
          if (r && r.ok && (await waitReady(savedModel, t0))) return;
          // 只有被明确拒绝（文件没了/契约不符）才清偏好；装到一半失败先保留
          if (!(r && r.ok)) localStorage.removeItem(LS.model);
        } else if (await waitReady(savedModel, t0)) {
          return;                               // 已在用：等到就绪即可
        }
      }
      const r2 = await post('/api/echo/model', { action: 'load', warmup: true });
      if (!r2 || !r2.ok) throw new Error((r2 && r2.error) || '模型加载请求失败');
      await waitReady('', performance.now());
    } catch (e) {
      setStep('echo', 'warn', String((e && e.message) || e));
    }
  })();

  await Promise.all([trackA, trackB, trackC, trackF]);

  // 下拉框里的选择已校验过「插件是否还存在」
  wantVst = $('vstlist').value;

  // 阶段 3：设备已就绪，这时加载音源 / 接入 MIDI 才不会被 open 踢掉
  const trackD = (async () => {
    try {
      const st = await refreshState();
      if (st.vst && st.vst.name) {
        setStep('vst', 'done', st.vst.name);          // 已随设备连接一起加载
      } else if ($('vstlist').value) {
        const ok = await doVstLoad();
        setStep('vst', ok ? 'done' : 'warn', ok ? '' : '加载失败');
      } else {
        // 没选到音源就不该显示绿勾：那会让用户以为已加载
        setStep('vst', 'warn', '未选择音源');
      }
    } catch (e) {
      setStep('vst', 'warn', String(e));
    }
  })();

  const trackE = (async () => {
    try {
      // MIDI 绑定在会话+槽位上：新会话不会继承旧会话的设备，
      // 所以两路只要有可用设备就逐路重新接入（服务端按会话+槽位+索引幂等，
      // 不会重复开关；两路先后接入，中间的状态帧不会误清后一路的选择）
      let any = false, allOk = true;
      for (const { slot, sel } of MIDI_SLOTS) {
        if ($(sel).value === '') continue;
        any = true;
        if (!(await doMidiOpen(slot, true))) allOk = false;
      }
      if (!any) setStep('midi', 'warn', '未检测到 MIDI 输入设备');
      else setStep('midi', allOk ? 'done' : 'warn', allOk ? '' : '见下方状态栏');
    } catch (e) {
      setStep('midi', 'warn', String(e));
    }
  })();

  await Promise.all([trackD, trackE]);

  // 没全绿先确认才进入：设备/音源/MIDI 有失败时，进来也弹不了、看不见原因
  const bad = LOAD_STEPS.filter(([id]) => {
    if (OPTIONAL_STEPS.has(id)) return false;      // 复述模型加载失败不阻挡进入
    const el = $('step-' + id);
    return !el || !el.classList.contains('done');
  });
  if (bad.length) {
    const names = new Map(LOAD_STEPS);
    const msg = bad.map(([id]) => {
      const el = $('step-' + id);
      const note = el ? el.querySelector('.note').textContent : '';
      return (names.get(id) || id) + (note ? '（' + note + '）' : '');
    }).join('、');
    // 不用 confirm()/alert()：会阻塞渲染线程，遮罩动画和 SSE 都得等它
    $('load-warn').textContent = '未完成：' + msg;
    $('load-warn').classList.add('show');
    $('load-actions').classList.add('show');
    return;                      // 停在加载页，等用户拍板
  }
  enterApp();
}

// 有失败步骤时由用户拍板：「仍要进入」（界面照常连流）或「重试」（整条流程重跑）
async function enterApp() {
  $('load-actions').classList.remove('show');
  connectSSE();
  if (!ticking) { ticking = true; requestAnimationFrame(tick); }   // 只跑一个 rAF 循环
  if (!rollPollStarted) { rollPollStarted = true; rollLogPoll(); }  // 时间线数据轮询
  // 确认进入才开音频流（加载阶段只 open 不 start）：
  // 钢琴页只发声，不采集输入（capture=false 只创建输出缓冲）
  if (engineState !== 'running') {
    const s = await post('/api/start', { capture: false });
    if (!s.ok) cardErr('driver', '启动失败: ' + s.error);
    await refreshState();
  }
  holdUntilConnected();   // 连上实时流之前继续盖着遮罩（第一帧到了才露出界面）
  updateCards();          // 卡片状态灯反映当前实际状态，不自动补救
}

// 断线重连：重走一遍加载流程（不是刷新页面）——
// 收起断线遮罩 -> 回到加载遮罩(分步进度) -> 重新枚举/连接设备、装音源、接 MIDI、连 SSE。
async function reconnect() {
  if (netES) {
    try { netES.close(); } catch (e) { /* ignore */ }
    netES = null;
  }
  netDown = false;      // 允许重新判定
  srvSid = '';          // 新会话，重新认
  lastFrameAt = 0;
  // MIDI 判定标志复位：否则 applySnapshot 在重试的 stage1~3 之间拿到
  // 「服务端暂无 MIDI」的快照时（接入标记还是上一轮的）会把 midilist
  // 归位成空值，trackE 就误报「未检测到 MIDI 输入设备」——
  // F5 没这个问题正是因为新页面这些标志从空起跑
  midiOpenedSlots.clear();
  midiLostNotified = false;
  midiBusy = false;     // 上一轮若有挂死的切换，别让它继续挡快照刷新
  // 其余本页运行期状态一并归零（新页面 F5 时它们本来就全是初始值）
  streamStarted = false;
  latest = null;        // 旧电平帧：tick 在新帧到来前别拿旧值画条
  lastState = null;     // 旧快照：别再喂给看门狗/updateCards
  outHold = [0, 0]; outVel = [0, 0];   // 峰值标记归零，别冻结在断线前的位置
  // MIDI 时间线归零：新会话从零开始（引擎侧的按键日志仍在，重连后会再取到近况）
  rollRects.length = 0;
  rollPhrase.length = 0;
  rollEats.length = 0;
  rollOpen.clear();
  rollActive = false;
  rollNow = 0;
  rollPhraseStart = 0;
  rollSinceSeq = 0;
  rollLastEchoT = 0;
  rollLastUserT = 0;
  rollLastCommitT = 0;
  rollSaveQ.length = 0;
  rollResetRange();
  rollTip.classList.remove('show');
  $('roll-state').textContent = '弹一个音开始';
  resetCards();         // 卡片灯与错误文本复位（renderSteps 只重置了步骤）
  $('netmask').classList.remove('show');
  showLoader();
  try {
    await bootstrap();
  } catch (e) {
    console.warn('重连失败:', e);
    awaitingStream = false;      // 别等流了，直接把界面放出来（后面会用断线遮罩盖住）
    finishLoading();
    showNetMask('重连失败：' + e);
  }
}
// 页面关闭/刷新：通知服务端结束会话，立即回收该会话全部资源
// （sendBeacon 在卸载阶段仍能发出；服务端另有 TTL 兜底）
addEventListener('pagehide', () => {
  try { navigator.sendBeacon('/api/session/close', '{}'); } catch (e) { /* ignore */ }
});

// ---------------- 复述（echo）：我弹什么，模型弹什么 ----------------
// 状态卡「LLM 复述」：点击启动/停止（启动即自动模式：停手 0.7s 后复述一句），
// 双击立刻复述一次。服务端从引擎环形缓冲取音频 -> echo_service(8770, torch)
// -> MIDI 回来重弹；同时用按键日志算 gap（note F1 / 起音 F1 / 力度 / 时延）。
let echoOn = false;        // 本页认为复述是否开着（服务端为准，轮询会纠正）
let echoLastT = 0;

function echoNum(v, digits) {
  return (v === null || v === undefined || !isFinite(v)) ? '-' : Number(v).toFixed(digits);
}

// 把服务端状态画到卡片上（卡片灯：idle 灰 / busy 蓝 / ok 绿 / err 红）
function echoGapText(g) {
  if (!g) return '';
  const dt = (g.dt_ms === null || g.dt_ms === undefined)
    ? '-' : (echoNum(g.dt_ms, 0) + 'ms');
  let s = 'F1 ' + echoNum(g.f1, 2) + ' · 命中 ' + (g.matched || 0) + '/' +
          (g.gt_notes || 0) + ' · ' + dt + ' · 力度 ' + echoNum(g.vel_mae, 0);
  // off 侧指标：模型"该 off 不 off"只看这些——on 侧 F1 再好也可能是常亮不灭
  if (g.no_off) s += ' · 无off ' + g.no_off;
  if (g.off_f1 !== undefined && g.off_f1 !== null) {
    s += ' · off F1 ' + echoNum(g.off_f1, 2);
  }
  if (g.dur_mae_ms !== undefined && g.dur_mae_ms !== null) {
    s += ' · 时长 ' + echoNum(g.dur_mae_ms, 0) + 'ms';
  }
  return s;
}
// 在用模型的时间戳：ep24 · 10-21 09:42（ckpt 文件的 mtime，训练一更新就变）
function echoStamp(m) {
  const parts = [];
  if (m && m.epoch !== null && m.epoch !== undefined) parts.push('ep' + m.epoch);
  if (m && m.ckpt_time) {
    const d = new Date(m.ckpt_time * 1000);
    const p = n => String(n).padStart(2, '0');
    parts.push(p(d.getMonth() + 1) + '-' + p(d.getDate()) + ' ' +
               p(d.getHours()) + ':' + p(d.getMinutes()));
  }
  return parts.join(' · ');
}

function paintEchoCard(st, errText) {
  if (!st) return;
  const sub = $('i-echo-sub');
  const svc = st.service || {};
  const m = st.model || {};
  const g = (st.last && st.last.gap) || null;
  // 1) 模型正在加载（页面加载阶段也会走到这里，进度步骤里同步显示）
  if (svc.starting) {
    refreshCard('echo', 'busy', '模型加载中（首次约 3 秒）');
    $('i-echo').textContent = '加载中…';
    sub.textContent = m.ckpt || '';
    return;
  }
  // 2) 模型不可用（server 用没装 torch 的 Python 启动时会走这里）
  if (!st.service_ok) {
    refreshCard('echo', 'err', svc.error ||
      '模型未加载：server 需用 H:\\Python\\Python310\\python.exe 启动');
    $('i-echo').textContent = svc.error ? '模型出错' : '模型未加载';
    sub.textContent = svc.error ? '看服务端控制台' : '';
    return;
  }
  // 3) 模型就绪但复述没开（页面加载完就是这个状态）
  if (!st.enabled) {
    refreshCard('echo', 'idle', '模型已就绪，点击启动（启动后停手约 0.7s 自动复述）');
    $('i-echo').textContent = '就绪';
    const w = m.watch || {};
    sub.textContent = [(m.device || 'cuda'), echoStamp(m),
                       (w.error ? '换模型失败(用旧模型)' : ''), '点击启动']
      .filter(Boolean).join(' · ');
    return;
  }
  if (st.busy) {
    refreshCard('echo', 'busy', '推理中');
    $('i-echo').textContent = '推理中…';
    return;
  }
  if (errText || st.error) {
    refreshCard('echo', 'err', errText || st.error);
    $('i-echo').textContent = '出错';
    return;
  }
  if (g && st.last) {
    refreshCard('echo', 'ok', '已复述：' + (st.last.n_events || 0) + ' 个事件，推理 ' +
      echoNum(st.last.infer_ms, 0) + 'ms，往返 ' + echoNum(st.last.roundtrip_ms, 0) +
      'ms，预测 ' + (g.pred_notes || 0) + ' 个音（真 ' + (g.gt_notes || 0) + '）');
  } else {
    refreshCard('echo', 'ok', st.auto ? '已启动（自动复述）：等你弹…' : '已启动：等你弹…');
  }
  $('i-echo').textContent = st.auto ? '自动' : '手动';
  sub.textContent = [g ? echoGapText(g) : '等你弹…', echoStamp(m)]
    .filter(Boolean).join(' · ');
}

async function echoSet(on) {
  const body = { enabled: on, auto: on, seconds: +$('echo-sec').value };
  const j = await post('/api/echo/config', body);
  echoOn = !!(j && j.ok && j.state && j.state.enabled);
  paintEchoCard(j && j.state);
  rollPrediction(j && j.state);   // 万一这一帧带着没见过的预测批（幂等去重）
  if (!echoOn) $('i-echo').textContent = '未启动';
  return j;
}

async function echoTriggerOnce() {
  refreshCard('echo', 'busy', '推理中');
  $('i-echo').textContent = '推理中…';
  try {
    const r = await post('/api/echo/trigger', {});
    if (r && r.ok) {
      echoLastT = r.t;
      rollPrediction({ last: r });   // 手动复述：响应里直接带预测批，立即画到右侧
      $('i-echo').textContent = '自动';
      $('i-echo-sub').textContent = echoGapText(r.gap);
      refreshCard('echo', 'ok', '已复述：' + (r.n_events || 0) + ' 个事件，推理 ' +
        echoNum(r.infer_ms, 0) + 'ms');
    } else {
      refreshCard('echo', 'err', (r && r.error) || '复述失败');
      $('i-echo').textContent = '出错';
    }
  } catch (e) {
    refreshCard('echo', 'err', '请求失败: ' + e);
  }
}

$('echo-sec').onchange = () => {
  rollUpdateRight();     // 时间线右侧窗口 = REC窗 + 0.5s 余量（整段预测一屏可见）
  if (echoOn) echoSet(true);
};
$('echo-go').onclick = () => echoTriggerOnce();

// ---------------- 模型选择 overlay ----------------
const MV = { list: [], sort: 'mtime', desc: true, cur: '', tab: 'ok' };

function mvTime(t) {
  const d = new Date(t * 1000);
  const p = n => String(n).padStart(2, '0');
  return p(d.getMonth() + 1) + '-' + p(d.getDate()) + ' ' +
         p(d.getHours()) + ':' + p(d.getMinutes());
}

function mvMetrics(m) {
  const v = m.val || {};
  if (v.mae_db !== undefined && v.mae_db !== null) {
    return 'MAE ' + Number(v.mae_db).toFixed(2) + ' dB';
  }
  const parts = [];
  if (v.note_best_f1 !== undefined) parts.push('note ' + Number(v.note_best_f1).toFixed(3));
  if (v.onset_best_f1 !== undefined) parts.push('onset ' + Number(v.onset_best_f1).toFixed(3));
  if (v.pedal_best_f1 !== undefined) parts.push('pedal ' + Number(v.pedal_best_f1).toFixed(3));
  if (v.vel_mae !== undefined) parts.push('vel ' + Number(v.vel_mae).toFixed(1));
  if (v.cond_dep !== undefined && v.cond_dep !== null) parts.push('Δcond ' + Number(v.cond_dep).toFixed(3));
  return parts.join(' · ');
}

function mvRender() {
  const q = ($('mv-q').value || '').trim().toLowerCase();
  const okAll = MV.list.filter(m => (m.compat || {}).ok);
  $('mv-n-ok').textContent = okAll.length;
  $('mv-n-all').textContent = MV.list.length;
  document.querySelectorAll('.mv-tabs .tab').forEach(b => {
    b.classList.toggle('on', b.dataset.tab === MV.tab);
  });
  let rows = (MV.tab === 'all') ? MV.list.slice() : okAll.slice();
  rows = rows.filter(m => !q ||
    (m.path + ' ' + m.stage + ' ' + ((m.args && m.args.tag) || '')).toLowerCase().includes(q));
  const key = MV.sort;
  const val = m => key === 'size' ? m.size_mb : m[key];
  rows.sort((a, b) => {
    const va = val(a), vb = val(b);
    if (va === null || va === undefined) return 1;
    if (vb === null || vb === undefined) return -1;
    if (typeof va === 'string') return MV.desc ? String(vb).localeCompare(va) : String(va).localeCompare(vb);
    return MV.desc ? vb - va : va - vb;
  });
  $('mv-tbody').innerHTML = rows.map(m => {
    const p = m.params ? (m.params / 1e6).toFixed(2) + 'M' : '-';
    const c = m.compat || {};
    const usable = (c.ok !== false) && !m.error;
    const reason = m.error || (c.errors && c.errors.length ? c.errors[0] : '');
    const metric = !usable
      ? '<span class="mv-bad" title="' + ((c.errors || []).join('&#10;') || reason) + '">不可用：' + (reason || '未知原因').slice(0, 42) + '</span>'
      : (mvMetrics(m) || '-');
    const cls = ['current', usable ? '' : 'bad'].filter(Boolean).join(' ');
    const warn = (c.warnings && c.warnings.length)
      ? '<span title="' + c.warnings.join('&#10;') + '"> ⚠</span>' : '';
    return '<tr data-path="' + m.path + '" data-ok="' + (usable ? '1' : '0') + '"' +
      (cls ? ' class="' + cls + '"' : '') + '>' +
      '<td>' + mvTime(m.mtime) + '</td>' +
      '<td><span class="' + (usable ? 'mv-ok' : 'mv-no') + '">●</span> ' + m.stage + warn + '</td>' +
      '<td>' + (m.epoch === null || m.epoch === undefined ? '-' : m.epoch) + '</td>' +
      '<td>' + p + '</td>' +
      '<td class="mv-metric">' + metric + '</td>' +
      '<td>' + m.size_mb + 'MB</td>' +
      '<td class="mv-path" title="' + m.path + '">' + m.path + '</td></tr>';
  }).join('') || '<tr><td colspan="7" style="color:var(--dim);padding:14px">' +
    (MV.tab === 'ok' ? '没有可用模型——切到「全部」看不可用的原因'
                     : '没有匹配的模型') + '</td></tr>';
  document.querySelectorAll('#models-ov th[data-sort]').forEach(th => {
    let ar = th.querySelector('.ar');
    if (!ar) { ar = document.createElement('span'); ar.className = 'ar'; th.appendChild(ar); }
    ar.textContent = (th.dataset.sort === MV.sort) ? (MV.desc ? '▼' : '▲') : '';
  });
  const c = MV.list.find(m => m.current);
  $('mv-cur').textContent = c
    ? ('当前：' + c.path + (c.epoch === null || c.epoch === undefined ? '' : ' (ep' + c.epoch + ')'))
    : '当前：-';
}

async function mvLoad(force) {
  $('mv-msg').textContent = '读取中…';
  try {
    const j = await get('/api/models' + (force ? '?refresh=1' : ''));
    MV.list = (j && j.models) || [];
    MV.cur = (j && j.current) || '';
    $('mv-msg').textContent = (j && j.ok === false)
      ? ('失败: ' + (j.error || '')) : (MV.list.length + ' 个模型');
    mvRender();
  } catch (e) {
    $('mv-msg').textContent = '读取失败: ' + e;
  }
}

async function mvPick(path) {
  $('mv-msg').textContent = '切换中…';
  const r = await post('/api/echo/model', { path });
  if (!r || !r.ok) { $('mv-msg').textContent = '失败: ' + ((r && r.error) || ''); return; }
  $('mv-msg').textContent = '加载中…';
  const t0 = Date.now();
  while (Date.now() - t0 < 40000) {
    await new Promise(res => setTimeout(res, 400));
    const j = await get('/api/echo/state');
    const st = (j && j.state) || {};
    const m = st.model || {};
    if (m.ready && m.ckpt === path) {
      localStorage.setItem(LS.model, path);   // 记住选择，刷新/重开页面自动恢复
      $('mv-msg').textContent = '已切换';
      paintEchoCard(st);
      MV.list.forEach(x => { x.current = (x.path === path); });
      mvRender();
      setTimeout(() => $('models-ov').classList.remove('show'), 500);
      return;
    }
    if (m.error) { $('mv-msg').textContent = '失败: ' + m.error; return; }
  }
  $('mv-msg').textContent = '超时（模型可能还在加载）';
}

$('echo-models').onclick = () => {
  MV.tab = 'ok';                 // 每次打开默认只看可用的
  $('models-ov').classList.add('show');
  mvLoad(false);
};
$('mv-close').onclick = () => $('models-ov').classList.remove('show');
$('mv-refresh').onclick = () => mvLoad(true);
$('mv-q').oninput = () => mvRender();
$('mv-tbody').onclick = (e) => {
  const tr = e.target.closest('tr[data-path]');
  if (!tr) return;
  if (tr.dataset.ok === '0') {                 // 契约校验没过：拒绝切换，给出原因
    const m = MV.list.find(x => x.path === tr.dataset.path);
    const c = (m && m.compat) || {};
    $('mv-msg').textContent = '不可用：' + ((c.errors || [])[0] || m.error || '未知');
    return;
  }
  mvPick(tr.dataset.path);
};
document.querySelectorAll('#models-ov th[data-sort]').forEach(th => {
  th.onclick = () => {
    const k = th.dataset.sort;
    if (MV.sort === k) MV.desc = !MV.desc;
    else { MV.sort = k; MV.desc = true; }
    mvRender();
  };
});
document.querySelectorAll('.mv-tabs .tab').forEach(b => {
  b.onclick = () => { MV.tab = b.dataset.tab; mvRender(); };
});
$('models-ov').addEventListener('click', (e) => {
  if (e.target.id === 'models-ov') $('models-ov').classList.remove('show');
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') $('models-ov').classList.remove('show');
});
$('echo-stop').onclick = async () => {
  try { await post('/api/echo/panic', {}); refreshCard('echo', 'ok', '已停止发声'); }
  catch (e) { refreshCard('echo', 'err', '停止失败: ' + e); }
};
// 轮询服务端状态把结果画到卡片上（模型状态也在里面：加载中/就绪/出错）
// 一直轮询：加载阶段模型是后台加载的，卡片要能跟着变；服务端在进程内，开销可忽略
async function echoTick() {
  try {
    // 复述开着时轮询提到 150ms：模型预测（last.events）要尽快画到时间线右侧，
    // 晚了预测就已经在播了。since_t 让服务端不重复传已经看过的那一批。
    const j = await get('/api/echo/state' + (echoOn ? '?since_t=' + rollLastEchoT : ''));
    if (j && j.ok && j.state) {
      const st = j.state;
      echoOn = !!st.enabled;
      // 复述是否 auto + 触发参数：预料REC区（提前画的那半格）用
      rollEchoAuto = !!(st.enabled && st.auto);
      if (st.cfg) {
        if (st.cfg.auto_gap) rollAutoGapMs = st.cfg.auto_gap * 1000;
        if (st.cfg.cooldown) rollCooldownMs = st.cfg.cooldown * 1000;
      }
      paintEchoCard(st);
      rollPrediction(st);
      if (st.last && st.last.t !== echoLastT) echoLastT = st.last.t;
    }
  } catch (e) { /* 断线时忽略 */ }
  setTimeout(echoTick, echoOn ? 150 : 700);
}
echoTick();

bootstrap();
