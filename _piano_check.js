
const $ = id => document.getElementById(id);
const LS = { dev: 'piano_dev', vst: 'piano_vst', oct: 'piano_octave',
             vel: 'piano_velocity', prog: 'piano_prog_', midi: 'piano_midi',
             midiname: 'piano_midi_name', size: 'piano_keysize',
             midi2: 'piano_midi2', midi2name: 'piano_midi2_name' };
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

// ---------------- 发音 ----------------
const noteAt = new Map();   // note -> 本地按下时刻（等服务器回声期间防抖）

async function press(note, source) {
  note = Math.max(0, Math.min(127, note));
  if (netDown) return;            // 断流遮罩挂着：先重连，别往死连接里塞请求
  if (activeNotes.has(note)) return;
  activeNotes.add(note);
  noteAt.set(note, performance.now());
  applyActive();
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
  // 弹奏反馈就是琴键高亮，息音不再额外提示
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
  requestAnimationFrame(tick);
}

// ---------------- 加载遮罩 ----------------
const LOAD_STEPS = [
  ['devices', '枚举音频设备'],
  ['connect', '连接设备并启动输出'],
  ['vst', '加载 VST 音源'],
  ['midi', '接入 MIDI 输入'],
];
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

  await Promise.all([trackA, trackB, trackC]);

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
  return 'F1 ' + echoNum(g.f1, 2) + ' · 命中 ' + (g.matched || 0) + '/' +
         (g.gt_notes || 0) + ' · ' + dt + ' · 力度 ' + echoNum(g.vel_mae, 0);
}
function paintEchoCard(st, errText) {
  if (!st) return;
  const sub = $('i-echo-sub');
  const g = (st.last && st.last.gap) || null;
  if (!st.enabled) {
    refreshCard('echo', 'idle', '未启动：点击启动（启动后停手约 0.7s 自动复述）');
    $('i-echo').textContent = '未启动';
    sub.textContent = '';
    return;
  }
  if (!st.service_ok) {
    refreshCard('echo', 'err', '推理服务未启动：echo_service.py --port 8770');
    $('i-echo').textContent = '服务离线';
    sub.textContent = '';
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
  sub.textContent = g ? echoGapText(g) : '等你弹…';
}

async function echoSet(on) {
  const body = { enabled: on, auto: on, seconds: +$('echo-sec').value };
  const j = await post('/api/echo/config', body);
  echoOn = !!(j && j.ok && j.state && j.state.enabled);
  paintEchoCard(j && j.state);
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
      const g = r.gap || {};
      $('i-echo').textContent = '自动';
      $('i-echo-sub').textContent = 'F1 ' + echoNum(g.f1, 2) + ' · 命中 ' +
        (g.matched || 0) + '/' + (g.gt_notes || 0) + ' · ' +
        ((g.dt_ms === null || g.dt_ms === undefined) ? '-' : echoNum(g.dt_ms, 0) + 'ms') +
        ' · 力度 ' + echoNum(g.vel_mae, 0);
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

$('echo-sec').onchange = () => { if (echoOn) echoSet(true); };
$('echo-go').onclick = () => echoTriggerOnce();
$('echo-stop').onclick = async () => {
  try { await post('/api/echo/panic', {}); refreshCard('echo', 'ok', '已停止发声'); }
  catch (e) { refreshCard('echo', 'err', '停止失败: ' + e); }
};
// 自动模式下服务端自己触发，这里轮询把结果画到卡片上
async function echoTick() {
  try {
    if (echoOn) {
      const j = await get('/api/echo/state');
      if (j && j.ok && j.state) {
        const st = j.state;
        paintEchoCard(st);
        if (st.last && st.last.t !== echoLastT) echoLastT = st.last.t;
      }
    }
  } catch (e) { /* 断线时忽略 */ }
  setTimeout(echoTick, 700);
}
echoTick();

bootstrap();
