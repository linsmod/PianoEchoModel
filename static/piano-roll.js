// piano-roll.js
// RollRenderer：MIDI 时间线（#roll 画布）绘制的面向对象封装。
//
// 设计要点：
//  - 把原 drawRoll 里「画」的部分（含图例对应的 5 块 + 背景/网格/播放头）收进类，
//    数据层（rollRects / rollPreds / rollListen 以及状态机 rollTouch/rollUpdate/...）
//    仍留在 piano.html 的全局作用域，每帧以 state 快照注入，保持最小耦合。
//  - 时间→像素映射与渲染位置（now）统一在实例上只算一次（x() / rowH / noteEnd /
//    noteBox），消除原 drawRoll 中散落各处的 g.x(...) / rollEnd(...) / rollBox(...) 重复计算。
//  - 图例对应的 5 个 section 各自独立成方法：
//      _drawNotes      → WebUI（蓝）+ MIDI 设备（绿）
//      _drawBatches    → 模型输出（每批一色）
//      _drawListen     → 模型REC + 停手判定
//
// 用法（piano.html）：
//   <script src="piano-roll.js"></script>
//   const rollRenderer = new RollRenderer(rollCv, { noteName });
//   ...
//   function drawRoll() {
//     ... // 算 now、推进状态机
//     rollRenderer.draw({ now, lo, hi, rightMs, nowFrac,
//                         echoOn, listenMs, autoGapMs, listen, preds, rects });
//   }
//   // 悬停命中：rollRenderer.hit(mx, my, now)

class RollRenderer {
  constructor(canvas, opts = {}) {
    this.cv = canvas;
    this.ctx = canvas.getContext('2d');
    this.w = 0;
    this.h = 0;
    // 视图参数（每帧由外部状态同步）
    this.lo = 36;
    this.hi = 96;
    this.rightMs = 5500;
    this.nowFrac = 0.5;          // 渲染位置在画布上的占比（0.5=居中）
    this.now = 0;                // 当前渲染位置（墙钟 ms）
    // 每帧配置（由 draw 注入）
    this.echoOn = false;
    this.listenMs = 5000;
    this.autoGapMs = 700;
    // 命中检测用的音符引用（draw 时同步，hit 时复用）
    this.rects = [];
    this.noteName = opts.noteName || (n => 'C' + (n % 12));
  }

  // 设备像素比适配 + 尺寸缓存（由 rollResize 调用）
  resize() {
    const rect = this.cv.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    this.w = Math.max(1, Math.round(rect.width));
    this.h = Math.max(1, Math.round(rect.height));
    this.cv.width = Math.round(this.w * dpr);
    this.cv.height = Math.round(this.h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  // 时间→像素：整屏同一比例尺，渲染位置固定在 nowFrac 处（只算一次）
  x(t) {
    return this.w * this.nowFrac + (t - this.now) * (this.w / (2 * this.rightMs));
  }
  get rowH() {
    return this.h / (this.hi - this.lo + 1);
  }

  // 音符右端时刻（替代原 rollEnd）
  noteEnd(r) {
    if (r.t1 !== null) return r.t1;
    if (r.state !== 'live') return r.t0 + 400;
    return this.now;             // 正在按的音：右端抵着渲染位置
  }
  // 音符像素矩形（替代原 rollBox）
  noteBox(r) {
    const end = this.noteEnd(r);
    return {
      x0: this.x(r.t0),
      x1: this.x(end),
      y: (this.hi - r.note) * this.rowH,
      h: Math.max(1.6, this.rowH - Math.min(1.2, this.rowH * 0.3)),
    };
  }

  // 一帧主入口：state 为绘制所需的外部状态快照
  draw(state) {
    this.now = state.now;
    this.lo = state.lo;
    this.hi = state.hi;
    this.rightMs = state.rightMs;
    this.nowFrac = state.nowFrac;
    this.echoOn = state.echoOn;
    this.listenMs = state.listenMs;
    this.autoGapMs = state.autoGapMs;
    this.rects = state.rects || [];
    if (!this.w || !this.h) return;
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.w, this.h);
    this._drawPitchRows();
    this._drawPredictionBg();
    this._drawGrid();
    this._drawListen(state.listen);              // 图例: 模型REC + 停手判定
    this._drawBatches(state.preds);              // 图例: 模型输出（每批一色）
    this._drawTimeScale();
    this._drawNoteNames();
    this._drawNotes(this.rects);                 // 图例: WebUI + MIDI 设备
    this._drawPlayhead();
  }

  _drawPitchRows() {
    const ctx = this.ctx;
    for (let n = this.lo; n <= this.hi; n++) {
      const pc = n % 12;
      if (pc === 1 || pc === 3 || pc === 6 || pc === 8 || pc === 10) ctx.fillStyle = 'rgba(255,255,255,.030)';
      else if (pc === 0) ctx.fillStyle = 'rgba(255,255,255,.055)';
      else continue;
      ctx.fillRect(0, (this.hi - n) * this.rowH, this.w, this.rowH);
    }
  }

  _drawPredictionBg() {
    const ctx = this.ctx;
    ctx.fillStyle = 'rgba(255,170,60,.035)';
    ctx.fillRect(this.w / 2, 0, this.w / 2, this.h);
  }

  _drawGrid() {
    const ctx = this.ctx;
    ctx.strokeStyle = 'rgba(255,255,255,.07)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let k = 1; k * 1000 <= this.rightMs; k++) {
      let x = Math.round(this.x(this.now - k * 1000)) + .5;
      ctx.moveTo(x, 0); ctx.lineTo(x, this.h);
      x = Math.round(this.x(this.now + k * 1000)) + .5;
      ctx.moveTo(x, 0); ctx.lineTo(x, this.h);
    }
    ctx.stroke();
  }

  // 图例: 输入(实际弹奏) + 模型REC + 停手判定
  //  INPUT 区：这次实际弹奏的音符占用宽度（含按住没抬起的开放音符）——无填充、只虚线。
  //  REC  区：最大 seconds 窗口，从 INPUT 右端切出（必在 INPUT 内部）——虚线 + 淡填充。
  //           实际弹不够 seconds 时 REC 就只等于已弹那段，不再画一整段空 REC。
  //  停手判定区：REC 区右边紧挨着的安静段（不填色、只虚线）。
  _drawListen(L) {
    if (!L || L.t1 <= 0) return;                  // 还没有任何音符：不画
    const ctx = this.ctx;
    const now = this.now;
    const held = L.nOpen > 0;                     // 还有音按着（开放音符）：仍在响
    const inR = held ? now : L.t1;                // INPUT 右缘 = 实际弹奏占用宽度（开放音符抵到走带）
    if (inR <= L.t0) return;
    if (inR < now - this.rightMs - 300 || L.t0 > now + this.rightMs + 300) return;
    const rgb = this.echoOn ? '255,170,60' : '140,146,158';   // 复述关着：灰，仅标记
    // ---- INPUT 区：实际弹奏的音符占用宽度（含开放音符）——无填充、只虚线 ----
    {
      const x0 = Math.max(0, this.x(L.t0));
      const x1 = Math.min(this.w, this.x(inR));
      if (x1 - x0 >= 1) {
        ctx.strokeStyle = 'rgba(' + rgb + ',' + (held ? .35 : .55) + ')';
        ctx.lineWidth = 1;
        ctx.setLineDash([2, 3]);
        ctx.strokeRect(x0 + .5, .5, x1 - x0 - 1, this.h - 1);
        ctx.setLineDash([]);
      }
    }
    // ---- REC 区：最大 seconds 窗口，从 INPUT 右端切出（在 INPUT 内部）----
    const recR = inR;
    const recL = Math.max(L.t0, recR - (this.listenMs || 0));
    {
      const x0 = Math.max(0, this.x(recL));
      const x1 = Math.min(this.w, this.x(recR));
      if (x1 - x0 >= 1) {
        ctx.fillStyle = 'rgba(' + rgb + ',' + (this.echoOn ? .17 : .13) + ')';
        ctx.fillRect(x0, 0, x1 - x0, this.h);
        ctx.strokeStyle = 'rgba(' + rgb + ',' + (held ? .35 : .55) + ')';
        ctx.lineWidth = 1;
        ctx.setLineDash(held ? [3, 3] : [4, 3]);
        ctx.strokeRect(x0 + .5, .5, x1 - x0 - 1, this.h - 1);
        ctx.setLineDash([]);
      }
    }
    // ---- 停手判定区：REC 区右边紧挨着的安静段（不填色、只虚线）----
    // 还有按着的音（held）时不画——手没停；全部松开后从最后一个音起向右生长，
    // 长满 auto_gap 即冻结（与服务端触发同口径）；冻结后右缘钉在提交点。
    if (!held) {
      const s0 = Math.max(L.t1, L.t0);
      const s1 = L.live ? Math.max(now, s0) : (L.submitT || s0 + this.autoGapMs);
      const sx0 = Math.max(0, this.x(s0));
      const sx1 = Math.min(this.w, this.x(s1));
      if (sx1 - sx0 >= 1) {
        ctx.strokeStyle = 'rgba(' + rgb + ',' + (L.live ? .35 : .55) + ')';
        ctx.lineWidth = 1;
        ctx.setLineDash(L.live ? [3, 3] : [4, 3]);
        ctx.strokeRect(sx0 + .5, .5, sx1 - sx0 - 1, this.h - 1);
        ctx.setLineDash([]);
      }
    }
  }

  // 图例: 模型输出（每批一份，时刻由后端定死）
  _drawBatches(preds) {
    if (!preds) return;
    const ctx = this.ctx;
    for (const b of preds) {
      const PR = b.rgb;
      let bx0 = Infinity, bx1 = -Infinity;      // 整批时间范围（区域框用）
      for (const r of b.notes) {
        const noOff = r.t1 === null;            // 模型没预测止音：画红（同实心样式）
        const rgb = noOff ? '255,70,70' : PR;
        const end = noOff ? r.t0 + 400 : r.t1;
        if (end < this.now - this.rightMs - 300 || r.t0 > this.now + this.rightMs + 300) continue;
        const x0 = Math.max(0, this.x(r.t0));
        const x1 = Math.min(this.w, this.x(end));
        if (x1 - x0 < 0.8) continue;
        const vel = (r.vel || 100) / 127;
        const y = (this.hi - r.note) * this.rowH;
        const h = Math.max(1.6, this.rowH - Math.min(1.2, this.rowH * 0.3));
        ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(x0, y, x1 - x0, h, Math.min(2, h / 2));
        else ctx.rect(x0, y, x1 - x0, h);
        ctx.fillStyle = 'rgba(' + rgb + ',' + (0.34 + 0.36 * vel).toFixed(3) + ')';
        ctx.fill();
        bx0 = Math.min(bx0, this.x(r.t0));
        bx1 = Math.max(bx1, this.x(end));
      }
      if (bx1 > bx0) {                          // 整批区域框（REC框同款样式）
        const x0 = Math.max(0, bx0), x1 = Math.min(this.w, bx1);
        if (x1 - x0 >= 1) {
          ctx.fillStyle = 'rgba(' + PR + ',.06)';
          ctx.fillRect(x0, 0, x1 - x0, this.h);
          ctx.strokeStyle = 'rgba(' + PR + ',.5)';
          ctx.lineWidth = 1;
          ctx.setLineDash([4, 3]);
          ctx.strokeRect(x0 + .5, .5, x1 - x0 - 1, this.h - 1);
          ctx.setLineDash([]);
        }
      }
    }
  }

  _drawTimeScale() {
    const ctx = this.ctx;
    ctx.font = '9px "Segoe UI", sans-serif';
    ctx.fillStyle = 'rgba(255,255,255,.30)';
    ctx.textBaseline = 'alphabetic';
    for (let k = 1; k * 1000 <= this.rightMs; k++) {
      ctx.textAlign = 'left';
      ctx.fillText('-' + k + 's', this.x(this.now - k * 1000) + 2, this.h - 3);
    }
    const step = this.rightMs > 5500 ? 2 : 1;
    for (let k = step; k * 1000 <= this.rightMs; k += step) {
      ctx.textAlign = 'right';
      ctx.fillText('+' + k + 's', this.x(this.now + k * 1000) - 2, this.h - 3);
    }
  }

  _drawNoteNames() {
    if (this.rowH < 9) return;
    const ctx = this.ctx;
    ctx.fillStyle = 'rgba(255,255,255,.35)';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    for (let n = this.lo; n <= this.hi; n++) {
      if (n % 12 !== 0) continue;
      ctx.fillText(this.noteName(n), 3, (this.hi - n) * this.rowH + this.rowH / 2);
    }
    ctx.textBaseline = 'alphabetic';
  }

  // 图例: WebUI（蓝）+ MIDI 设备（绿）；其余来源走橙色兜底
  _drawNotes(rects) {
    const ctx = this.ctx;
    for (const r of rects) {
      const end = this.noteEnd(r);
      if (end < this.now - this.rightMs - 300 || r.t0 > this.now + this.rightMs + 300) continue;
      const b = this.noteBox(r);
      const cx0 = Math.max(0, b.x0), cx1 = Math.min(this.w, b.x1);
      if (cx1 - cx0 < 0.8) continue;
      const vel = (r.vel || 100) / 127;
      let fill;
      if (r.src === 'local') fill = 'rgba(79,140,255,' + (0.40 + 0.45 * vel).toFixed(3) + ')';
      else if (r.src === 'midi') fill = 'rgba(62,207,142,' + (0.40 + 0.40 * vel).toFixed(3) + ')';
      else fill = 'rgba(255,170,60,' + (0.45 + 0.45 * vel).toFixed(3) + ')';
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(cx0, b.y, cx1 - cx0, b.h, Math.min(2, b.h / 2));
      else ctx.rect(cx0, b.y, cx1 - cx0, b.h);
      ctx.fillStyle = fill;
      ctx.fill();
      if (r.state === 'live' && r.t1 === null) {    // 在响：在"已发声到 now"处画亮帽
        const cxn = Math.min(this.w, this.x(this.now));
        if (cxn >= cx0 - 0.5) {
          ctx.fillStyle = 'rgba(255,255,255,.85)';
          ctx.fillRect(cxn - 1.5, b.y, 1.5, b.h);
        }
      }
    }
  }

  // 渲染位置（now）：居中亮线 + 两侧渐隐
  _drawPlayhead() {
    const ctx = this.ctx;
    const cx = this.x(this.now);
    const glow = ctx.createLinearGradient(cx - 18, 0, cx + 18, 0);
    glow.addColorStop(0, 'rgba(120,170,255,0)');
    glow.addColorStop(.5, 'rgba(120,170,255,.14)');
    glow.addColorStop(1, 'rgba(120,170,255,0)');
    ctx.fillStyle = glow;
    ctx.fillRect(cx - 18, 0, 36, this.h);
    ctx.fillStyle = 'rgba(255,255,255,.92)';
    ctx.fillRect(cx - .75, 0, 1.5, this.h);
  }

  // 悬停命中检测（替代原 rollHit）：复用实例几何与最近一帧的音符
  hit(mx, my, now) {
    this.now = now;
    for (let i = this.rects.length - 1; i >= 0; i--) {
      const r = this.rects[i];
      if (this.noteEnd(r) < now - this.rightMs || r.t0 > now + this.rightMs) continue;
      const b = this.noteBox(r);
      if (mx >= b.x0 && mx <= b.x1 && my >= b.y && my <= b.y + b.h) return r;
    }
    return null;
  }
}

// 经典 <script> 引入：保证后续脚本能直接用到 RollRenderer
if (typeof window !== 'undefined') window.RollRenderer = RollRenderer;
