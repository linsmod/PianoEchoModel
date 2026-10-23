# -*- coding: utf-8 -*-
"""
vst_render.py -- 用 vst_host 离线渲染 MIDI 事件为 WAV（二阶段测试数据目标音色）

为什么需要这个模块：训练目标音频必须是「真实 VST 渲染」，不是加性合成（见 README.md
第 6-9 行：MIDI + vst渲染 + 环境录音 = 测试数据）。加性合成出的是平顶假音色，
会让模型学错目标。这里复用一阶段的 vst_host.VSTPlugin，走 processReplacing 离线
渲染（不需要 ASIO/音频硬件）。

两种用法：
  1) render_midi(...)          一次性：每调用一次就 load/unload 一个插件实例。
                               适合零散调用，单文件要多付 ~2.5s 的插件初始化。
  2) VSTRenderer(...)          常驻：load 一次跑完所有任务才 unload。
                               渲染前可 flush（all-sound-off + 静音块）避免上一段
                               的混响尾巴/挂音污染下一段。
                               gen_chord_dataset 的每个 worker 进程绑一个这样的实例。

用法：
  from vst_render import render_midi, VSTRenderer
  wav = render_midi(midi_events, sr=48000, block=512)
  r = VSTRenderer(); r.load()
  for evs in tasks: wav = r.render(evs)
  r.close()

自测（对比 常驻 vs 全新实例 的渲染一致性 + 耗时）：
  python vst_render.py --selftest
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from vst_host import VSTPlugin, enumerate_vst_plugins

SR = 48000
BLOCK = 512

# ------------------------------------------------------------------
# 全局增益标定（固定 gain，替代「逐段按峰值归一化」）
# ------------------------------------------------------------------
# 标定值放在独立配置模块 gain_config.py（由 calib_gain.py 生成/更新），
# 这里只 import —— 标定值不写死在渲染代码里。
# 为什么不用逐段归一化：钢琴 VST 的 raw 峰值横跨 ~38dB（实测：弱音
# 0.0034 / 中音 vel100 0.089 / 强音 0.278 / 三和弦 0.295）。按峰值归一化
# 会把这些差异全抹平——每段都变成 0.9，「力度」这个标签在音量上就没了
# （只剩音色里那点暗示）。固定增益：所有片段乘同一个 g——片段内部的相对
# 电平（力度、片段间的相对响度）全部保留，同时给出与数据集内容无关的
# 外部尺度（跨数据集可比、可混训）。
_WARNED_NO_CALIB = [False]


def default_gain():
    """当前生效的固定增益（来自 gain_config.json；没标定则 1.0 + 提醒）。"""
    try:
        import gain_config
    except ImportError:
        if not _WARNED_NO_CALIB[0]:
            _WARNED_NO_CALIB[0] = True
            print("[vst_render] 警告：找不到 gain_config.py —— 渲染用 gain=1.0"
                  "（不缩放）。跑 python gain_config.py --calibrate 生成标定。",
                  file=sys.stderr, flush=True)
        return 1.0
    if not gain_config.CALIBRATED and not _WARNED_NO_CALIB[0]:
        _WARNED_NO_CALIB[0] = True
        print("[vst_render] 警告：gain 尚未标定（gain=1.0，不缩放）。"
              "跑 python gain_config.py --calibrate 生成标定。",
              file=sys.stderr, flush=True)
    return float(gain_config.GAIN)


def _default_piano_vst():
    """挑一个钢琴音源：优先 Pianoteq，否则取枚举到的第一个。"""
    ps = enumerate_vst_plugins()
    if not ps:
        raise RuntimeError("没枚举到任何 VST（检查注册表 VSTPluginsPath）")
    for p in ps:
        if "pianoteq" in p["name"].lower():
            return p["path"]
    return ps[0]["path"]


def _render_loop(vst, evs, sr, block, tail_s, gain, n_out=1):
    """把已按时间排序的 midi_events 逐块送进已 start 的插件，返回 mono 波形。

    **不做逐段峰值归一化**：只乘一个固定增益 g（gain_config.GAIN，由一次
    raw 渲染实测的 REF_PEAK 定标）→ 力度与片段间的相对电平全部保留。
    gain=None 用全局标定；gain<=0 视为 1.0（原样不缩放——注意 gain=0 会把
    音频变成全零，不能拿 0 表示"不缩放"）。
    clip 只兜浮点毛刺，不是超纲输入的处理手段。
    """
    ne = len(evs)
    last = evs[-1][0] if ne else 0
    n_total = int(last + tail_s * sr)
    n_blocks = max(1, (n_total + block - 1) // block)

    out = np.zeros(n_total, dtype=np.float32)
    ei = 0
    for b in range(n_blocks):
        bs = b * block
        n = min(block, n_total - bs)        # 本块实际采样数（末块更短）
        be = bs + n
        # 把落在本块时间窗内的事件送入插件（deltaFrames=0 -> 块首生效）
        while ei < ne and evs[ei][0] < be:
            _, b0, b1, b2 = evs[ei]
            vst.send_midi(b0, b1, b2)
            ei += 1
        bufs = vst.process(n=n)
        if bufs:
            ch = len(bufs)
            seg = bufs[0].astype(np.float32)
            for k in range(1, ch):
                seg = seg + bufs[k].astype(np.float32)
            if ch > 1:
                seg = seg / ch
            out[bs:be] = seg[:n]

    peak = float(np.abs(out).max())
    g = default_gain() if gain is None else float(gain)
    if g <= 0:
        g = 1.0
    out = np.clip(out * g, -0.999, 0.999)
    return out.astype(np.float32)


class VSTRenderer(object):
    """常驻 VST 实例的离线渲染器（一个进程一个实例，任务队列逐个喂）。

    render() 之前会自动 flush：All Sound Off + All Notes Off + 踏板抬起 +
    Reset All Controllers，再跑一段静音把混响尾巴衰减掉，避免上一段的余音
    混进下一段的起音（会让训练目标的 onset 失真）。
    """

    def __init__(self, sr=SR, block=BLOCK, vst_path=None, tail_s=0.6,
                 flush_s=3.0, gain=None, snapshot_reset=False):
        self.sr = int(sr)
        self.block = int(block)
        self.vst_path = vst_path or _default_piano_vst()
        self.tail_s = float(tail_s)
        self.flush_s = float(flush_s)
        # gain=None -> 用全局标定 DEFAULT_GAIN（固定增益，不做逐段归一化）
        self.gain = None if gain is None else float(gain)
        self.snapshot_reset = bool(snapshot_reset)
        self.vst = None
        self.rendered = 0
        self._t_load = 0.0
        self._snap = b""

    # -- 生命周期 ----------------------------------------------------------
    def load(self):
        if self.vst is not None:
            return False
        t0 = time.time()
        self.vst = VSTPlugin(self.vst_path)
        self.vst.load()
        self.vst.start(self.sr, self.block)
        if self.snapshot_reset:
            self._snap = self.vst.get_chunk() or b""
        self._t_load = time.time() - t0
        return True

    def close(self):
        if self.vst is None:
            return
        try:
            self.vst.stop()
            self.vst.unload()
        finally:
            self.vst = None

    def __enter__(self):
        self.load()
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # -- 渲染 --------------------------------------------------------------
    def flush(self, seconds=None):
        """清空挂音 + 把混响尾巴跑掉（输出丢弃）。"""
        if self.vst is None:
            return
        sec = self.flush_s if seconds is None else float(seconds)
        for cc in (120, 123, 121):                # all sound off / all notes off / reset
            self.vst.send_midi(0xB0, cc, 0)
        self.vst.send_midi(0xB0, 64, 0)           # sustain up
        self.vst.send_midi(0xB0, 66, 0)
        self.vst.send_midi(0xB0, 67, 0)
        n = int(max(0.0, sec) * self.sr)
        for _ in range(max(1, n // self.block)):
            self.vst.process(n=self.block)

    def render(self, midi_events, tail_s=None):
        """midi_events: [(sample, b0, b1, b2), ...]（未排序也行）。返回 float32 mono。"""
        if self.vst is None:
            self.load()
        evs = sorted(midi_events, key=lambda e: e[0])
        if self.rendered:
            if self.snapshot_reset and self._snap:
                # 用 chunk 快照把插件状态复原成「刚 load 完」的样子（最彻底）
                self.vst.stop()
                self.vst.set_chunk(self._snap)
                self.vst.start(self.sr, self.block)
            elif self.flush_s > 0:
                self.flush()
        out = _render_loop(self.vst, evs, self.sr, self.block,
                           self.tail_s if tail_s is None else tail_s,
                           self.gain)
        self.rendered += 1
        return out

    # -- 诊断 --------------------------------------------------------------
    def stats(self):
        return {"rendered": self.rendered, "load_sec": round(self._t_load, 2),
                "vst": self.vst_path}


# 进程级单例（worker 里用：整个进程寿命内只 load 一次）
_SINGLETON = None


def get_renderer(**kw):
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = VSTRenderer(**kw)
        _SINGLETON.load()
    return _SINGLETON


def close_renderer():
    global _SINGLETON
    if _SINGLETON is not None:
        _SINGLETON.close()
        _SINGLETON = None


def render_reuse(midi_events, **kw):
    """用进程级常驻实例渲染（worker 用这个）。"""
    return get_renderer(**kw).render(midi_events)


def render_midi(midi_events, sr=SR, vst_path=None, block=BLOCK, tail_s=0.6,
                gain=None):
    """离线渲染 midi_events -> float32 mono WAV（乘固定增益 g，不做逐段归一化）。

    gain=None 用全局标定 DEFAULT_GAIN；gain=1.0 = 原样不缩放。

    每次调用都新建并销毁插件实例（无状态、可任意并发）；
    批量场景请改用 VSTRenderer / render_reuse。
    """
    if vst_path is None:
        vst_path = _default_piano_vst()

    vst = VSTPlugin(vst_path)
    vst.load()
    vst.start(sr, block)
    try:
        out = _render_loop(vst, sorted(midi_events, key=lambda e: e[0]),
                           sr, block, tail_s, gain)
    finally:
        vst.stop()
        vst.unload()
    return out


def notes_to_midi_events(notes, sr, pedal=True, seed=0):
    """notes:[(pitch,start,end,vel)] -> midi_events(含可选延音踏板 CC64)。

    与 gen_chord_dataset.notes_to_events 保持一致，确保音频与 events.jsonl 同源。
    """
    import random
    evs = []
    for pitch, start, end, vel in notes:
        s = max(0, int(round(start * sr)))
        e = max(0, int(round(end * sr)))
        evs.append((s, 0x90, pitch, int(vel)))
        evs.append((e, 0x80, pitch, 0))
    if pedal and notes:
        rng = random.Random(seed)
        total = max(end for _, _, end, _ in notes)
        for k in range(max(1, int(total // 1.5))):
            tt = rng.uniform(0, total)
            evs.append((int(round(tt * sr)), 0xB0, 64, 127 if k % 2 == 0 else 0))
    evs.sort(key=lambda x: x[0])
    return evs


# ----------------------------------------------------------------------------
# 自测
# ----------------------------------------------------------------------------
def _selftest():
    import random
    src = r"H:\Program Files\Ardour8\share\ardour8\media\MIDI Progressions\Major"
    paths = [os.path.join(src, n) for n in
             ("A - I I IV iii.mid", "A - I IIM iii V6.mid",
              "A - I IV Isus2 IV.mid")]
    paths = [p for p in paths if os.path.exists(p)]
    if not paths:
        print("找不到自测素材：%s" % src, flush=True)
        return
    import pretty_midi

    def evs_of(p):
        pm = pretty_midi.PrettyMIDI(p)
        notes = [(n.pitch, n.start, n.end, n.velocity)
                 for inst in pm.instruments for n in inst.notes]
        return notes_to_midi_events(sorted(notes), SR)

    evs = [evs_of(p) for p in paths]
    print("素材 %d 个" % len(evs), flush=True)

    def corr(x, y):
        n = min(len(x), len(y))
        a, b = x[:n], y[:n]
        return (float(np.dot(a, b) / max(1e-12, np.linalg.norm(a)
                                       * np.linalg.norm(b))),
                float(np.abs(a - b).max()))

    def env(x, hop_ms=50.0):
        k = int(hop_ms * SR / 1000.0)
        m = len(x) // k
        return np.sqrt((x[:m * k].reshape(m, k) ** 2).mean(axis=1) + 1e-12)

    def feat_diff(x, y):
        """真正的训练输入差异：log-mel / log-cqt 的平均绝对差（dB 量级）。"""
        from audio_feats import audio_features
        m1, c1 = audio_features(x, SR, hop_ms=5.0)
        m2, c2 = audio_features(y, SR, hop_ms=5.0)
        n = min(len(m1), len(m2))
        return (float(np.abs(m1[:n] - m2[:n]).mean()),
                float(np.abs(c1[:n] - c2[:n]).mean()))

    t0 = time.time()
    ref1 = render_midi(evs[0], SR)
    t_cold = time.time() - t0
    t0 = time.time()
    ref2 = render_midi(evs[0], SR)
    t_fresh = time.time() - t0
    c, d = corr(ref1, ref2)
    dm, dc = feat_diff(ref1, ref2)
    print("全新实例耗时: 首个(冷启动) %.2fs  再次 %.2fs" % (t_cold, t_fresh),
          flush=True)
    print("全新 vs 全新（同一文件，两个独立实例）: corr=%.5f maxdiff=%.3e "
          "包络corr=%.5f mel差=%.4f cqt差=%.4f"
          % (c, d, corr(env(ref1), env(ref2))[0], dm, dc), flush=True)

    for flush_s, snap in ((3.0, False), (10.0, False), (0.0, True)):
        t0 = time.time()
        with VSTRenderer(SR, flush_s=flush_s, snapshot_reset=snap) as r:
            t_load = time.time() - t0
            out0 = r.render(evs[0])
            t_first = time.time() - t0 - t_load
            _ = r.render(evs[1])              # 中间渲染另一首
            t0b = time.time()
            out1 = r.render(evs[0])           # 再渲第一首
            t_reuse = time.time() - t0b
            _ = r.render(evs[1])
            out2 = r.render(evs[0])           # 第三遍（看预热后是否自洽）
        c1, d1 = corr(out0, out1)             # 首遍 vs 第二遍
        c3, d3 = corr(out1, out2)             # 第二遍 vs 第三遍（预热后自洽？）
        c2, d2 = corr(ref1, out2)             # 与全新实例的差距
        dm, dc = feat_diff(ref1, out2)
        print("%-9s load %.2fs 首个 %.2fs 复用 %.2fs | corr 1-2=%.4f 2-3=%.4f "
              "对全新=%.4f | 包络 %.5f mel差 %.4f cqt差 %.4f"
              % ("chunk复位" if snap else "flush=%.0fs" % flush_s,
                 t_load, t_first, t_reuse, c1, c3, c2,
                 corr(env(ref1), env(out2))[0], dm, dc), flush=True)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        # 默认：渲染一个 C 大三和弦，打印逐块 RMS 看是否真的有包络（非平顶）
        test = [(60, 0.2, 2.0, 100), (64, 0.2, 2.0, 90), (67, 0.2, 2.0, 80)]
        evs = notes_to_midi_events(test, SR)
        wav = render_midi(evs, SR)
        hop = int(0.05 * SR)
        rms = [float(np.sqrt(np.mean(wav[i:i + hop] ** 2)))
               for i in range(0, len(wav) - hop, hop)]
        print("VST:", _default_piano_vst())
        print("len=%.2fs  peak=%.3f" % (len(wav) / SR, float(np.abs(wav).max())))
        print("RMS(每50ms):", " ".join("%.3f" % x for x in rms))
        dbfs = [max(-120, 20 * np.log10(x + 1e-9)) for x in rms]
        print("dBFS(每50ms):", " ".join("%6.1f" % x for x in dbfs))
