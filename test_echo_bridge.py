# -*- coding: utf-8 -*-
"""复述桥的单元测试（不需要 ASIO / torch）：用假引擎验证 gap 计算与播放调度。

跑：python test_echo_bridge.py
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from echo_bridge import EchoBridge
from asio_engine import PORT_USER, PORT_WEB, PORT_ECHO


class FakeEngine(object):
    """够 echo_bridge 用的最小引擎：环形音频 + 按键日志 + 播放记账。"""

    def __init__(self, pcm, sr=48000, notes=None):
        self._pcm = pcm
        self.sample_rate = float(sr)
        self.state = "running"
        self._echo_samples = int(len(pcm))
        self._notes = list(notes or [])
        self.played = []
        self.frames = []               # _broadcast 收到的帧（SSE 推送验证用）
        self.echo_mute = False
        self.held = False              # user_notes_held() 的返回（停手判定用）
        self.echo_held = False         # echo_notes_held() 的返回（闭环续触发用）
        # 取音选路（与真引擎默认一致）：USER 喂模型，MODEL 不喂
        self._mixer = {"model_send": [True, False]}

    def set_echo_mute(self, on):
        self.echo_mute = bool(on)

    def echo_audio(self, seconds, end_ago=0.0):
        self.audio_calls = getattr(self, "audio_calls", [])
        self.audio_calls.append((float(seconds), float(end_ago)))
        n = min(int(seconds * self.sample_rate), len(self._pcm))
        back = min(int(end_ago * self.sample_rate),
                   max(0, len(self._pcm) - n))
        return (self._pcm[-n - back:len(self._pcm) - back].copy(),
                int(self._echo_samples - back - n), int(self.sample_rate))

    def echo_notes(self, s0, s1, ports=(PORT_USER, PORT_WEB)):
        out = []
        for e in self._notes:                 # (sample_abs, note, on, vel, port)
            sp, note, on, vel, p = e
            if p in ports and s0 <= sp < s1:
                out.append({"sample": int(sp - s0), "note": int(note),
                            "on": bool(on), "velocity": int(vel),
                            "port": int(p), "channel": 0})
        out.sort(key=lambda x: x["sample"])
        return out

    def note_on(self, note, velocity=100, channel=0, port=PORT_WEB):
        self.played.append(("on", note, velocity, port, time.time()))
        return {"ok": True}

    def note_off(self, note, channel=0, port=PORT_WEB):
        self.played.append(("off", note, port, time.time()))
        return {"ok": True}

    def all_notes_off(self, channel=0):
        self.played.append(("all_off",))
        return {"ok": True}

    def user_notes_held(self):
        return bool(self.held)

    def echo_notes_held(self):
        return bool(self.echo_held)

    def _broadcast(self, frame):
        # echo_bridge 经 SSE 推状态帧用（真引擎的 _broadcast）：假引擎记下来
        self.frames.append(frame)


def test_gap_perfect():
    sr = 48000
    # 用户弹了两个音：0.10s 处 C4、0.50s 处 E4
    user = [
        {"sample": int(0.10 * sr), "note": 60, "on": True, "velocity": 100},
        {"sample": int(0.30 * sr), "note": 60, "on": False, "velocity": 0},
        {"sample": int(0.50 * sr), "note": 64, "on": True, "velocity": 80},
        {"sample": int(0.80 * sr), "note": 64, "on": False, "velocity": 0},
    ]
    pcm = np.zeros(sr, dtype=np.float32)
    pcm[sr // 4: sr // 2] = 0.1
    eng = FakeEngine(pcm, sr, [(e["sample"] + 0, e["note"], e["on"],
                                e["velocity"], PORT_WEB) for e in user])
    # FakeEngine.echo_notes 的过滤基于 e["sample"]+s0，这里 s0=0 所以直接用
    br = EchoBridge(eng)
    pred = [{"t_sec": 0.10, "status": "note_on", "note": 60, "velocity": 100},
            {"t_sec": 0.30, "status": "note_off", "note": 60},
            {"t_sec": 0.50, "status": "note_on", "note": 64, "velocity": 90},
            {"t_sec": 0.80, "status": "note_off", "note": 64}]
    g = br._gap(pred, [{"sample": e["sample"], "note": e["note"],
                        "on": e["on"], "velocity": e["velocity"]} for e in user],
                sr)
    assert g["pred_notes"] == 2 and g["gt_notes"] == 2, g
    assert g["matched"] == 2, g
    assert abs(g["f1"] - 1.0) < 1e-6, g
    assert g["dt_ms"] == 0.0, g
    assert abs(g["vel_mae"] - 5.0) < 1e-6, g
    assert abs(g["off_f1"] - 1.0) < 1e-6, g        # off 侧也要全对
    assert g["no_off"] == 0, g
    assert g["dur_mae_ms"] == 0.0, g
    print("test_gap_perfect   OK", g, flush=True)


def test_gap_no_off_detected():
    """预测起了音却整窗没有 off：no_off 计数 + off 侧指标把缺陷暴露出来。"""
    sr = 48000
    user = [{"sample": 4800, "note": 60, "on": True, "velocity": 100},
            {"sample": 9600, "note": 60, "on": False, "velocity": 0},
            {"sample": 14400, "note": 64, "on": True, "velocity": 100},
            {"sample": 19200, "note": 64, "on": False, "velocity": 0}]
    pred = [{"t_sec": 0.10, "status": "note_on", "note": 60, "velocity": 100},
            {"t_sec": 0.30, "status": "note_on", "note": 64, "velocity": 100}]
    br = EchoBridge(FakeEngine(np.zeros(sr, np.float32), sr))
    g = br._gap(pred, user, sr)
    assert g["no_off"] == 2, g                     # 两个音都没有止音
    assert g["off_recall"] == 0.0 and g["off_f1"] == 0.0, g
    assert g["dur_mae_ms"] is None, g
    print("test_gap_no_off_detected OK no_off=%d off_f1=%s"
          % (g["no_off"], g["off_f1"]), flush=True)


def test_gap_miss_and_extra():
    sr = 48000
    user = [{"sample": 4800, "note": 60, "on": True, "velocity": 100},
            {"sample": 9600, "note": 60, "on": False, "velocity": 0}]
    pred = [{"t_sec": 0.12, "status": "note_on", "note": 60, "velocity": 100},
            {"t_sec": 0.40, "status": "note_on", "note": 67, "velocity": 100}]
    br = EchoBridge(FakeEngine(np.zeros(sr, np.float32), sr))
    g = br._gap(pred, user, sr)
    assert g["matched"] == 1 and g["pred_notes"] == 2 and g["gt_notes"] == 1, g
    assert abs(g["precision"] - 0.5) < 1e-6 and abs(g["recall"] - 1.0) < 1e-6, g
    assert g["dt_ms"] is not None and g["dt_ms"] > 0, g
    print("test_gap_miss_and_extra OK", g, flush=True)


class FakeInfer(object):
    """替身：假装模型已加载，直接返回固定事件（避免测试依赖 torch/GPU）。"""

    ready = True

    def status(self):
        return {"ready": True, "starting": False, "error": "", "ckpt": "fake",
                "device": "cpu", "rounds": 6, "n_infer": 0, "last_ms": None,
                "load_sec": 0.0}

    def ensure_loaded_async(self):
        return None

    def infer(self, pcm, sr=48000, **kw):
        return {"ok": True, "latency_ms": 12.3, "frames": 1000,
                "n_events": 2,
                "events": [{"t_sec": 0.2, "status": "note_on", "note": 60,
                            "velocity": 95},
                           {"t_sec": 0.6, "status": "note_off", "note": 60}]}


def test_trigger_plays(monkeypatch_ret=None):
    sr = 48000
    pcm = np.zeros(int(5 * sr), dtype=np.float32)
    pcm[int(0.2 * sr):int(0.6 * sr)] = 0.2      # 非静音，才会通过静音检查
    user = [{"sample": int(0.2 * sr), "note": 60, "on": True, "velocity": 90},
            {"sample": int(0.6 * sr), "note": 60, "on": False, "velocity": 0}]
    eng = FakeEngine(pcm, sr, [(e["sample"], e["note"], e["on"], e["velocity"],
                                PORT_WEB) for e in user])
    br = EchoBridge(eng)
    br.infer = FakeInfer()
    br.cfg["lead_ms"] = 30
    r = br.trigger(play=True)
    assert r["ok"], r
    assert r["gap"]["f1"] == 1.0, r
    time.sleep(0.9)                            # 等播放线程跑完
    got_on = [p for p in eng.played if p[0] == "on"]
    got_off = [p for p in eng.played if p[0] == "off"]
    assert len(got_on) == 1 and len(got_off) == 1, eng.played
    assert got_on[0][3] == PORT_ECHO, eng.played   # 播放要以 PORT_ECHO（MIDI3）记账
    print("test_trigger_plays OK events=%d played=%s"
          % (r["n_events"], eng.played), flush=True)


def test_trigger_frontend_window():
    """前端提交的 win_ms/end_ms 决定取音窗（句子多长取多长，下限 0.5s）；
    超过模型训练窗的部分从头部截断（_eff_seconds 上限）——位置嵌入只在
    [0,window) 内训过，超窗即分布外。rid 用前端传入的（同 id 配对存档）。"""
    sr = 48000
    pcm = np.zeros(int(5 * sr), dtype=np.float32)
    # 信号放在缓冲末段：1.2s 窗取 [3.8, 5.0]s，3.0s 窗取 [2.0, 5.0]s 都能盖住
    pcm[int(4.2 * sr):int(4.6 * sr)] = 0.2      # 非静音
    user = [{"sample": int(4.2 * sr), "note": 60, "on": True, "velocity": 90},
            {"sample": int(4.6 * sr), "note": 60, "on": False, "velocity": 0}]
    eng = FakeEngine(pcm, sr, [(e["sample"], e["note"], e["on"], e["velocity"],
                                PORT_WEB) for e in user])
    br = EchoBridge(eng)
    br.infer = FakeInfer()
    br.cfg["lead_ms"] = 30
    br.infer.max_seconds = 3.0                  # 模型训练窗（折合秒）
    r = br.trigger(win_ms=1200, end_ms=0, request_id="pdeadbeef")
    assert r["ok"] and r["request_id"] == "pdeadbeef", r
    assert eng.audio_calls[-1] == (1.2, 0.0), eng.audio_calls  # 句子实际宽度
    r = br.trigger(win_ms=9000, end_ms=0)       # 长句：截到训练窗 3.0s
    assert r["ok"], r
    assert eng.audio_calls[-1] == (3.0, 0.0), eng.audio_calls
    time.sleep(0.9)                             # 等播放线程跑完再退出
    print("test_trigger_frontend_window OK audio_calls=%s" % (eng.audio_calls,),
          flush=True)


def test_overlap_plays_even_when_user_acting():
    """重叠也播：auto 触发不再做命中判定——推理期间用户还按着音也照常回放。
    （2026-10 起混音台可管两路音量/取音，不再靠整批枪毙避免声音纠缠。）"""
    sr = 48000
    pcm = np.zeros(int(5 * sr), dtype=np.float32)
    pcm[int(0.2 * sr):int(0.6 * sr)] = 0.2
    user = [{"sample": int(0.2 * sr), "note": 60, "on": True, "velocity": 90},
            {"sample": int(0.6 * sr), "note": 60, "on": False, "velocity": 0}]
    eng = FakeEngine(pcm, sr, [(e["sample"], e["note"], e["on"], e["velocity"],
                                PORT_WEB) for e in user])
    br = EchoBridge(eng)
    br.infer = FakeInfer()
    eng.held = True                       # 出声前还按着：以前脱靶取消，现在照播
    r = br.trigger(play=True, auto=True)
    assert r["ok"], r
    assert not r.get("cancelled"), r
    time.sleep(0.9)
    assert len([p for p in eng.played if p[0] == "on"]) == 1, eng.played
    print("test_overlap_plays_even_when_user_acting OK", flush=True)


def test_silence_rejected():
    eng = FakeEngine(np.zeros(48000, np.float32))
    br = EchoBridge(eng)
    br.infer = FakeInfer()          # 模型就绪，才会走到"静音"这条判定
    r = br.trigger()
    assert not r["ok"] and "静音" in r["error"], r
    print("test_silence_rejected OK", flush=True)


def test_repeat_trigger_replays_whole_batch():
    """同一窗口触发两次：两批各自**完整**回放，互不打断。

    一批 = 一个 pair（这一段输入 ↔ 它的完整输出）。后续批次不再关心前面
    的批次：输出盖在前一批上同时播，用户自己控制输入时机。以前有"回放
    游标"把已复述过的部分切掉（避免"按三遍"），现在按需求取消。
    """
    sr = 48000
    pcm = np.zeros(int(5 * sr), dtype=np.float32)
    pcm[int(0.2 * sr):int(0.6 * sr)] = 0.2
    user = [{"sample": int(0.2 * sr), "note": 60, "on": True, "velocity": 90},
            {"sample": int(0.6 * sr), "note": 60, "on": False, "velocity": 0}]
    eng = FakeEngine(pcm, sr, [(e["sample"], e["note"], e["on"], e["velocity"],
                                PORT_WEB) for e in user])
    br = EchoBridge(eng)
    br.infer = FakeInfer()
    br.cfg["lead_ms"] = 30
    r1 = br.trigger(play=True)
    assert r1["ok"], r1
    time.sleep(0.9)                            # 等播放线程跑完
    n_on = len([p for p in eng.played if p[0] == "on"])
    assert n_on == 1, eng.played
    assert not eng.echo_mute, "播放结束后应解除静音"
    r2 = br.trigger(play=True)                 # 同一窗口：第二批照旧完整回放
    assert r2["ok"], r2
    time.sleep(0.9)
    n_on2 = len([p for p in eng.played if p[0] == "on"])
    assert n_on2 == 2, "第二批应整批回放: %s" % (eng.played,)
    print("test_repeat_trigger_replays_whole_batch OK played=%s" % (eng.played,),
          flush=True)


def test_auto_only_note_off_no_crash():
    """回归：窗口里只有 note_off（上一窗按住的音在本窗松开）时不能触发，
    也不能抛 max() arg is an empty sequence（早期实现的坑）。"""
    sr = 48000
    n0 = 10 * sr
    win = int(5.0 * sr)
    eng = FakeEngine(np.zeros(sr, np.float32), sr,
                     [(n0 - int(0.5 * sr), 60, False, 0, PORT_WEB)])
    br = EchoBridge(eng)
    assert br._auto_should_fire(n0, sr, win) is False   # noqa: SLF001
    print("test_auto_only_note_off_no_crash OK", flush=True)


def test_auto_fires_on_new_note_after_cursor():
    """auto 只在「停手够久 + 游标之后有新用户键」时触发。"""
    sr = 48000
    n0 = 10 * sr
    win = int(5.0 * sr)
    eng = FakeEngine(np.zeros(sr, np.float32), sr,
                     [(n0 - int(2.0 * sr), 60, True, 90, PORT_WEB)])
    br = EchoBridge(eng)
    br._echoed_to = n0 - win          # 游标在窗口起点：窗内的 on 是新的
    assert br._auto_should_fire(n0, sr, win) is True    # noqa: SLF001
    br._echoed_to = n0                # 游标推到当前：没有新键，别空转
    assert br._auto_should_fire(n0, sr, win) is False   # noqa: SLF001
    print("test_auto_fires_on_new_note_after_cursor OK", flush=True)


def test_auto_loop_window_from_last_batch():
    """闭环续拍取「上一批回弹实际发声」段：win = now-(play_t0+首个note_on)，
    不是整条滚动窗；无上一批/无起音时回退整窗（_loop_window 返回空 dict）。"""
    eng = FakeEngine(np.zeros(int(5 * 48000), np.float32), 48000)
    br = EchoBridge(eng)
    assert br._loop_window() == {}                    # noqa: SLF001 无批
    br.last = {"play_t0": time.time() - 2.0,
               "all_events": [{"t_sec": 0.3, "status": "note_on", "note": 60},
                              {"t_sec": 0.8, "status": "note_off", "note": 60}]}
    w = br._loop_window()                             # noqa: SLF001
    assert 1400 <= w["win_ms"] <= 1800 and w["end_ms"] == 0, w
    br.last = {"play_t0": time.time(), "all_events": []}   # 无起音：回退
    assert br._loop_window() == {}                    # noqa: SLF001
    # 带窗口触发：取音按 win 走（FakeInfer 无 max_seconds，不截）
    eng._pcm[int(4.0 * 48000):int(4.4 * 48000)] = 0.2
    eng._notes = [(int(4.0 * 48000), 60, True, 90, PORT_ECHO)]
    br.infer = FakeInfer()
    br.cfg["lead_ms"] = 30
    r = br.trigger(**w)
    assert r["ok"], r
    assert eng.audio_calls[-1][0] * 48000 >= 1.4 * 48000 - 4800, eng.audio_calls
    time.sleep(0.9)
    print("test_auto_loop_window_from_last_batch OK w=%s audio=%s"
          % (w, eng.audio_calls), flush=True)


def test_auto_loop_follows_model_send():
    """闭环由界面决定（MODEL 轨 Send To Model = model_send[1]）：
    send 关（默认）= 回弹键（port3）不算"新输入"，一问一答；
    send 开 = 回弹键也计入，回弹播完安静 auto_gap 后自动续环；
    且回弹还有音没收尾（echo_notes_held）时不触发，不边播边续。"""
    sr = 48000
    n0 = 10 * sr
    win = int(5.0 * sr)
    # 窗内只有回弹键（PORT_ECHO），游标之后，且已收尾停稳 auto_gap 以上
    eng = FakeEngine(np.zeros(sr, np.float32), sr,
                     [(n0 - int(2.0 * sr), 60, True, 90, PORT_ECHO),
                      (n0 - int(1.5 * sr), 60, False, 0, PORT_ECHO)])
    br = EchoBridge(eng)
    br._echoed_to = n0 - win
    assert br._auto_should_fire(n0, sr, win) is False   # noqa: SLF001 send 关
    eng._mixer = {"model_send": [True, True]}
    assert br._auto_should_fire(n0, sr, win) is True    # noqa: SLF001 send 开→续环
    eng.echo_held = True
    assert br._auto_should_fire(n0, sr, win) is False   # noqa: SLF001 回弹还在响
    eng.echo_held = False
    assert br._auto_should_fire(n0, sr, win) is True    # noqa: SLF001 收尾后可续
    print("test_auto_loop_follows_model_send OK", flush=True)


def test_auto_blocked_while_holding():
    """按着不放不算停手：idle 够久也不触发；没有按着的音才放行。"""
    sr = 48000
    n0 = 10 * sr
    win = int(5.0 * sr)
    eng = FakeEngine(np.zeros(sr, np.float32), sr,
                     [(n0 - int(2.0 * sr), 60, True, 90, PORT_WEB)])
    br = EchoBridge(eng)
    br._echoed_to = n0 - win
    eng.held = True
    assert br._auto_should_fire(n0, sr, win) is False   # noqa: SLF001
    eng.held = False                                   # 松手：放行
    assert br._auto_should_fire(n0, sr, win) is True    # noqa: SLF001
    print("test_auto_blocked_while_holding OK", flush=True)


class ScriptInfer(FakeInfer):
    """按脚本依次返回事件（验证跨窗迟来的 off 被放行）。"""

    def __init__(self, seq):
        self.seq = list(seq)
        self.i = 0

    def infer(self, pcm, sr=48000, **kw):
        ev = self.seq[min(self.i, len(self.seq) - 1)]
        self.i += 1
        return {"ok": True, "latency_ms": 1.0, "frames": 100,
                "n_events": len(ev), "events": ev}


def test_play_held_force_release():
    """只有 on 没有 off 的音：先挂着等真正的 off；挂超一个REC窗才强释。"""
    sr = 48000
    eng = FakeEngine(np.zeros(sr, np.float32), sr)
    br = EchoBridge(eng)
    br.cfg["lead_ms"] = 30
    br.cfg["seconds"] = 0.3                 # 强释期限 = 一个REC窗
    br._play([{"t_sec": 0.05, "status": "note_on", "note": 60,   # noqa: SLF001
               "velocity": 90}], sr)
    time.sleep(0.15)
    assert 60 in br._echo_held, br._echo_held          # noqa: SLF001
    assert [p for p in eng.played if p[0] == "on"], eng.played
    time.sleep(0.5)                         # 超过 hold_max：强释（并告警）
    assert 60 not in br._echo_held, br._echo_held       # noqa: SLF001
    assert [p for p in eng.played if p[0] == "off"], eng.played
    print("test_play_held_force_release OK played=%s" % (eng.played,),
          flush=True)


def test_trigger_off_passthrough_for_held():
    """跨窗迟来的 off：第二轮只返回 off（on 在上一轮、已被游标挡掉），
    只要回声还挂着这个音，off 就必须放行——时长由模型/用户决定，
    不被游标截断、也不被我们编造的批尾 off 掩盖。"""
    sr = 48000
    pcm = np.zeros(int(5 * sr), dtype=np.float32)
    pcm[int(0.2 * sr):int(0.6 * sr)] = 0.2
    eng = FakeEngine(pcm, sr)
    br = EchoBridge(eng)
    br.infer = ScriptInfer([
        [{"t_sec": 0.2, "status": "note_on", "note": 60, "velocity": 90}],
        [{"t_sec": 0.3, "status": "note_off", "note": 60}],
    ])
    br.cfg["lead_ms"] = 30
    r1 = br.trigger(play=True)
    assert r1["ok"], r1
    time.sleep(0.4)                         # 等第一轮的 on 真的弹出去
    assert 60 in br._echo_held, br._echo_held          # noqa: SLF001
    r2 = br.trigger(play=True)              # 第二轮只有 off
    assert r2["ok"], r2
    time.sleep(0.4)
    offs = [p for p in eng.played if p[0] == "off"]
    assert offs and offs[0][2] == PORT_ECHO, eng.played
    assert 60 not in br._echo_held, br._echo_held      # noqa: SLF001
    print("test_trigger_off_passthrough_for_held OK played=%s"
          % (eng.played,), flush=True)


def test_midi_notes_logged_for_echo():
    """MIDI 设备的音也要进复述按键日志：gap 真值和 auto 触发都只认这个日志，
    以前只有鼠标/HTTP 路径（engine.note_on）会记账，MIDI 弹的音全漏——
    表现就是 MIDI 演奏时 gap 真值为空、auto 永不触发。"""
    from asio_engine import AsioEngine

    class FakeVST(object):
        running = True

        def note_on(self, note, velocity, channel=0):
            pass

        def note_off(self, note, channel=0):
            pass

        def all_notes_off(self, channel=0):
            pass

        def send_midi(self, b0, b1, b2):
            pass

    eng = AsioEngine()
    eng.vst = FakeVST()
    eng.state = "running"
    eng._echo_samples = 48000
    eng._on_midi_event(0x90, 60, 100)          # MIDI 键盘按下 C4
    eng._on_midi_event(0x90, 64, 90)           # 再按 E4
    eng._on_midi_event(0x80, 60, 0)            # 松开 C4
    got = eng.echo_notes(0, 96000)
    assert [(e["note"], e["on"], e["velocity"]) for e in got] == \
        [(60, True, 100), (64, True, 90), (60, False, 0)], got
    # All-Notes-Off：剩余活动音补 off 记账，否则变成"起了音没有 off"的假缺陷
    eng._on_midi_event(0xB0, 123, 0)
    got = eng.echo_notes(0, 96000)
    assert (64, False) in [(e["note"], e["on"]) for e in got if not e["on"]], got
    print("test_midi_notes_logged_for_echo OK n=%d" % len(got), flush=True)


def test_note_log_uses_wallclock_not_sample_clock():
    """回归：卷轴音符时刻必须用墙钟（perf_counter 锚），不能用 t0 + sp/sr 推导。

    设备实际采样率与标称值有偏差时（USB 声卡/外接时钟/面板改率），样本时钟
    相对墙钟线性漂移，页面表现为"音符起点逐渐向左漂移"。这里把样本计数器
    按"比标称快 0.1%"推进，旧公式会把音符时刻算到未来 10ms。
    """
    from asio_engine import AsioEngine

    class FakeVST(object):
        running = True

        def note_on(self, note, velocity, channel=0):
            pass

        def note_off(self, note, channel=0):
            pass

        def all_notes_off(self, channel=0):
            pass

        def send_midi(self, b0, b1, b2):
            pass

    eng = AsioEngine()
    eng.vst = FakeVST()
    eng.state = "running"
    eng._echo_sr = 48000.0
    eng._pc0 = time.perf_counter() - 10.0       # 假装 10 秒前启动
    eng._echo_t0 = time.time() - 10.0
    eng._echo_samples = int(48000 * 10 * 1.001)  # 设备比标称快 0.1%
    with eng._vst_lock:
        eng._log_note(eng._echo_samples, 60, True, 100, PORT_WEB, 0)
    evs, mx = eng.note_log_events(0, seconds=60.0)
    assert len(evs) == 1 and evs[0]["note"] == 60, evs
    drift = abs(evs[0]["t"] - time.time())
    assert drift < 0.005, "音符时刻偏离墙钟 %.3fs（样本时钟漂移）" % drift
    # sp 仍按样本记账：复述/gap 的样本对齐没被这次改动破坏
    got = eng.echo_notes(0, 10 ** 9)
    assert [(e["note"], e["on"]) for e in got] == [(60, True)], got
    print("test_note_log_uses_wallclock_not_sample_clock OK drift=%.4fs" % drift,
          flush=True)


def test_batches_independent_and_not_cancelled():
    """批次化：一批 = 一个 pair = 一份独立状态；**新批次不打断旧批次的播放**。

    以前"来一批就掐掉上一批的播放线程"，上一批还没轮到的音就此永远不响；
    而游标（_echoed_to）已经把它们划进"已复述"区，下一批也不会再补——那段
    音符两头都丢了（后一批的 head 就是这么没的）。

    现在每批都用同一套逻辑（和第一批一样）：整批输出从 now+lead 起回弹、
    整块画在时间线右边；后续批次不关心前面的批次，输出可以盖上去同时播。
    """
    sr = 48000
    pcm = np.zeros(int(5 * sr), dtype=np.float32)
    pcm[int(0.2 * sr):int(0.6 * sr)] = 0.2
    eng = FakeEngine(pcm, sr)
    br = EchoBridge(eng)
    ev1 = [{"t_sec": 0.5, "status": "note_on", "note": 60, "velocity": 90},
           {"t_sec": 1.0, "status": "note_off", "note": 60},
           {"t_sec": 2.0, "status": "note_on", "note":  64, "velocity": 90},
           {"t_sec": 2.5, "status": "note_off", "note": 64}]
    br.infer = ScriptInfer([
        ev1,
        ev1 + [{"t_sec": 4.5, "status": "note_on", "note": 67, "velocity": 90},
               {"t_sec": 4.9, "status": "note_off", "note": 67}]])
    br.cfg["lead_ms"] = 30
    t0 = time.time()
    r1 = br.trigger(play=True)
    assert r1["ok"], r1
    # 排期基准 = now+lead（每批都一样）
    assert abs((r1["play_t0"] - t0) - 0.03) < 0.15, r1
    time.sleep(1.0)                                  # 用户又弹了一句
    eng._echo_samples += int(sr)                     # 窗口往前走 1s
    t1 = time.time()
    r2 = br.trigger(play=True)
    assert r2["ok"], r2
    assert abs((r2["play_t0"] - t1) - 0.03) < 0.15, r2    # 同一套逻辑
    assert r2["n_played"] == 3, r2                  # 整批都复述（不切头）
    time.sleep(5.0)
    ons = [p for p in eng.played if p[0] == "on"]
    # 批1 的 60/64 照响（没被批2 取消），批2 再整批来一遍 + 67
    assert sorted(p[1] for p in ons) == [60, 60, 64, 64, 67], eng.played
    t67 = [p[4] for p in ons if p[1] == 67][0]
    # 批内相对时序保留：67 在批内 4.5s 处 → 从批的起点(lead)起 4.5s
    assert abs((t67 - t1) - (0.03 + 4.5)) < 0.3, (t67 - t1)
    # 批次列表：每批一份状态（新的在前）
    st = br.state()
    assert len(st["batches"]) == 2, st["batches"]
    assert st["batches"][0]["request_id"] == r2["request_id"], st["batches"]
    assert st["batches"][1]["request_id"] == r1["request_id"], st["batches"]
    # 每批整块都在 now 右边（不横跨 now）：显示时刻 = 发声时刻 = play_t0+t_sec
    for b in br.batches:
        assert b["all_events"], b
        ons_b = [e["t_sec"] for e in b["all_events"] if e["status"] == "note_on"]
        assert ons_b, b
        assert b["play_t0"] + min(ons_b) >= b["t"] - 1.0, b
    print("test_batches_independent_and_not_cancelled OK played=%s"
          % (eng.played,), flush=True)


if __name__ == "__main__":
    test_gap_perfect()
    test_gap_miss_and_extra()
    test_gap_no_off_detected()
    test_trigger_plays()
    test_trigger_frontend_window()
    test_silence_rejected()
    test_repeat_trigger_replays_whole_batch()
    test_auto_only_note_off_no_crash()
    test_auto_fires_on_new_note_after_cursor()
    test_auto_loop_window_from_last_batch()
    test_auto_loop_follows_model_send()
    test_auto_blocked_while_holding()
    test_overlap_plays_even_when_user_acting()
    test_play_held_force_release()
    test_trigger_off_passthrough_for_held()
    test_batches_independent_and_not_cancelled()
    test_midi_notes_logged_for_echo()
    test_note_log_uses_wallclock_not_sample_clock()
    print("\n全部通过")
