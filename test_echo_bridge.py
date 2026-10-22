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


class FakeEngine(object):
    """够 echo_bridge 用的最小引擎：环形音频 + 按键日志 + 播放记账。"""

    def __init__(self, pcm, sr=48000, notes=None):
        self._pcm = pcm
        self.sample_rate = float(sr)
        self.state = "running"
        self._echo_samples = int(len(pcm))
        self._notes = list(notes or [])
        self.played = []
        self.echo_mute = False

    def set_echo_mute(self, on):
        self.echo_mute = bool(on)

    def echo_audio(self, seconds):
        n = min(int(seconds * self.sample_rate), len(self._pcm))
        return self._pcm[-n:].copy(), int(self._echo_samples - n), int(self.sample_rate)

    def echo_notes(self, s0, s1, src="user"):
        out = []
        for e in self._notes:                 # (sample_abs, note, on, vel, src)
            sp, note, on, vel, s = e
            if s == src and s0 <= sp < s1:
                out.append({"sample": int(sp - s0), "note": int(note),
                            "on": bool(on), "velocity": int(vel)})
        out.sort(key=lambda x: x["sample"])
        return out

    def note_on(self, note, velocity=100, channel=0, src="user"):
        self.played.append(("on", note, velocity, src))
        return {"ok": True}

    def note_off(self, note, channel=0, src="user"):
        self.played.append(("off", note, src))
        return {"ok": True}

    def all_notes_off(self, channel=0):
        self.played.append(("all_off",))
        return {"ok": True}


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
                                e["velocity"], "user") for e in user])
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
    print("test_gap_perfect   OK", g, flush=True)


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
                                "user") for e in user])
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
    assert got_on[0][3] == "echo", eng.played   # 播放要以 src="echo" 记账
    print("test_trigger_plays OK events=%d played=%s"
          % (r["n_events"], eng.played), flush=True)


def test_silence_rejected():
    eng = FakeEngine(np.zeros(48000, np.float32))
    br = EchoBridge(eng)
    br.infer = FakeInfer()          # 模型就绪，才会走到"静音"这条判定
    r = br.trigger()
    assert not r["ok"] and "静音" in r["error"], r
    print("test_silence_rejected OK", flush=True)


def test_trigger_cursor_no_replay():
    """游标回归：同一窗口触发两次，第二次不应重播已复述过的音。"""
    sr = 48000
    pcm = np.zeros(int(5 * sr), dtype=np.float32)
    pcm[int(0.2 * sr):int(0.6 * sr)] = 0.2
    user = [{"sample": int(0.2 * sr), "note": 60, "on": True, "velocity": 90},
            {"sample": int(0.6 * sr), "note": 60, "on": False, "velocity": 0}]
    eng = FakeEngine(pcm, sr, [(e["sample"], e["note"], e["on"], e["velocity"],
                                "user") for e in user])
    br = EchoBridge(eng)
    br.infer = FakeInfer()
    br.cfg["lead_ms"] = 30
    r1 = br.trigger(play=True)
    assert r1["ok"], r1
    time.sleep(0.9)                            # 等播放线程跑完
    n_on = len([p for p in eng.played if p[0] == "on"])
    assert n_on == 1, eng.played
    assert not eng.echo_mute, "播放结束后应解除静音"
    r2 = br.trigger(play=True)                 # 同一窗口：游标后无新起音
    assert r2["ok"], r2
    time.sleep(0.5)
    n_on2 = len([p for p in eng.played if p[0] == "on"])
    assert n_on2 == 1, "第二次触发重播了旧音: %s" % (eng.played,)
    print("test_trigger_cursor_no_replay OK played=%s" % (eng.played,), flush=True)


def test_auto_only_note_off_no_crash():
    """回归：窗口里只有 note_off（上一窗按住的音在本窗松开）时不能触发，
    也不能抛 max() arg is an empty sequence（早期实现的坑）。"""
    sr = 48000
    n0 = 10 * sr
    win = int(5.0 * sr)
    eng = FakeEngine(np.zeros(sr, np.float32), sr,
                     [(n0 - int(0.5 * sr), 60, False, 0, "user")])
    br = EchoBridge(eng)
    assert br._auto_should_fire(n0, sr, win) is False   # noqa: SLF001
    print("test_auto_only_note_off_no_crash OK", flush=True)


def test_auto_fires_on_new_note_after_cursor():
    """auto 只在「停手够久 + 游标之后有新用户键」时触发。"""
    sr = 48000
    n0 = 10 * sr
    win = int(5.0 * sr)
    eng = FakeEngine(np.zeros(sr, np.float32), sr,
                     [(n0 - int(2.0 * sr), 60, True, 90, "user")])
    br = EchoBridge(eng)
    br._echoed_to = n0 - win          # 游标在窗口起点：窗内的 on 是新的
    assert br._auto_should_fire(n0, sr, win) is True    # noqa: SLF001
    br._echoed_to = n0                # 游标推到当前：没有新键，别空转
    assert br._auto_should_fire(n0, sr, win) is False   # noqa: SLF001
    print("test_auto_fires_on_new_note_after_cursor OK", flush=True)


if __name__ == "__main__":
    test_gap_perfect()
    test_gap_miss_and_extra()
    test_trigger_plays()
    test_silence_rejected()
    test_trigger_cursor_no_replay()
    test_auto_only_note_off_no_crash()
    test_auto_fires_on_new_note_after_cursor()
    print("\n全部通过")
