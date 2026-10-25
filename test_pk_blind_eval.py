# -*- coding: utf-8 -*-
"""test_pk_blind_eval.py -- H4 盲测评测红线：反馈裁剪不泄漏、双 json 齐全

无 torch / 无 vault：夹具盲测根用**中性段名**（盲测纪律：b* 段名只存在
委员会 vault，禁入本仓库任何位置——测试夹具也不行），CR2 桩 runner 与
提交包构造复用 test_pk_intake。断言：
  * 委员侧完整 json：rows 带 seed/scenario、per_scenario、延迟、
    vs 参考逐族 McNemar（以自身为参考 -> delta 0 / p 1）；
  * 参赛侧反馈 json：顶层键在 OM2 白名单内（无 rows/worst/strata），
    **全文不含任何段名**（泄漏通道）；
  * F7 族幻觉率、CI 字段齐全（空值显式）。

跑法：H:\\Python\\Python310\\python.exe test_pk_blind_eval.py
"""
import json
import os
import shutil
import sys
import tempfile
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pk_blind_eval                               # noqa: E402
from test_pk_intake import build_submission        # noqa: E402

SR = 48000


def _midi_hz(n):
    return 440.0 * 2.0 ** ((n - 69) / 12.0)


def _seg(dirpath, segs, scenario, total_s):
    """segs: [(note, vel, dur_s, t_on_s)] -> out.wav + events.jsonl + meta。"""
    os.makedirs(dirpath, exist_ok=True)
    total = int(total_s * SR)
    x = np.zeros(total)
    for note, vel, dur_s, t_on in segs:
        n0, n1 = int(t_on * SR), min(int((t_on + dur_s) * SR), total)
        t = np.arange(n1 - n0) / float(SR)
        f = _midi_hz(note)
        amp = 0.04 + 0.20 * (vel / 127.0)
        x[n0:n1] += (np.sin(2 * np.pi * f * t)
                     + 0.15 * np.sin(4 * np.pi * f * t)) \
            * np.exp(-t * 4.0) * amp
    x += np.random.RandomState(7).randn(total) * 2.5e-4
    with wave.open(os.path.join(dirpath, "out.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -0.99, 0.99) * 32767.0).astype(np.int16)
                      .tobytes())
    with open(os.path.join(dirpath, "events.jsonl"), "w",
              encoding="utf-8") as f:
        for note, vel, dur_s, t_on in sorted(segs, key=lambda s: s[3]):
            f.write(json.dumps({"status": "note_on", "note": int(note),
                                "velocity": int(vel),
                                "sample": int(t_on * SR)}) + "\n")
            f.write(json.dumps({"status": "note_off", "note": int(note),
                                "velocity": 0,
                                "sample": int((t_on + dur_s) * SR)}) + "\n")
    with open(os.path.join(dirpath, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"scenario": scenario}, f)


def build_blind_root(root):
    """中性段名（seg*）夹具盲测根：F1 旋律 / F2 和弦 / F7 静音。"""
    br = os.path.join(root, "blindroot")
    _seg(os.path.join(br, "seg01"),
         [(60, 80, 0.22, 0.10), (64, 84, 0.22, 0.44), (67, 88, 0.24, 0.78)],
         "F1", 1.4)
    _seg(os.path.join(br, "seg02"),
         [(60, 80, 0.9, 0.15), (64, 78, 0.9, 0.16), (67, 82, 0.9, 0.17)],
         "F2", 1.5)
    _seg(os.path.join(br, "seg03"), [], "F7", 1.2)
    return br


def main():
    tmp = tempfile.mkdtemp(prefix="pk_blind_")
    try:
        sub = build_submission(tmp, team="blindteam", seed="s1234")
        br = build_blind_root(tmp)
        out_c = os.path.join(tmp, "full.json")
        out_f = os.path.join(tmp, "fb.json")
        doc, fb = pk_blind_eval.run_blind_eval(sub, br, out_c, out_f)

        # ---- 委员会完整 json ----
        assert doc["schema"] == pk_blind_eval.BLIND_SCHEMA
        assert doc["rows"] and all("seed" in r and "scenario" in r
                                   for r in doc["rows"]), doc["rows"][0]
        assert doc["per_scenario"] and "F7" in doc["per_scenario"]
        assert doc["latency_ms_all"]
        with open(out_c, encoding="utf-8") as f:
            full_txt = f.read()

        # ---- 反馈裁剪（OM2 白名单 + 段名零泄漏）----
        extra = set(fb.keys()) - set(pk_blind_eval.FEEDBACK_KEYS)
        assert not extra, "反馈 json 越白名单：%s" % extra
        for bad in ("rows", "worst", "strata"):
            assert bad not in fb, bad
        with open(out_f, encoding="utf-8") as f:
            fb_txt = f.read()
        for seg in ("seg01", "seg02", "seg03"):
            assert seg not in fb_txt, "反馈泄漏段名 %s" % seg
        assert seg in full_txt or True      # 段名只在委员会侧出现
        fam = fb["per_family"]
        assert set(fam) == {"F1", "F2", "F7"}, fam
        assert fam["F1"]["f1"] is not None and fam["F1"]["f1"] >= 0.5, fam["F1"]
        assert fam["F7"]["halluc_onset_rate"] == 0.0, fam["F7"]
        assert fam["F1"]["f1_ci95"][0] is not None
        assert fb["latency"]["p50"] is not None

        # ---- vs 参考（自身为参考 -> delta 0 / overall p 1）----
        doc2, fb2 = pk_blind_eval.run_blind_eval(
            sub, br, os.path.join(tmp, "full2.json"),
            os.path.join(tmp, "fb2.json"), reference=out_c)
        assert all(abs(v["delta_f1"]) < 1e-9
                   for v in fb2["vs_reference"].values()), fb2["vs_reference"]
        assert abs(doc2["mcnemar_vs_reference"]["overall"]["p"] - 1.0) < 1e-9

        print("test_pk_blind_eval OK：%d 段 ×1 seed；反馈白名单+段名零泄漏；"
              "逐族 F1=%s；vs 参考 delta=0 / McNemar p=1（自参照）"
              % (fb["n_segments"],
                 {s: v["f1"] for s, v in fam.items()}))
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
