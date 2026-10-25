# -*- coding: utf-8 -*-
"""test_pk_intake.py -- H2 提交准入红线：结构/契约/信封/canary 五查可判

不依赖 torch / 硬件 / 真实模型：用 contract.json sidecar + 一个纯 numpy 的
CR2 桩 runner（能量起音 + FFT 基频）组一个最小合规提交包，断言：
  * 正例：intake pass（桩 runner 过 canary 三段——证明 CR2 管线对第三方
    实现是通的，接口契约不是只对本仓库参考实现开放）；
  * 负例分别驳回：schema 旧版 / gain_sig 不一致 / runner 引用 vault 路径 /
    事件越域（note=999）/ F1 段零检出。

跑法：H:\\Python\\Python310\\python.exe test_pk_intake.py
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pk_contract                                   # noqa: E402
import pk_intake                                     # noqa: E402

CANARY = os.path.join(HERE, "tests", "runner_canary")

STUB_RUNNER = u'''
# CR2 桩 runner（纯 numpy）：能量起音 + FFT 基频——证明接口对第三方开放
import time

import numpy as np

SR = 48000


class Runner:
    name = "stub:energy_fft"
    bad_note = False          # pk_intake 测试用开关（正例保持 False）

    def infer(self, pcm, sr):
        t0 = time.time()
        x = np.asarray(pcm, dtype=np.float32)
        if sr != SR:
            n = int(len(x) * SR / float(sr))
            x = np.interp(np.linspace(0.0, len(x) - 1.0, n),
                          np.arange(len(x)), x).astype(np.float32)
        win, hop = int(0.02 * SR), int(0.01 * SR)
        rms = np.array([float(np.sqrt(np.mean(x[i:i + win] ** 2) + 1e-12))
                        for i in range(0, max(1, len(x) - win), hop)])
        act = rms > 0.01
        events, onsets = [], []
        for k in range(1, len(act)):
            if act[k] and not act[k - 1]:
                t = k * hop / float(SR)
                if not onsets or t - onsets[-1] > 0.05:
                    onsets.append(t)
        for t in onsets:
            i0, i1 = int(t * SR), min(int(t * SR) + int(0.10 * SR), len(x))
            seg = x[i0:i1] * np.hanning(max(1, i1 - i0))
            sp = np.abs(np.fft.rfft(seg, 16384))
            freqs = np.fft.rfftfreq(16384, 1.0 / SR)
            # 钢琴音色泛音强：基音=低于最强峰、幅度≥其 0.4 倍的最低强峰
            k = int(np.argmax(sp))
            f = float(freqs[k])
            band = (freqs > 25.0) & (freqs < freqs[k] * 0.92)
            if band.any():
                below = np.where(band & (sp >= 0.4 * sp[k]))[0]
                if below.size:
                    f = float(freqs[below[0]])
            note = int(round(69 + 12 * np.log2(max(f, 1.0) / 440.0)))
            if self.bad_note:
                note = 999
            if 21 <= note <= 108 or self.bad_note:
                events.append({"status": "note_on", "note": note,
                               "t_sec": round(float(t), 4), "velocity": 80})
        return {"ok": True, "events": events,
                "latency_ms": round((time.time() - t0) * 1000.0, 1)}


def load(ckpt_dir):
    return Runner()
'''


def _gain_sig():
    try:
        import gain_config
        return gain_config.sig()
    except Exception:                               # noqa: BLE001
        return ""


def build_submission(root, team="stubteam", schema=None, gain_sig=None,
                     runner_src=STUB_RUNNER, eval_extra=None,
                     seed="s1234"):
    """组一个最小提交包（sidecar 契约路径，无 torch）。"""
    sub = os.path.join(root, "submission_%s_20261025" % team)
    seed_dir = os.path.join(sub, "ckpt", seed)
    os.makedirs(seed_dir)
    with open(os.path.join(seed_dir, "best.pt"), "wb") as f:
        f.write(b"stub")                            # 契约走 sidecar，不 load
    con = {"stage": "B", "hop_ms": pk_contract.HOP_MS,
           "thr_note": 0.95, "gain_sig": gain_sig if gain_sig is not None
           else _gain_sig(), "pack_sha256": "0" * 64,
           "harness_version": pk_contract.HARNESS_VERSION,
           "data_manifest": None}
    with open(os.path.join(seed_dir, "contract.json"), "w",
              encoding="utf-8") as f:
        json.dump(con, f)
    with open(os.path.join(seed_dir, "manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump({"schema": "run_manifest/v1", "args": {"tag": seed}},
                  f, ensure_ascii=False)
    rd = os.path.join(sub, "runner")
    os.makedirs(rd)
    with open(os.path.join(rd, "runner.py"), "w", encoding="utf-8") as f:
        f.write(runner_src)
    with open(os.path.join(rd, "runner_spec.json"), "w",
              encoding="utf-8") as f:
        json.dump({"entry": "runner.py", "loader": "load",
                   "ckpt_dir": "../ckpt"}, f)
    with open(os.path.join(rd, "env.json"), "w", encoding="utf-8") as f:
        json.dump({"python": "3.10.7", "torch": None, "note": "stub"},
                  f, ensure_ascii=False)
    shutil.copyfile(pk_contract.profile_path(),
                    os.path.join(sub, "decode_profile.json"))
    ev = {"schema": schema or pk_contract.SCHEMA_VERSION,
          "harness": pk_contract.HARNESS_VERSION}
    ev.update(eval_extra or {})
    with open(os.path.join(sub, "echo_gap.json"), "w",
              encoding="utf-8") as f:
        json.dump(ev, f)
    with open(os.path.join(sub, "report.md"), "w", encoding="utf-8") as f:
        f.write("# 报告骨架\n")
    with open(os.path.join(sub, "code_sha.txt"), "w", encoding="utf-8") as f:
        f.write("rev: stub\nharness: %s\n" % pk_contract.HARNESS_VERSION)
    with open(os.path.join(sub, "data_manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump({"external_data": None}, f)
    return sub


def _fails(record):
    return [c["check"] for s in record["sections"].values()
            for c in s if c["level"] == "fail"]


def main():
    tmp = tempfile.mkdtemp(prefix="pk_intake_")
    try:
        # ---- 正例：桩 runner 全链通过 ----
        sub = build_submission(tmp)
        ok, rec = pk_intake.run_intake(sub, CANARY, intake_out="")
        assert ok, "正例应 pass，fail=%s" % _fails(rec)
        assert rec["result"] == "pass" and rec["team"] == "stubteam"
        canary_pass = [c["check"] for c in rec["sections"]["canary"]
                       if c["level"] == "pass"]
        assert any("canary_f1_mono" in c and "recall" in c for c in canary_pass), \
            canary_pass
        assert any("canary_f7_silence" in c for c in canary_pass), canary_pass

        # ---- 负例 1：schema 旧版（v2 存档）----
        sub2 = build_submission(tmp, team="oldschema",
                                schema="echo_gap/v2")
        ok2, rec2 = pk_intake.run_intake(sub2, CANARY, intake_out="")
        assert not ok2 and any("schema" in c for c in _fails(rec2)), _fails(rec2)

        # ---- 负例 2：gain_sig 与当期标定不一致 ----
        sub3 = build_submission(tmp, team="badgain", gain_sig="ffffffff")
        ok3, rec3 = pk_intake.run_intake(sub3, CANARY, intake_out="")
        assert not ok3 and any("gain_sig" in c for c in _fails(rec3)), _fails(rec3)

        # ---- 负例 3：runner 引用 vault 路径（盲测资产）----
        sub4 = build_submission(
            tmp, team="vaultleak",
            runner_src=STUB_RUNNER + u"\n# tuned on F:\\\\ModelPK-chroma12v1\\\\_vault\n")
        ok4, rec4 = pk_intake.run_intake(sub4, CANARY, intake_out="")
        assert not ok4 and any("盲测资产" in c for c in _fails(rec4)), _fails(rec4)

        # ---- 负例 4：事件越域（note=999）----
        bad_runner = STUB_RUNNER.replace("bad_note = False",
                                         "bad_note = True")
        sub5 = build_submission(tmp, team="badnote", runner_src=bad_runner)
        ok5, rec5 = pk_intake.run_intake(sub5, CANARY, intake_out="")
        assert not ok5 and any("越域" in c for c in _fails(rec5)), _fails(rec5)

        # ---- 负例 5：F1 段零检出（功能性粗筛）----
        deaf_runner = STUB_RUNNER.replace("act = rms > 0.01",
                                          "act = rms > 99.0")
        sub6 = build_submission(tmp, team="deaf", runner_src=deaf_runner)
        ok6, rec6 = pk_intake.run_intake(sub6, CANARY, intake_out="")
        assert not ok6 and any("recall" in c for c in _fails(rec6)), _fails(rec6)

        print("test_pk_intake OK：正例 pass（桩 runner 过 canary F1/F2/F7）+ "
              "5 类负例驳回（schema/gain_sig/vault 引用/越域/零检出）")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
