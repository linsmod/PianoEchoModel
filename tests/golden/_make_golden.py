# -*- coding: utf-8 -*-
"""_make_golden.py -- 生成 R7 金标准夹具（tests/golden/，委员会参考实现口径）

金标准 = 固定的合成概率矩阵 + GT 事件，走「frames_to_events + gap_metrics +
summarize」全链，期望值逐位入库。双方评测器改动任何指标代码都必须先更新
golden 并在报告第 0 节声明（R7）；test_golden_parity.py 保证本仓库的实现
与夹具逐位一致（浮点精确相等：所有输出都是确定性运算，无并行/随机）。

跑法（生成/重生成）：
  H:\\Python\\Python310\\python.exe tests\\golden\\_make_golden.py
产物：
  golden_inputs.npz     p_note/note/onset/vel/pedal/dur（确定性合成）
  golden_gt.json        GT 事件（sample 口径，与 events.jsonl/load_gt 一致）
  golden_expected.json  期望的 pred 事件 + 行指标 + 汇总（mean/micro/coverage）
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))   # 仓库根（tests/golden 的上两级）
sys.path.insert(0, ROOT)

from infer_stageB import frames_to_events            # noqa: E402
import pk_stats                                      # noqa: E402

SR = 48000
HOP_MS = 6.0
THR = 0.9
ON_REL = 0.6                          # 解码 profile 的默认回溯系数
SEED = 20261024


def build_inputs():
    """确定性合成：一段旋律 + 同键连击 + 假阳性 blob（考验匹配/回溯/汇总）。"""
    rng = np.random.RandomState(SEED)
    T = 320                                   # 320 帧 × 6ms = 1.92s
    N = 88
    note = np.zeros((T, N), np.uint8)
    onset = np.zeros((T, N), np.uint8)
    vel = np.zeros((T, N), np.uint8)
    dur = np.zeros((T, N), np.float32)        # log1p 域
    p_note = np.zeros((T, N), np.float32)
    pedal = np.zeros((T, 3), np.float32)
    pedal[100:180, 0] = 1.0                   # 一段延音踏板

    # 旋律：note=21+k，音序 + 时值（帧行程），中间一个同键连击
    plan = [(21, 30), (23, 25), (25, 40), (21, 20),   # 21 在 t=95 再按（连击）
            (28, 35), (30, 30), (32, 50)]
    t = 5
    for k, d in plan:
        onset[t, k] = 1
        note[t:t + d, k] = 1
        vel[t:t + d, k] = int(rng.randint(4, 30))
        dur[t, k] = np.log1p(float(d) - 1.0)
        # 概率场：起音后爬坡（考验 on_rel 回溯），平台 0.93，释放前微降
        ramp = np.minimum(np.arange(d) / 8.0, 1.0)
        p_note[t:t + d, k] = 0.55 + 0.40 * ramp - 0.02 * (np.arange(d) > d - 4)
        t += d + int(rng.randint(3, 8))       # 音间空隙（下降沿可辨）
    # 尾部一个 note 悬着不释放（dur 头口径会补 off；edge 口径悬到段尾）
    onset[t, 33] = 1
    note[t:T, 33] = 1
    vel[t:T, 33] = 20
    dur[t, 33] = np.log1p(float(T - t) + 9.0)   # dur 故意偏大（考验 dur MAE）
    p_note[t:T, 33] = 0.94
    # 假阳性 blob：短促、概率 0.62（过 0.5 但不过 0.9 判决，考验 thr 校准）
    for tf, k in ((12, 40), (14, 40), (16, 40), (150, 45), (152, 45)):
        p_note[tf, k] = 0.62
        note[tf, k] = 0                        # GT 里没有这些
    # GT 侧没有但概率高过判决阈的「幻觉」（FP，进指标）
    p_note[200:208, 50] = 0.95
    return {"p_note": p_note, "note": note, "onset": onset, "vel": vel,
            "pedal": pedal, "dur": dur}


def gt_events(inp):
    """GT 事件（sample 口径）：note 上升沿为起音、下降沿为止音（与
    eval_echo_gap.load_gt 的输入同构）。"""
    note = inp["note"]
    vel = inp["vel"]
    T, N = note.shape
    out = []
    for k in range(N):
        col = note[:, k].astype(np.int8)
        d = np.diff(np.concatenate([[0], col, [0]]))
        for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            out.append({"sample": int(s * HOP_MS / 1000.0 * SR),
                        "note": 21 + k,
                        "velocity": int(round(float(vel[s, k])
                                              * 127.0 / 31.0)),
                        "on": True})
            out.append({"sample": int(e * HOP_MS / 1000.0 * SR),
                        "note": 21 + k, "velocity": 0, "on": False})
    out.sort(key=lambda e: e["sample"])
    return out


def run_pipeline(inp, gt):
    """被测链路（与推理/评测同口径）：判决 -> frames_to_events（edge off +
    on_rel 回溯）-> gap_metrics -> summarize。"""
    p_note = inp["p_note"]
    nb = p_note > THR
    evs = frames_to_events(nb, inp["onset"] > 0.5, inp["vel"], inp["pedal"],
                           hop_ms=HOP_MS, smooth=3, min_on=6, min_off=3,
                           dur=inp["dur"], p_note=p_note,
                           on_rel=THR * ON_REL)
    pred = [{"t_sec": float(e["t_sec"]), "status": e["status"],
             "note": int(e["note"]),
             "velocity": int(e.get("velocity", 100))}
            for e in evs if e["status"] in ("note_on", "note_off")]
    row = pk_stats.gap_metrics(pred, gt, SR)
    row["name"] = "golden_seg"
    row["ms"] = 42.0
    row["gt_off_notes"] = sum(1 for e in gt if not e["on"])
    summ = pk_stats.summarize([row])
    return pred, row, summ


def empty_pred_case(gt):
    """R9 空预测用例（2026-10-25 增）：有 GT off 事件、预测为空 ->
    micro.off_f1 必须显式 None（此前 op+orr==0 会除零崩溃）。"""
    row = pk_stats.gap_metrics([], gt, SR)
    row["name"] = "golden_empty"
    row["ms"] = 42.0
    row["gt_off_notes"] = sum(1 for e in gt if not e["on"])
    summ = pk_stats.summarize([row])
    return {"micro": summ["micro"], "coverage": summ["coverage"]}


def main():
    inp = build_inputs()
    gt = gt_events(inp)
    pred, row, summ = run_pipeline(inp, gt)
    expected = {"params": {"sr": SR, "hop_ms": HOP_MS, "thr": THR,
                           "on_rel": ON_REL, "smooth": 3, "min_on": 6,
                           "min_off": 3, "off_from": "edge"},
                "pred_events": pred,
                "row": {k: v for k, v in row.items() if k != "name"},
                "mean": summ["mean"], "micro": summ["micro"],
                "coverage": summ["coverage"],
                "empty_pred": empty_pred_case(gt)}
    np.savez_compressed(os.path.join(HERE, "golden_inputs.npz"), **inp)
    with open(os.path.join(HERE, "golden_gt.json"), "w",
              encoding="utf-8") as f:
        json.dump(gt, f, ensure_ascii=False)
    with open(os.path.join(HERE, "golden_expected.json"), "w",
              encoding="utf-8") as f:
        json.dump(expected, f, ensure_ascii=False, indent=1)
    print("golden 已生成：inputs=%d 帧，GT=%d 事件，pred=%d 事件，F1=%s"
          % (inp["note"].shape[0], len(gt), len(pred), row["f1"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
