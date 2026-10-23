# -*- coding: utf-8 -*-
"""
gain_config.py -- 全局渲染增益标定（固定 gain，替代「逐段按峰值归一化」）

数据在 gain_config.json（标定记录）；**没有就自动生成一份默认的**
（gain=1.0、calibrated=false），有就读它。各处直接 import：

    from gain_config import GAIN, REF_PEAK, TARGET_PEAK, CALIBRATED
    # 或
    import gain_config;  gain_config.GAIN

标定（实测一次 raw 渲染的峰值，写回 json）：
    H:\\Python\\Python310\\python.exe gain_config.py --calibrate
    H:\\Python\\Python310\\python.exe gain_config.py --check

为什么不用逐段按峰值归一化：钢琴 VST 的 raw 峰值横跨 ~38dB（实测：弱音
0.0034 / 中音 vel100 0.089 / 强音 0.278 / 三和弦 0.295），按每段峰值归一化
会把这些差异全抹平——每段都变成 0.9，「力度」这个标签在音量上就没了（只剩
音色里那点暗示）。固定增益：所有片段乘同一个 g——片段内部的相对电平（力度、
片段间的相对响度）全部保留，同时给出与数据集内容无关的外部尺度（跨数据集
可比、可混训）。

⚠️ 换 VST / 改插件默认参数（音色、混响、力度曲线）/ 改采样率后必须重标，
否则新旧数据的绝对尺度对不上，norm.json / pack / ckpt 全部失配。
"""
import argparse
import datetime
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.environ.get("PYASIO_GAIN_CFG",
                              os.path.join(HERE, "gain_config.json"))

# 标定内容（固定写死 → 可复跑复测）：中音区三和弦 C4-E4-G4，vel=100，0.8s。
# 中音区共鸣最强、音量有代表性；用和弦是因为它比单音更响，定标偏保守 →
# 实际数据的峰值都低于 target_peak → 不会削顶。
CALIB = {"pitches": [60, 64, 67], "velocity": 100, "duration_sec": 0.8,
         "tail_s": 0.35, "sample_rate": 48000, "block": 512}
TARGET_PEAK = 0.35        # 目标峰值（-9 dBFS，给 VST 正常 gain 留余量）

_DEFAULT = {
    "calibrated": False,
    "ref_peak": 0.0,
    "target_peak": TARGET_PEAK,
    "gain": 1.0,
    "calib": dict(CALIB),
    "vst": {"name": "", "path": ""},
    "measured_at": "",
    "note": "未标定：gain=1.0（不缩放，原始电平）。"
            "跑 python gain_config.py --calibrate 生成标定",
}


def save_config(cfg, path=None):
    p = path or CONFIG_PATH
    with open(p, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    return p


def load_config(path=None, create=True):
    """读标定配置；没有就生成一份默认的（create=False 则不落盘）。"""
    p = path or CONFIG_PATH
    cfg = None
    try:
        with open(p, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception:                                     # noqa: BLE001
        cfg = None
    if not isinstance(cfg, dict):
        cfg = dict(_DEFAULT)
        if create:
            save_config(cfg, p)
    else:
        merged = dict(_DEFAULT)
        merged.update(cfg)
        cfg = merged
    return cfg


# 模块级：全项目各处 import 这些
CONFIG = load_config()
GAIN = float(CONFIG.get("gain") or 1.0)
REF_PEAK = float(CONFIG.get("ref_peak") or 0.0)
TARGET_PEAK = float(CONFIG.get("target_peak") or TARGET_PEAK)
CALIBRATED = bool(CONFIG.get("calibrated"))


def reload_config(path=None):
    """重新读配置（标定写回后调用）。"""
    global CONFIG, GAIN, REF_PEAK, TARGET_PEAK, CALIBRATED
    CONFIG = load_config(path)
    GAIN = float(CONFIG.get("gain") or 1.0)
    REF_PEAK = float(CONFIG.get("ref_peak") or 0.0)
    TARGET_PEAK = float(CONFIG.get("target_peak") or 0.35)
    CALIBRATED = bool(CONFIG.get("calibrated"))
    return CONFIG


def sig():
    """标定指纹（12 位）：标定变了 → 指纹变 → 训练/推理侧据此判兼容。

    只取影响音频尺度的字段（gain / ref_peak / target_peak / 标定内容 / 插件），
    测量时间不算（重测同一套参数也会变时间）。
    """
    import hashlib
    c = CONFIG or {}
    key = json.dumps({
        "gain": c.get("gain"),
        "ref_peak": c.get("ref_peak"),
        "target_peak": c.get("target_peak"),
        "calib": c.get("calib"),
        "vst": (c.get("vst") or {}).get("name"),
    }, sort_keys=True, ensure_ascii=False)
    return hashlib.md5(key.encode("utf-8")).hexdigest()[:12]


def info():
    """标定参数（写进 ckpt 契约 / 数据 meta，供溯源与兼容校验）。"""
    c = CONFIG or {}
    return {
        "sig": sig(),
        "gain": c.get("gain"),
        "ref_peak": c.get("ref_peak"),
        "target_peak": c.get("target_peak"),
        "calib": c.get("calib") or {},
        "vst": (c.get("vst") or {}).get("name", ""),
        "measured_at": c.get("measured_at", ""),
    }


def calibrate(vst_path=None, write=True):
    """实测标定：渲染标定内容（raw，不缩放）→ 峰值 → 写回配置。"""
    sys.path.insert(0, HERE)
    from vst_render import close_renderer, get_renderer, _default_piano_vst
    import numpy as np

    vp = vst_path or _default_piano_vst()
    c = CONFIG.get("calib") or CALIB
    pitches = list(c.get("pitches") or CALIB["pitches"])
    vel = int(c.get("velocity", CALIB["velocity"]))
    dur = float(c.get("duration_sec", CALIB["duration_sec"]))
    tail = float(c.get("tail_s", CALIB["tail_s"]))
    sr = int(c.get("sample_rate", CALIB["sample_rate"]))
    block = int(c.get("block", CALIB["block"]))
    off = int(dur * sr)
    evs = [(0, 0x90, p, vel) for p in pitches]
    evs += [(off, 0x80, p, 0) for p in pitches]
    print("VST: %s" % vp, flush=True)
    print("标定内容：%s vel=%d dur=%.1fs（raw，不缩放）"
          % (pitches, vel, dur), flush=True)
    r = get_renderer(vst_path=vp, sr=sr, block=block, tail_s=tail,
                     flush_s=0.5, gain=1.0)
    try:
        out = r.render(evs, tail_s=tail)
    finally:
        close_renderer()
    ref = float(np.abs(out).max())
    g = TARGET_PEAK / max(ref, 1e-9)
    print("实测 raw 峰值 = %.4f (%.1f dBFS)"
          % (ref, 20 * np.log10(max(ref, 1e-9))), flush=True)
    print("GAIN = target/ref = %.2f/%.4f = %.4f" % (TARGET_PEAK, ref, g), flush=True)
    peak_after = float(np.abs(out).max()) * g
    print("标定内容乘 g 后峰值 = %.3f（离削顶 0.999 还有 %.3f）"
          % (peak_after, 0.999 - peak_after), flush=True)
    cfg = dict(CONFIG)
    cfg.update({"calibrated": True, "ref_peak": round(ref, 6),
                "target_peak": TARGET_PEAK, "gain": round(g, 6),
                "calib": {"pitches": pitches, "velocity": vel,
                          "duration_sec": dur, "tail_s": tail,
                          "sample_rate": sr, "block": block},
                "vst": {"name": os.path.basename(vp), "path": vp},
                "measured_at": datetime.datetime.now().isoformat(
                    timespec="seconds"),
                "note": ""})
    if write:
        p = save_config(cfg)
        print("已写 %s" % p, flush=True)
        reload_config()
    return cfg


def main():
    ap = argparse.ArgumentParser(description="全局渲染增益标定")
    ap.add_argument("--calibrate", action="store_true",
                    help="实测标定并写回 %s" % os.path.basename(CONFIG_PATH))
    ap.add_argument("--check", action="store_true", help="只打印当前配置")
    args = ap.parse_args()
    if args.calibrate:
        calibrate()
        return 0
    print("配置 %s" % CONFIG_PATH)
    print("  calibrated=%s  ref_peak=%.4f  target_peak=%.2f  gain=%.4f"
          % (CALIBRATED, REF_PEAK, TARGET_PEAK, GAIN))
    print("  vst=%s  标定于 %s" % (CONFIG.get("vst", {}).get("name", "?"),
                                   CONFIG.get("measured_at", "?")))
    if not CALIBRATED:
        print("  ⚠ 未标定：渲染用 gain=1.0（不缩放）。"
              "跑 python gain_config.py --calibrate 生成标定")
    return 0


if __name__ == "__main__":
    sys.exit(main())
