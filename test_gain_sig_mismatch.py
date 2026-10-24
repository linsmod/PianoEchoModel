# -*- coding: utf-8 -*-
"""test_gain_sig_mismatch.py -- R19 红线：渲染标定不一致必须告警/拒绝

渲染标定（gain_config.json）一变 = 训练数据的绝对电平尺度变了，声学代理/
主模型的 CQT 口径错位（错 10dB 也不报错，静默学歪）。ckpt 契约带 gain_sig，
ckpt_meta.verify 在不一致时必须给出 warning（train_bridge 加载代理是硬
退出，这里校验 verify 的告警路径）。

跑法：H:\\Python\\Python310\\python.exe test_gain_sig_mismatch.py
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ckpt_meta import gain_info, verify               # noqa: E402


def _fake_acoustic_ck(gain_sig):
    """最小声学代理 ck（stage 推断 = acoustic，跳过架构重建）。"""
    return {"model": {"pos": torch.zeros(1)},
            "contract": {"gain_sig": gain_sig, "hop_ms": 6.0,
                         "stats_md5": "", "arch_sig": ""},
            "val": {"mae_db": 6.0},          # -> _infer_stage = acoustic
            "cfg": {"n_bins": 295}}


def main():
    real_sig, real_info = gain_info()
    if not real_sig:
        print("!! 当前仓库没有可用的 gain_config 标定，测试无法进行")
        return 1

    # T1 标定一致 -> 无标定告警
    v_ok = verify(_fake_acoustic_ck(real_sig), expect_stage=None)
    assert not any("渲染标定" in w for w in v_ok["warnings"]), v_ok["warnings"]

    # T2 标定不一致 -> 必须出现「渲染标定」告警（信息里给出双方 sig）
    v_bad = verify(_fake_acoustic_ck("f" * 32), expect_stage=None)
    hit = [w for w in v_bad["warnings"] if "渲染标定" in w]
    assert hit, "标定不一致未告警：%s" % v_bad["warnings"]
    assert real_sig[:8] in hit[0] and "ffff" in hit[0], hit[0]
    assert v_bad["info"].get("gain_match") is False

    # T3 旧 ckpt 没记录标定 -> 提示性 warning（无法确认）
    v_old = verify({"model": {"pos": torch.zeros(1)},
                    "contract": {}, "val": {"mae_db": 6.0},
                    "cfg": {"n_bins": 295}}, expect_stage=None)
    assert any("没记录渲染标定" in w for w in v_old["warnings"])

    print("test_gain_sig_mismatch OK：一致静默、不一致告警（%s… vs %s…）、"
          "缺失提示" % (real_sig[:8], "f" * 8))
    return 0


if __name__ == "__main__":
    sys.exit(main())
