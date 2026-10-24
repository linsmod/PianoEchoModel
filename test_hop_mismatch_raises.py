# -*- coding: utf-8 -*-
"""test_hop_mismatch_raises.py -- R19 红线：hop 不一致必须报错退出（守护 R20）

hop 是「帧 t ↔ 时刻」的唯一换算，错位 = 监督/评测整体拉伸。历史上靠人守
（注释与文档），R20 起统一为 pk_contract.check_hop_ms 的机制闸：训练入口
（train_acoustic/train_bridge）对 pack trailer 的 hop 硬校验，不一致直接
退出（exit 2），不许静默错位。

本测试：
  T1  check_hop_ms(≠6ms) 抛 ValueError；6ms 通过；
  T2  两个训练入口确实调用了 check_hop_ms（源级断言，防被静默删掉）。

跑法：H:\\Python\\Python310\\python.exe test_hop_mismatch_raises.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pk_contract                                    # noqa: E402


def main():
    # T1：机制本身
    try:
        pk_contract.check_hop_ms(5.0, where="legacy")
        print("!! check_hop_ms(5.0) 没有抛错")
        return 1
    except ValueError:
        pass
    assert pk_contract.check_hop_ms(6.0) == 6.0
    assert pk_contract.check_hop_ms("6.0") == 6.0     # 字符串数字也接受

    # T2：训练入口必须调用（源级断言）
    for f in ("train_acoustic.py", "train_bridge.py"):
        src = open(os.path.join(HERE, f), encoding="utf-8").read()
        assert "check_hop_ms" in src, "%s 没有调用 check_hop_ms（hop 硬闸被移除？）" % f

    print("test_hop_mismatch_raises OK：5ms 被拒、6ms 通过、训练入口已挂闸")
    return 0


if __name__ == "__main__":
    sys.exit(main())
