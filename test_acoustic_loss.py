# -*- coding: utf-8 -*-
"""
test_acoustic_loss.py -- masked_db_loss 算子单测（不需要训练/数据集）

验证 train_acoustic.masked_db_loss 的每条行为：
  1. 反归一化正确（pred_norm==0 时 pred==mean，误差=|mean-db|）
  2. padding 帧不参与（往 padding 帧里塞垃圾不改变 loss）
  3. bin 活跃度加权：帧内 max 的 bin 权重 1.0，低于 max-50dB 的 bin 权重 0.2
  4. 阈值是「相对每帧自身 max」的：-49.9dB 活跃、-50.1dB 静音（两个不同
     能量级的帧各自独立判）
  5. 梯度只从非 padding 位置流过
  6. dBFS>-50 帧门控：静音帧整帧剔除
  7. 可听下限 db_floor=-120：db<=-120 的 bin 权重 0

用法：
  pytorch.bat test_acoustic_loss.py
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from train_acoustic import masked_db_loss      # noqa: E402


def test_denorm():
    """pred_norm 全 0：反归一化后 pred==mean，loss==对 |mean-db| 的加权平均。"""
    mean = torch.tensor([[[10.0, -20.0]]])
    std = torch.tensor([[[2.0, 0.5]]])
    db = torch.tensor([[[12.0, -18.0]]])
    mask = torch.ones(1, 1, dtype=torch.bool)
    # 两个 bin 的权重都是 1（各自是本帧 max）
    loss = masked_db_loss(torch.zeros(1, 1, 2), db, mask, mean, std)
    assert abs(float(loss) - 2.0) < 1e-6, float(loss)   # |10-12|=2, |−20+18|=2
    print("test_denorm OK: 反归一化在 dB 域生效，误差就是字面 dB")


def test_padding_ignored():
    """padding 帧塞大垃圾：loss 不变（垃圾帧权重 0）。"""
    mean = torch.zeros(1, 1, 1)
    std = torch.ones(1, 1, 1)
    db = torch.zeros(1, 2, 1)
    mask = torch.tensor([[True, False]])
    pred_clean = torch.zeros(1, 2, 1)
    pred_dirty = pred_clean.clone()
    pred_dirty[0, 1, 0] = 1000.0                    # padding 帧 1000dB 误差
    l1 = float(masked_db_loss(pred_clean, db, mask, mean, std))
    l2 = float(masked_db_loss(pred_dirty, db, mask, mean, std))
    assert l1 == 0.0 and l2 == 0.0, (l1, l2)
    print("test_padding_ignored OK: padding 帧不参与（连梯度都没有）")


def test_bin_weights():
    """一帧两个 bin：max bin 误差权重 1.0，低于 max-50dB 的 bin 权重 0.2。"""
    mean = torch.zeros(1, 1, 2)
    std = torch.ones(1, 1, 2)
    db = torch.tensor([[[-80.0, -30.0]]])           # 帧 max=-30：bin0=-80(低50)静音
    mask = torch.ones(1, 1, dtype=torch.bool)
    pred = torch.tensor([[[0.0, 0.0]]])             # pred=0：误差 80 与 30
    loss = float(masked_db_loss(pred, db, mask, mean, std))
    expect = (80.0 * 0.2 + 30.0 * 1.0) / (0.2 + 1.0)  # ≈ 38.33
    assert abs(loss - expect) < 1e-4, (loss, expect)
    print("test_bin_weights OK: 活跃 bin 权重 1.0 / 静音 bin 0.2（%.2f dB）" % loss)


def test_relative_threshold():
    """阈值是相对每帧自身 max 的：帧内 max-49.9 的 bin 活跃、max-50.1 的
    静音；弱帧（底噪帧）独立按自己的 max 判，不因帧弱而全体失权。"""
    mean = torch.zeros(1, 2, 1)
    std = torch.ones(1, 2, 1)
    # 帧0 max=0：-49.9 活跃 / -50.1 静音；帧1 max=-90：-139.9 活跃 / -140.1 静音
    db = torch.tensor([[[0.0, -49.9, -50.1],
                        [-90.0, -139.9, -140.1]]])
    mask = torch.ones(1, 2, dtype=torch.bool)
    pred = torch.zeros(1, 2, 3)
    # db_floor=-1000 关掉可听下限，单独测相对规则（下限行为见 test_db_floor：
    # 否则帧1 的 -139.9/-140.1 两个 bin 会被 -120 下限剔除）
    loss = float(masked_db_loss(pred, db, mask, mean, std, db_floor=-1000.0))
    expect = (49.9 + 50.1 * 0.2 + 90.0 + 139.9 + 140.1 * 0.2) / (2.2 + 2.2)
    assert abs(loss - expect) < 1e-4, (loss, expect)
    print("test_relative_threshold OK: 阈值按帧内相对 max 判（底噪帧同样参与）")


def test_gradient_only_where_masked_in():
    """反向：padding 帧的 pred 梯度必须为 0。"""
    mean = torch.zeros(1, 2, 1)
    std = torch.ones(1, 2, 1)
    db = torch.tensor([[[1.0], [1.0]]])
    mask = torch.tensor([[True, False]])
    pred = torch.zeros(1, 2, 1, requires_grad=True)
    loss = masked_db_loss(pred, db, mask, mean, std)
    loss.backward()
    g = pred.grad[0, :, 0]
    assert g[0].item() != 0.0 and g[1].item() == 0.0, g.tolist()
    print("test_gradient_only_where_masked_in OK: 梯度不流过 padding")


def test_dbfs_gate():
    """dBFS>-50 帧门控（masked_db_loss 的 dbfs 参数）：静音帧整帧剔除——
    真静音帧的 bin 会低到 -150dB 以下，0.2 的静音权重也压不住 150dB 误差。"""
    mean = torch.zeros(1, 2, 1)
    std = torch.ones(1, 2, 1)
    db = torch.tensor([[[1.0], [1.0]]])
    dbfs = torch.tensor([[-10.0, -70.0]])                # 帧1 整帧底噪
    mask = torch.ones(1, 2, dtype=torch.bool)
    pred = torch.zeros(1, 2, 1)
    l_off = float(masked_db_loss(pred, db, mask, mean, std))          # 不传 dbfs：两帧都算
    l_on = float(masked_db_loss(pred, db, mask, mean, std, dbfs=dbfs))  # 只算帧0
    assert abs(l_off - 1.0) < 1e-6 and abs(l_on - 1.0) < 1e-6
    # 误差不对称时差异可见：底噪帧 4dB 误差被门控剔除
    db2 = torch.tensor([[[0.0], [4.0]]])
    l_off2 = float(masked_db_loss(pred, db2, mask, mean, std))          # (0+4)/2=2
    l_on2 = float(masked_db_loss(pred, db2, mask, mean, std, dbfs=dbfs))  # 0
    assert abs(l_off2 - 2.0) < 1e-6 and abs(l_on2 - 0.0) < 1e-6
    # padding 帧叠加门控：mask=0 的帧即使 dbfs 高也不参与
    mask2 = torch.tensor([[False, True]])
    l_pad = float(masked_db_loss(pred, db2, mask2, mean, std, dbfs=dbfs))
    assert l_pad == 0.0, l_pad
    print("test_dbfs_gate OK: 静音帧（dbfs<=-50）整帧剔除，且不破 padding 门控")


def test_db_floor():
    """可听下限（db_floor=-120）：db<=-120 的 bin 权重 0，即使它还挂着
    0.2 的静音权重——谷底 bin 的上百 dB 误差不许淹没 audible 区域。"""
    mean = torch.zeros(1, 1, 2)
    std = torch.ones(1, 1, 2)
    mask = torch.ones(1, 1, dtype=torch.bool)
    pred = torch.zeros(1, 1, 2)
    # 帧 max=10：bin0 活跃；bin1=-150 既是静音(0.2)又在下限之下
    db = torch.tensor([[[10.0, -150.0]]])
    l_on = float(masked_db_loss(pred, db, mask, mean, std))                # bin1 剔除
    l_off = float(masked_db_loss(pred, db, mask, mean, std, db_floor=-1000.0))
    assert abs(l_on - 10.0) < 1e-6, l_on
    assert abs(l_off - (10.0 + 150.0 * 0.2) / 1.2) < 1e-4, l_off   # ≈33.33
    # 边界：-119.9（>下限）保留 0.2 权重；-120.1 剔除
    db_keep = torch.tensor([[[10.0, -119.9]]])
    l_keep = float(masked_db_loss(pred, db_keep, mask, mean, std))
    assert abs(l_keep - (10.0 + 119.9 * 0.2) / 1.2) < 1e-4, l_keep
    db_drop = torch.tensor([[[10.0, -120.1]]])
    l_drop = float(masked_db_loss(pred, db_drop, mask, mean, std))
    assert abs(l_drop - 10.0) < 1e-6, l_drop
    # 下限叠加 dbfs 帧门控：有声帧的谷底同样被剔
    db2 = torch.tensor([[[0.0, -160.0]]])
    dbfs = torch.tensor([[-20.0]])
    l2 = float(masked_db_loss(pred, db2, mask, mean, std, dbfs=dbfs))
    assert abs(l2 - 0.0) < 1e-6, l2
    print("test_db_floor OK: db<=-120 的 bin 权重 0，边界 -119.9/-120.1 分界正确")


if __name__ == "__main__":
    test_denorm()
    test_padding_ignored()
    test_bin_weights()
    test_relative_threshold()
    test_gradient_only_where_masked_in()
    test_dbfs_gate()
    test_db_floor()
    print("ALL PASS")
