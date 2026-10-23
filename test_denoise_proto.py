# -*- coding: utf-8 -*-
"""test_denoise_proto.py -- infer_stageB.denoise 提交口径的单元测试（无需数据）

为什么测这个：复述「不管输入都吐同一串音」的根因在提交口径——
旧口径按 |p-0.5| 排序提交 0/1（负例天然更"自信"），把阈值化的 0 写进可见
MIDI 后，模型（训练时学的就是"看可见邻居"）据此把后面的音符判成静音。
这里用假模型把该机制固定成断言：

  T1  commit="all" 在「可见上下文变多 -> 后段音符概率被压下去」时丢音符；
      commit="pos" 不丢（复现 + 回归）
  T2  commit="pos" 从不给负例解掩（可见 MIDI 里绝不出现被提交的 0）
  T3  init="aux" 不再写死可见 MIDI（第一次前向的 mask 全 True），
      只给 aux 正例加 logit 先验
  T4  rounds=1（默认）只前向 2 次（1 次判完 + 1 次取力度/时长）
  T5  onset 必须落在 note=1 的格子上（一致性后处理）

跑法：H:\\Python\\Python310\\python.exe test_denoise_proto.py
"""
import sys

import torch
import torch.nn as nn

from infer_stageB import denoise

N = 88
T = 40
NEG_P = 0.02            # 负例概率（|p-0.5|=0.48，天然"自信"）
POS_P = 0.70            # 音符概率（|p-0.5|=0.20，排在负例后面）


def _logit(p):
    return float(torch.logit(torch.tensor(float(p))))


class FakeModel(nn.Module):
    """按「可见比例」调节音符概率的假模型，模拟真实模型的可见上下文依赖。

    note[i] = POS_P * (1 - visible_ratio) + NEG_P * visible_ratio
    —— 可见格子越多，越倾向判静音（这就是死亡螺旋的机制）。
    aux_prob 给 init="aux" 用。
    """

    def __init__(self, pos_mask, aux_mask=None, visible_kill=True, aux_p=NEG_P):
        super().__init__()
        self.n_notes, self.n_pedal, self.n_vel = N, 3, 32
        self.dur_head = nn.Linear(1, 1)           # 只是让 hasattr 为真
        self.register_buffer("pos", pos_mask.clone().float())
        self.aux = (aux_mask.clone().float() if aux_mask is not None
                    else torch.zeros_like(pos_mask.float()))
        self.visible_kill = bool(visible_kill)
        self.aux_p = float(aux_p)                 # aux 格子的"主模型基础概率"
        self.calls = []                           # (mask 快照, 已解掩格子数)

    def forward(self, note, onset, velocity, pedal, masks=None, audio=None):
        B, T_, _ = note.shape
        vis = 0.0
        if masks is not None:
            vis = float((~masks["note"]).float().mean())
            self.calls.append(({k: v.clone() for k, v in masks.items()}, vis))
        k = 1.0 if not self.visible_kill else max(0.0, 1.0 - vis)
        pos = self.pos[:T_].float()
        # aux 格子：主模型给"边缘概率"（低于 0.5，靠 aux 先验才能翻过来）
        p = (pos * POS_P * k
             + (1.0 - pos) * (self.aux[:T_].float() * self.aux_p
                              + (1.0 - self.aux[:T_].float()) * NEG_P))
        p = p.clamp(1e-4, 1 - 1e-4)
        aux = (self.aux[:T_].float() * 0.99 + 0.01).clamp(1e-4, 1 - 1e-4)
        vel = torch.zeros(B, T_, N, self.n_vel, device=note.device)
        vel[..., 20] = 4.0                        # 力度桶 20
        return {"note": torch.logit(p).unsqueeze(0).expand(B, -1, -1),
                "onset": torch.full((B, T_, N), _logit(0.9), device=note.device),
                "dur": torch.full((B, T_, N), 2.0, device=note.device),
                "velocity": vel,
                "pedal": torch.full((B, T_, 3), _logit(NEG_P), device=note.device),
                "aux_note": torch.logit(aux).unsqueeze(0).expand(B, -1, -1)}


def _pos_mask(n_pos=40, seed=0):
    m = torch.zeros(T, N, dtype=torch.bool)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(T * N, generator=g)[:n_pos]
    m.view(-1)[idx] = True
    return m


def _run(model, rounds, commit, init="zero", with_audio=False):
    # 假模型不看音频；init="aux" 需要 audio 非 None 才会走先验分支
    audio = torch.zeros(1, T, 384) if with_audio else None
    return denoise(model, audio, T, rounds=rounds, init=init, commit=commit, B=1)


def t1_commit_pos_keeps_notes():
    pos = _pos_mask()
    n_pos = int(pos.sum())
    res = {}
    for commit in ("all", "pos"):
        m = FakeModel(pos)
        note = _run(m, rounds=6, commit=commit)[0][0]
        res[commit] = int((note > 0.5).sum())
    assert res["all"] < n_pos // 2, "旧口径本应丢音符，实际保留 %d/%d" % (
        res["all"], n_pos)
    assert res["pos"] == n_pos, "pos 口径应保留全部音符：%d/%d" % (
        res["pos"], n_pos)
    print("  T1 ok：丢音符 all=%d / pos=%d（共 %d）" % (res["all"], res["pos"], n_pos))


def t2_pos_never_unmasks_negatives():
    pos = _pos_mask()
    m = FakeModel(pos)
    _run(m, rounds=6, commit="pos")
    assert len(m.calls) >= 2
    # 只看循环内的前向：最后一次是"收尾精修"，它有意全解掩（只为取力度/时长，
    # 已经没有任何格子需要预测），不算提交
    loop_calls = [(masks, vis) for masks, vis in m.calls
                  if bool(masks["note"].any())]
    assert len(loop_calls) == 6, "应有 6 次循环前向，实际 %d" % len(loop_calls)
    for masks, _vis in loop_calls:
        opened = ~masks["note"][0]
        assert not bool((opened & ~pos).any()), \
            "pos 口径把负例解掩了（可见 MIDI 出现被提交的 0）"
    print("  T2 ok：%d 次循环前向，被解掩格子全是正例" % len(loop_calls))


def t3_aux_prior_without_visible_midi():
    pos = _pos_mask(n_pos=0)                    # 主模型对所有格子都判静音
    aux = _pos_mask(n_pos=12, seed=7)           # 只有 aux 头认为这些格子在响
    # 主模型在 aux 格子上只给 0.35（边缘概率）：不加先验翻不过来
    m0 = FakeModel(pos, aux_mask=aux, aux_p=0.35)
    n0 = int((_run(m0, rounds=1, commit="pos", init="zero")[0][0] > 0.5).sum())
    m1 = FakeModel(pos, aux_mask=aux, aux_p=0.35)
    note = _run(m1, rounds=1, commit="pos", init="aux", with_audio=True)[0][0]
    # 第一次前向的 mask 必须全 True（不许把 aux 结果写成可见 MIDI）
    assert bool(m1.calls[0][0]["note"].all()), "init=aux 把可见 MIDI 写死了"
    n1 = int((note > 0.5).sum())
    want = int(aux.sum())
    assert n0 == 0, "不加先验时不应有音符，实际 %d" % n0
    assert n1 == want, "aux 先验应点亮 %d 格，实际 %d" % (want, n1)
    print("  T3 ok：首次前向全掩；aux 先验把 %d 个边缘格子点起来（无先验 0）" % n1)


def t4_single_round_two_forwards():
    pos = _pos_mask()
    m = FakeModel(pos)
    _run(m, rounds=1, commit="pos")
    assert len(m.calls) == 2, "rounds=1 应只前向 2 次（判定+精修），实际 %d" % len(m.calls)
    print("  T4 ok：rounds=1 -> %d 次前向" % len(m.calls))


def t5_onset_subset_of_note():
    pos = _pos_mask()
    m = FakeModel(pos)
    note, onset, dur, vel, pedal = _run(m, rounds=1, commit="pos")
    assert not bool(((onset > 0.5) & (note < 0.5)).any()), "onset 越过了 note"
    assert dur is not None and vel.shape[-1] == N
    print("  T5 ok：onset ⊆ note，dur/vel 形状正常")


def main():
    print("denoise 提交口径单元测试")
    t1_commit_pos_keeps_notes()
    t2_pos_never_unmasks_negatives()
    t3_aux_prior_without_visible_midi()
    t4_single_round_two_forwards()
    t5_onset_subset_of_note()
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
