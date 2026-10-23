# -*- coding: utf-8 -*-
"""
aug_mids.py -- 把切好的 seg_*.mid 派生成大量「节奏相同、内容变体」的曲子

思路：每段曲子照抄原始 onset 网格（节奏不变），每个音独立采样一个变体：
  * 音高：八度 -1..+1（保持声学相似性，大幅偏移会破坏谐波结构）
  * 力度：从 bins [(40,60), (60,80), (80,100), (100,127)] 随机采样
  * 抖动：整体平移 {-15,-7,0,+7,+15} ms（缩小范围，保持时间对齐）
  * 踏板：随机添加/移除（影响余音和谐波衰减）
组合数 = 3*4*5*2 = 120^N，每段随机采样 --per-seg 首落盘。
音高/抖动按「同一时刻的音组」（和弦）共享采样，和弦保持原位不散架；
力度按音独立。全部在内存拼装，只有成品 .mid 写盘。

说明：缩小了变体范围以保持声学相似性，让声学模型学到稳定的MIDI→CQT映射。

用法：
  python aug_mids.py --src dataset/seoul_src --out dataset/seoul_aug_src \
      --per-seg 50 --seed 42
然后渲染（走现行链路）：
  H:\\Python\\Python310\\python.exe gen_chord_dataset.py \\
      --src dataset/seoul_aug_src --out dataset/seoul_aug --workers 64 --build
"""
import argparse
import glob
import os
import random

import pretty_midi

PITCH_OCTS = (-1, 0, 1)                   # 3 档八度（缩小范围，保持声学相似性）
PITCH_FIFTHS = (0,)                       # 移除五度偏移（声学价值低）
VEL_BINS = [(40, 60), (60, 80), (80, 100), (100, 127)]  # 力度分段
JITTER_MS = (-15, -7, 0, 7, 15)           # 5 档整体平移（缩小范围）
PEDAL_PROB = (0.0, 0.3, 0.7, 1.0)         # 踏板存在概率（新增）
PMIN, PMAX = 21, 108                      # 钢琴音域 (A0..C8)


def load_seg(path):
    """读一段 mid：返回 (乐器元数据, 音组列表, pedal 事件)。
    音组 = 同一 start 的若干 note（和弦），组内共享音高/抖动采样。"""
    pm = pretty_midi.PrettyMIDI(path)
    meta = [(ins.program, ins.is_drum, ins.name) for ins in pm.instruments]
    notes = [n for ins in pm.instruments for n in ins.notes]
    groups = {}
    for n in notes:
        groups.setdefault(round(n.start, 4), []).append(n)
    ordered = [groups[t] for t in sorted(groups)]
    pedal = [(cc.time, cc.value) for ins in pm.instruments
             for cc in ins.control_changes if cc.controller == 64]
    return meta, ordered, pedal


def valid_shifts(group):
    """一组音共用的合法音高偏移：所有成员都落在钢琴音域内才要。"""
    out = []
    for oct_s in PITCH_OCTS:
        for f in PITCH_FIFTHS:
            s = 12 * oct_s + f
            if all(PMIN <= n.pitch + s <= PMAX for n in group):
                out.append(s)
    return out or [0]


def make_variant(meta, groups, pedal, rng):
    """拼一首变体：音组采样共享的 (shift, jitter)，力度按音独立采样。"""
    pm = pretty_midi.PrettyMIDI()
    has_pedal = rng.choice(PEDAL_PROB) > 0.5  # 随机决定是否加踏板
    
    for program, is_drum, name in meta:
        ins = pretty_midi.Instrument(program=program, is_drum=is_drum, name=name)
        for g in groups:
            shift = rng.choice(valid_shifts(g))
            jit = rng.choice(JITTER_MS) / 1000.0
            for n in g:
                # 力度采样：从bins中随机选一个范围，然后在范围内随机
                vel_bin = rng.choice(VEL_BINS)
                v = rng.randint(vel_bin[0], vel_bin[1])
                start = max(0.0, n.start + jit)
                end = max(start + 0.05, n.end + jit)
                ins.notes.append(pretty_midi.Note(
                    velocity=max(1, min(127, v)),
                    pitch=n.pitch + shift, start=start, end=end))
        # 踏板变体
        if has_pedal:
            for t, val in pedal:
                ins.control_changes.append(pretty_midi.ControlChange(
                    number=64, value=val, time=t))
        pm.instruments.append(ins)
    return pm


def main():
    ap = argparse.ArgumentParser(description="seg mid -> 节奏不变的随机变体曲")
    ap.add_argument("--src", default="dataset/seoul_src")
    ap.add_argument("--out", default="dataset/seoul_aug_src")
    ap.add_argument("--per-seg", type=int, default=50,
                    help="每段采样多少首变体（默认 50）")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    srcs = sorted(glob.glob(os.path.join(args.src, "*.mid")))
    if not srcs:
        raise SystemExit("源目录没有 .mid：%s" % args.src)
    os.makedirs(args.out, exist_ok=True)

    total_pieces = total_notes = total_sec = 0
    for src in srcs:
        stem = os.path.splitext(os.path.basename(src))[0]
        meta, groups, pedal = load_seg(src)
        n_notes = sum(len(g) for g in groups)
        dur = max((n.end for g in groups for n in g), default=0.0)
        for k in range(args.per_seg):
            pm = make_variant(meta, groups, pedal, rng)
            out = os.path.join(args.out, "%s__v%03d.mid" % (stem, k))
            pm.write(out)
            total_pieces += 1
            total_sec += dur
        total_notes += n_notes
        print("  %s: %d 音组/%d 音 x%d 变体 (每音 %.1f 变体, 时长 %.1fs)"
              % (stem, len(groups), n_notes, args.per_seg,
                 len(valid_shifts(groups[0])) * 4 * 5 if groups else 0, dur),
              flush=True)

    print("完成：%d 段源 -> %d 首变体曲，共 %d 音，约 %.1f 分钟音频待渲染"
          % (len(srcs), total_pieces, total_notes, total_sec / 60.0),
          flush=True)


if __name__ == "__main__":
    main()
