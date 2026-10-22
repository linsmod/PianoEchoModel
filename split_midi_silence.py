# -*- coding: utf-8 -*-
"""
split_midi_silence.py -- 把长 MIDI 按静音间隙切成小段（给 gen_chord_dataset 用）

为什么：一首 405s 的曲子里有几十秒的纯静音（这首最大间隙 79s），整曲渲染成
一个样本喂给因果滑窗（window 512 帧 = 2.56s）会把大量静音帧算进去；按静音处
切成几十秒的小段后，每段一个源 .mid，后续 渲染→events→features→网格缓存
链路原样复用（gen_chord_dataset --src/--out 单对模式）。

切法：贪心扫描音符，遇到「距本段最后声音结束 > gap」或「段长将超 max_dur」
就封段。每段时间平移到 0 起，写成独立 .mid（音色/鼓标记照抄）。

用法：
  H:\\Python\\Python310\\python.exe split_midi_silence.py ^
      "dataset/piano_mids/陈沁扬和声-首尔看雪.midi" ^
      --out dataset/seoul_src --gap-s 0.8 --min-dur 1.5 --max-dur 25
"""
import argparse
import os
import sys

import warnings

warnings.filterwarnings("ignore", category=UserWarning,
                        message=r".*pkg_resources is deprecated.*")

import pretty_midi  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="按静音间隙切分长 MIDI")
    ap.add_argument("src")
    ap.add_argument("--out", required=True, help="分段 .mid 的输出目录（源目录）")
    ap.add_argument("--gap-s", type=float, default=0.8,
                    help="静音间隙超过该秒数就切（默认 0.8）")
    ap.add_argument("--min-dur", type=float, default=1.5,
                    help="段最短时长秒，太短丢弃（默认 1.5）")
    ap.add_argument("--max-dur", type=float, default=25.0,
                    help="无足够静音时的强制上限（默认 25）")
    args = ap.parse_args()

    pm = pretty_midi.PrettyMIDI(args.src)
    notes = []                                   # (start, end, pitch, vel, ii)
    for ii, ins in enumerate(pm.instruments):
        for n in ins.notes:
            notes.append((n.start, n.end, n.pitch, n.velocity, ii))
    notes.sort()
    if not notes:
        sys.exit("源 MIDI 没有音符")

    # 贪心分段
    segs = []                                    # [(seg_start, seg_sound_end)]
    cur = None
    for s, e, *_ in notes:
        if cur is None:
            cur = [s, e]
            continue
        if (s - cur[1] > args.gap_s) or (e - cur[0] > args.max_dur):
            segs.append(tuple(cur))
            cur = [s, e]
        else:
            cur[1] = max(cur[1], e)
    if cur:
        segs.append(tuple(cur))

    os.makedirs(args.out, exist_ok=True)
    kept = 0
    for si, (a, b) in enumerate(segs):
        seg_notes = [n for n in notes if a <= n[0] < b]
        if (b - a) < args.min_dur or not seg_notes:
            continue
        out_pm = pretty_midi.PrettyMIDI()
        by_ins = {}
        for s, e, pitch, vel, ii in seg_notes:
            by_ins.setdefault(ii, []).append((s, e, pitch, vel))
        for ii, ns in by_ins.items():
            src_ins = pm.instruments[ii]
            ins = pretty_midi.Instrument(program=src_ins.program,
                                         is_drum=src_ins.is_drum)
            for s, e, pitch, vel in ns:
                ins.notes.append(pretty_midi.Note(
                    velocity=vel, pitch=pitch, start=s - a, end=e - a))
            out_pm.instruments.append(ins)
        path = os.path.join(args.out, "seg_%03d.mid" % kept)
        out_pm.write(path)
        kept += 1
        print("seg_%03d  %.2fs-%.2fs  %.2fs  %d 音"
              % (kept - 1, a, b, b - a, len(seg_notes)))
    print("共 %d 段（丢弃 %d 段短于 %.1fs）-> %s"
          % (kept, len(segs) - kept, args.min_dur, args.out))


if __name__ == "__main__":
    main()
