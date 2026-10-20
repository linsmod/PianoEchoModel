# -*- coding: utf-8 -*-
"""
record.py -- 无界面训练数据采集（二阶段数据合成入口，前置版，不依赖 loopMIDI）

用法：
  # 自动开默认 ASIO 设备，加载第一个 VST（并恢复已保存音色），接上 MIDI 键盘，
  # 监听麦克风输入 RMS，超阈值自动录 5s
  python record.py --midi 0 --threshold 0.02 --seconds 5

  # 不接键盘、不加载 VST：只录环境声 + 空 out.wav（用于纯环境音基线）
  python record.py --no-vst --no-midi

每段录制落在 ./recordings/rec_NNNNNN/ 下：
  out_with_env.wav   —— 麦克风/线路输入（真实环境声）
  out.wav            —— MIDI -> VST 渲染输出（干净合成声）
  events.jsonl       —— 与音频按同一时钟对齐的 MIDI 事件标签
  meta.json          —— 本段元信息

Ctrl-C 停止并收尾未完成的录制窗口。
"""
import argparse
import os
import sys
import time

from asio_engine import AsioEngine, enumerate_drivers
from midi_input import enumerate_midi_devices
from recorder import SessionRecorder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0, help="ASIO 设备索引")
    ap.add_argument("--threshold", type=float, default=0.02, help="触发录制的输入 RMS 阈值")
    ap.add_argument("--seconds", type=float, default=5.0, help="每次录制时长（秒）")
    ap.add_argument("--midi", type=int, default=-1, help="MIDI 输入设备索引，-1 不接")
    ap.add_argument("--vst", type=str, default="", help="VST dll 路径；空=加载第一个并恢复音色")
    ap.add_argument("--no-vst", action="store_true", help="不加载 VST（out.wav 将为静音）")
    ap.add_argument("--no-midi", action="store_true", help="不接 MIDI 键盘")
    ap.add_argument("--out", type=str, default=None, help="录制输出目录，默认 ./recordings")
    args = ap.parse_args()

    eng = AsioEngine()
    eng.start()

    drivers = enumerate_drivers()
    if not drivers:
        print("未枚举到 ASIO 设备")
        return
    dev = drivers[args.device] if args.device < len(drivers) else drivers[0]
    print("ASIO 设备: %s (idx=%d)" % (dev.get("name", "?"), drivers.index(dev)))

    r = eng.open(drivers.index(dev))
    if not r.get("ok"):
        print("打开 ASIO 失败:", r)
        return

    # VST：默认加载第一个插件（会恢复已保存音色 chunk），否则用指定路径
    if not args.no_vst:
        if args.vst:
            lr = eng.vst_load(args.vst)
        else:
            from vst_host import enumerate_vst_plugins
            plugins = enumerate_vst_plugins()
            if plugins:
                lr = eng.vst_load(plugins[0]["path"])
                print("加载 VST: %s" % plugins[0]["name"])
            else:
                lr = {"ok": False, "error": "未找到 VST"}
        if not lr.get("ok"):
            print("VST 加载失败: %s（仍将录制，out.wav 为静音）" % lr.get("error"))

    # 启动音频流（capture=True 才会读输入，供 RMS 监听）
    sr = eng.start_stream(capture=True)
    if not sr.get("ok"):
        print("启动音频流失败:", sr)
        return
    print("音频流已启动: %s" % sr.get("state"))

    # MIDI 键盘（slot 0），提供训练标签的来源
    if not args.no_midi and args.midi >= 0:
        mr = eng.midi_open(args.midi, slot=0)
        if mr.get("ok"):
            print("MIDI 输入: %s" % mr.get("midi", {}).get("name", "?"))
        else:
            print("MIDI 打开失败: %s（仍录制，但无 MIDI 标签）" % mr.get("error"))

    # 装配采集器：直接挂到 engine，回调会驱动它
    out_dir = args.out or os.path.join(os.getcwd(), "recordings")
    rec = SessionRecorder(out_dir, threshold=args.threshold, seconds=args.seconds)
    eng.recorder = rec
    rec.arm()
    print("监听中：输入 RMS > %.3f 自动录 %.1fs。Ctrl-C 停止。" % (args.threshold, args.seconds))

    try:
        while True:
            time.sleep(1.0)
            st = eng.recorder_state()
            if st.get("state") == "recording":
                sys.stdout.write("\r  录制中… 已完成段数=%d" % st.get("captured", 0))
                sys.stdout.flush()
    except KeyboardInterrupt:
        print("\n正在收尾…")
        rec.disarm()
        if not args.no_midi and args.midi >= 0:
            try:
                eng.midi_close(0)
            except Exception:  # noqa: BLE001
                pass
        eng.stop_stream()
        eng.close()

    print("共采集 %d 段，保存在: %s" % (rec._count, out_dir))


if __name__ == "__main__":
    main()
