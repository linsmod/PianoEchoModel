# -*- coding: utf-8 -*-
"""
slim_dataset.py -- 把已有 features.npz 原地瘦身（不重渲染）

瘦身两招（内容等价）：
  1. mel_out/cqt_out 与 mel_in/cqt_in 完全相同（没有 out_with_env.wav 时就是这样）
     -> 直接不存，读侧按 meta.audio_out_dup 回退到 *_in
  2. mel/cqt 从 float32 降为 float16（log 幅值，相对精度 ~1e-3，训练无感）
典型效果：12s 的 progressions 一段 6.2MB -> ~1.5MB（约 4 倍）。

安全：逐个读原文件 -> 写 <name>.tmp -> os.replace 原子替换；中途中断不会留下半截文件。
已瘦身过的文件（无 *_out 且 float16）自动 skip。

用法：
  # 先看看能省多少（不写盘）
  H:\\Python\\Python310\\python.exe slim_dataset.py dataset/ardour8/progressions --dry-run
  # 实际瘦身
  H:\\Python\\Python310\\python.exe slim_dataset.py dataset/ardour8/progressions dataset/ardour8/chords
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def find_npz(root):
    out = []
    for dp, _dns, fns in os.walk(root):
        if "features.npz" in fns:
            out.append(os.path.join(dp, "features.npz"))
            _dns[:] = []
    out.sort()
    return out


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024.0:
            return "%.1f%s" % (n, unit)
        n /= 1024.0
    return "%.1fTB" % n


def slim_one(path, dry_run=False, atol=1e-3):
    """返回 (before_bytes, after_bytes)。已瘦身则两者相等。"""
    before = os.path.getsize(path)
    # Windows 下 npz 会一直持有文件句柄，必须在 os.replace 之前关闭
    z = np.load(path, allow_pickle=False)
    try:
        files = set(z.files)
        already = ("mel_out" not in files
                   and z["mel_in"].dtype == np.float16
                   and z["cqt_in"].dtype == np.float16)
        if already or dry_run:
            after = before
            if dry_run and not already:
                m_in = z["mel_in"]
                bytes_audio = int(m_in.shape[0]) * (int(m_in.shape[1]) * 2) * 2
                after = min(before, int(before * 0.35 + bytes_audio * 0.15))
            return before, after, already

        meta = json.loads(str(z["meta"][0]))
        arrays = {
            "note": np.array(z["note"]), "onset": np.array(z["onset"]),
            "velocity": np.array(z["velocity"]), "pedal": np.array(z["pedal"]),
            "mel_in": z["mel_in"].astype(np.float16),
            "cqt_in": z["cqt_in"].astype(np.float16),
        }
        has_out = "mel_out" in files
        dup = True
        if has_out:
            m_in = z["mel_in"].astype(np.float32)
            m_out = z["mel_out"].astype(np.float32)
            c_in = z["cqt_in"].astype(np.float32)
            c_out = z["cqt_out"].astype(np.float32)
            n = min(len(m_in), len(m_out))
            dup = (np.allclose(m_in[:n], m_out[:n], atol=atol)
                   and np.allclose(c_in[:n], c_out[:n], atol=atol))
            if not dup:                        # 真的不一样才保留
                arrays["mel_out"] = z["mel_out"].astype(np.float16)
                arrays["cqt_out"] = z["cqt_out"].astype(np.float16)
    finally:
        z.close()

    meta["audio_dtype"] = "float16"
    meta["audio_out_dup"] = bool(dup)
    arrays["meta"] = np.array([json.dumps(meta, ensure_ascii=False)])

    tmp = path + ".tmp"
    with open(tmp, "wb") as f:                  # 传文件对象，避免 savez 自动补 .npz
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)
    return before, os.path.getsize(path), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+", help="数据集根目录（可有多个）")
    ap.add_argument("--dry-run", action="store_true", help="只统计，不写盘")
    ap.add_argument("--report-sec", type=float, default=5.0)
    ap.add_argument("--skip-bad", action="store_true",
                    help="损坏的 npz 跳过并记到 bad_files.txt（默认立即停止）")
    ap.add_argument("--bad-out", default=None, help="坏文件清单路径")
    args = ap.parse_args()

    grand_before = grand_after = 0
    bad_all = []
    for root in args.roots:
        root = root if os.path.isabs(root) else os.path.join(HERE, root)
        if not os.path.isdir(root):
            print("跳过不存在的目录：%s" % root, flush=True)
            continue
        paths = find_npz(root)
        print("\n%s\n== %s  (%d 个 features.npz)" % ("=" * 70, root, len(paths)),
              flush=True)
        t0 = last = time.time()
        before_sum = after_sum = 0
        done = skipped = 0
        for i, p in enumerate(paths, 1):
            try:
                b, a, already = slim_one(p, dry_run=args.dry_run)
            except Exception as e:             # noqa: BLE001
                if args.skip_bad:
                    bad_all.append(p)
                    print("  [坏] %s: %s" % (p, e), flush=True)
                    continue
                print("!!! 处理失败，立即停止：%s: %s" % (p, e), flush=True)
                raise
            before_sum += b
            after_sum += a
            skipped += int(already or args.dry_run)
            done += 1
            now = time.time()
            if i == len(paths) or (now - last) >= args.report_sec:
                last = now
                el = now - t0
                rate = i / max(1e-9, el)
                print("  [%d/%d %.1f%%] %s -> %s (累计节省 %s, %.1f/s, 已用 %.1fmin)"
                      % (i, len(paths), 100.0 * i / len(paths),
                         human(before_sum), human(after_sum),
                         human(before_sum - after_sum), rate, el / 60.0),
                      flush=True)
        print("完成：%d 个，其中已瘦身/未改 %d 个；%s -> %s（省 %s）"
              % (done, skipped, human(before_sum), human(after_sum),
                 human(before_sum - after_sum)), flush=True)
        grand_before += before_sum
        grand_after += after_sum

    if len(args.roots) > 1:
        print("\n合计：%s -> %s（省 %s）"
              % (human(grand_before), human(grand_after),
                 human(grand_before - grand_after)), flush=True)

    if bad_all:
        out = args.bad_out or os.path.join(HERE, "bad_files.txt")
        with open(out, "w", encoding="utf-8") as f:
            for p in bad_all:
                f.write(p + "\n")
        print("\n发现 %d 个损坏的 npz（清单已写 %s）：" % (len(bad_all), out),
              flush=True)
        for p in bad_all[:10]:
            print("  " + p, flush=True)
        if len(bad_all) > 10:
            print("  ...", flush=True)
        print("修复：删掉这些 features.npz 后重跑渲染（worker 会视为未完成重渲），"
              "或 python slim_dataset.py <root> --skip-bad 先跳过。", flush=True)

    if args.dry_run:
        print("（dry-run：未写盘；去掉 --dry-run 才真正瘦身）", flush=True)


if __name__ == "__main__":
    sys.exit(main())
