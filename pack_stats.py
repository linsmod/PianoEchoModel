# -*- coding: utf-8 -*-
"""pack_stats.py -- 从 PACKv01 pack 就地算归一化统计：写 <root>/dataset_stats.json
（兼容层）+ 可选 --stamp 把统计补录/收窄进 pack trailer（单一事实源）。

两种口径：
  1. 兼容模式（不给 --split-manifest）：全段统计（旧行为）。只补缺失的
     mel/cqt 键，已存的 mean/std 不动。
  2. 收窄模式（--split-manifest，R3/W2.3 正式口径）：只累计 **train+val 段**
     的统计，重算 295 bin 网格 mean/std 与 mel/cqt 输入统计，整份 norm 重写
     进 trailer，并嵌 norm_scope（段集 + names_md5 + split_md5）供审计；
     dataset_stats.json 同步写收窄后的统计。盲测制度下 test/盲测段绝不允许
     参与归一化统计（G1 泄漏已定性的修法）。

背景：归一化统计的唯一事实源是 **pack trailer 的 norm**（audio_grid --pack
直出时嵌入）。旧 pack（全段口径）用本脚本的收窄模式重打一次即可，数据区
一个字节不动（packio.stamp_norm 只重写尾部 JSON）。

用法：
  # 兼容产物（老链路 inference 绑定口径用）
  H:\\Python\\Python310\\python.exe pack_stats.py --pack F:\\packs\\scale12b.pack --root dataset/scale12b
  # R3 收窄（正式数据集必跑一次；与对方队重打结果 norm_scope 必须一致）
  H:\\Python\\Python310\\python.exe pack_stats.py --pack F:\\packs\\scale12b.pack --root dataset/scale12b --stamp --split-manifest dataset/scale12b
"""
import argparse
import json
import os
import time

import numpy as np

import packio

HERE = os.path.dirname(os.path.abspath(__file__))


def _acc(x, acc):
    """x [T,C] -> acc [sum, sumsq, n] 累计（float64）。"""
    x = np.asarray(x, np.float64)
    if acc is None:
        acc = [np.zeros(x.shape[1]), np.zeros(x.shape[1]), 0]
    acc[0] += x.sum(axis=0)
    acc[1] += (x * x).sum(axis=0)
    acc[2] += x.shape[0]
    return acc


def _ms(acc):
    """acc -> (mean, std)。"""
    mean = acc[0] / acc[2]
    var = np.maximum(acc[1] / acc[2] - mean * mean, 0.0)
    return mean.tolist(), np.sqrt(var).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True,
                    help="PACKv01 单文件（packio.PackReader 可读）")
    ap.add_argument("--root", required=True,
                    help="数据集根目录，统计写 <root>/dataset_stats.json")
    ap.add_argument("--stamp", action="store_true",
                    help="把统计写进 pack trailer（兼容模式只补 mel/cqt 缺键；"
                         "收窄模式整份重写）")
    ap.add_argument("--split-manifest", default="",
                    help="切分清单（R3 收窄模式开关）：给出时 norm 只累计 "
                         "train+val 段并嵌 norm_scope")
    args = ap.parse_args()
    root = args.root if os.path.isabs(args.root) else os.path.join(HERE, args.root)

    scoped = bool(args.split_manifest)
    scope = None
    norm_scope = None
    if scoped:
        import split_manifest as _sm
        man_dir = args.split_manifest
        if os.path.basename(man_dir) == "split_manifest.json":
            man_dir = os.path.dirname(man_dir)
        man_dir = man_dir if os.path.isabs(man_dir) \
            else os.path.join(HERE, man_dir)
        man = _sm.load(man_dir)
        scope = sorted(set(man["splits"]["train"]) | set(man["splits"]["val"]))
        from pk_contract import names_md5, file_md5
        norm_scope = {"segments": scope, "n_segments": len(scope),
                      "names_md5": names_md5(scope),
                      "split_md5": file_md5(_sm.manifest_path(man_dir))}

    rd = packio.PackReader(args.pack)
    hop_ms = float((rd.norm or {}).get("hop_ms", 6.0))
    all_names = sorted(rd.segs.keys())
    todo = [n for n in all_names if scope is None or n in set(scope)]
    print("pack=%s  段数=%d  hop=%.1fms  内嵌norm=%s  口径=%s"
          % (args.pack, len(all_names), hop_ms, "有" if rd.norm else "无",
             "train+val（%d 段）" % len(todo) if scoped else "全段"),
          flush=True)

    acc_db = acc_mel = acc_cqt = None
    n_frames = 0
    t0 = last = time.time()
    for i, name in enumerate(todo):
        a = rd.arrays(name)
        T = rd.segs[name][1]
        n_frames += T
        acc_db = _acc(a["db"], acc_db)
        acc_mel = _acc(a["mel_in"], acc_mel)
        acc_cqt = _acc(a["cqt_in"], acc_cqt)
        now = time.time()
        if (i + 1) % 20 == 0 or (i + 1) == len(todo) or now - last >= 10:
            last = now
            print("  [%d/%d] frames=%d  已用 %.1fmin"
                  % (i + 1, len(todo), n_frames, (now - t0) / 60),
                  flush=True)

    if acc_db is None or acc_db[2] == 0:
        raise SystemExit("统计口径内没有数据（scope 与 pack 段名对不上？）")
    mean_db, std_db = _ms(acc_db)
    mean_mel, std_mel = _ms(acc_mel)
    mean_cqt, std_cqt = _ms(acc_cqt)

    stats = {
        "n_recordings": len(todo),
        "total_frames": int(n_frames),
        "total_duration_sec": round(n_frames * hop_ms / 1000.0, 1),
        "hop_ms": hop_ms,
        "source_pack": os.path.abspath(args.pack),
        "mel_in_mean": mean_mel, "mel_in_std": std_mel,
        "cqt_in_mean": mean_cqt, "cqt_in_std": std_cqt,
        "norm_scope": (norm_scope["n_segments"] if norm_scope else len(todo)),
    }
    out = os.path.join(root, "dataset_stats.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False)

    if args.stamp:
        norm = dict(rd.norm or {})
        if not scoped:
            # 兼容模式：只补缺失键（老 pack 补 mel/cqt），已存 mean/std 不动
            for k, v in (("mel_mean", mean_mel), ("mel_std", std_mel),
                         ("cqt_mean", mean_cqt), ("cqt_std", std_cqt)):
                norm.setdefault(k, v)
            print("兼容 stamp：只补缺失键（旧口径，norm 仍是全段统计）",
                  flush=True)
        else:
            # 收窄模式（R3）：整份重写——295 bin 网格与 mel/cqt 输入统计
            # 全部只来自 train+val，并嵌 norm_scope。注意：db 数组在 pack 里
            # 是 f16，重算统计与直出时（f32 现算）有 f16 量化级差异（~1e-3），
            # 收窄重打后新训练一律以 trailer 为准，无混用问题。
            norm.update({"mean": mean_db, "std": std_db,
                         "frames": int(n_frames),
                         "mel_mean": mean_mel, "mel_std": std_mel,
                         "cqt_mean": mean_cqt, "cqt_std": std_cqt,
                         "norm_scope": norm_scope})
            print("收窄 stamp：norm 重写为 train+val 口径（%d 段，"
                  "norm_scope 已嵌 trailer）" % len(scope), flush=True)
        rd.close()                       # Windows：mmap 不释放就没法 truncate
        packio.stamp_norm(args.pack, norm)
        print("trailer 已更新：%s" % args.pack, flush=True)
    print("完成：%d 段 / %d 帧 / %.1fs 音频 -> %s%s"
          % (len(todo), n_frames, stats["total_duration_sec"], out,
             "（trailer 已更新）" if args.stamp else ""),
          flush=True)


if __name__ == "__main__":
    main()
