# -*- coding: utf-8 -*-
"""_fix_pack_trailer.py -- 一次性修复：把旧布局 trailer（[4B len][JSON]）的
已完整 pack 重写成新布局（[JSON][4B len]），数据区一个字节都不动。

只用 sidecar（.idx.jsonl，每段一行）推数据区末尾，因此不需要知道旧 JSON 多长。
修复后做结构自检 + 抽样字节级回读，全过才删 sidecar。用完删。
"""
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from packio import PackReader, MAGIC, seg_nbytes, _read_grid, _feature_files   # noqa: E402

PACK = sys.argv[1] if len(sys.argv) > 1 else "E:/packs/grid_prog_all.pack"
SIDE = PACK + ".idx.jsonl"
ROOT = "dataset/ardour8/progressions"
CACHE = "cache/grid_prog_all"


def log(m):
    print(m, flush=True)


def main():
    with open(SIDE, encoding="utf-8") as f:
        entries = [json.loads(l) for l in f if l.strip()]
    log("sidecar：%d 条" % len(entries))
    # 数据区末尾 = magic + 最后一段的 off+bytes（偏移以 magic 之后为 0 起算）
    data_end = len(MAGIC) + entries[-1]["off"] + entries[-1]["bytes"]
    size = os.path.getsize(PACK)
    log("文件当前 %.2fGiB，按 sidecar 推算数据区末尾 %.2fGiB（差 %.2fMiB 应是旧 trailer）"
        % (size / 2 ** 30, data_end / 2 ** 30, (size - data_end) / 2 ** 20))
    if size < data_end:
        log("!! 文件比数据区还小，sidecar 与文件不符，放弃")
        return 2

    idx_bytes = json.dumps({"segments": entries}, ensure_ascii=False).encode("utf-8")
    with open(PACK, "r+b") as f:
        f.truncate(data_end)                 # 砍掉旧 trailer，数据区不动
        f.seek(data_end)
        f.write(idx_bytes)                   # 新布局：先 JSON
        f.write(struct.pack("<I", len(idx_bytes)))   # 后长度
        f.flush()
        os.fsync(f.fileno())
    log("trailer 已重写（新布局 [JSON][4B len]），新大小 %.2fGiB"
        % (os.path.getsize(PACK) / 2 ** 30))

    # ---- 结构自检（off 以 magic 之后为 0 起算）----
    rd = PackReader(PACK)
    assert len(rd) == len(entries), "段数不符 %d != %d" % (len(rd), len(entries))
    exp = 0
    for j, s in enumerate(entries):
        assert s["off"] == exp, "第 %d 段 offset 不连续" % j
        assert s["bytes"] == seg_nbytes(s["T"]), "第 %d 段字节数不符" % j
        exp += s["bytes"]
    assert len(MAGIC) + exp + 4 + len(idx_bytes) == os.path.getsize(PACK), \
        "总大小不符"
    log("结构自检通过：%d 段、offset 连续、总大小吻合" % len(entries))

    # ---- 抽样字节级回读（30 段）----
    feats = _feature_files(ROOT)
    full = [(s, feats[s]) for s in [e["name"] for e in entries] if s in feats]
    step = max(1, len(full) // 30)
    nbad = 0
    for stem, fp in full[::step]:
        a = rd.arrays(stem)
        db, dbfs = _read_grid(CACHE, stem)
        f = np.load(fp)
        T = min(len(db), len(f["note"]))
        for k, src in [("db", db[:T]), ("dbfs", dbfs[:T]),
                       ("note", f["note"][:T]), ("onset", f["onset"][:T]),
                       ("velocity", f["velocity"][:T]), ("pedal", f["pedal"][:T]),
                       ("mel_in", f["mel_in"][:T]), ("cqt_in", f["cqt_in"][:T])]:
            if a[k].tobytes() != np.ascontiguousarray(src).tobytes():
                nbad += 1
                log("!! %s 的 %s 回读不一致" % (stem, k))
    log("回读 %d 段，不一致 %d 处" % (len(full[::step]), nbad))
    if nbad:
        return 1
    os.remove(SIDE)
    log("全部通过，sidecar 已删。pack 可用：%s" % PACK)
    return 0


if __name__ == "__main__":
    sys.exit(main())
