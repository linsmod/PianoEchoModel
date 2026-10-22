# -*- coding: utf-8 -*-
"""packio.py -- 数据集单文件打包（PACKv01）的读写。

为什么需要：5280 个小文件（db.npy/dbfs.npy + features.npz）放在机械盘上，
DataLoader 的随机窗口访问 = 随机读 + 逐文件打开 + npz 现场解压，GPU 被饿死
（实测 24MB/s@100% busy、GPU 锯齿 84%/0%）。打包成单文件后：一次 mmap、
按段取视图（零拷贝）、无解压、无逐文件打开；配合页缓存（23GB 工作集 < 36GB
可用内存），第二个 epoch 起基本零磁盘 I/O。

布局（小端）：
  [8B magic "PACKv01"][段数据...][index JSON][4B index_len]
  ——长度放在最后，reader 从文件尾往前 4 字节即可定位，无需知道 JSON 多长。
  段内数组顺序（C 连续、无对齐填充）：
    db f2[T,295]  dbfs f4[T]  note u1[T,88]  onset u1[T,88]
    velocity u1[T,88]  pedal f4[T,3]  mel_in f2[T,128]  cqt_in f2[T,128]

用法：
  # 打包（_pack_dataset.py 是 CLI 包装）
  from packio import pack_dataset
  pack_dataset(r"E:/packs/grid_prog_all.pack", "cache/grid_prog_all",
               "dataset/ardour8/progressions")
  # 读取
  r = PackReader(path); a = r.arrays("Major__A - I I IV iii")   # {key: view}
"""
import json
import os
import struct

import numpy as np

MAGIC = b"PACKv01"
# (key, dtype, 每帧的形状尾部)；db 的 295 / 88 / 128 / 3 与现行口径绑定
ARRAYS = (
    ("db", np.float16, (295,)),
    ("dbfs", np.float32, ()),
    ("note", np.uint8, (88,)),
    ("onset", np.uint8, (88,)),
    ("velocity", np.uint8, (88,)),
    ("pedal", np.float32, (3,)),
    ("mel_in", np.float16, (128,)),
    ("cqt_in", np.float16, (128,)),
)


def seg_nbytes(T):
    """一段 T 帧在 pack 里占多少字节（与写入顺序一致）。"""
    return sum(int(np.dtype(dt).itemsize) * T * max(1, int(np.prod(tail)))
               for _k, dt, tail in ARRAYS)


class PackReader:
    """打开 pack 文件，按段名取数组视图（memmap 视图，只读，勿就地改）。"""

    def __init__(self, path):
        self.path = path
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            f.seek(0)
            if f.read(len(MAGIC)) != MAGIC:
                raise ValueError("不是 PACKv01 文件: %s" % path)
            f.seek(size - 4)
            (n,) = struct.unpack("<I", f.read(4))
            f.seek(size - 4 - n)
            idx = json.loads(f.read(n).decode("utf-8"))
        self.base = len(MAGIC)
        self.segs = {}
        for s in idx["segments"]:
            self.segs[s["name"]] = (s["off"], s["T"])
        self._mm = None

    def __contains__(self, name):
        return name in self.segs

    def __len__(self):
        return len(self.segs)

    def _mmap(self):
        if self._mm is None:
            self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        return self._mm

    def arrays(self, name):
        """{key: ndarray 视图}；视图共享 mmap，只在碰到的页上触发读盘。"""
        off, T = self.segs[name]
        mm = self._mmap()
        out = {}
        p = self.base + off
        for key, dt, tail in ARRAYS:
            n = T * max(1, int(np.prod(tail)))
            a = np.frombuffer(mm, dtype=dt, count=n, offset=p)
            out[key] = a.reshape((T,) + tail) if tail else a.reshape(T)
            p += a.nbytes
        return out


# ---------------------------------------------------------------- 打包
def _feature_files(root):
    """与 GridDataset/BridgeDataset 完全相同的配对口径：
    features.npz 目录相对路径（os.sep -> __）作 key。"""
    import glob
    feats = {}
    for p in glob.glob(os.path.join(root, "**", "features.npz"), recursive=True):
        rel = os.path.relpath(os.path.dirname(p), root)
        feats[rel.replace(os.sep, "__")] = p
    return feats


def _cache_stems(cache_dir):
    """cache 下的段名列表（顺序 = sorted(npz) 顺序，保证训练/val 划分不变）。
    优先按 .npz 枚举；npz 已删（npy 化）则按 .db.npy。"""
    import glob
    npz = sorted(glob.glob(os.path.join(cache_dir, "*.npz")))
    if npz:
        return [os.path.splitext(os.path.basename(p))[0] for p in npz]
    return [os.path.basename(p)[:-len(".db.npy")] for p in
            sorted(glob.glob(os.path.join(cache_dir, "*.db.npy")))]


def _read_grid(cache_dir, stem):
    """db/dbfs：优先 .npy（mmap），否则 npz。"""
    dbn = os.path.join(cache_dir, stem + ".db.npy")
    if os.path.exists(dbn):
        return (np.load(dbn, mmap_mode="r"),
                np.load(os.path.join(cache_dir, stem + ".dbfs.npy"),
                        mmap_mode="r"))
    g = np.load(os.path.join(cache_dir, stem + ".npz"))
    return g["db"], g["dbfs"]


def pack_dataset(pack_path, cache_dir, root, verify=100, progress=None,
                 force=False):
    """把 cache 网格 + features.npz 打包成单文件。返回统计 dict。

    断点续传 + 全程日志：
      数据写 <pack_path>.part；每写完一段就往 <pack_path>.idx.jsonl 追加一行
      {"name","T","off","bytes"} 并 flush。重启后按 .part 的**实际大小**对账：
      sidecar 里 off+bytes 超出实际大小的条目全部作废、sidecar 重写为保留条目、
      .part 截断到最后一个完整段末尾，从下一段继续。掉电时两条流（数据/索引）
    各自残一部分，对账逻辑正好覆盖。
    进度每 100 段打一次（字节数/速度/ETA），每个阶段（对账/写完/rename/
    结构自检/回读校验）都有打点，崩溃栈由调用方重定向 stderr 收尾。
    verify: 写完随机抽多少段做字节级回读比对（0=关）。
    """
    import time
    t0 = time.time()
    feats = _feature_files(root)
    stems = _cache_stems(cache_dir)
    full = [(s, feats[s]) for s in stems if s in feats]
    todo = list(full)
    if progress:
        progress("配对 %d/%d 段" % (len(todo), len(stems)))
    # 幂等：成品已存在且索引完整（段数对得上）就跳过，不重打 15 分钟
    if os.path.exists(pack_path) and not force:
        try:
            rd = PackReader(pack_path)
            if len(rd) == len(full):
                if progress:
                    progress("成品已存在且索引完整：%s（%d 段，%.2fGiB），跳过"
                             "（--force 可强制重打）"
                             % (pack_path, len(rd),
                                os.path.getsize(pack_path) / 2 ** 30))
                return {"segments": len(rd), "skipped": True,
                        "bytes": os.path.getsize(pack_path), "verify_bad": 0}
        except Exception:                                     # noqa: BLE001
            pass                                              # 读不了就重打
    os.makedirs(os.path.dirname(os.path.abspath(pack_path)), exist_ok=True)
    part = pack_path + ".part"
    sidecar = pack_path + ".idx.jsonl"

    # ---- 续传对账 ----
    entries = []
    if os.path.exists(sidecar) and os.path.exists(part):
        with open(sidecar, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
        n_sc = len(entries)
        size = os.path.getsize(part)
        while entries and entries[-1]["off"] + entries[-1]["bytes"] > size:
            entries.pop()
        with open(part, "r+b") as f:
            f.truncate(entries[-1]["off"] + entries[-1]["bytes"]
                       if entries else len(MAGIC))
        with open(sidecar, "w", encoding="utf-8") as f:   # 重写为保留条目
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        done = {e["name"] for e in entries}
        todo = [(s, fp) for s, fp in full if s not in done]
        if progress:
            progress("续传：sidecar %d 条保留 %d（作废 %d），.part 截断到 %.2fGB，"
                     "从第 %d 段继续，剩 %d 段"
                     % (n_sc, len(entries), n_sc - len(entries),
                        os.path.getsize(part) / 1e9,
                        len(entries) + 1, len(todo)))
    else:
        for p in (part, sidecar):
            if os.path.exists(p):
                os.remove(p)
                if progress:
                    progress("清理残留：%s" % os.path.basename(p))
    if os.path.exists(pack_path):
        old_sz = os.path.getsize(pack_path)
        os.remove(pack_path)
        if progress:
            progress("删除旧成品（可能残缺）：%s（%.2fGB）"
                     % (pack_path, old_sz / 1e9))

    total = sum(e["bytes"] for e in entries)
    with open(part, "r+b" if entries else "wb") as out, \
            open(sidecar, "a", encoding="utf-8") as sc:
        if not entries:
            out.write(MAGIC)
            out.flush()
        n_all = len(full)
        for i, (stem, fp) in enumerate(todo):
            db, dbfs = _read_grid(cache_dir, stem)
            f = np.load(fp)
            T = min(len(db), len(f["note"]))
            blobs = []
            for key, _dt, _tail in ARRAYS:
                if key in ("db", "dbfs"):
                    a = (db if key == "db" else dbfs)[:T]
                else:
                    a = f[key][:T]
                blobs.append(np.ascontiguousarray(a).tobytes())
            off = out.tell() - len(MAGIC)
            for b in blobs:
                out.write(b)
            nbytes = sum(len(b) for b in blobs)
            e = {"name": stem, "T": int(T), "off": int(off),
                 "bytes": int(nbytes)}
            entries.append(e)
            sc.write(json.dumps(e, ensure_ascii=False) + "\n")
            sc.flush()
            total += nbytes
            dn = len(entries)
            if dn % 100 == 0 or dn == n_all:
                el = time.time() - t0
                rate = dn / max(1e-9, el)
                if progress:
                    progress("  [%d/%d] %.2fGB  %.2f 段/s  已用 %.1fmin  剩 %.1fmin"
                             % (dn, n_all, total / 1e9, rate, el / 60,
                                (n_all - dn) / max(1e-9, rate) / 60))
        idx_bytes = json.dumps({"segments": entries},
                               ensure_ascii=False).encode("utf-8")
        # trailer：先 JSON 后长度（reader 从尾读 4 字节定位，见模块 docstring）
        out.write(idx_bytes)
        out.write(struct.pack("<I", len(idx_bytes)))
        out.flush()
    if progress:
        progress("数据+trailer 写完：%d 段  %.2fGB  用时 %.1fmin"
                 % (len(entries), os.path.getsize(part) / 1e9,
                    (time.time() - t0) / 60))
    os.replace(part, pack_path)
    if progress:
        progress("rename 成成品：%s" % pack_path)

    # ---- 结构自检：重开文件，全量核对 offset/字节数/总大小 ----
    # 注意 off 以 magic 之后为 0 起算；文件 = magic + 数据区 + 4B 长 + JSON
    rd = PackReader(pack_path)
    assert len(rd) == len(entries), "索引段数不符 %d != %d" % (len(rd), len(entries))
    exp = 0
    for j, s in enumerate(entries):
        assert s["off"] == exp, "第 %d 段 offset 不连续" % j
        assert s["bytes"] == seg_nbytes(s["T"]), "第 %d 段字节数不符" % j
        exp += s["bytes"]
    assert (len(MAGIC) + exp + 4 + len(idx_bytes)
            == os.path.getsize(pack_path)), "文件大小不符"
    if progress:
        progress("结构自检通过：%d 段、offset 连续、总大小吻合（%.2fGB）"
                 % (len(entries), os.path.getsize(pack_path) / 1e9))

    # ---- 抽样字节级回读 ----
    nbad = 0
    nsample = 0
    if verify > 0 and full:
        step = max(1, len(full) // verify)
        sample = full[::step]
        for j, (stem, fp) in enumerate(sample):
            a = rd.arrays(stem)
            db, dbfs = _read_grid(cache_dir, stem)
            f = np.load(fp)
            T = min(len(db), len(f["note"]))
            checks = [("db", db[:T]), ("dbfs", dbfs[:T])] + \
                     [(k, f[k][:T]) for k in ("note", "onset", "velocity",
                                              "pedal", "mel_in", "cqt_in")]
            for k, src in checks:
                if a[k].tobytes() != np.ascontiguousarray(src).tobytes():
                    nbad += 1
                    if progress:
                        progress("!! %s 的 %s 回读不一致" % (stem, k))
            nsample += 1
            if progress and (j + 1) % 20 == 0:
                progress("  回读校验 %d/%d，不一致 %d 处"
                         % (j + 1, len(sample), nbad))
    if os.path.exists(sidecar):
        os.remove(sidecar)
        if progress:
            progress("清理 sidecar：%s" % os.path.basename(sidecar))
    if progress:
        progress("完成：%s  %d 段  %.2fGB  回读 %d 段，不一致 %d 处  总用时 %.1fmin"
                 % (pack_path, len(entries), os.path.getsize(pack_path) / 1e9,
                    nsample, nbad, (time.time() - t0) / 60))
    return {"segments": len(entries), "bytes": os.path.getsize(pack_path),
            "verify_bad": nbad}
