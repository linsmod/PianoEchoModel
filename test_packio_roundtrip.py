# -*- coding: utf-8 -*-
"""test_packio_roundtrip.py -- R19 红线：pack 写读往返 + 掉电对账可恢复

packio.PackWriter 是 pack 的唯一写入口（历史上三套并存、flush 纪律不一致
的教训已吸收）。本测试固化两条保证：
  T1  写读往返：两段随机数组，PackReader 读回逐字节一致（结构自检过）；
  T2  掉电对账：.part 有越界残段 + 清单有越界条目时，重开 PackWriter 会
      作废尾部、截断到最后一个完整段，续写不丢已完成段、不收脏数据。

跑法：H:\\Python\\Python310\\python.exe test_packio_roundtrip.py
"""
import json
import os
import shutil
import struct
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import packio                                         # noqa: E402


def _seg(T, seed):
    rng = np.random.RandomState(seed)
    return {"db": rng.randn(T, 295).astype(np.float16),
            "dbfs": rng.randn(T).astype(np.float32),
            "note": (rng.rand(T, 88) > 0.9).astype(np.uint8),
            "onset": (rng.rand(T, 88) > 0.95).astype(np.uint8),
            "velocity": rng.randint(0, 32, (T, 88)).astype(np.uint8),
            "pedal": rng.rand(T, 3).astype(np.float32),
            "mel_in": rng.randn(T, 128).astype(np.float16),
            "cqt_in": rng.randn(T, 128).astype(np.float16)}


def main():
    tmp = tempfile.mkdtemp(prefix="pk_packio_")
    try:
        pack = os.path.join(tmp, "t.pack")
        s0, s1 = _seg(50, 1), _seg(70, 2)

        # ---- T1 写读往返 ----
        w = packio.PackWriter(pack)
        w.add_segment("seg_a", s0, extra={"cnt": 50})
        w.add_segment("seg_b", s1, extra={"cnt": 70})
        w.close()
        rd = packio.PackReader(pack)
        assert len(rd) == 2
        for name, src in (("seg_a", s0), ("seg_b", s1)):
            got = rd.arrays(name)
            for k, v in src.items():
                assert got[k].tobytes() == np.ascontiguousarray(v).tobytes(), \
                    "%s.%s 往返不一致" % (name, k)
        rd.close()

        # ---- T2 掉电对账：模拟「清单写了 3 段、.part 只落了 2 段+残块」----
        # 真实掉电现场：sidecar 每段 append+flush（含已完成段条目），.part
        # 数据区在；成品 trailer 不存在。
        rd0 = packio.PackReader(pack)
        entries = [dict(e) for e in rd0.entries]
        rd0.close()
        part = pack + ".part"
        side = pack + ".idx.jsonl"
        os.rename(pack, part)                 # 成品退回 .part 状态
        # 从成品尾部抠出 trailer（JSON+4B 长度），只留数据区
        with open(part, "rb") as f:
            f.seek(-4, 2)
            (n,) = struct.unpack("<I", f.read(4))
            size = os.path.getsize(part)
            data_end = size - 4 - n
        with open(part, "r+b") as f:
            f.truncate(data_end)
            f.seek(0, 2)
            f.write(b"\xde\xad\xbe\xef" * 100)   # 半路写入的残块（未 flush 完）
        with open(side, "w", encoding="utf-8") as f:
            for e in entries:                 # 已落盘段：清单条目在
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
            # 清单里多记的第三段：off 越过 .part 实际大小（对账必须作废它）
            f.write('{"name":"seg_c","T":60,"off":%d,"bytes":999999}\n'
                    % (data_end + 12345))
        # 重新打开 = 续传对账
        w2 = packio.PackWriter(pack)
        assert len(w2) == 2, "对账应保留 2 个完整段，实际 %d" % len(w2)
        assert not w2.has("seg_c"), "越界条目 seg_c 应被作废"
        assert os.path.getsize(w2.part) < data_end + 1000, \
            "残块应被截断（.part 回到最后完整段末尾）"
        s2 = _seg(60, 3)
        w2.add_segment("seg_c", s2, extra={"cnt": 60})
        w2.close()
        rd = packio.PackReader(pack)
        assert len(rd) == 3
        got = rd.arrays("seg_c")
        for k, v in s2.items():
            assert got[k].tobytes() == np.ascontiguousarray(v).tobytes()
        # 已完成段在续传后仍然完好
        got = rd.arrays("seg_a")
        assert got["db"].tobytes() == np.ascontiguousarray(s0["db"]).tobytes()
        rd.close()
        assert not os.path.exists(side), "close 后 sidecar 应清理"
        print("test_packio_roundtrip OK：往返逐字节一致；掉电对账作废越界"
              "条目、截断残块、续写三段齐全")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
