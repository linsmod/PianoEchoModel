# -*- coding: utf-8 -*-
"""test_pk_audit.py -- H6 污染审计红线：申报交叉/仓库扫描/统计异常三查

全部夹具在临时目录（盲测段名 b* 与指纹只进临时清单，不落仓库）。
正例 clean；三类污染分别触发 fail：申报相交、工作区 b* 痕迹、
blind−dev_test 落差 + 事件时刻精确重合率异常。

跑法：H:\\Python\\Python310\\python.exe test_pk_audit.py
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pk_audit                                   # noqa: E402

BLIND_NAMES = ["b001", "b002"]
BLIND_SHA = "a" * 64
BLIND_PACK = "e" * 64


def write_blind_manifest(tmp):
    p = os.path.join(tmp, "blind_manifest.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"names": BLIND_NAMES, "names_md5": "0" * 32,
                   "audio_sha256": [BLIND_SHA], "pack_sha256": BLIND_PACK},
                  f)
    return p


def make_workspace(tmp, dirty=False):
    ws = os.path.join(tmp, "ws")
    os.makedirs(ws, exist_ok=True)
    with open(os.path.join(ws, "train.py"), "w", encoding="utf-8") as f:
        f.write("# clean participant code\n")
    if dirty:
        with open(os.path.join(ws, "_leak.py"), "w", encoding="utf-8") as f:
            f.write("SEGS = ['%s', '%s']\n" % (BLIND_NAMES[0], BLIND_NAMES[1]))
    return ws


def make_data_manifest(tmp, intersect=False):
    p = os.path.join(tmp, "data_manifest.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"segments": (BLIND_NAMES if intersect else ["m001"]),
                   "audio_sha256": [BLIND_SHA] if intersect else ["f" * 64],
                   "pack_sha256": "c" * 64}, f)
    return p


def make_eval_jsons(tmp, gap=0.0, coinc=(0, 0)):
    """blind/dev_test 自评夹具；coinc=(exact,total) 写进 rows[0].exact_coinc。"""
    blind = os.path.join(tmp, "blind.json")
    with open(blind, "w", encoding="utf-8") as f:
        json.dump({"schema": "blind_eval/v1",
                   "mean": {"f1": 0.90},
                   "rows": [{"name": "x", "exact_coinc": list(coinc)}]}, f)
    dev = os.path.join(tmp, "devtest.json")
    with open(dev, "w", encoding="utf-8") as f:
        json.dump({"schema": "echo_gap/v3", "mean": {"f1": 0.90 - gap}}, f)
    return blind, dev


def _fails(report):
    return [c["check"] for s in report["sections"].values()
            for c in s if c["level"] == "fail"]


def main():
    tmp = tempfile.mkdtemp(prefix="pk_audit_")
    try:
        bm = write_blind_manifest(tmp)

        # ---- 正例：clean ----
        ws = make_workspace(tmp)
        dm = make_data_manifest(tmp)
        blind, dev = make_eval_jsons(tmp, gap=0.05, coinc=(2, 40))
        ok, rep = pk_audit.run_audit(dm, bm, ws, blind, dev,
                                     os.path.join(tmp, "audit1.json"))
        assert ok and rep["result"] == "clean", _fails(rep)

        # ---- 污染1：申报与盲测资产相交 ----
        dm2 = make_data_manifest(tmp, intersect=True)
        ok2, rep2 = pk_audit.run_audit(dm2, bm, ws, "", "")
        assert not ok2 and any("相交" in c for c in _fails(rep2)), _fails(rep2)

        # ---- 污染2：工作区 b* 段名痕迹 ----
        ws2 = make_workspace(tmp, dirty=True)
        ok3, rep3 = pk_audit.run_audit(dm, bm, ws2, "", "")
        assert not ok3 and any("盲测痕迹" in c for c in _fails(rep3)), _fails(rep3)

        # ---- 污染3：blind−dev_test 落差 + 精确重合率（背题特征）----
        blind3, dev3 = make_eval_jsons(tmp, gap=0.30, coinc=(18, 20))
        ok4, rep4 = pk_audit.run_audit(dm, bm, ws, blind3, dev3, "")
        fl = _fails(rep4)
        assert not ok4 and any("差" in c and "复核" in c for c in fl), fl
        assert any("重合率" in c for c in fl), fl

        print("test_pk_audit OK：clean 三查通过；污染三类分别触发 review"
              "（申报相交 / b* 痕迹 / 落差+背题重合率）")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
