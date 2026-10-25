# -*- coding: utf-8 -*-
"""test_lineage_chain.py -- v0.4 红线：ckpt 契约的训练溯源栈（lineage）

堆栈语义：contract.lineage[0]=当前 run（TOP），往下是 warm 祖先 / 本 run
resume 前段；旧契约 ckpt 无 lineage 时合成单个 legacy 帧截断（能溯多深
算多深）。断言：
  * scratch 契约：栈深 1，帧 kind=scratch，带时间起止与 ep 起止；
  * 旧 ckpt（无 lineage）：load_lineage 合成 legacy 帧（tag 提示/epoch/
    gain_sig 从契约取，缺项显式 None）；
  * warm 链：TOP=warm，下接 legacy（深度 2），pack_sha/gain_sig 逐帧携带；
  * resume 链：TOP=resume（ep 续前段编号），栈保留本 run 前段 + 祖先
    （深度 3），栈序 [resume, warm, legacy]；
  * 帧是实例级：同名重训可由 started_at/ended_at 区分。

跑法：H:\\Python\\Python310\\python.exe test_lineage_chain.py
"""
import json
import os
import shutil
import sys
import tempfile
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import ckpt_meta                                   # noqa: E402


class StubModel:
    """make_contract 只需要 state_dict()（arch_sig 吃 dict of tensor）。"""

    def state_dict(self):
        return {"w": torch.zeros(2), "b": torch.zeros(1)}


def _save(path, contract, epoch=1):
    torch.save({"model": StubModel().state_dict(), "contract": contract,
                "epoch": epoch}, path)


def main():
    tmp = tempfile.mkdtemp(prefix="lineage_")
    try:
        m = StubModel()
        base = {"tag": "ds_b1", "root": "dataset/ds", "seed": 1234}

        # ---- scratch ----
        c0 = ckpt_meta.make_contract(
            "B", m, args=dict(base), ep_start=1, ep_end=20,
            started_at="2026-10-25T10:00:00Z", pack_sha="a" * 64)
        lin = c0["lineage"]
        assert len(lin) == 1 and lin[0]["kind"] == "scratch", lin
        f = lin[0]
        assert f["tag"] == "ds_b1" and f["ep_start"] == 1 and f["ep_end"] == 20
        assert f["started_at"] == "2026-10-25T10:00:00Z" and f["ended_at"]
        assert f["pack_sha256"] == "a" * 64 and f["dataset"] == "dataset/ds"
        assert c0["train_started_at"] == "2026-10-25T10:00:00Z"
        json.dumps(c0["lineage"])                      # 可序列化入库

        # ---- 旧契约 ckpt：legacy 合成帧截断 ----
        legacy_path = os.path.join(tmp, "legacy_last.pt")
        old_con = ckpt_meta.make_contract("B", m, args=dict(base))
        old_con.pop("lineage")                        # 模拟 v0.3 前旧 ckpt
        _save(legacy_path, old_con, epoch=200)
        parent = ckpt_meta.load_lineage(legacy_path, fallback_tag="old_b1")
        assert len(parent) == 1 and parent[0]["kind"] == "legacy", parent
        assert parent[0]["tag"] == "old_b1" and parent[0]["ep_end"] == 200
        assert parent[0]["ep_start"] is None and parent[0]["started_at"] is None

        # ---- warm：TOP=warm，下接 legacy ----
        cw = ckpt_meta.make_contract(
            "B", m, args=dict(base, init=legacy_path), ep_start=1, ep_end=80,
            started_at="2026-10-25T11:00:00Z", pack_sha="b" * 64,
            lineage_parent=parent)
        linw = cw["lineage"]
        assert len(linw) == 2, linw
        assert linw[0]["kind"] == "warm" and linw[0]["init_from"] == legacy_path
        assert linw[1]["kind"] == "legacy"
        warm_path = os.path.join(tmp, "warm_last.pt")
        _save(warm_path, cw, epoch=80)

        # ---- resume：TOP=resume（ep 续号），栈保留前段+祖先 ----
        back = ckpt_meta.load_lineage(warm_path, fallback_tag="ds_b1")
        assert len(back) == 2 and back[0]["kind"] == "warm"
        cr = ckpt_meta.make_contract(
            "B", m, args=dict(base, resume=True), ep_start=81, ep_end=120,
            started_at="2026-10-25T12:00:00Z", pack_sha="b" * 64,
            lineage_parent=back)
        linr = cr["lineage"]
        assert [f["kind"] for f in linr] == ["resume", "warm", "legacy"], linr
        assert linr[0]["ep_start"] == 81 and linr[0]["ep_end"] == 120
        assert linr[1]["ep_end"] == 80                 # warm 段的终点

        # ---- 同名重训可区分（实例级：时间戳不同即不同帧） ----
        c2 = ckpt_meta.make_contract(
            "B", m, args=dict(base), ep_start=1, ep_end=80,
            started_at="2026-10-25T13:00:00Z", pack_sha="c" * 64)
        assert c2["lineage"][0]["tag"] == linw[0]["tag"] \
            and c2["lineage"][0]["started_at"] != linw[0]["started_at"]

        # ---- verify 暴露 lineage 摘要 ----
        r = ckpt_meta.verify({"model": StubModel().state_dict(),
                              "contract": cr}, need_torch=False)
        assert r["info"].get("lineage", {}).get("depth") == 3, r["info"]

        print("test_lineage_chain OK：scratch/legacy 截断/warm 链/resume 续号"
              "（栈深 3：resume→warm→legacy）、同名重训实例级可分、"
              "verify 暴露栈摘要")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
