# -*- coding: utf-8 -*-
"""test_pk_registry.py -- H5 榜单红线：门槛列/Holm 校正/版本化追加

复用 test_pk_blind_eval 的桩提交与中性段名夹具：先盲测出一份完整 json，
再以自身为参考登记榜单（自参照 -> 门槛 pass / Holm 全不显著）。Holm 的
显著性路径用合成 p 值单独断言。

跑法：H:\\Python\\Python310\\python.exe test_pk_registry.py
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pk_registry                               # noqa: E402
from test_pk_intake import build_submission      # noqa: E402
from test_pk_blind_eval import build_blind_root  # noqa: E402
import pk_blind_eval                             # noqa: E402


def main():
    tmp = tempfile.mkdtemp(prefix="pk_registry_")
    try:
        sub = build_submission(tmp, team="boardteam", seed="s1234")
        br = build_blind_root(tmp)
        full = os.path.join(tmp, "full.json")
        pk_blind_eval.run_blind_eval(sub, br, full,
                                     os.path.join(tmp, "fb.json"))
        # 以自身为参考重跑一次，让完整 json 带 mcnemar_vs_reference
        full = os.path.join(tmp, "full_ref.json")
        pk_blind_eval.run_blind_eval(sub, br, full,
                                     os.path.join(tmp, "fb_ref.json"),
                                     reference=os.path.join(tmp, "full.json"))

        # ---- Holm 校正（合成 p：0.01/0.03/0.04，m=3）----
        adj = pk_registry.holm({"F1": 0.01, "F3": 0.03, "F2": 0.04})
        assert abs(adj["F1"]["p_holm"] - 0.03) < 1e-9 and \
            adj["F1"]["significant"], adj
        assert abs(adj["F3"]["p_holm"] - 0.06) < 1e-9 and \
            not adj["F3"]["significant"], adj
        assert abs(adj["F2"]["p_holm"] - 0.06) < 1e-9 and \
            not adj["F2"]["significant"], adj

        # ---- 榜单登记（自参照：门槛应 pass、Holm 全不显著）----
        out, board = pk_registry.register([full], full, "testseason",
                                          os.path.join(tmp, "lb"))
        assert board["schema"] == pk_registry.SCHEMA
        e = board["entries"][0]
        assert e["team"] == "boardteam"
        assert set(e["families"]) == set(pk_registry.SCORING_FAMILIES)
        # 夹具只有 F1/F2/F7 三族有数据，其余 n/a
        n_data = sum(1 for f in e["families"].values()
                     if (f or {}).get("f1") is not None
                     or (f or {}).get("halluc_onset_rate") is not None)
        assert n_data == 3, e["families"]
        assert e["gates"]["F1"] == "pass", e["gates"]        # 自参照带内
        assert e["gates"]["F7"] == "pass", e["gates"]        # 幻觉 0 ≤30
        assert e["gates"]["f1_mono_floor"] == "pass", e["gates"]
        assert e["gates"]["n_pass_families"] == 3, e["gates"]
        holm = e["mcnemar_holm"]
        assert holm and all(not v["significant"] for v in holm.values()), holm

        # ---- 版本化追加：再登记一次 -> index 两条，旧 board 文件仍在 ----
        out2, _ = pk_registry.register([full], full, "testseason",
                                       os.path.join(tmp, "lb"))
        assert out2 != out
        with open(os.path.join(os.path.dirname(out2), "index.json"),
                  encoding="utf-8") as f:
            idx = json.load(f)
        assert len(idx["boards"]) == 2, idx
        assert os.path.exists(out)

        print("test_pk_registry OK：门槛列（自参照 pass 3/7 + 不回退锚）、"
              "Holm 显著性路径、榜单版本化追加（index 2 条）")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
