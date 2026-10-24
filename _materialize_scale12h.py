# -*- coding: utf-8 -*-
"""_materialize_scale12h.py -- 物化 scale12h 数据集根 + ardour8_ood 评测根

做四件事（幂等，可重跑）：
  1. 硬链 scale12b 的精选 train 段 + 完整 val/calib/dev_test 段进
     dataset/scale12h/（ardour8 新料已由 _render_ardour8.py 落在
     scale12h/a_prog|a_chords/ 下）；
  2. 写 dataset/scale12h/split_manifest.json（schema 与 split_manifest.generate
     一致；train = 精选 m* + 新料，val/calib/dev_test = scale12b 原样）；
  3. 写 dataset/scale12h/gen_meta.json（curation 溯源）；
  4. 写 dataset/ardour8_ood/split_manifest.json（dev_test = OOD 48 段，
     train/val/calib 为空 —— 该根只作评测，绝不训练）。

硬链失败（跨卷等）自动退回复制。段名安全检查：train/val/calib 里不得出现
p*/b* 前缀（pk_contract PROBE/BLIND），探针只允许出现在 dev_test。
"""
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pk_contract                                    # noqa: E402
from pk_contract import names_md5                     # noqa: E402
import split_manifest as sm                           # noqa: E402


def link_dir(src, dst):
    os.makedirs(dst, exist_ok=True)
    for fn in os.listdir(src):
        s = os.path.join(src, fn)
        d = os.path.join(dst, fn)
        if os.path.exists(d):
            continue
        if os.path.isfile(s):
            try:
                os.link(s, d)
            except OSError:
                shutil.copy2(s, d)
        else:
            shutil.copytree(s, d)


def main():
    src_root = os.path.join(HERE, "dataset/scale12b")
    new_root = os.path.join(HERE, "dataset/scale12h")
    ood_root = os.path.join(HERE, "dataset/ardour8_ood")
    plan_path = os.path.join(new_root, "curation_plan.json")
    with open(plan_path, encoding="utf-8") as f:
        plan = json.load(f)
    base_man = sm.load(src_root)
    base_splits = base_man["splits"]

    # ardour8 段名（相对各自 family 目录的扫描结果）
    a_names = []
    for w in sm.scan_segments(new_root):
        a_names.append(w)

    keep = set(plan["selected_scale12b"]["names"])
    for split in ("val", "calib", "dev_test"):
        for n in base_splits[split]:
            keep.add(n)

    linked = 0
    for n in sorted(keep):
        src = os.path.join(src_root, n)
        dst = os.path.join(new_root, n)
        if not os.path.exists(os.path.join(dst, "out.wav")):
            link_dir(src, dst)
            linked += 1

    train = sorted(set(plan["selected_scale12b"]["names"])
                   | {n for n in a_names if n.startswith(("a_prog", "a_chords"))})
    man = {
        "schema": sm.SCHEMA,
        "dataset": "scale12h",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": plan["seed"],
        "ratios": "N/A（curation：train=精选+新料，其余沿用 scale12b 原切分）",
        "rule": "scale12h curation：train = scale12b 精选 %d 段（覆盖度贪心，"
                "bin 全覆盖）+ ardour8 新料 %d 段；val/calib/dev_test 与 "
                "scale12b split_manifest 完全一致（对照公平）。OOD 保留集在 "
                "dataset/ardour8_ood，不进本 manifest。"
                % (plan["selected_scale12b"]["n"], len(plan["ardour8_train"])),
        "n_segments": 0,
        "n_probes": sum(1 for n in base_splits["dev_test"]
                        if n.startswith(pk_contract.PROBE_PREFIX)),
        "names_md5": "",
        "splits": {
            "train": train,
            "val": sorted(base_splits["val"]),
            "calib": sorted(base_splits["calib"]),
            "dev_test": sorted(base_splits["dev_test"]),
        },
    }
    all_names = sorted(set(sum(man["splits"].values(), [])))
    man["n_segments"] = len(all_names)
    man["names_md5"] = names_md5(all_names)

    # 段名安全检查（契约语义：p*=探针只许 dev_test；b* 盲测禁止出现）
    problems = []
    for split, names in man["splits"].items():
        for n in names:
            if n.startswith(pk_contract.BLIND_PREFIX):
                problems.append("盲测前缀段 %s 出现在 %s" % (n, split))
            if n.startswith(pk_contract.PROBE_PREFIX) and split != "dev_test":
                problems.append("探针段 %s 出现在 %s" % (n, split))
    # manifest 段集 == 根下实际段集（pack 对账的前置）
    actual = set(sm.scan_segments(new_root))
    declared = set(all_names)
    for label, extra in (("manifest 有而盘上没有", declared - actual),
                         ("盘上有而 manifest 没有", actual - declared)):
        if extra:
            problems.append("%s: %s" % (label, sorted(extra)[:5]))
    if problems:
        print("!! 物化校验失败：\n  - " + "\n  - ".join(problems))
        return 1

    with open(os.path.join(new_root, "split_manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=2)

    gen_meta = {
        "schema": "gen_meta/scale12h_curation",
        "created_at": man["created_at"],
        "kind": "curated",
        "parents": [
            {"root": "dataset/scale12b",
             "split_md5": pk_contract.file_md5(
                 os.path.join(src_root, "split_manifest.json"))},
        ],
        "curation_plan": "curation_plan.json",
        "curation_plan_md5": pk_contract.file_md5(plan_path),
        "scripts": ["_curate_scale12h.py", "_render_ardour8.py",
                    "_materialize_scale12h.py"],
        "summary": {
            "baseline_train": plan["baseline"],
            "new_train": plan["result"],
            "ardour8_train_segments": len(plan["ardour8_train"]),
            "ardour8_ood_segments": len(plan["ardour8_ood"]),
        },
        "gain_sig": __import__("gain_config").sig(),
        "note": "训练数据量（train 音频时长）减半实验：取精华（scale12b 覆盖度"
                "贪心精选）+ 去糟粕（冗余段弃用）+ 加新料（ardour8 干净变体，"
                "无踏板 CC、同音去重、当前渲染标定）",
    }
    with open(os.path.join(new_root, "gen_meta.json"), "w",
              encoding="utf-8") as f:
        json.dump(gen_meta, f, ensure_ascii=False, indent=2)

    # OOD 评测根
    ood_names = sorted(sm.scan_segments(ood_root))
    ood_man = {
        "schema": sm.SCHEMA,
        "dataset": "ardour8_ood",
        "created_at": man["created_at"],
        "seed": plan["seed"],
        "ratios": "N/A（评测专用根：全部段归 dev_test）",
        "rule": "OOD 保留集（未登录输入泛化评测）：与 scale12h 训练新料按源"
                "文件不相交（见 curation_plan.json ardour8_ood）；只作 "
                "eval_echo_gap 的 dev_test，任何训练/校准流程不得使用",
        "n_segments": len(ood_names),
        "n_probes": 0,
        "names_md5": names_md5(ood_names),
        "splits": {"train": [], "val": [], "calib": [],
                   "dev_test": ood_names},
    }
    with open(os.path.join(ood_root, "split_manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(ood_man, f, ensure_ascii=False, indent=2)

    print("scale12h 物化完成：硬链 %d 段；train=%d（m* %d + 新料 %d）val=%d "
          "calib=%d dev_test=%d，共 %d 段"
          % (linked, len(train), plan["selected_scale12b"]["n"],
             len(train) - plan["selected_scale12b"]["n"],
             len(man["splits"]["val"]), len(man["splits"]["calib"]),
             len(man["splits"]["dev_test"]), man["n_segments"]))
    print("split_md5=%s" % pk_contract.file_md5(
        os.path.join(new_root, "split_manifest.json")))
    print("ardour8_ood：dev_test=%d 段，split_md5=%s"
          % (len(ood_names), pk_contract.file_md5(
              os.path.join(ood_root, "split_manifest.json"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
