# -*- coding: utf-8 -*-
"""make_submission.py -- R24/OM1 提交包组装：submission_<队名>_<日期>/

目录结构（OM1 提交物清单，chroma12 轮）：
  submission_<队名>_<日期>/
    ckpt/<seed>/         best.pt + manifest.json（R17 运行清单）×N seeds
    runner/              CR2 接口合规推理单元（参考适配 pk_runner + 环境声明）
    decode_profile.json  申报解码（信封内，封存；R22）
    data_manifest.json   外部数据申报（CR7；无外部数据显式 null）
    echo_gap.json        dev_test 自评（schema v3，交叉核对用）
    report.md            按《评比评测报告模板 v1.0》填写（这里落骨架）
    code_sha.txt         git rev + dirty + harness 版本 pin（H7）

seed 目录名取 tag 的 `_s<seed>` 后缀；无后缀的 tag 用全名（warn：CR9 统计
宣称须 ≥3 正式种子）。组装完用 pk_intake.py 自检一遍再交（dogfood 纪律：
本队提交与外部队走同一准入）。

用法：
  H:\\Python\\Python310\\python.exe make_submission.py \\
      --tags chroma12_b1_s1234,chroma12_b1_s2345,chroma12_b1_s3456 \\
      [--eval runs/bridge/<tag>/eval/<ts>_<label>/echo_gap.json] \\
      [--data-manifest path/to/data_manifest.json]

--eval 缺省取第一个 tag 的 eval/latest.json 指向的最新一份。
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pk_contract                                    # noqa: E402

REPORT_SKELETON = """# MODEL PK 评测报告（第 __ 轮）—— {team}

> 本文件是《评比评测报告模板 v1.0》的骨架：按模板 0–13 节逐节填写，
> 缺节按无效处理。echo_gap.json（{schema}，harness={harness}）与各 seed
> 的 manifest.json 已随包附上，第 0 节的自检可直接引用它们。
"""

RUNNER_SHIM = """# -*- coding: utf-8 -*-
# CR2 参考适配：本队提交的推理单元 = harness 源仓库的 PianoInference
# （内部实现自由，接口契约见内容定义 4.1；torch 只经 load() 边界进入）
import os


def load(ckpt_dir):
    import sys
    root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))     # 提交包在 <root>/submissions/ 下
    if root not in sys.path:
        sys.path.insert(0, root)
    import pk_runner
    return pk_runner.load_reference(os.path.join(ckpt_dir, "best.pt"))
"""


def latest_eval(tag):
    p = os.path.join(HERE, "runs", "bridge", tag, "eval", "latest.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        rel = json.load(f).get("echo_gap")
    return os.path.normpath(os.path.join(os.path.dirname(p), rel or ""))


def seed_name(tag):
    """tag -> ckpt/<seed> 目录名：_s<seed> 后缀优先（R11/R13），否则全名。"""
    m = re.search(r"_s(\d+)$", tag)
    return m.group(1) if m else tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", default="PianoLLM")
    ap.add_argument("--tags", required=True,
                    help="bridge run tag 列表（逗号分隔，runs/bridge/<tag>）")
    ap.add_argument("--eval", default="",
                    help="echo_gap.json 路径（缺省取第一个 tag 的 latest）")
    ap.add_argument("--data-manifest", default="",
                    help="外部数据申报文件（CR7；缺省写显式 null 声明）")
    ap.add_argument("--out", default="submissions",
                    help="提交包父目录（缺省 ./submissions）")
    args = ap.parse_args()

    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    if not tags:
        print("!! --tags 为空")
        return 1
    out_dir = os.path.join(HERE, args.out,
                           "submission_%s_%s" % (args.team, time.strftime("%Y%m%d")))
    if os.path.exists(out_dir):
        print("!! 提交包已存在（不得覆盖，换 --out 或手动清理）：%s" % out_dir)
        return 1
    os.makedirs(os.path.join(out_dir, "ckpt"), exist_ok=True)

    # ---- ckpt/<seed>/ ×N（OM1 结构）----
    no_seed = []
    for tag in tags:
        seed = seed_name(tag)
        if seed == tag:
            no_seed.append(tag)
        src = os.path.join(HERE, "runs", "bridge", tag)
        best = os.path.join(src, "best.pt")
        if not os.path.exists(best):
            print("!! 缺 %s" % best)
            return 1
        sd = os.path.join(out_dir, "ckpt", seed)
        os.makedirs(sd, exist_ok=True)
        shutil.copyfile(best, os.path.join(sd, "best.pt"))
        # dataset_stats.json 是 stats_md5 契约的绑定文件：推理按「ckpt 旁
        # 优先」解析归一化统计，缺了会静默回退旧默认路径（dogfood 抓到）
        for aux, name in (("manifest.json", "manifest.json"),
                          ("history.json", "history.json"),
                          ("dataset_stats.json", "dataset_stats.json")):
            if os.path.exists(os.path.join(src, aux)):
                shutil.copyfile(os.path.join(src, aux),
                                os.path.join(sd, name))
        if not os.path.exists(os.path.join(sd, "dataset_stats.json")):
            print("!! %s 缺 dataset_stats.json（stats_md5 契约绑定文件，"
                  "先跑 pack_stats --root）" % tag)
            return 1
        print("ckpt/%s: %s" % (seed, tag))
    if no_seed:
        print("!! 以下 tag 无 _s<seed> 后缀（CR9 正式宣称须 ≥3 种子）：%s"
              % ",".join(no_seed))

    # ---- runner/（CR2 + 环境声明，OM1）----
    rd = os.path.join(out_dir, "runner")
    os.makedirs(rd, exist_ok=True)
    with open(os.path.join(rd, "runner.py"), "w", encoding="utf-8") as f:
        f.write(RUNNER_SHIM)
    with open(os.path.join(rd, "runner_spec.json"), "w",
              encoding="utf-8") as f:
        json.dump({"entry": "runner.py", "loader": "load",
                   "ckpt_dir": "../ckpt",
                   "note": "load(ckpt_dir) 收到具体 seed 目录；参考适配="
                           "pk_runner.load_reference"}, f, ensure_ascii=False,
                  indent=2)
    env = pk_contract.env_info()
    with open(os.path.join(rd, "env.json"), "w", encoding="utf-8") as f:
        json.dump({"python": env["python"], "torch": env["torch"],
                   "cuda": env["cuda"], "gpu": env["gpu"],
                   "runner": "reference:PianoInference"},
                  f, ensure_ascii=False, indent=2)

    # ---- decode_profile.json（R22 封存）----
    shutil.copyfile(pk_contract.profile_path(),
                    os.path.join(out_dir, "decode_profile.json"))

    # ---- data_manifest.json（CR7；无外部数据显式 null）----
    dm_path = os.path.join(out_dir, "data_manifest.json")
    if args.data_manifest:
        src = args.data_manifest if os.path.isabs(args.data_manifest) \
            else os.path.join(HERE, args.data_manifest)
        if not os.path.exists(src):
            print("!! --data-manifest 指向不存在：%s" % src)
            return 1
        shutil.copyfile(src, dm_path)
        print("data_manifest: %s（外部数据申报）" % src)
    else:
        with open(dm_path, "w", encoding="utf-8") as f:
            json.dump({"external_data": None,
                       "note": "仅标准共享数据集训练；CR7 申报不适用"},
                      f, ensure_ascii=False, indent=2)

    # ---- echo_gap.json（自评，schema v3）----
    eval_path = args.eval
    if eval_path:
        eval_path = eval_path if os.path.isabs(eval_path) \
            else os.path.join(HERE, eval_path)
    else:
        eval_path = latest_eval(tags[0])
    if not eval_path or not os.path.exists(eval_path):
        print("!! 找不到自评 echo_gap.json（先跑 eval_echo_gap.py）：%s"
              % eval_path)
        return 1
    with open(eval_path, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("schema") != pk_contract.SCHEMA_VERSION:
        print("!! %s 不是 %s（旧口径 json 不得进提交包）"
              % (eval_path, pk_contract.SCHEMA_VERSION))
        return 1
    if doc.get("harness") != pk_contract.HARNESS_VERSION:
        print("!! 自评 harness=%r ≠ 当期 %s（先重评再提交）"
              % (doc.get("harness"), pk_contract.HARNESS_VERSION))
        return 1
    shutil.copyfile(eval_path, os.path.join(out_dir, "echo_gap.json"))

    # ---- code_sha.txt（rev + dirty + harness pin，H7）----
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE,
                         capture_output=True, text=True).stdout.strip()
    st = subprocess.run(["git", "status", "--porcelain"], cwd=HERE,
                        capture_output=True, text=True).stdout
    with open(os.path.join(out_dir, "code_sha.txt"), "w",
              encoding="utf-8") as f:
        f.write("rev: %s\n" % rev)
        f.write("dirty: %s\n" % bool(st.strip()))
        f.write("harness: %s\n" % pk_contract.HARNESS_VERSION)
        if st.strip():
            f.write("-- git status --porcelain --\n%s" % st)
        f.write("pack_sha256(ckpt 契约): %s\n"
                % (doc.get("data", {}).get("pack_sha256") or "(旧 ckpt 无)"))
        f.write("split_md5: %s\n" % doc.get("data", {}).get("split_md5"))

    # ---- report.md 骨架 ----
    with open(os.path.join(out_dir, "report.md"), "w",
              encoding="utf-8") as f:
        f.write(REPORT_SKELETON.format(
            team=args.team, schema=pk_contract.SCHEMA_VERSION,
            harness=pk_contract.HARNESS_VERSION))

    print("提交包就绪：%s（%d seeds，eval=%s）"
          % (out_dir, len(tags), os.path.basename(eval_path)))
    print("下一步：H:\\Python\\Python310\\python.exe pk_intake.py "
          "--submission %s（准入自检，dogfood 同一通道）" % out_dir)
    print("注意：报告 report.md 仍是骨架，按《模板》填完再交；工作区%s"
          % ("不干净，须在报告 0 节声明" if st.strip() else "干净"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
