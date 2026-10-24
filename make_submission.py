# -*- coding: utf-8 -*-
"""make_submission.py -- R24 提交包组装：submission_<队名>_<日期>/

目录结构（R24）：
  submission_<队名>_<日期>/
    ckpt/            best.pt ×N seeds（各自目录的 manifest.json 一并带上）
    decode_profile.json
    echo_gap.json    dev_test 自评（v2 schema，含全部指纹）
    report.md        按《评比评测报告模板 v1.0》填写（这里落骨架）
    code_sha.txt     git rev-parse HEAD + git status --porcelain 摘要

用法：
  H:\\Python\\Python310\\python.exe make_submission.py \\
      --tags scale12b_b1_s1234,scale12b_b1_s2345,scale12b_b1_s3456 \\
      [--eval runs/bridge/<tag>/eval/<ts>_<label>/echo_gap.json]

--eval 缺省取第一个 tag 的 eval/latest.json 指向的最新一份。
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pk_contract                                    # noqa: E402

REPORT_SKELETON = """# MODEL PK 评测报告（第 __ 轮）—— {team}

> 本文件是《评比评测报告模板 v1.0》的骨架：按模板 0–13 节逐节填写，
> 缺节按无效处理。echo_gap.json（v2 schema）与各 seed 的 manifest.json
> 已随包附上，第 0 节的自检可直接引用它们。
"""


def latest_eval(tag):
    p = os.path.join(HERE, "runs", "bridge", tag, "eval", "latest.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        rel = json.load(f).get("echo_gap")
    return os.path.normpath(os.path.join(os.path.dirname(p), rel or ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", default="PianoLLM")
    ap.add_argument("--tags", required=True,
                    help="bridge run tag 列表（逗号分隔，runs/bridge/<tag>）")
    ap.add_argument("--eval", default="",
                    help="echo_gap.json 路径（缺省取第一个 tag 的 latest）")
    ap.add_argument("--out", default="submissions",
                    help="提交包父目录（缺省 ./submissions）")
    args = ap.parse_args()

    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    if not tags:
        print("!! --tags 为空")
        return 1
    date = time_stamp = __import__("time").strftime("%Y%m%d")
    out_dir = os.path.join(HERE, args.out,
                           "submission_%s_%s" % (args.team, date))
    if os.path.exists(out_dir):
        print("!! 提交包已存在（不得覆盖，换 --out 或手动清理）：%s" % out_dir)
        return 1
    os.makedirs(os.path.join(out_dir, "ckpt"), exist_ok=True)

    # ckpt ×N seeds + 各自 manifest
    for tag in tags:
        src = os.path.join(HERE, "runs", "bridge", tag)
        best = os.path.join(src, "best.pt")
        if not os.path.exists(best):
            print("!! 缺 %s" % best)
            return 1
        shutil.copyfile(best, os.path.join(out_dir, "ckpt",
                                           "%s_best.pt" % tag))
        for aux in ("manifest.json", "history.json"):
            if os.path.exists(os.path.join(src, aux)):
                shutil.copyfile(os.path.join(src, aux),
                                os.path.join(out_dir, "ckpt",
                                             "%s_%s" % (tag, aux)))
        print("ckpt: %s" % tag)

    # decode_profile.json
    shutil.copyfile(pk_contract.profile_path(),
                    os.path.join(out_dir, "decode_profile.json"))

    # echo_gap.json（自评）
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
    shutil.copyfile(eval_path, os.path.join(out_dir, "echo_gap.json"))

    # code_sha.txt（R24：rev + dirty 摘要）
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE,
                         capture_output=True, text=True).stdout.strip()
    st = subprocess.run(["git", "status", "--porcelain"], cwd=HERE,
                        capture_output=True, text=True).stdout
    with open(os.path.join(out_dir, "code_sha.txt"), "w",
              encoding="utf-8") as f:
        f.write("rev: %s\n" % rev)
        f.write("dirty: %s\n" % bool(st.strip()))
        if st.strip():
            f.write("-- git status --porcelain --\n%s" % st)
        f.write("pack_sha256(ckpt 契约): %s\n"
                % (doc.get("data", {}).get("pack_sha256") or "(旧 ckpt 无)"))
        f.write("split_md5: %s\n" % doc.get("data", {}).get("split_md5"))

    # report.md 骨架
    with open(os.path.join(out_dir, "report.md"), "w",
              encoding="utf-8") as f:
        f.write(REPORT_SKELETON.format(team=args.team))

    print("提交包就绪：%s（%d seeds，eval=%s）"
          % (out_dir, len(tags), os.path.basename(eval_path)))
    print("注意：报告 report.md 仍是骨架，按《模板》填完再交；工作区%s"
          % ("不干净，须在报告 0 节声明" if st.strip() else "干净"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
