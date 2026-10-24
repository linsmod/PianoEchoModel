# -*- coding: utf-8 -*-
"""taglint.py -- run tag 命名规范校验（AGENTS §8，run_checks 集成）

语法：<dataset>_<role><gen>[-<variant>][_s<seed>]

  role    a=acoustic 声学代理（train_acoustic → runs/acoustic/）
          b=bridge   ECHO 主模型（train_bridge → runs/bridge/）
  gen     谱系代数：换数据版本 / 换 proxy / 改 model_cfg 才 +1
  variant 消融/尝试短标签（-e200 / -lam03 / -d384），不占代数位
  _s<seed> R11 正式种子（pk_contract.SEEDS；正式提交用委员会三种子）

解析从右往左：[_s<seed>] → [-variant] → _<role><gen> → 剩余全部是数据集名
（数据集名可含下划线与自己的代数/特征字母，如 scale7b、scale12h、chroma12v2）。

数据集特征字母必须先登记（下方 DATASETS，与 AGENTS §8 登记表同步）——
未登记前缀直接 FAIL：新数据集先登记、再开训。

存量白名单 LEGACY_OK：历史孤例（music_c1/c2，c=bridge 时代的字母），只许
存量、不许新增。历史 tag 一律不回改（eval json / ckpt 契约引用路径）。

用法：
  python taglint.py chroma12_b1_s1234 scale12h_a1-e200   # 校验给定 tag
  python taglint.py --scan                               # 扫 runs/（role 位
                                                          # 须与所在目录一致）
"""
import argparse
import os
import re
import sys

# 数据集登记表：名 -> (特征字母说明, 状态)。新增数据集 = 先加这里 + AGENTS §8。
DATASETS = {
    "scale7":    ("无标记 = 第一代（v1 profile：紧贴、固定力度）", "已归档 H:\\pk_archive"),
    "scale7b":   ("b = 第二代数据集口径（v2 profile：音间留隙 60-120ms、4 档力度）",
                  "现行（run_checks 审计依赖）"),
    "scale12b":  ("b = 第二代数据集口径（同 scale7b，12 半音）", "现行"),
    "scale12h":  ("h = half：训练集减半精选（curation_plan.json 溯源）", "实验"),
    "single":    ("单音训练集（无特征字母）", "现行"),
    "music":     ("组合生成音乐（music_composed 链；pack 已归档 H:\\pk_archive）", "归档"),
    "chroma12":  ("chroma12 轮场景族数据集（升版用 v2 后缀，如 chroma12v2）", "待生成"),
}

ROLE = {
    "a": "acoustic 声学代理",
    "b": "bridge ECHO 主模型",
}

TAG_RE = re.compile(
    r"^(?P<ds>.+)_(?P<role>[ab])(?P<gen>\d+)"
    r"(?:-(?P<var>[A-Za-z0-9]+))?(?:_s(?P<seed>\d+))?$")

LEGACY_OK = {"music_c1": "历史孤例：c=bridge（规范前命名），只许存量",
             "music_c2": "历史孤例：c=bridge（规范前命名），只许存量"}


def check(tag):
    """返回 (ok, 说明)。ok=False 时说明即问题。"""
    if tag in LEGACY_OK:
        return True, LEGACY_OK[tag] + "（白名单）"
    m = TAG_RE.match(tag)
    if not m:
        return False, ("不匹配 <dataset>_<role><gen>[-variant][_s<seed>]；"
                       "role 位只能是 a（acoustic）/ b（bridge）")
    ds = m.group("ds")
    if ds not in DATASETS:
        return False, ("数据集前缀 %r 未登记：特征字母须先登记进 "
                       "taglint.DATASETS 与 AGENTS §8 再开训" % ds)
    desc = "%s · %s · 第 %s 代" % (ds, ROLE[m.group("role")], m.group("gen"))
    if m.group("var"):
        desc += " · 变体 -%s" % m.group("var")
    if m.group("seed"):
        desc += " · 种子 %s" % m.group("seed")
    return True, desc


def scan(runs_root="runs"):
    """扫 runs/acoustic|bridge 的目录名；role 位还须与所在目录一致。"""
    bad = []
    for stage in ("acoustic", "bridge"):
        d = os.path.join(runs_root, stage)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if not os.path.isdir(os.path.join(d, name)):
                continue
            ok, msg = check(name)
            m = TAG_RE.match(name)
            if ok and m and m.group("role") != stage[0]:
                ok, msg = False, ("role 位 %s 与所在目录 runs/%s 不一致"
                                  % (m.group("role"), stage))
            if not ok:
                bad.append((stage, name, msg))
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tags", nargs="*", help="待校验 tag（空则需 --scan）")
    ap.add_argument("--scan", action="store_true", help="扫描 runs/ 全部 tag")
    ap.add_argument("--runs", default="runs", help="runs 根目录（默认 runs）")
    args = ap.parse_args()

    bad = []
    if args.tags:
        for t in args.tags:
            ok, msg = check(t)
            print("%-28s %s %s" % (t, "OK  " if ok else "FAIL", msg))
            if not ok:
                bad.append(t)
    if args.scan:
        s_bad = scan(args.runs)
        n = 0
        for stage in ("acoustic", "bridge"):
            d = os.path.join(args.runs, stage)
            if os.path.isdir(d):
                n += sum(1 for x in os.listdir(d)
                         if os.path.isdir(os.path.join(d, x)))
        print("scan %s：共 %d 个 run tag" % (args.runs, n))
        for stage, name, msg in s_bad:
            print("  FAIL runs/%s/%s：%s" % (stage, name, msg))
        bad += [b[1] for b in s_bad]
    if not args.tags and not args.scan:
        print(__doc__)
        return 2
    if bad:
        print("!! taglint 不合规 %d 个：%s" % (len(bad), ", ".join(bad)))
        return 1
    print("taglint OK（正则 ^.+_[ab]\\d+(-\\w+)?(_s\\d+)?$ + 数据集登记表）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
