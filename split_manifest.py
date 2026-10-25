# -*- coding: utf-8 -*-
"""split_manifest.py -- 切分单一权威（R2）：train/val/calib/dev_test 段名清单落盘

废除三套并存的旧定义（G2）：
  ① build_dataset 随机 80/10/10（manifest.json，遗留链路专用，不动）
  ② pack 链按段名排序 90/5/5（train_acoustic/train_bridge 内嵌 ratios）
  ③ eval 重新 glob wav 目录取排序尾部（eval_echo_gap --tail）
现行 pack 链（train_acoustic / train_bridge / eval_echo_gap）一律读本脚本生成
的 `<root>/split_manifest.json`，找不到或不一致直接报错退出。

规则（生成即封存，md5 记入 ckpt 契约与评测 json）：
  * 探针（段名 p* 开头）恒归 dev_test，绝不进 train/val/calib（R2）；
  * 盲测段名前缀 b* 不允许出现在任何 split 里（盲测集由委员会另行封存，R23）；
  * 其余段按 seed 确定性洗牌后按 ratios 顺序切 train/val/calib/dev_test；
  * 段名与 pack 索引一致（rel 路径，os.sep -> __），--pack 时强校验段集相等。

用法：
  # 生成（一次性，委员会封存 md5 后不得重生成；重跑同参数结果逐位一致）
  H:\\Python\\Python310\\python.exe split_manifest.py --root dataset/scale12b \\
      --pack F:\\packs\\scale12b.pack
  # 校验（run_checks / 中检用）
  H:\\Python\\Python310\\python.exe split_manifest.py --root dataset/scale12b \\
      --pack F:\\packs\\scale12b.pack --check
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from pk_contract import SPLITS, PROBE_PREFIX, BLIND_PREFIX, \
    names_md5, file_md5  # noqa: E402

SCHEMA = "split_manifest/v1"


def manifest_path(root):
    return os.path.join(root, "split_manifest.json")


def scan_segments(root):
    """数据根下的段名清单（与 audio_grid/packio 完全同口径：out.wav 所在
    目录的相对路径，os.sep -> __，排序后即 pack 构建顺序）。"""
    names = []
    for w in glob.glob(os.path.join(root, "**", "out.wav"), recursive=True):
        names.append(os.path.relpath(os.path.dirname(w), root)
                     .replace(os.sep, "__"))
    return sorted(names)


def generate(root, ratios=(0.85, 0.05, 0.04, 0.06), seed=1234, pack=None,
             write=True, by_family=False, dev_test_min=0):
    """生成切分 manifest（确定性：同 root/seed/ratios 重跑逐位一致）。

    ratios 依次为 train/val/calib/dev_test（对非探针段）；探针段全部并入
    dev_test。by_family=True（CR3）：按段名族前缀 `f[1-8]` 分组，组内洗牌
    后同 ratios 切，且每族 dev_test 保底 dev_test_min 段（每族 ≥40 段的
    覆盖下限靠它；无族前缀的段归 "_组" 按普通规则切）。返回 manifest dict。"""
    names = scan_segments(root)
    if not names:
        raise SystemExit("!! %s 下没有找到任何 out.wav 段" % root)
    probes = [n for n in names if n.startswith(PROBE_PREFIX)]
    blind = [n for n in names if n.startswith(BLIND_PREFIX)]
    if blind:
        raise SystemExit(
            "!! 数据根里出现盲测前缀段（%s）：盲测集由委员会封存，"
            "不得与本数据集混放" % ", ".join(blind[:5]))
    rest = [n for n in names if not n.startswith(PROBE_PREFIX)]
    rng = np.random.RandomState(int(seed))
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise SystemExit("!! ratios 之和必须为 1（当前 %s）" % (ratios,))
    if by_family:
        import re
        groups = {}
        for n in rest:
            m = re.match(r"^(f[1-8])", n)
            groups.setdefault(m.group(1) if m else "_", []).append(n)
        tr, va, ca, dt = [], [], [], list(probes)
        for g in sorted(groups):
            segs = sorted(groups[g])
            perm = rng.permutation(len(segs))
            segs = [segs[i] for i in perm]
            if g == "f8":
                # CR8：F8 踏板是诊断族（不计分、不进 train/val/calib），
                # 整组归 dev_test（内容定义 §2.2 行「不进 train，不计分」）
                dt.extend(segs)
                continue
            gmin = min(int(dev_test_min), max(0, len(segs) - 3))
            n_dt = max(int(round(len(segs) * ratios[3])), gmin)
            n_dt = min(n_dt, len(segs))
            remain = len(segs) - n_dt
            n_va = int(round(remain * ratios[1] / (ratios[0] + ratios[1]
                                                   + ratios[2])))
            n_ca = int(round(remain * ratios[2] / (ratios[0] + ratios[1]
                                                   + ratios[2])))
            ca.extend(segs[:n_ca])
            va.extend(segs[n_ca:n_ca + n_va])
            tr.extend(segs[n_ca + n_va:remain])
            dt.extend(segs[remain:])
        splits = {"train": sorted(tr), "val": sorted(va), "calib": sorted(ca),
                  "dev_test": sorted(dt)}
        rule = ("探针 %s* 恒归 dev_test；其余按族前缀 f[1-8] 分组、组内按 "
                "seed=%d 洗牌后按 ratios 切，每族 dev_test 保底 %d 段（CR3）；"
                "f8 诊断族整组归 dev_test，不进 train/val/calib（CR8）"
                % (PROBE_PREFIX, seed, dev_test_min))
    else:
        perm = rng.permutation(len(rest))
        rest = [rest[i] for i in perm]
        cuts, acc = [], 0
        for r in ratios[:-1]:
            acc += r
            cuts.append(int(round(len(rest) * acc)))
        parts = np.split(np.array(rest, dtype=object),
                         [c for c in cuts if 0 < c < len(rest)])
        parts = [list(p) for p in parts]
        while len(parts) < 4:
            parts.append([])
        splits = {"train": sorted(parts[0]), "val": sorted(parts[1]),
                  "calib": sorted(parts[2]),
                  "dev_test": sorted(parts[3] + probes)}
        rule = ("探针 %s* 恒归 dev_test；其余按 seed=%d 洗牌后按 ratios "
                "顺序切 train/val/calib/dev_test" % (PROBE_PREFIX, seed))
    man = {"schema": SCHEMA,
           "dataset": os.path.basename(os.path.normpath(root)),
           "created_at": __import__("time").strftime(
               "%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()),
           "seed": int(seed),
           "ratios": {k: float(v) for k, v in zip(SPLITS, ratios)},
           "rule": rule,
           "n_segments": len(names),
           "n_probes": len(probes),
           "names_md5": names_md5(names),
           "splits": splits}
    if pack:
        problems = check_against_pack(man, pack,
                                      man_md5=file_md5(manifest_path(root))
                                      if os.path.exists(manifest_path(root))
                                      else None)
        if problems:
            raise SystemExit("!! manifest 与 pack 不一致：\n  - "
                             + "\n  - ".join(problems))
    if write:
        out = manifest_path(root)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(man, f, ensure_ascii=False, indent=2)
        print("split manifest 写入 %s（md5=%s）" % (out, file_md5(out)))
    return man


def load(root):
    """读 manifest 并做结构校验；缺失/损坏 -> SystemExit（R2 硬闸）。"""
    p = manifest_path(root)
    if not os.path.exists(p):
        raise SystemExit(
            "!! 找不到切分清单 %s。\n"
            "   R2 生效后训练/评测只认 split_manifest.json（切分单一权威），"
            "不再按段名排序硬切。先用 split_manifest.py 生成并封存 md5。" % p)
    with open(p, encoding="utf-8") as f:
        man = json.load(f)
    problems = check_structure(man)
    if problems:
        raise SystemExit("!! split_manifest.json 结构不合格（%s）：\n  - %s"
                         % (p, "\n  - ".join(problems)))
    return man


def check_structure(man):
    """结构校验：四集合齐全、互斥、并集自洽、探针全在 dev_test、无盲测段。"""
    problems = []
    if man.get("schema") != SCHEMA:
        problems.append("schema=%s != %s" % (man.get("schema"), SCHEMA))
    sp = man.get("splits") or {}
    for k in SPLITS:
        if not isinstance(sp.get(k), list):
            problems.append("缺少 split: %s" % k)
    if problems:
        return problems
    seen = {}
    for k in SPLITS:
        for n in sp[k]:
            if n in seen:
                problems.append("段 %s 同时出现在 %s 与 %s"
                                % (n, seen[n], k))
            seen[n] = k
    probes = [n for n in seen if n.startswith(PROBE_PREFIX)]
    bad = [n for n in probes if seen[n] != "dev_test"]
    if bad:
        problems.append("探针段 %s 不在 dev_test（R2：探针绝不进 train/val/calib）"
                        % ", ".join(bad[:5]))
    blinds = [n for n in seen if n.startswith(BLIND_PREFIX)]
    if blinds:
        problems.append("出现盲测前缀段 %s（盲测集不得进入本 manifest）"
                        % ", ".join(blinds[:5]))
    return problems


def check_against_pack(man, pack_path, man_md5=None):
    """manifest 段集必须与 pack 索引完全一致（补渲染/删段后静默错位的闸，
    R2）。另校验 norm_scope（R3）：trailer 里 norm_scope 的段集 ==
    train+val；trailer 内嵌 split_md5 与当前 manifest 文件指纹一致
    （「旧 pack + 新 manifest」的 stale 态直接报错——2026-10-25 返工
    事故加固：同名段集下段名对账抓不到，指纹对账能）。返回问题列表。"""
    import packio
    problems = check_structure(man)
    if problems:
        return problems
    rd = packio.PackReader(pack_path)
    pack_names = set(rd.segs.keys())
    man_names = set(n for k in SPLITS for n in man["splits"][k])
    for label, extra in (("manifest 有而 pack 没有", man_names - pack_names),
                         ("pack 有而 manifest 没有", pack_names - man_names)):
        if extra:
            problems.append("%s: %s%s" % (label, ", ".join(sorted(extra)[:5]),
                                          " …共 %d 个" % len(extra)
                                          if len(extra) > 5 else ""))
    scope = (rd.norm or {}).get("norm_scope") or None
    if scope:
        tr_va = set(man["splits"]["train"]) | set(man["splits"]["val"])
        sc = set(scope.get("segments") or [])
        if sc != tr_va:
            problems.append(
                "norm_scope 段集与 manifest train+val 不一致（R3）：scope 多 %s… "
                "少 %s…" % (sorted(sc - tr_va)[:3], sorted(tr_va - sc)[:3]))
        t_md5 = scope.get("split_md5")
        if t_md5 and man_md5 and t_md5 != man_md5:
            problems.append(
                "pack trailer 内嵌 split_md5=%s… 与当前 manifest=%s… 不一致"
                "（pack 按旧切分构建；重建前先删旧 pack）"
                % (t_md5[:8], man_md5[:8]))
    return problems


def audit_norm_scope(man, pack_path):
    """R3 验收：norm_scope 存在且段集 == manifest train+val 交集为全集。
    通过返回 (True, 描述)；否则 (False, 问题)。"""
    import packio
    rd = packio.PackReader(pack_path)
    scope = (rd.norm or {}).get("norm_scope")
    if not scope:
        return False, "pack trailer 没有 norm_scope（跑 pack_stats --stamp " \
                      "--split-manifest 收窄口径）"
    tr_va = sorted(set(man["splits"]["train"]) | set(man["splits"]["val"]))
    sc = sorted(scope.get("segments") or [])
    if sc != tr_va:
        return False, ("norm_scope 段集 != train+val（scope=%d 段，"
                       "train+val=%d 段）" % (len(sc), len(tr_va)))
    return True, "norm_scope=%d 段，与 manifest train+val 一致" % len(sc)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, help="数据集根目录")
    ap.add_argument("--pack", default="", help="pack 路径（生成/校验时对账）")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--ratios", type=float, nargs=4,
                    default=[0.85, 0.05, 0.04, 0.06],
                    metavar=("TRAIN", "VAL", "CALIB", "DEVTEST"),
                    help="非探针段的切分比例（和为 1）")
    ap.add_argument("--by-family", action="store_true",
                    help="按族前缀 f[1-8] 分层切分（CR3：chroma12 每族 "
                         "dev_test 保底）；无族前缀段按普通规则切")
    ap.add_argument("--dev-test-min", type=int, default=40,
                    help="--by-family 时每族 dev_test 保底段数（CR3 下限 40）")
    ap.add_argument("--check", action="store_true",
                    help="只校验不生成（run_checks / 中检用）")
    ap.add_argument("--audit-norm", action="store_true",
                    help="追加 R3 norm_scope 审计")
    args = ap.parse_args()
    root = args.root if os.path.isabs(args.root) \
        else os.path.join(HERE, args.root)
    pack = args.pack if (not args.pack or os.path.isabs(args.pack)) \
        else os.path.join(HERE, args.pack)

    if args.check:
        man = load(root)
        problems = check_structure(man)
        if args.pack and os.path.exists(pack):
            problems += check_against_pack(
                man, pack, man_md5=file_md5(manifest_path(root)))
        if args.audit_norm and args.pack and os.path.exists(pack):
            ok, msg = audit_norm_scope(man, pack)
            print("norm_scope 审计：%s" % msg)
            if not ok:
                problems.append(msg)
        if problems:
            print("!! 校验不通过：\n  - " + "\n  - ".join(problems))
            return 1
        print("校验通过：%s（md5=%s）" % (manifest_path(root),
                                         file_md5(manifest_path(root))))
        for k in SPLITS:
            print("  %-8s %d 段" % (k, len(man["splits"][k])))
        return 0

    man = generate(root, ratios=tuple(args.ratios), seed=args.seed,
                   pack=(pack or None), by_family=args.by_family,
                   dev_test_min=args.dev_test_min)
    for k in SPLITS:
        print("  %-8s %d 段" % (k, len(man["splits"][k])))
    print("探针 %d 段全部落在 dev_test" % man["n_probes"])
    if args.by_family:
        import re
        fam = {}
        for k in ("train", "dev_test"):
            for n in man["splits"][k]:
                m = re.match(r"^(f[1-8])", n)
                if m:
                    fam.setdefault(m.group(1), {}).setdefault(k, 0)
                    fam[m.group(1)][k] += 1
        print("按族（train/dev_test）：" + "  ".join(
            "%s=%d/%d" % (f, v.get("train", 0), v.get("dev_test", 0))
            for f, v in sorted(fam.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
