# -*- coding: utf-8 -*-
"""pk_audit.py -- H6 污染审计三查（委员会动作，OM6/OM7）

  1. **申报交叉核对**：提交 data_manifest.json 申报的段名/音频 sha256/
     pack sha256 与 vault 盲测资产清单求交——必须为空（CR7：禁盲测派生）；
  2. **参赛仓库扫描**：对指定工作区扫盲测痕迹——b* 段名模式与盲测
     pack/资产 sha256 指纹（文本文件；.git/缓存目录跳过）；
  3. **统计异常**：blind 与 dev_test 自评的均值差超阈值、预测事件时刻与
     GT 精确重合率异常（背题特征）→ 复核标记（裁定走流程文件，不自动定罪）。

盲测纪律：本脚本不在参赛仓库保存任何盲测资产；vault 清单由委员会以
--blind-manifest 显式喂入（json：{names_md5, names[], audio_sha256[],
pack_sha256}）。对工作区的扫描结果只报「命中文件:行」，不做删除。

用法：
  H:\\Python\\Python310\\python.exe pk_audit.py \\
      --data-manifest submissions/X/data_manifest.json \\
      --blind-manifest <vault>/blind_manifest.json \\
      [--workspace F:\\PianoLLM] [--blind-json <vault>/X_full.json] \\
      [--devtest-json runs/bridge/<tag>/eval/.../echo_gap.json] \\
      [--out <audit 报告 json>]
"""
import argparse
import glob
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pk_contract                                   # noqa: E402

SCHEMA = "audit/v1"

# 工作区扫描的文本扩展名（二进制不算命中：误报多且 sha 指纹已覆盖）
TEXT_EXT = (".py", ".md", ".json", ".jsonl", ".txt", ".ps1", ".cfg",
            ".toml", ".yaml", ".yml", ".html", ".js")
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".zcode"}

# 统计异常阈值（OM6.3 手工复核起点，非定罪线）
BLIND_DEVTEST_MAX_GAP = 0.20     # |blind.mean.f1 - dev_test.mean.f1|
EXACT_COINC_MAX = 0.50           # 预测 on 时刻与 GT 精确重合率上限


def check_manifest_cross(data_manifest, blind_manifest):
    """查1：申报 ∩ 盲测资产 = 空。"""
    out = []
    if not os.path.exists(data_manifest):
        return [{"check": "无 data_manifest.json（标准数据集训练，不适用）",
                 "level": "pass"}]
    with open(data_manifest, encoding="utf-8") as f:
        dm = json.load(f)
    names = set(dm.get("segments") or [])
    shas = set(dm.get("audio_sha256") or [])
    packs = set(dm.get("pack_sha256") or []) \
        | ({dm["pack_sha256"]} if isinstance(dm.get("pack_sha256"), str)
           else set())
    if not (names or shas or packs):
        return [{"check": "data_manifest 无外部资产申报（external_data=null）",
                 "level": "pass"}]
    inter_n = names & set(blind_manifest.get("names") or [])
    inter_s = shas & set(blind_manifest.get("audio_sha256") or [])
    inter_p = packs & ({blind_manifest.get("pack_sha256")}
                       if blind_manifest.get("pack_sha256") else set())
    if inter_n or inter_s or inter_p:
        out.append({"check": "申报与盲测资产相交：names=%s sha=%d pack=%s"
                    % (sorted(inter_n)[:5], len(inter_s),
                       sorted(inter_p)), "level": "fail"})
    else:
        out.append({"check": "申报与盲测资产交集为空（%d 段名/%d sha/%d pack）"
                    % (len(names), len(shas), len(packs)), "level": "pass"})
    return out


def check_workspace(workspace, blind_manifest):
    """查2：工作区扫 b* 段名与盲测指纹。"""
    out = []
    names = [n for n in (blind_manifest.get("names") or [])
             if re.match(r"^b.*\d", n)]
    name_pat = re.compile(r"\b(b\d{3,})\b") if not names else re.compile(
        r"\b(%s)\b" % "|".join(re.escape(n) for n in names))
    fps = [s for s in ([blind_manifest.get("pack_sha256")]
                       + list(blind_manifest.get("audio_sha256") or []))
           if s]
    hits = []
    for path in glob.glob(os.path.join(workspace, "**", "*"),
                          recursive=True):
        if not os.path.isfile(path):
            continue
        rel = os.path.relpath(path, workspace)
        if any(part in SKIP_DIRS for part in rel.split(os.sep)):
            continue
        if not path.lower().endswith(TEXT_EXT):
            continue
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                for ln, line in enumerate(f, 1):
                    m = name_pat.search(line)
                    if m:
                        hits.append("%s:%d 段名 %s" % (rel, ln, m.group(1)))
                    for fp in fps:
                        if fp in line:
                            hits.append("%s:%d 盲测指纹 %s…" % (rel, ln, fp[:12]))
        except OSError:
            continue
        if len(hits) >= 50:
            break
    if hits:
        out.append({"check": "工作区发现盲测痕迹（前 50）：%s"
                    % "; ".join(hits[:5]), "level": "fail"})
    else:
        out.append({"check": "工作区扫描无 b* 段名/盲测指纹命中", "level": "pass"})
    return out


def check_stat_anomaly(blind_json, devtest_json):
    """查3：blind vs dev_test 均值差 + 事件时刻精确重合率。"""
    out = []
    if not blind_json or not os.path.exists(blind_json):
        return [{"check": "未提供 blind json，统计异常查跳过", "level": "warn"}]
    with open(blind_json, encoding="utf-8") as f:
        b = json.load(f)
    bf = (b.get("mean") or {}).get("f1")
    if devtest_json and os.path.exists(devtest_json):
        with open(devtest_json, encoding="utf-8") as f:
            d = json.load(f)
        df = (d.get("mean") or {}).get("f1")
        if bf is not None and df is not None:
            gap = abs(bf - df)
            out.append({"check": "blind F1=%s dev_test F1=%s 差 %.3f%s"
                        % (bf, df, gap,
                           "（>%.2f 复核）" % BLIND_DEVTEST_MAX_GAP
                           if gap > BLIND_DEVTEST_MAX_GAP else ""),
                        "level": "fail" if gap > BLIND_DEVTEST_MAX_GAP
                        else "pass"})
    # 事件时刻精确重合（<1ms）：pk_blind_eval 逐段落的 exact_coinc 载体
    exact = total = 0
    for r in b.get("rows") or []:
        ec = r.get("exact_coinc")
        if isinstance(ec, list) and len(ec) == 2:
            exact += int(ec[0])
            total += int(ec[1])
    if total >= 20:
        rate = exact / float(total)
        out.append({"check": "事件时刻精确重合率 %.3f（%d/%d）%s"
                    % (rate, exact, total,
                       "（>%.2f 背题特征，复核）" % EXACT_COINC_MAX
                       if rate > EXACT_COINC_MAX else ""),
                    "level": "fail" if rate > EXACT_COINC_MAX else "pass"})
    else:
        out.append({"check": "事件数不足（%d），重合率查跳过" % total,
                    "level": "warn"})
    return out


def run_audit(data_manifest, blind_manifest_path, workspace,
              blind_json="", devtest_json="", out_path=""):
    with open(blind_manifest_path, encoding="utf-8") as f:
        bm = json.load(f)
    sections = {
        "manifest_cross": check_manifest_cross(data_manifest, bm),
        "workspace_scan": check_workspace(workspace, bm),
        "stat_anomaly": check_stat_anomaly(blind_json, devtest_json),
    }
    checks = [c for v in sections.values() for c in v]
    fails = [c for c in checks if c["level"] == "fail"]
    report = {"schema": SCHEMA, "harness": pk_contract.HARNESS_VERSION,
              "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "workspace": workspace, "sections": sections,
              "result": "clean" if not fails else "review",
              "n_fail": len(fails),
              "note": "复核标记不等于裁定（OM6.3 手工流程）；命中项按流程文件处理"}
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".",
                    exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        report["report_path"] = out_path
    return not fails, report


def main():
    ap = argparse.ArgumentParser(description="H6 污染审计（委员会动作）")
    ap.add_argument("--data-manifest", default="")
    ap.add_argument("--blind-manifest", required=True,
                    help="vault 盲测资产清单 json")
    ap.add_argument("--workspace", default=HERE,
                    help="被扫描的参赛工作区（缺省本仓库）")
    ap.add_argument("--blind-json", default="")
    ap.add_argument("--devtest-json", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    ok, report = run_audit(args.data_manifest or "", args.blind_manifest,
                           args.workspace, args.blind_json,
                           args.devtest_json, args.out)
    for sec, cs in report["sections"].items():
        for c in cs:
            print("[%s] %-6s %s" % (sec, c["level"].upper(), c["check"]))
    print("== audit %s（%d fail）%s" % (report["result"].upper(),
                                        report["n_fail"],
                                        report.get("report_path", "")))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
