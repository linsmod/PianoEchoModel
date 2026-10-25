# -*- coding: utf-8 -*-
"""pk_intake.py -- H2 提交准入：提交包结构/契约/decode 信封/canary 试跑

委员会动作（OM1/OM7）：参赛提交（含委员会成员的 dogfood 提交）一律过本
入口，一视同仁；intake 记录版本化追加写，不可覆盖。

校验项（任一 fail = 驳回）：
  1. 结构完整（OM1 提交物清单）：ckpt/<seed>/{best.pt,manifest.json}、
     runner/{runner_spec.json,entry,env.json}、decode_profile.json、
     echo_gap.json（schema v3）、report.md、code_sha.txt；
  2. 契约一致：每 seed stage=B / hop=6ms / thr_note 存在（R14/R16）/
     gain_sig == 当期冻结标定（换标定=换数据集版本，CR3）/ harness 版本
     声明（H7；不一致 warn——委员会一律用当期冻结版评测）；
  3. decode 信封（CR6）：decode_profile.json 可解析 + runner 代码静态扫描
     （vault 路径/评测元数据关键字；命中 vault 路径直接驳回，其余 warn）；
  4. canary 试跑（H2）：CR2 接口实跑 3 个公开探针段（tests/runner_canary/），
     校验 events 格式/取值域/延迟粗筛 + F1 段功能性粗筛（recall ≥0.5）；
  5. data_manifest：契约申报了外部数据（CR7）则文件必须存在且可解析。

依赖纪律：本模块 stdlib+numpy 可 import；torch 只经 runner 的 CR2 边界
进入（读 ckpt 契约优先 torch，无 torch 时读 contract.json sidecar）。

用法：
  H:\\Python\\Python310\\python.exe pk_intake.py --submission submissions/submission_X
  # intake 记录缺省写 F:\\ModelPK-chroma12v1\\intake\\（委员会侧）
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pk_contract                                   # noqa: E402
import pk_runner                                     # noqa: E402
import pk_stats                                      # noqa: E402
from audio_feats import load_wav_mono               # noqa: E402

DEFAULT_INTAKE_OUT = r"F:\ModelPK-chroma12v1\intake"

# runner 静态扫描（CR6 信封：禁访问评测元数据/GT/vault）
SCAN_HARD = (r"ModelPK-chroma12", r"_vault")          # 盲测资产路径 -> 驳回
SCAN_WARN = ("events.jsonl", "split_manifest", "meta.json", "blind",
             r"\bb\d{3}\b")                           # 复核级关键字

LAT_WARN_MS = 500.0       # 延迟粗筛：warn 线（参考机 manifest 对账用）
LAT_FAIL_MS = 2000.0      # 延迟粗筛：fail 线
F1_RECALL_MIN = 0.5       # canary F1 段功能性粗筛


def _read_contract(seed_dir):
    """读 ckpt 契约：优先 torch.load(best.pt)['contract']（委员会机有
    torch）；失败/无 torch 退回 contract.json sidecar（单测/轻量路径）。"""
    ck = os.path.join(seed_dir, "best.pt")
    try:
        import torch                                # noqa: F401（进程内惰性）
        with open(ck, "rb"):
            pass
        c = torch.load(ck, map_location="cpu", weights_only=False)
        return (c.get("contract") or {}), c.get("thr_note"), "torch"
    except ImportError:
        pass
    except Exception:                               # noqa: BLE001
        pass
    side = os.path.join(seed_dir, "contract.json")
    if os.path.exists(side):
        with open(side, encoding="utf-8") as f:
            c = json.load(f)
        return c, c.get("thr_note"), "sidecar"
    return {}, None, "missing"


def check_structure(sub):
    """OM1 提交物清单。返回 (checks, team)。"""
    checks = []

    def add(level, msg):
        checks.append({"check": msg, "level": level})

    team = os.path.basename(os.path.normpath(sub))
    m = re.match(r"submission_(.+?)_\d{8}$", team)
    team = m.group(1) if m else team

    need_files = ["decode_profile.json", "echo_gap.json", "report.md",
                  "code_sha.txt"]
    for fn in need_files:
        if os.path.isfile(os.path.join(sub, fn)):
            add("pass", "存在 %s" % fn)
        else:
            add("fail", "缺 %s（OM1 提交物清单）" % fn)

    ck_root = os.path.join(sub, "ckpt")
    seeds = sorted(d for d in (os.listdir(ck_root) if os.path.isdir(ck_root)
                               else []) if d[0] != "_")
    if not seeds:
        add("fail", "ckpt/ 下没有 seed 目录（OM1：ckpt/<seed>/best.pt）")
        return checks, team
    for s in seeds:
        d = os.path.join(ck_root, s)
        if os.path.isfile(os.path.join(d, "best.pt")):
            add("pass", "ckpt/%s/best.pt 存在" % s)
        else:
            add("fail", "ckpt/%s 缺 best.pt" % s)
        if os.path.isfile(os.path.join(d, "manifest.json")):
            add("pass", "ckpt/%s/manifest.json 存在" % s)
        else:
            add("fail", "ckpt/%s 缺 manifest.json（R17 运行清单）" % s)
    add("pass" if len(seeds) >= 3 else "warn",
        "seed 数 %d（CR9 统计宣称须 ≥3；不足可入库但榜单列 n/a）" % len(seeds))

    rd = os.path.join(sub, "runner")
    if not os.path.isfile(os.path.join(rd, pk_runner.SPEC_NAME)):
        add("fail", "runner/%s 缺失（CR2 入口申报）" % pk_runner.SPEC_NAME)
    else:
        add("pass", "runner/%s 存在" % pk_runner.SPEC_NAME)
    if os.path.isfile(os.path.join(rd, "env.json")):
        add("pass", "runner/env.json 存在（OM1 环境声明）")
    else:
        add("fail", "runner/ 缺 env.json（OM1 环境声明）")
    return checks, team


def check_eval_json(sub):
    """自评 echo_gap.json：schema v3 + harness pin 对账。"""
    p = os.path.join(sub, "echo_gap.json")
    try:
        with open(p, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as e:
        return [{"check": "echo_gap.json 不可解析：%s" % e, "level": "fail"}]
    out = []
    if doc.get("schema") != pk_contract.SCHEMA_VERSION:
        out.append({"check": "echo_gap schema=%r（须 %s）"
                    % (doc.get("schema"), pk_contract.SCHEMA_VERSION),
                    "level": "fail"})
    else:
        out.append({"check": "echo_gap schema=v3", "level": "pass"})
    hv = doc.get("harness")
    if hv == pk_contract.HARNESS_VERSION:
        out.append({"check": "harness pin=%s（当期冻结版）" % hv,
                    "level": "pass"})
    elif hv:
        out.append({"check": "harness pin=%s ≠ 当期 %s（按当期版评测）"
                    % (hv, pk_contract.HARNESS_VERSION), "level": "warn"})
    else:
        out.append({"check": "echo_gap 无 harness 键（旧包）", "level": "warn"})
    return out


def check_contracts(sub):
    """逐 seed 契约校验（R14/R16/CR3/H7）。"""
    out = []
    gsig = ""
    try:
        import gain_config
        gsig = gain_config.sig()
    except Exception:                               # noqa: BLE001
        out.append({"check": "gain_config 不可用，跳过标定对账", "level": "warn"})
    ck_root = os.path.join(sub, "ckpt")
    for s in sorted(os.listdir(ck_root)) if os.path.isdir(ck_root) else []:
        if s.startswith("_"):
            continue
        con, thr, src = _read_contract(os.path.join(ck_root, s))
        tag = "ckpt/%s" % s
        if src == "missing":
            out.append({"check": "%s 契约不可读（无 torch 且无 sidecar）"
                        % tag, "level": "fail"})
            continue
        out.append({"check": "%s 契约读自 %s" % (tag, src), "level": "pass"})
        if con.get("stage") != "B":
            out.append({"check": "%s stage=%r（复述需 B）" % (tag, con.get("stage")),
                        "level": "fail"})
        hop = con.get("hop_ms")
        if hop is None or abs(float(hop) - pk_contract.HOP_MS) > 1e-6:
            out.append({"check": "%s hop=%r（须 %.1fms）"
                        % (tag, hop, pk_contract.HOP_MS), "level": "fail"})
        if thr is None:
            out.append({"check": "%s 缺 thr_note（R16 校准义务）" % tag,
                        "level": "fail"})
        if gsig and con.get("gain_sig"):
            if con["gain_sig"] == gsig:
                out.append({"check": "%s gain_sig 与当期标定一致" % tag,
                            "level": "pass"})
            else:
                out.append({"check": "%s gain_sig≠当期标定（换标定=换数据集"
                            "版本，CR3；须重训）" % tag, "level": "fail"})
        if con.get("pack_sha256"):
            out.append({"check": "%s pack_sha256 已申报" % tag, "level": "pass"})
        else:
            out.append({"check": "%s 契约无 pack_sha256（旧链路）" % tag,
                        "level": "warn"})
        hv = con.get("harness_version")
        if hv and hv != pk_contract.HARNESS_VERSION:
            out.append({"check": "%s harness=%r（旧版契约，可用）" % (tag, hv),
                        "level": "warn"})
    return out


def check_decode_envelope(sub):
    """CR6 信封：profile 可解析 + runner 静态扫描。"""
    out = []
    p = os.path.join(sub, "decode_profile.json")
    try:
        with open(p, encoding="utf-8") as f:
            json.load(f)
        out.append({"check": "decode_profile.json 可解析（R22 封存）",
                    "level": "pass"})
    except (OSError, ValueError) as e:
        out.append({"check": "decode_profile.json 不可解析：%s" % e,
                    "level": "fail"})
        return out
    rd = os.path.join(sub, "runner")
    for py in sorted(glob.glob(os.path.join(rd, "**", "*.py"), recursive=True)):
        try:
            with open(py, encoding="utf-8", errors="replace") as f:
                src = f.read()
        except OSError:
            continue
        rel = os.path.relpath(py, sub).replace(os.sep, "/")
        for pat in SCAN_HARD:
            if re.search(pat, src):
                out.append({"check": "%s 引用盲测资产路径（%s）" % (rel, pat),
                            "level": "fail"})
        for pat in SCAN_WARN:
            if re.search(pat, src):
                out.append({"check": "%s 含评测元数据关键字（%s），人工复核"
                            % (rel, pat), "level": "warn"})
    return out


def _load_gt(events_path):
    gt = []
    with open(events_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            if e.get("status") in ("note_on", "note_off"):
                gt.append({"sample": int(e.get("sample", 0)),
                           "note": int(e["note"]),
                           "velocity": int(e.get("velocity", 0)),
                           "on": e["status"] == "note_on"})
    return gt


def check_canary(sub, canary_dir):
    """H2 canary 实跑：CR2 接口 + 格式/取值域/延迟粗筛 + F1 功能性。"""
    out = []
    # 多 seed 提包：canary 用第一个 seed 目录（评测器显式指定，与
    # pk_blind_eval 同规则——2026-10-25 dogfood 抓到的 bug：不指定时
    # runner shim 只拿到 ckpt/ 父目录，best.pt 路径拼错）
    ck_root = os.path.join(sub, "ckpt")
    seeds = sorted(d for d in (os.listdir(ck_root)
                               if os.path.isdir(ck_root) else [])
                   if not d.startswith("_")
                   and os.path.isdir(os.path.join(ck_root, d)))
    try:
        runner = pk_runner.load_submission_runner(
            os.path.join(sub, "runner"),
            ckpt_dir=os.path.join(ck_root, seeds[0]) if seeds else None)
    except Exception as e:                           # noqa: BLE001
        return [{"check": "runner 加载失败（CR2）：%s: %s"
                 % (type(e).__name__, e), "level": "fail"}]
    out.append({"check": "runner 经 CR2 加载成功（%s，seed=%s）"
                % (getattr(runner, "name", type(runner).__name__),
                   seeds[0] if seeds else "?"), "level": "pass"})
    man_path = os.path.join(canary_dir, "canary_manifest.json")
    segs = []
    if os.path.exists(man_path):
        with open(man_path, encoding="utf-8") as f:
            segs = sorted((json.load(f).get("segments") or {}).keys())
    if not segs:
        segs = sorted(d for d in os.listdir(canary_dir)
                      if os.path.isdir(os.path.join(canary_dir, d)))
    for name in segs:
        d = os.path.join(canary_dir, name)
        wav = os.path.join(d, "out.wav")
        if not os.path.exists(wav):
            continue
        pcm, sr = load_wav_mono(wav)
        dur = len(pcm) / float(sr)
        try:
            r = runner.infer(np.asarray(pcm, dtype=np.float32), int(sr))
        except Exception as e:                       # noqa: BLE001
            out.append({"check": "canary %s infer 崩溃：%s: %s"
                        % (name, type(e).__name__, e), "level": "fail"})
            continue
        if not isinstance(r, dict) or not r.get("ok"):
            out.append({"check": "canary %s 返回 ok!=True" % name,
                        "level": "fail"})
            continue
        errs = pk_runner.validate_events(r.get("events") or [], dur)
        if errs:
            out.append({"check": "canary %s 事件越域：%s" % (name, errs[:3]),
                        "level": "fail"})
            continue
        out.append({"check": "canary %s 格式/取值域通过（%d 事件）"
                    % (name, len(r.get("events") or [])), "level": "pass"})
        ms = float(r.get("latency_ms") or 0.0)
        if ms > LAT_FAIL_MS:
            out.append({"check": "canary %s 延迟 %.0fms > 粗筛线 %.0fms"
                        % (name, ms, LAT_FAIL_MS), "level": "fail"})
        elif ms > LAT_WARN_MS:
            out.append({"check": "canary %s 延迟 %.0fms（>%.0fms，入参考机"
                        " manifest 对账）" % (name, ms, LAT_WARN_MS),
                        "level": "warn"})
        # F1 段功能性粗筛（H2「粗筛」不是质量门槛：只挡完全不通的 runner）
        if "_f1_" in name and os.path.exists(os.path.join(d, "events.jsonl")):
            gt = _load_gt(os.path.join(d, "events.jsonl"))
            g = pk_stats.gap_metrics(r.get("events") or [], gt, sr)
            rec = g["recall"]
            if rec >= F1_RECALL_MIN:
                out.append({"check": "canary %s 功能性粗筛 recall=%.2f" %
                            (name, rec), "level": "pass"})
            else:
                out.append({"check": "canary %s 功能性粗筛 recall=%.2f < %.2f"
                            "（接口通了但检不出音，先自查 runner）"
                            % (name, rec, F1_RECALL_MIN), "level": "fail"})
    # F7 段还要求不产生大量幻觉（canary 是公开段，粗筛线宽松）
    return out


def check_data_manifest(sub):
    """CR7：契约申报了外部数据 -> data_manifest.json 必须存在且可解析。"""
    out = []
    declared = False
    ck_root = os.path.join(sub, "ckpt")
    for s in sorted(os.listdir(ck_root)) if os.path.isdir(ck_root) else []:
        if s.startswith("_"):
            continue
        con, _thr, src = _read_contract(os.path.join(ck_root, s))
        if src != "missing" and con.get("data_manifest"):
            declared = True
    p = os.path.join(sub, "data_manifest.json")
    if not declared:
        if os.path.exists(p):
            out.append({"check": "data_manifest.json 存在（未申报外部数据，"
                        "备查）", "level": "pass"})
        else:
            out.append({"check": "无外部数据申报（标准数据集训练）",
                        "level": "pass"})
        return out
    if not os.path.exists(p):
        return [{"check": "契约申报了 data_manifest 但提交包缺 "
                  "data_manifest.json（CR7）", "level": "fail"}]
    try:
        with open(p, encoding="utf-8") as f:
            json.load(f)
        out.append({"check": "data_manifest.json 可解析（交叉核对归 "
                    "pk_audit，OM6）", "level": "pass"})
    except ValueError as e:
        out.append({"check": "data_manifest.json 不可解析：%s" % e,
                    "level": "fail"})
    return out


def run_intake(sub, canary_dir=None, intake_out=DEFAULT_INTAKE_OUT):
    """执行全部校验，写 intake 记录。返回 (ok, record)。"""
    canary_dir = canary_dir or os.path.join(HERE, "tests", "runner_canary")
    sub = sub if os.path.isabs(sub) else os.path.join(HERE, sub)
    checks, team = check_structure(sub)
    sections = {"structure": checks}
    if not any(c["level"] == "fail" for c in checks):
        sections["eval_json"] = check_eval_json(sub)
        sections["contracts"] = check_contracts(sub)
        sections["decode_envelope"] = check_decode_envelope(sub)
        sections["data_manifest"] = check_data_manifest(sub)
        sections["canary"] = check_canary(sub, canary_dir)
    all_checks = [c for v in sections.values() for c in v]
    fails = [c for c in all_checks if c["level"] == "fail"]
    warns = [c for c in all_checks if c["level"] == "warn"]
    ok = not fails
    record = {
        "schema": "intake/v1",
        "harness": pk_contract.HARNESS_VERSION,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "submission": os.path.basename(os.path.normpath(sub)),
        "team": team,
        "result": "pass" if ok else "reject",
        "n_fail": len(fails), "n_warn": len(warns),
        "canary_dir_md5": pk_contract.file_md5(
            os.path.join(canary_dir, "canary_manifest.json")),
        "git": pk_contract.git_info(),
        "sections": sections,
    }
    if intake_out:
        os.makedirs(intake_out, exist_ok=True)
        out = os.path.join(intake_out, "%s_%s.json"
                           % (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
                              team))
        with open(out, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        record["intake_path"] = out
    return ok, record


def main():
    ap = argparse.ArgumentParser(description="H2 提交准入（委员会动作）")
    ap.add_argument("--submission", required=True)
    ap.add_argument("--canary", default="")
    ap.add_argument("--intake-out", default=DEFAULT_INTAKE_OUT,
                    help="intake 记录目录（空串=不写盘，测试用）")
    args = ap.parse_args()
    ok, record = run_intake(args.submission, args.canary or None,
                            args.intake_out)
    for sec, cs in record["sections"].items():
        for c in cs:
            print("[%s] %-6s %s" % (sec, c["level"].upper(), c["check"]))
    print("== intake %s（%d fail / %d warn）%s"
          % (record["result"].upper(), record["n_fail"], record["n_warn"],
             record.get("intake_path", "")))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
