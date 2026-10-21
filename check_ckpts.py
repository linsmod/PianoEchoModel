# -*- coding: utf-8 -*-
"""
check_ckpts.py -- 训练/推理一致性检查：把所有 ckpt 按「能否直接用于复述」列出来

用法：
  H:\\Python\\Python310\\python.exe check_ckpts.py            # 扫 runs/**
  H:\\Python\\Python310\\python.exe check_ckpts.py --json     # 机器可读

判定依据见 ckpt_meta.py：阶段（必须 B）+ 架构指纹 + hop_ms/n_vel + stats 指纹 + 代码指纹。
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from model_index import list_models        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="忽略缓存重新解析")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    ms = list_models(refresh=args.refresh)
    if args.json:
        print(json.dumps(ms, ensure_ascii=False, indent=2))
        return 0
    ok = sum(1 for m in ms if (m["compat"] or {}).get("ok"))
    print("模型 %d 个（可用 %d），解析 %.1fs\n" % (len(ms), ok, time.time() - t0))
    print("%-19s %-6s %-16s %-5s %-8s %-6s %s"
          % ("时间", "可用", "阶段", "ep", "参数量", "大小", "路径 / 原因"))
    for m in ms:
        c = m["compat"] or {}
        good = "✓" if c.get("ok") else "✗"
        p = ("%.2fM" % (m["params"] / 1e6)) if m.get("params") else "-"
        note = m["path"]
        if not c.get("ok"):
            note += "   ← " + ((c.get("errors") or ["?"])[0])
        elif c.get("warnings"):
            note += "   ⚠ " + c["warnings"][0]
        print("%-19s %-6s %-16s %-5s %-8s %-6s %s"
              % (time.strftime("%m-%d %H:%M", time.localtime(m["mtime"])),
                 good, m["stage"], m.get("epoch") if m.get("epoch") is not None else "-",
                 p, "%.1fMB" % m["size_mb"], note))
    print("\n提示：✗ 的行不能用于复述（可在前端的「模型…」里看到同样原因）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
