# 任务 B1 解码侧 off 扫描驱动（chroma12_迭代任务_v1）
# 网格 off_rel {0,.3,.5,.7} x min_off {3,6,12} x off_from {edge,dur}
# 段集 = split_manifest 的 calib（R14：扫描只许 calib，dev_test 只读）
# ckpt 固定 chroma12_b1/best.pt（seed 1234 臂，已训完）
# 产物：runs/bridge/chroma12_b1/calib_sweep/<combo>/echo_gap.json + sweep_summary.json
#       （--out 定向输出，不动 eval/latest.json 指针）
import itertools
import json
import os
import subprocess
import sys

PY = r"H:\Python\Python310\python.exe"
CKPT = "runs/bridge/chroma12_b1/best.pt"
ROOT = "dataset/chroma12"
OUT_BASE = os.path.join("runs", "bridge", "chroma12_b1", "calib_sweep")

combos = list(itertools.product([0.0, 0.3, 0.5, 0.7], [3, 6, 12], ["edge", "dur"]))
rows = []
for orl, mo, of in combos:
    tag = "or%s_mo%d_%s" % (orl, mo, of)
    outdir = os.path.join(OUT_BASE, tag)
    cmd = [PY, "eval_echo_gap.py", "--ckpt", CKPT, "--root", ROOT,
           "--split", "calib", "--warmup", "0",
           "--off-rel", str(orl), "--min-off", str(mo), "--off-from", of,
           "--out", outdir, "--label", tag]
    print(">> %s" % tag, flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    j = os.path.join(outdir, "echo_gap.json")
    if not os.path.exists(j):
        print("   FAIL %s\n%s\n%s" % (tag, r.stdout[-300:], r.stderr[-300:]),
              flush=True)
        continue
    m = json.load(open(j))["mean"]
    rows.append({"off_rel": orl, "min_off": mo, "off_from": of,
                 "off_f1": m["off_f1"], "off_recall": m["off_recall"],
                 "off_dt_ms": m.get("off_dt_ms"),
                 "dur_mae_ms": m.get("dur_mae_ms"),
                 "no_off_rate": m.get("no_off_rate"),
                 "on_f1": m["f1"]})

rows.sort(key=lambda x: -(x["off_f1"] or 0.0))
hdr = ("%-7s %-7s %-5s %-8s %-10s %-8s %-7s %-7s"
       % ("off_rel", "min_off", "off", "off_f1", "off_recall",
          "dur_mae", "no_off", "on_f1"))
print("\n" + hdr, flush=True)
for r in rows:
    print("%-7s %-7s %-5s %-8.4f %-10.4f %-8s %-7s %-7.4f"
          % (r["off_rel"], r["min_off"], r["off_from"], r["off_f1"],
             r["off_recall"],
             "n/a" if r["dur_mae_ms"] is None else "%.0f" % r["dur_mae_ms"],
             "n/a" if r["no_off_rate"] is None else "%.3f" % r["no_off_rate"],
             r["on_f1"]), flush=True)

os.makedirs(OUT_BASE, exist_ok=True)
with open(os.path.join(OUT_BASE, "sweep_summary.json"), "w",
          encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=2)
print("\nbest = off_rel=%s min_off=%s off_from=%s off_f1=%.4f"
      % (rows[0]["off_rel"], rows[0]["min_off"], rows[0]["off_from"],
         rows[0]["off_f1"]), flush=True)
