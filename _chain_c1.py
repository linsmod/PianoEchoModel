# 串行管线（WMI 分离进程）：任务 C1 低音区采样加权消融
# chroma12_b1-loww2（--low-w 2.0，seed 默认 1234 与 b1 配对）→ dev_test eval
# 验收：strata.low 显著提升（同 seed 配对 McNemar 或 CI 不重叠）且总体 on F1 不降
import subprocess
import sys
import time
import traceback

PY = r"H:\Python\Python310\python.exe"
LOG = "_chain_c1.log"


def run(step, cmd):
    cmd = [PY] + list(cmd)
    with open(LOG, "ab") as f:
        f.write(("\n===== [%s] %s  %s =====\n"
                 % (time.strftime("%m-%d %H:%M:%S"), step, " ".join(cmd)))
                .encode("utf-8"))
        f.flush()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                           cwd=r"F:\PianoLLM")
    with open(LOG, "ab") as f:
        f.write(("[%s] %s 退出码=%d\n"
                 % (time.strftime("%m-%d %H:%M:%S"), step, r.returncode))
                .encode("utf-8"))
    return r.returncode


def main():
    rc = run("C1:loww2-train",
             ["train_bridge.py", "--root", "dataset/chroma12",
              "--pack", "F:/packs/chroma12.pack",
              "--proxy", "runs/acoustic/chroma12_a1/best.pt",
              "--tag", "chroma12_b1-loww2", "--low-w", "2.0",
              "--mask_min", "1.0", "--dur_over_w", "1.0",
              "--epochs", "130", "--patience", "15"])
    if rc != 0:
        sys.exit(1)
    run("C1:loww2-eval",
        ["eval_echo_gap.py", "--ckpt", "runs/bridge/chroma12_b1-loww2/best.pt",
         "--root", "dataset/chroma12"])


try:
    main()
except SystemExit:
    raise
except Exception:
    with open(LOG, "ab") as f:
        f.write(("[wrapper 崩溃] %s\n%s"
                 % (time.strftime("%m-%d %H:%M:%S"),
                    traceback.format_exc())).encode("utf-8"))
    raise
