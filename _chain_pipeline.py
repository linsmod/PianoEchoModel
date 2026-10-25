# 串行管线（分离进程跑，抗会话重启）：任务 A s3456 --resume 续训
# -> dev_test 全量 eval -> 三种子快照(_seed_ci) -> 任务 B2 消融(chroma12_b1-dow3)
# 各步输出重定向到 _chain_pipeline.log；任一步非零退出即中止。
# 注意：外层 cmd 重定向必须用别的文件（_chain_wrapper.out）——cmd 的 >>
# 会独占句柄，与本文件内 open(LOG,'ab') 自锁（PermissionError 实证过）。
import subprocess
import sys
import time
import traceback

PY = r"H:\Python\Python310\python.exe"   # 硬编码：经 cmd 引号剥壳后 sys.executable 不可信（WinError 193 实证）
LOG = "_chain_pipeline.log"

with open(LOG, "ab") as f:
    f.write(("[wrapper 启动] %s  cwd=%s  argv=%s\n"
             % (time.strftime("%m-%d %H:%M:%S"), __import__("os").getcwd(),
                sys.argv)).encode("utf-8"))


def run(step, cmd):
    cmd = [PY] + list(cmd)   # cmd 是脚本相对参数；exe 一律 PY（漏拼曾致 WinError 193）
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


BASE = ["train_bridge.py", "--root", "dataset/chroma12",
        "--pack", "F:/packs/chroma12.pack",
        "--proxy", "runs/acoustic/chroma12_a1/best.pt",
        "--mask_min", "1.0", "--epochs", "130", "--patience", "15"]


def main():
    rc = run("A:s3456-resume", BASE + ["--tag", "chroma12_b1_s3456",
                                       "--seed", "3456", "--dur_over_w", "1.0",
                                       "--resume"])
    if rc != 0:
        sys.exit(1)
    rc = run("A:s3456-eval",
             ["eval_echo_gap.py", "--ckpt",
              "runs/bridge/chroma12_b1_s3456/best.pt",
              "--root", "dataset/chroma12"])
    if rc != 0:
        sys.exit(1)
    run("A:seed-ci", ["_seed_ci.py"])
    rc = run("B2:dow3-train", BASE + ["--tag", "chroma12_b1-dow3",
                                      "--dur_over_w", "3.0"])
    if rc != 0:
        sys.exit(1)
    run("B2:dow3-eval",
        ["eval_echo_gap.py", "--ckpt", "runs/bridge/chroma12_b1-dow3/best.pt",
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
