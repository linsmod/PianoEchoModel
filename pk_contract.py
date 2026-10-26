# -*- coding: utf-8 -*-
"""pk_contract.py -- MODEL PK 共享契约常量（双库 md5 同源，run_checks 校验）

《MODEL PK 下一版测试体系与规范 v1.0》R20：全链路口径常量收敛到这一份文件，
双方仓库的副本 md5 必须一致（改任何常量 = 走规范 §5.2 变更流：提案 -> 双方
书面确认 -> 主席批准 -> 双库同步换版）。散落的旧常量（ckpt_meta.ECHO_HOP_MS、
eval_echo_gap 的 tol 100ms、train_bridge 的 event_f1 tol）一律改为引用本文件。

只依赖标准库（hashlib/json/os/subprocess/sys/time）：server 在不带 torch 的
Python 里也要能 import（inference.py / ckpt_meta.py 会引用）。

内容：
  HOP_MS            全链路帧移（6ms，seoul_aug 管线口径）
  TOL_ON/OFF_MS     事件匹配容差（线上 echo_bridge、离线 eval、CLI 三处统一）
  SCHEMA_VERSION    echo_gap JSON schema 版本（附录 B；v3 = CR4 增补，
                    v4 = A.11 失败归因块）
  HARNESS_VERSION   harness 发布版本（H7：口径/评测层指纹冻结号，ckpt 契约
                    与评测 json 都内嵌它，参赛方 pin 版本）
  SEEDS             PK 轮统一训练种子（R11）
  SPLITS            切分集合名（R2/R14：val=选模早停、calib=阈值扫描、
                    dev_test=只读不调）
  DATASET_MIN       chroma12 覆盖下限（CR3 §2.2，分布审计验收线）
  SCENARIOS         chroma12 场景族表（CR3：F1–F8；F8 诊断不计分）
  CHORD_WIN_MS      A.7 和弦组窗（30ms，与族定义滚奏偏移一致）
  HELD_MIN_MS       A.6 长音判定（GT 持续 >300ms 才计 reattack 分母）
  PITCH_BUCKETS 等  A.10 分层桶口径（音域/力度/复音度/时值）
 ProbePrefix        探针段名前缀（恒归 dev_test，绝不进 train/val/calib）
  file_md5/file_sha256         文件指纹（契约与评测 json 共用）
  git_info()/env_info()        运行指纹（R17 manifest 与评测 json 内嵌）
  check_hop_ms()               hop 不一致直接抛错（R19 test_hop_mismatch_raises）
  load_profile()               decode_profile.json 单一来源（R22）
  write_manifest()/finish_manifest()  训练/评测运行清单（R17）
"""
import hashlib
import json
import os
import subprocess
import sys
import time

# ---------------------------------------------------------------- 常量
HOP_MS = 6.0                    # 帧移：features/pack/训练/推理/评测全链统一
BPO = 36                        # CQT 每八度 bin 数（3 bin/半音）
N_BINS = 295                    # CQT 网格 bin 数（train_acoustic 目标口径）
TOL_ON_MS = 50.0                # on 事件匹配容差（与线上一致，R8）
TOL_OFF_MS = 50.0               # off 事件匹配容差
SCHEMA_VERSION = "echo_gap/v4"  # 附录 B 评测 JSON schema（v3 = CR4：rows.scenario
                                # + strata/per_scenario + A.6-A.10 新指标字段；
                                # v4 = A.11 失败归因块 failure_attribution）
HARNESS_VERSION = "harness/v0.6"  # H7 发布版本（v0.1=P1 口径收口；v0.2=P2
                                  # harness 主体；v0.3=split/pack 对账加固；
                                  # v0.4=ckpt 契约 lineage 溯源栈；v0.5=
                                  # dogfood 三修：canary 指定 seed 目录/
                                  # 提包带 dataset_stats/canary 改 VST 真渲染；
                                  # v0.6=A.11 失败归因块，schema v4）。
                                  # 参赛提交 manifest/ckpt 契约/评测
                                  # json 内嵌，pin 住
SEEDS = (1234, 2345, 3456)      # PK 轮统一训练种子（R11）
BOOTSTRAP_N = 1000              # 95% CI 的段级重采样次数（附录 A.4）
WARMUP_SEGS = 10                # 延迟测量协议：先跑 10 段 warmup 丢弃（R21）

# ---- CR4 增补指标的口径常量（实现见 pk_stats，golden 钉住）----
CHORD_WIN_MS = 30.0             # A.7 和弦组窗：GT on 落在 30ms 内同起为一组
HELD_MIN_MS = 300.0             # A.6 长音判定：GT 持续 > 300ms 才进 reattack 分母
SILENCE_SCENARIO = "F7"         # A.8 静音幻觉率只在 F7 段上定义（次/分钟）

# chroma12 场景族（CR3 内容定义 §1.2；F8 只诊断不计分）
SCENARIOS = {"F1": "mono", "F2": "chord", "F3": "sweep", "F4": "repress",
             "F5": "mix", "F6": "chaos", "F7": "silence", "F8": "pedal"}

# A.10 分层桶（评测器直接产出，参赛方不得后处理分层）
PITCH_BUCKETS = (("low", 21, 59), ("mid", 60, 83), ("high", 84, 108))
VEL_LEVELS = 8                  # 力度 8 档：level = (v-1)//16 + 1（1..8）
DUR_EDGES_S = (0.2, 1.0)        # 时值 log 三桶：<0.2 / 0.2-1 / >1（秒）
POLY_BUCKETS = ("1", "2", "3-4", "5+")   # GT（或预测）同时发声数

# 切分集合（R2/R14）：val=早停与 best 选模；calib=阈值/解码超参扫描；
# dev_test=只读不调（胜负以盲测为准，R23）
SPLITS = ("train", "val", "calib", "dev_test")
# 探针段名前缀：恒归 dev_test（R2），生成器与切分脚本共同遵守
PROBE_PREFIX = "p"
# 盲测段名前缀（委员会封存集，R23；出现于任何训练/校准流程即违规）
BLIND_PREFIX = "b"

# chroma12 轮数据集覆盖下限（CR3 §2.2，分布审计验收线；取代 v1.0 的
# scale25b 规模下限——"分得清"的事件量经验下限，首轮后复锚【E3】）
DATASET_MIN = {
    "train_events_per_family": 2000,     # 计分 7 族每族 train on 事件
    "dev_test_events_per_family": 150,   # 每族 dev_test on 事件
    "dev_test_segments_per_family": 40,  # 每族 dev_test 段数（探针 ≥1/3）
    "blind_events_per_family": 100,      # 盲测侧（vault，委员会审计用）
    "blind_segments_per_family": 25,
    "pitch_class_x_region": 150,         # pitch class×音区桶 36 组各 ≥150
    "vel_levels": 8,                     # 力度 8 档，每档 ≥ 总事件 5%
    "vel_min_share": 0.05,
    "long_note_share": 0.08,             # ≥2s 长音全局占比
    "f5_layered_share": 0.30,            # F5 和弦内力度分层段占比
}

# ckpt 契约格式版本（ckpt_meta.FORMAT 的口径说明随契约走，这里只留引用名）
SELECTION_RULE = ("early stop 与 best 均以 val 事件级 F1（在 calib split 扫出的"
                  " thr_note 下）为准；THR_SWEEP 只在 calib 上选（R13/R14）")


# ---------------------------------------------------------------- 指纹
def file_md5(path, chunk=1 << 20):
    """文件 md5；读不了返回空串。"""
    try:
        h = hashlib.md5()
        with open(path, "rb") as f:
            while True:
                b = f.read(chunk)
                if not b:
                    break
                h.update(b)
        return h.hexdigest()
    except OSError:
        return ""


def file_sha256(path, chunk=1 << 20):
    """大文件 sha256（pack/ckpt 契约用；流式读，不占内存）。"""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                b = f.read(chunk)
                if not b:
                    break
                h.update(b)
        return h.hexdigest()
    except OSError:
        return ""


def text_md5(s):
    """字符串 md5（段名清单/norm_scope 等口径指纹）。"""
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def names_md5(names):
    """段名清单的口径指纹：排序后 \\n 连接再 md5（顺序无关）。"""
    return text_md5("\n".join(sorted(names)))


def git_info():
    """{repo, rev, dirty}：rev=HEAD 40 位 SHA，dirty=工作区是否有未提交改动。
    不在 git 仓库/命令不可用时字段为空串并置 unknown=True。"""
    out = {"repo": "", "rev": "", "dirty": None, "unknown": False}
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            timeout=15)
        st = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True,
            timeout=15)
        if rev.returncode == 0:
            out["rev"] = rev.stdout.strip()
            out["dirty"] = bool(st.stdout.strip())
        else:
            out["unknown"] = True
        url = subprocess.run(
            ["git", "remote", "get-url", "origin"], capture_output=True,
            text=True, timeout=15)
        if url.returncode == 0 and url.stdout.strip():
            out["repo"] = os.path.splitext(os.path.basename(
                url.stdout.strip().rstrip("/")))[0]
        if not out["repo"]:
            # 没有 origin：退回仓库目录名（两队队名与目录名一致的约定）
            top = subprocess.run(
                ["git", "rev-parse", "--show-toplevel"], capture_output=True,
                text=True, timeout=15)
            if top.returncode == 0 and top.stdout.strip():
                out["repo"] = os.path.basename(top.stdout.strip())
    except Exception:                                     # noqa: BLE001
        out["unknown"] = True
    return out


def env_info(with_torch=True):
    """运行环境指纹（R17）：python/torch/cuda/cudnn/gpu/hostname。
    torch 缺失时对应字段为 null（不抛错，server 的无 torch 环境可调用）。"""
    o = {"python": "%d.%d.%d" % sys.version_info[:3],
         "hostname": os.uname().nodename if hasattr(os, "uname")
         else os.environ.get("COMPUTERNAME", ""),
         "torch": None, "cuda": None, "cudnn": None, "gpu": None}
    if with_torch:
        try:
            import torch
            o["torch"] = torch.__version__
            if torch.cuda.is_available():
                o["cuda"] = torch.version.cuda
                o["cudnn"] = torch.backends.cudnn.version()
                o["gpu"] = torch.cuda.get_device_name(0)
        except Exception:                                 # noqa: BLE001
            pass
    return o


def pip_key_versions(packages=("torch", "numpy", "pretty_midi", "mido")):
    """关键包版本（R17 manifest 用；import 失败的包跳过）。"""
    out = {}
    for name in packages:
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "")
        except Exception:                                 # noqa: BLE001
            pass
    return out


# ---------------------------------------------------------------- 校验
def check_hop_ms(hop_ms, where=""):
    """hop 与全链口径不一致 -> 抛 ValueError（训练/评测入口统一调用；
    「发现不一致直接报错退出」从人守变成机制，R19 test_hop_mismatch_raises）。"""
    hop = float(hop_ms or 0)
    if abs(hop - HOP_MS) > 1e-6:
        raise ValueError(
            "hop=%.1fms 与 pk_contract.HOP_MS=%.1fms 不一致%s：帧 t 与 MIDI 帧"
            "会错位（监督/评测整体错位）。请用同口径 hop 重建特征与 pack。"
            % (hop, HOP_MS, "（%s）" % where if where else ""))
    return hop


# ---------------------------------------------------------------- 解码 profile
def profile_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "decode_profile.json")


def load_profile(refresh=False):
    """decode_profile.json（R22 解码单一来源）：线上 echo_bridge、离线 eval、
    CLI 三处默认值都从这里读。文件缺失/损坏 -> 抛错（不许静默回退旧常量，
    否则三入口又会各自漂移）。带 md5 缓存，评测 json 嵌 profile_md5 用。"""
    global _PROFILE_CACHE
    if not refresh and _PROFILE_CACHE is not None:
        return _PROFILE_CACHE
    p = profile_path()
    with open(p, encoding="utf-8") as f:
        prof = json.load(f)
    prof = dict(prof)
    prof["profile_md5"] = file_md5(p)
    _PROFILE_CACHE = prof
    return prof


_PROFILE_CACHE = None


def decode_label(profile=None):
    """解码配置 -> 输出目录标签（eval 版本化目录用，防互相覆盖）。"""
    pr = profile or load_profile()
    parts = [str(pr.get("mode", "denoise")), "r%d" % pr.get("rounds", 1),
             str(pr.get("commit", "pos"))]
    if pr.get("init") and pr["init"] != "zero":
        parts.append("init-" + str(pr["init"]))
    if pr.get("agg_win"):
        parts.append("agg%d" % int(pr["agg_win"]))
    if pr.get("on_rel"):
        parts.append("onrel%s" % pr["on_rel"])
    if pr.get("off_rel"):
        parts.append("offrel%s" % pr["off_rel"])
    return "_".join(parts)


# ---------------------------------------------------------------- 运行清单
def write_manifest(out_dir, args, extra=None, name="manifest.json"):
    """训练/评测运行清单（R17）：env/git/args/数据指纹随跑落盘。
    args 须是可 JSON 序列化的 dict（argparse vars()）；pack_sha256/split_md5
    这类大指纹由调用方算好放进 extra。返回 manifest 路径；结束时用
    finish_manifest() 补写 ended_at 与结果摘要（整文件重写，字段齐全）。"""
    m = {"schema": "run_manifest/v1",
         "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "ended_at": None,
         "env": env_info(),
         "pip": pip_key_versions(),
         "git": git_info(),
         "args": {k: (v if isinstance(v, (int, float, str, bool, list,
                                          type(None))) else str(v))
                  for k, v in (args or {}).items()},
         "data": {}}
    if extra:
        m.update(extra)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)
    return path


def finish_manifest(path, extra=None):
    """补写 ended_at + 结果摘要（best/历史等由调用方给）。manifest 缺失
    （训练中途才开始记）时静默跳过。"""
    try:
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
    except Exception:                                     # noqa: BLE001
        return
    m["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if extra:
        m.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)
