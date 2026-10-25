# -*- coding: utf-8 -*-
"""
ckpt_meta.py -- ckpt 契约：保证「训练保存的 pt」「model.py 的架构」「infer 的用法」
三者对得上，避免前端随便选一个过期的模型也能跑。

契约在训练时写进 ckpt["contract"]：
  format      契约版本
  stage       "B"（音频条件，复述可用）/ "A"（纯 MIDI）/ "acoustic"
  arch_sig    state_dict 的 (key, shape) 指纹 —— 架构一变就不同
  preset      预设名（small/mid/base）
  model_cfg   建模型用的覆盖参数
  n_vel/n_notes/n_pedal   张量维度
  hop_ms      时间网格（推理必须一致）
  stats_md5   训练用的 dataset_stats.json 指纹（归一化必须一致）
  code        {model.py, infer_stageB.py} 的 md5（改了要提示重训）
  data_root   训练数据根（提示用）
  gain_sig    渲染标定指纹（gain_config.json：gain/ref_peak/标定内容/插件）
  render_gain 标定参数明细（溯源：gain / ref_peak / 插件 / 标定时间）
  train_hparams 训练口径超参摘要（掩码课程/损失权重/vel_mode 等，见
               HPARAM_KEYS）——「同架构同数据不同课程」训出来的模型也不可
               直接对比（如 tail_prob 0 与 0.3），这个摘要让 ckpt 单独被
               拷走时也答得上「什么条件训的」
  hparams_sig 上面摘要的 md5 指纹（run 列表/A-B 对比用）
  harness_version 训练时的 harness 发布版本（H7/P1：口径/评测层指纹
               冻结号；评测 json 的 schema/指标口径随它走）
  data_manifest 外部/自选训练数据的申报文件指纹（CR7：来源/生成参数/
               指纹；标准数据集训练时为 null）

校验发生在两处：
  * inference._build()  —— 加载前，不通过就保留旧模型并报错；
  * model_index          —— 前端列表里标出「可用/不可用 + 原因」。
"""
import hashlib
import json
import os
import time

from pk_contract import HOP_MS as _PK_HOP_MS, \
    HARNESS_VERSION as _PK_HARNESS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FORMAT = 1
ECHO_STAGE = "B"          # 复述只接受「音频条件」模型
# hop 唯一事实源 = pk_contract.HOP_MS（6ms，R20/G13：旧 5.0 常量与训练强制
# 6ms 冲突已废除；5ms 旧数据集的 ckpt 在 verify 里给出 warning）
ECHO_HOP_MS = _PK_HOP_MS
ECHO_N_VEL = 32

# 训练口径超参：这些键「变了 = 同架构同数据训出来的模型也不可直接对比/
# 复用」。掩码课程（mask_*/tail_prob）改变输入分布；损失权重与 vel_mode
# 改变监督语义；window/stride 改变样本切分；lr/batch 影响收敛。只作摘要
# 记录与指纹，不参与兼容性硬校验（硬校验只针对架构/hop/stats/标定）。
HPARAM_KEYS = ("mask_rate", "mask_min", "tail_prob", "note_pw", "onset_pw",
               "pw_clip", "vel_mode", "lam", "aux_w", "aux_pw",
               "audio_dropout", "window", "stride", "batch", "lr",
               "hop_ms", "n_vel", "dropout", "audio_dim", "seed",
               "dur_over_w")

_REF_CACHE = {}

LINEAGE_VERSION = "lineage/v1"   # 契约内训练溯源栈（TOP=当前 run）


def lineage_frame(stage, tag, kind, started_at, ended_at, ep_start, ep_end,
                  dataset=None, pack_sha=None, split_md5=None, gain_sig=None,
                  hop_ms=None, init=None, seed=None):
    """lineage 栈帧（TOP=当前 run，往下按 warm/resume 溯源，类堆栈）。

    帧是**实例级**标识：tag 会撞（同名重训），必须带 started_at/pack_sha
    才能唯一定位是哪一份训练。kind：scratch=从零 / warm=--init 权重起步
    / resume=同 run 续段 / legacy=旧契约 ckpt 合成的截断帧。"""
    return {"schema": LINEAGE_VERSION, "stage": stage or "", "tag": tag or "",
            "kind": kind, "started_at": started_at, "ended_at": ended_at,
            "ep_start": ep_start, "ep_end": ep_end,
            "dataset": dataset or "", "pack_sha256": pack_sha or None,
            "split_md5": split_md5 or None, "gain_sig": gain_sig or None,
            "hop_ms": hop_ms, "init_from": init or None, "seed": seed}


def load_lineage(ckpt_path, fallback_tag="", fallback_stage=None):
    """读一份 ckpt 的 lineage 栈（warm 的父栈 / resume 的前段栈）。

    新契约直接取 contract.lineage；旧契约（无该字段）合成单个 legacy 帧
    ——能从契约里拿到的（tag 提示/时间/epoch/指纹）都进这一帧，拿不到的
    显式 null，链在此截断（溯多深算多深）。"""
    import torch
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    con = ck.get("contract") or {}
    lin = con.get("lineage")
    if isinstance(lin, list) and lin:
        return list(lin)
    ta = con.get("trained_at")
    return [lineage_frame(
        stage=con.get("stage") or fallback_stage or "",
        tag=fallback_tag or con.get("data_root") or "",
        kind="legacy",
        started_at=None,
        ended_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ta))
        if ta else None,
        ep_start=None, ep_end=ck.get("epoch"),
        dataset=con.get("data_root"), pack_sha=con.get("pack_sha256"),
        split_md5=con.get("split_md5"), gain_sig=con.get("gain_sig"),
        hop_ms=con.get("hop_ms"),
        seed=(con.get("train_hparams") or {}).get("seed"))]


def file_md5(path, chunk=1 << 20):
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


def arch_sig(sd):
    """state_dict -> 架构指纹（只看 key 与 shape，不看权重值）。"""
    if not isinstance(sd, dict):
        return ""
    items = []
    for k in sorted(sd.keys()):
        v = sd[k]
        shape = tuple(v.shape) if hasattr(v, "shape") else ()
        items.append("%s:%s" % (k, ",".join(str(x) for x in shape)))
    return hashlib.md5("|".join(items).encode()).hexdigest()


def _code_sig():
    return {"model.py": file_md5(os.path.join(HERE, "model.py")),
            "infer_stageB.py": file_md5(os.path.join(HERE, "infer_stageB.py"))}


def gain_info():
    """当前渲染标定（gain_config.json）的指纹 + 明细；没有配置模块就空。"""
    try:
        import gain_config
    except ImportError:
        return "", {}
    try:
        return gain_config.sig(), gain_config.info()
    except Exception:                                     # noqa: BLE001
        return "", {}


def hparams_from_args(args):
    """从训练 args 里挑「口径相关」超参（定义模型学到了什么）。

    只收 args 里实际出现的键（不同脚本参数集不同），缺键不补默认值；
    旧脚本/旧 ckpt 没有这些键时返回空 dict。浮点 round 到 1e-6 保证
    同一意图两次运行指纹一致（如 lr=0.0002 不会因序列化抖动变指纹）。
    """
    args = args or {}
    hp = {}
    for k in HPARAM_KEYS:
        v = args.get(k)
        if v is None:
            continue
        hp[k] = round(v, 6) if isinstance(v, float) else v
    return hp


def hparams_sig(hp):
    """训练口径超参摘要 -> md5 指纹（空摘要返回空串）。"""
    if not hp:
        return ""
    blob = json.dumps(hp, sort_keys=True, ensure_ascii=False)
    return hashlib.md5(blob.encode("utf-8")).hexdigest()


def make_contract(stage, model, args=None, stats_path=None, preset=None,
                  model_cfg=None, hop_ms=ECHO_HOP_MS, extra=None,
                  pack_sha=None, split_md5=None, data_manifest=None,
                  started_at=None, ep_start=None, ep_end=None,
                  lineage_parent=None):
    """训练侧调用：生成要写进 ckpt 的契约。

    pack_sha/split_md5（R1/R2）：训练数据 pack 的 sha256 与切分清单 md5——
    pack 重生成后旧指纹校验照样通过的缺口（G6）由此封住；评测 json 与
    报告第 2 节对账委员会登记值用。
    data_manifest（CR7）：外部/自选数据给申报文件路径（记 md5+路径）或
    已组装好的 dict；标准数据集训练不给（契约里显式 null）。
    lineage（v0.4）：训练溯源栈 TOP=当前帧（kind 由 args.init/resume 推
    断），lineage_parent 给父栈（warm=load_lineage(父 ckpt)；resume=
    load_lineage(本 run last.pt)），旧 ckpt 自动落 legacy 截断帧。"""
    sd = model.state_dict() if hasattr(model, "state_dict") else {}
    gsig, ginfo = gain_info()
    hp = hparams_from_args(args)
    if isinstance(data_manifest, str):
        data_manifest = {"path": data_manifest,
                         "md5": file_md5(data_manifest)}
    args = args or {}
    kind = "warm" if args.get("init") else \
        ("resume" if args.get("resume") else "scratch")
    frame = lineage_frame(
        stage, args.get("tag") or "", kind, started_at,
        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        ep_start, ep_end, dataset=args.get("root"),
        pack_sha=pack_sha, split_md5=split_md5, gain_sig=gsig,
        hop_ms=float(hop_ms), init=args.get("init"),
        seed=args.get("seed"))
    c = {
        "format": FORMAT,
        "stage": stage,
        "arch_sig": arch_sig(sd),
        "preset": preset,
        "model_cfg": dict(model_cfg or {}),
        "n_vel": int(getattr(model, "n_vel", 0) or 0),
        "n_notes": int(getattr(model, "n_notes", 88) or 88),
        "n_pedal": int(getattr(model, "n_pedal", 3) or 3),
        "hop_ms": float(hop_ms),
        "stats_md5": file_md5(stats_path) if stats_path else "",
        "data_root": args.get("root"),
        "code": _code_sig(),
        # 渲染标定：训练数据是怎么渲染的（固定增益，不是逐段归一化）。
        # 标定一变 = 数据的绝对电平尺度变了 → 代理/主模型的 CQT 口径错位，
        # 必须重训（不重训时靠这个指纹发现）。
        "gain_sig": gsig,
        "render_gain": ginfo,
        # 训练口径超参摘要 + 指纹（见 HPARAM_KEYS）：ckpt 单独被拷走时
        # 也答得上「什么条件训的」；同指纹 = 同口径，可直接对比指标
        "train_hparams": hp,
        "hparams_sig": hparams_sig(hp),
        # H7/P1：harness 发布版本（指标 schema/口径随它冻结）+ CR7 外部
        # 数据申报指纹（标准数据集 = null 显式）
        "harness_version": _PK_HARNESS,
        "data_manifest": data_manifest or None,
        # v0.4：训练溯源栈（TOP=当前 run；warm/resume 链不断）+ 时间起止
        "train_started_at": started_at,
        "lineage": [frame] + list(lineage_parent or []),
        "trained_at": round(time.time(), 3),
    }
    if pack_sha:
        c["pack_sha256"] = pack_sha
    if split_md5:
        c["split_md5"] = split_md5
    if extra:
        c.update(extra)
    return c


def _ref_sig(preset, cfg):
    """用当前 model.py 建一个同配置模型，取它的架构指纹（带缓存）。"""
    key = (preset or "mid", json.dumps(cfg or {}, sort_keys=True))
    if key in _REF_CACHE:
        return _REF_CACHE[key]
    from model import build_model
    m = build_model(preset or "mid", **(cfg or {}))
    sig = arch_sig(m.state_dict())
    _REF_CACHE[key] = sig
    return sig


def _infer_stage(ck):
    args = ck.get("args") or {}
    cfg = ck.get("model_cfg") or {}
    if (ck.get("val") or {}).get("mae_db") is not None or "n_bins" in cfg:
        return "acoustic"
    if args.get("audio_dropout") is not None or args.get("aux_w") is not None \
            or cfg.get("audio_dim"):
        return "B"
    return "A"


def verify(ck, stats_path=None, expect_stage=ECHO_STAGE, need_torch=True):
    """校验一个已加载的 ckpt dict。返回 {ok, errors, warnings, info}。"""
    errors, warnings, info = [], [], {}
    if not isinstance(ck, dict) or "model" not in ck:
        return {"ok": False, "errors": ["不是训练 ckpt（缺少 model）"],
                "warnings": [], "info": {}}

    stage = _infer_stage(ck)
    info["stage"] = stage
    info["epoch"] = ck.get("epoch")
    info["preset"] = ck.get("preset")
    con = ck.get("contract") or {}
    info["has_contract"] = bool(con)

    # 1) 用途：复述只能吃「音频条件」模型
    if expect_stage and stage != expect_stage:
        errors.append("阶段不符：这个是 %s，复述需要 %s（带音频分支）"
                      % ({"A": "阶段A(纯MIDI)", "B": "ECHO模型",
                          "acoustic": "声学代理"}.get(stage, stage),
                         "ECHO模型" if expect_stage == "B" else expect_stage))

    # 2) 架构：用当前 model.py 按 ckpt 的配置重建，比对 state_dict 指纹
    #    （声学代理不是 model.build_model 建的，跳过这一项，阶段不符已经报错）
    cfg = ck.get("model_cfg") or {}
    sig_now = ""
    if stage != "acoustic":
        try:
            sig_now = _ref_sig(ck.get("preset"), cfg)
        except Exception as e:      # noqa: BLE001
            errors.append("当前 model.py 建不出该配置：%s: %s"
                          % (type(e).__name__, e))
    sig_ck = con.get("arch_sig") or arch_sig(ck["model"])
    info["arch_sig"] = sig_ck[:8]
    if sig_now and sig_ck and sig_now != sig_ck:
        errors.append("架构不一致（pt 与当前 model.py 不同）；"
                      "按当前代码建的模型 %s…，ckpt 是 %s…"
                      % (sig_now[:8], sig_ck[:8]))

    # 3) 维度
    sd = ck["model"]
    for name, want in (("n_vel", ECHO_N_VEL), ("n_notes", 88), ("n_pedal", 3)):
        got = con.get(name)
        if got is not None and int(got) != int(want):
            errors.append("%s=%s，推理要求 %s" % (name, got, want))
    hop = con.get("hop_ms")
    if hop is not None:
        # hop 是 ckpt 自带配置：推理自适应读取，不再当硬错误
        info["hop_ms"] = float(hop)
        if abs(float(hop) - ECHO_HOP_MS) > 1e-6:
            warnings.append("hop_ms=%.1f（非默认 %.1fms）：推理按 ckpt 自适应，"
                            "与旧 5ms 数据集混用时注意口径" % (hop, ECHO_HOP_MS))

    # 4) 归一化统计（最隐蔽的"过期"来源：stats 重建后 mean/std 变了）
    stats_md5 = con.get("stats_md5")
    cur_md5 = file_md5(stats_path) if stats_path and os.path.exists(stats_path) else ""
    info["stats_match"] = None
    if stats_md5 and cur_md5:
        info["stats_match"] = (stats_md5 == cur_md5)
        if stats_md5 != cur_md5:
            errors.append("训练用的 dataset_stats.json 与当前不同"
                          "（mel/cqt 归一化变了，推理结果会失真）")
    elif not stats_md5:
        warnings.append("旧 ckpt 没记录 stats 指纹，无法确认归一化是否一致")

    # 5) 代码指纹（改了模型/推理实现，模型不一定还能用）
    code = con.get("code") or {}
    now = _code_sig()
    for f, md5 in code.items():
        if f in now and now[f] and md5 and now[f] != md5:
            warnings.append("%s 在训练后被修改过，建议用新数据重训后再用" % f)

    # 6) 渲染标定（训练数据是怎么渲染的：固定增益，不是逐段归一化）
    #    标定变了 = 数据的绝对电平尺度变了 → 声学代理/主模型的 CQT 口径
    #    错位（错 10dB 也不报错，静默学歪）→ 必须重训
    gsig, ginfo = gain_info()
    ck_sig = con.get("gain_sig") or ""
    info["gain_sig"] = gsig
    info["ckpt_gain_sig"] = ck_sig
    if ck_sig and gsig:
        info["gain_match"] = (ck_sig == gsig)
        if ck_sig != gsig:
            rg = con.get("render_gain") or {}
            warnings.append(
                "渲染标定与当前 gain_config.json 不同（训练时 %s… gain=%s，"
                "当前 %s… gain=%s）：训练数据的绝对电平尺度变了，"
                "声学代理/主模型的 CQT 口径可能错位，建议用当前标定重训"
                % (ck_sig, rg.get("gain"), gsig, ginfo.get("gain")))
    elif not ck_sig:
        warnings.append("旧 ckpt 没记录渲染标定（gain_sig），"
                        "无法确认训练数据的绝对电平尺度")

    # 6.5) 数据契约指纹（R1/R2，信息项不告警）：新契约带 pack_sha256 与
    # split_md5（评测 json/报告对账委员会登记值用）；旧 ckpt 没有属正常
    for k in ("pack_sha256", "split_md5"):
        if con.get(k):
            info[k] = con[k]

    # 6.6) harness 版本与外部数据申报（H7/P1 + CR7，信息项）：旧 ckpt
    # 没有属正常（过渡期）；版本不同只提示不拦截（模型仍可推理，但该
    # ckpt 的评测口径须按其契约版本对账）
    hv = con.get("harness_version")
    info["harness_version"] = hv
    if hv and hv != _PK_HARNESS:
        warnings.append("ckpt 契约 harness 版本 %s 与当前 %s 不同：模型"
                        "可加载，但训练时指标 schema/口径与当前冻结版不同，"
                        "跨版本对比指标前先走 H7 变更流对齐" % (hv, _PK_HARNESS))
    if con.get("data_manifest"):
        info["data_manifest"] = con["data_manifest"]

    # 6.7) 训练溯源栈（v0.4，信息项）：TOP=当前 run；warm/resume 链不断，
    # 旧 ckpt 合成 legacy 帧截断。列表页显示深度与栈顶摘要。
    lin = con.get("lineage") or []
    if lin:
        info["lineage"] = {"depth": len(lin), "top": lin[0]}

    if not con:
        warnings.append("旧 ckpt 没有契约字段，只能按架构判断（建议重训）")

    # 7) 训练口径超参（信息项，不参与硬校验）：有指纹 = 可与同指纹 run 直接
    #    对比；没有 = 旧 ckpt，只能靠 train.log 人肉核对条件
    hsig = con.get("hparams_sig") or ""
    info["hparams_sig"] = hsig[:8]
    if con.get("train_hparams"):
        info["train_hparams"] = con["train_hparams"]
    elif con:
        warnings.append("旧 ckpt 没记录训练口径超参（train_hparams），"
                        "无法确认与其它 run 是否同条件（掩码课程/损失权重）")

    return {"ok": not errors, "errors": errors, "warnings": warnings,
            "info": info}
