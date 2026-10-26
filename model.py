# -*- coding: utf-8 -*-
"""
model.py -- PianoSoundLLM 补全模型（PianoSoundLLM.md §3.2 + §3.3 + §5A + §10）

阶段 A：纯 MIDI 掩码补全（无音频）。
  frame_emb_t = NoteEmb(note) + OnsetEmb(onset) + VelEmb(vel) + PedalEmb(pedal) + PosEmb(t)
  其中各子流先线性投影到 d，被掩码的子流位置换成本流的 [MASK] 向量。
  主干：decoder-only Transformer（causal），规约成「自回归去噪」语义，与 §6 推理对齐。
  输出 4 个并行头（§3.2）：
    note     [B,T,88]   sigmoid      （每键是否按下）
    onset    [B,T,88]   sigmoid      （该帧新按下）
    velocity [B,T,88,32] softmax     （仅 onset 处算损失）
    pedal    [B,T,3]    sigmoid      （sustain/sostenuto/soft）

阶段 B 预留：audio_dim>0 时把音频连续向量投影到 d 并加到 frame_emb（§4.3 拼接融合），
            并保留 audio_dropout 接口（训练时随机置零防忽略）。
"""
import torch
import torch.nn as nn


class PianoSoundLLM(nn.Module):
    def __init__(self, d=768, n_heads=12, n_layers=12, max_len=4096,
                 n_notes=88, n_vel=32, n_pedal=3, dropout=0.1,
                 causal=True, audio_dim=0, audio_dropout=0.15, aux_heads=True,
                 close_head=False):
        super().__init__()
        self.d = d
        self.n_notes = n_notes
        self.n_vel = n_vel
        self.n_pedal = n_pedal
        self.causal = causal
        self.audio_dropout = float(audio_dropout)

        # 各子流线性投影到 d（§3.2 「线性投影到 d」选项）
        self.note_proj = nn.Linear(n_notes, d)
        self.onset_proj = nn.Linear(n_notes, d)
        self.vel_proj = nn.Linear(n_notes, d)
        self.pedal_proj = nn.Linear(n_pedal, d)

        # 每子流在「输入空间」的 [MASK] 向量：被掩位置先把对应键/踏板替成它，再投影到 d
        self.mask_note_in = nn.Parameter(torch.zeros(n_notes))
        self.mask_onset_in = nn.Parameter(torch.zeros(n_notes))
        self.mask_vel_in = nn.Parameter(torch.zeros(n_notes))
        self.mask_pedal_in = nn.Parameter(torch.zeros(n_pedal))

        # 绝对位置嵌入
        self.pos_emb = nn.Parameter(torch.zeros(max_len, d))

        # 可选音频融合（阶段 B）：连续音频向量投影到 d 后加到帧 embedding（§4.3 起步方案）
        self.audio_dim = audio_dim
        if audio_dim and audio_dim > 0:
            self.audio_proj = nn.Linear(audio_dim, d)
            self.audio_norm = nn.LayerNorm(d)
            # §4.3 防忽略：辅助头（音频 -> 该帧哪些键在响），逼音频分支真的编码音高信息
            self.aux_note_head = nn.Linear(d, n_notes) if aux_heads else None
        else:
            self.audio_proj = None
            self.audio_norm = None
            self.aux_note_head = None

        # decoder-only Transformer（用 Encoder 实现 causal 自注意力）
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=4 * d,
            dropout=dropout, batch_first=True, activation="gelu")
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)

        # 4 个并行输出头 + dur 头（显式时长建模：note_off 时刻 = onset +
        # exp(dur)。下降沿是边缘事件，正样本率 ~0.02%，逐帧 BCE 加多大权重
        # 都过不了 0.5（onset 头的死因）；改为只在起音格子回归 log 时长）
        self.note_head = nn.Linear(d, n_notes)
        self.onset_head = nn.Linear(d, n_notes)
        self.dur_head = nn.Linear(d, n_notes)
        self.vel_head = nn.Linear(d, n_notes * n_vel)
        self.pedal_head = nn.Linear(d, n_pedal)
        # S1 close 头（off 专用监督）：每键发声段的结束帧直接过阈 = note_off。
        # 条件构造（model_cfg.close_head）：旧 ckpt 无此头 -> 缺头时 close
        # 概率置 None、解码回退 edge；warm --init 部分加载时新头随机初始化。
        self.close_head = nn.Linear(d, n_notes) if close_head else None

        self._init_weights()

    def _init_weights(self):
        for p in (self.mask_note_in, self.mask_onset_in,
                  self.mask_vel_in, self.mask_pedal_in):
            nn.init.normal_(p, std=0.02)
        nn.init.normal_(self.pos_emb, std=0.02)

    def _embed(self, note, onset, velocity, pedal, masks, audio):
        # note/onset/velocity: [B,T,n_notes]; pedal: [B,T,n_pedal]
        # 掩码在投影前作用到输入空间：被掩键/踏板 -> 该子流的 [MASK] 向量
        if masks is not None:
            note = torch.where(masks["note"], self.mask_note_in, note)
            onset = torch.where(masks["onset"], self.mask_onset_in, onset)
            velocity = torch.where(masks["vel"], self.mask_vel_in, velocity)
            pedal = torch.where(masks["pedal"], self.mask_pedal_in, pedal)

        e_note = self.note_proj(note)
        e_onset = self.onset_proj(onset)
        e_vel = self.vel_proj(velocity)
        e_pedal = self.pedal_proj(pedal)

        T = note.shape[1]
        if T > self.pos_emb.shape[0]:
            # 序列比预设 max_len 长时按需扩展（推理遇到长片段时不用改配置）
            extra = torch.zeros(T - self.pos_emb.shape[0], self.d,
                                dtype=self.pos_emb.dtype,
                                device=self.pos_emb.device)
            self.pos_emb = nn.Parameter(torch.cat([self.pos_emb, extra], dim=0))
        x = e_note + e_onset + e_vel + e_pedal + self.pos_emb[:T]
        a = None
        if audio is not None and self.audio_proj is not None:
            a = self.audio_norm(self.audio_proj(audio))
            # §4.3 防忽略：训练时按整段概率把音频置零（模拟"没有音频"分支）
            if self.training and self.audio_dropout > 0:
                keep = (torch.rand(a.shape[0], 1, 1, device=a.device)
                        >= self.audio_dropout).to(a.dtype)
                a = a * keep
            x = x + a
        return x, a

    def forward(self, note, onset, velocity, pedal, masks=None, audio=None):
        x, a = self._embed(note, onset, velocity, pedal, masks, audio)
        T = x.shape[1]
        src_mask = None
        if self.causal and T > 1:
            src_mask = nn.Transformer.generate_square_subsequent_mask(
                T, device=x.device)
        h = self.transformer(x, mask=src_mask)   # [B,T,d]

        note_logits = self.note_head(h)                       # [B,T,88]
        onset_logits = self.onset_head(h)                     # [B,T,88]
        vel_logits = self.vel_head(h).view(-1, T, self.n_notes,
                                           self.n_vel)        # [B,T,88,32]
        pedal_logits = self.pedal_head(h)                     # [B,T,3]
        out = {
            "note": note_logits,
            "onset": onset_logits,
            "dur": self.dur_head(h),
            "velocity": vel_logits,
            "pedal": pedal_logits,
        }
        if self.close_head is not None:
            out["close"] = self.close_head(h)
        # 辅助头：只用音频预测该帧哪些键在响（防忽略，训练时加辅助损失）
        if a is not None and self.aux_note_head is not None:
            out["aux_note"] = self.aux_note_head(a)
        return out

    @torch.no_grad()
    def num_params(self):
        return sum(p.numel() for p in self.parameters())


def build_model(preset="base", **overrides):
    """preset: base(~100M) / mid(~5M，小数据基线) / small(冒烟用)。"""
    cfgs = {
        "base": dict(d=768, n_heads=12, n_layers=12),
        "mid": dict(d=256, n_heads=8, n_layers=4),
        "small": dict(d=128, n_heads=4, n_layers=2),
    }
    cfg = dict(cfgs[preset])
    cfg.update(overrides)
    return PianoSoundLLM(**cfg)
