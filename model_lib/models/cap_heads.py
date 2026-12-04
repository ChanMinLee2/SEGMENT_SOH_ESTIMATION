"""
cap_heads.py — Capacity Head 팩토리.

Phase 2에서 yaml의 model.regression_model 값에 따라 회귀 헤드를 교체한다.
Phase 1은 항상 MLPHead (build_cap_head 호출 시 model_cfg 미전달).

지원 모델:
  mlp            : 기본 MLP 2-hidden-layer (기존 동작과 완전 동일)
  transformer    : Transformer Encoder — probe/scen/meta 3 semantic 토큰
  i_transformer  : Inverted Transformer — 130개 피처(+n_kernel_hi>0이면 커널 융합 HI도
                   각각 개별 토큰으로 추가) 전부가 독립 토큰 (feature-wise attention,
                   2026-09-10 커널 지원 추가)
  resnet_tab     : ResNet for tabular (Gorishniy et al., NeurIPS 2021) — skip-connection blocks
  ft_transformer : FT-Transformer + CLS 토큰 + Sparse Attention Mask (Gorishniy et al., NeurIPS 2021)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from utils.hi_schema import N_HI, get_hi_category_counts

_HEAD_IN = N_HI + N_HI + 1 + 1  # 64+64+1+1 = 130
_D_CNN = 3  # RawCNN 출력 차원 — 3개 의미고정 스칼라 [h_scen,h_intensity,h_soh]
            # (docs/260803_RESULTS.md §10, 이전 d_out=64 "HI와 정렬" 설계에서 전환)
_HEAD_IN_WITH_CNN = N_HI + N_HI + _D_CNN + 1 + 1  # 64+64+3+1+1 = 133


# ---------------------------------------------------------------------------
# 1. MLP (baseline)
# ---------------------------------------------------------------------------

class MLPHead(nn.Module):
    """
    Configurable MLP head.

    mlp_hidden_dims=None (default) → [d_head, d_head//2] (기존 동작과 동일)
    mlp_hidden_dims=[256,128,64]   → 3-hidden-layer MLP
    dropout은 hidden layers 사이에만 적용 (출력층 직전 제외).
    """

    def __init__(
        self,
        d_head: int = 128,
        dropout: float = 0.1,
        mlp_hidden_dims: list[int] | None = None,
        head_in: int = _HEAD_IN,
    ):
        super().__init__()
        hidden = mlp_hidden_dims if mlp_hidden_dims is not None else [d_head, d_head // 2]
        layers: list[nn.Module] = []
        in_d = head_in
        for i, h in enumerate(hidden):
            layers.append(nn.Linear(in_d, h))
            layers.append(nn.ReLU())
            if i < len(hidden) - 1:   # hidden layers 사이에만 dropout
                layers.append(nn.Dropout(dropout))
            in_d = h
        layers.append(nn.Linear(in_d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 130)  →  (B,)
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# 2. Transformer
# ---------------------------------------------------------------------------

class TransformerHead(nn.Module):
    """
    130-dim(with_raw_cnn=True면 133-dim) 입력을
    semantic 토큰으로 분할해 Transformer Encoder에 입력한다(drop_probe=True면 probe_x
    토큰이 통째로 빠져 N_HI만큼 더 좁은 입력을 받는다, 2026-10-21).
      Token 0: probe_x  (64-dim)  — 방향별 probe gate 출력(drop_probe=True면 없음)
      Token 1: scen_x   (64-dim)  — 시나리오 gate 출력
      Token 2: (n_kernel_hi>0) kernel_x (n_kernel_hi-dim) — kernel.py
               산출물(그룹당 RBF 커널 융합값), probe/scen과 동일하게 통째로 한 토큰으로
               선형 투영(2026-09-08, v4를 transformer에서도 돌릴 수 있게 추가)
      Token 3: (with_raw_cnn=True) cnn_emb (3-dim) — raw V/I/t CNN 임베딩
               [h_scen,h_intensity,h_soh], 쪼개지 않고 통째로 한 토큰(docs/260803_RESULTS.md §10)
      마지막 Token: meta (2-dim) — direction + cap_init

    각 토큰을 d_model로 선형 투영 후 TransformerEncoder → mean pool → 스칼라 출력.

    2026-11-07 옵션(기본값이면 기존과 100% 동일, state_dict 키도 같음):
      hi_tokens="category": raw HI 블록(drop_probe=True 전용)을 한 토큰 대신 HI 카테고리
                 (stat/diff/lfp/morph, hi_schema.get_hi_category_counts) 토큰 4개로 나눈다
      readout="cls"      : 평균 대신 학습 가능한 CLS 토큰을 맨 앞에 붙이고 그 출력으로 읽는다
      attn_off=True      : 각 토큰이 자기 자신만 보도록 attention을 막는다(토큰 간 상호작용
                 제거 어블레이션, readout="mean" 전용 — CLS는 다른 토큰을 못 보면 의미 없음)
      n_out>1            : 스칼라 대신 n_out개 logit(HL-Gauss 칸별 logit)을 낸다
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        with_raw_cnn: bool = False,
        n_kernel_hi: int = 0,
        drop_probe: bool = False,
        hi_tokens: str = "block",
        readout: str = "mean",
        attn_off: bool = False,
        n_out: int = 1,
        n_scen_embed: int = 0,
    ):
        super().__init__()
        if hi_tokens not in ("block", "category"):
            raise ValueError(f"tr_hi_tokens은 'block' | 'category' (받은 값: {hi_tokens!r})")
        if readout not in ("mean", "cls"):
            raise ValueError(f"tr_readout은 'mean' | 'cls' (받은 값: {readout!r})")
        if hi_tokens == "category" and not drop_probe:
            raise NotImplementedError("tr_hi_tokens='category'는 raw HI 블록이 1개인 경우"
                                      "(drop_probe_from_regression 또는 probe_union_into_scen)만 지원합니다.")
        if attn_off and readout == "cls":
            raise ValueError("tr_attn_off=True는 tr_readout='mean'과만 쓸 수 있습니다(CLS가 다른 토큰을 못 봄).")
        self.with_raw_cnn = with_raw_cnn
        self.n_kernel_hi = n_kernel_hi
        self.drop_probe = drop_probe
        self.hi_tokens = hi_tokens
        self.readout = readout
        self.attn_off = attn_off
        self.n_out = n_out
        # drop_probe=True(2026-10-21): probe_x 토큰 자체를 안 만든다 — 입력에 probe_x
        # 블록이 없으므로(scr_model.py forward() 참고) probe_embed가 필요 없다.
        self.probe_embed = nn.Linear(N_HI, d_model) if not drop_probe else None
        if hi_tokens == "category":
            self.cat_sizes = [n for _, n in get_hi_category_counts()]
            self.scen_embed = None
            self.cat_embeds = nn.ModuleList([nn.Linear(n, d_model) for n in self.cat_sizes])
        elif n_scen_embed > 0:
            # 2026-12-02 scen_head_embed: raw HI 블록 투영을 시나리오별로 둔다(scen_embeds[s]).
            # 게이트 서브셋만 시나리오별이고 투영 가중치는 공유이던 구조에서, 서브셋과 가중치를
            # 함께 시나리오별로 만든다. 모두 같은 값으로 초기화해 공유 헤드에서 출발하게 한다.
            # 꺼져 있으면(0) 이 분기를 안 타서 state_dict 키(scen_embed)가 기존과 같다.
            if not drop_probe:
                raise NotImplementedError("scen_head_embed는 raw HI 블록이 1개인 경우"
                                          "(drop_probe_from_regression 또는 probe_union_into_scen)만 지원합니다.")
            first = nn.Linear(N_HI, d_model)
            self.scen_embed = None
            self.scen_embeds = nn.ModuleList([first] + [nn.Linear(N_HI, d_model) for _ in range(n_scen_embed - 1)])
            for lin in list(self.scen_embeds)[1:]:
                lin.load_state_dict(first.state_dict())
        else:
            self.scen_embed = nn.Linear(N_HI, d_model)
        if n_scen_embed <= 0 or hi_tokens == "category":
            self.scen_embeds = None
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02) if readout == "cls" else None
        self.meta_embed  = nn.Linear(2, d_model)
        # 커널 융합 HI 블록(kernel.py 산출물) — probe/scen과 마찬가지로
        # 별도 semantic 토큰 1개로 투영한다. scr_model.py의 concat 순서(probe‖scen‖kernel‖
        # cnn_emb‖meta)와 정확히 맞춰 forward()에서 슬라이싱한다.
        self.kernel_embed = nn.Linear(n_kernel_hi, d_model) if n_kernel_hi > 0 else None
        self.cnn_embed   = nn.Linear(_D_CNN, d_model) if with_raw_cnn else None

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,     # Pre-LN: 학습 안정성 향상
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.output  = nn.Linear(d_model, n_out)

    def forward(self, x: torch.Tensor, scen_idx: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, 130) 또는 (B, 133) — with_raw_cnn 여부에 따라(drop_probe=True면 N_HI만큼 더 좁음)
        # scen_idx: scen_head_embed일 때만 필요(세그먼트별 시나리오 → scen_embeds[s])
        if self.scen_embeds is not None:
            if scen_idx is None:
                raise ValueError("scen_head_embed=True인 TransformerHead는 scen_idx가 필요합니다.")
            scen_x = x[:, :N_HI]
            t1 = torch.zeros(x.size(0), self.scen_embeds[0].out_features, dtype=x.dtype, device=x.device)
            for s, lin in enumerate(self.scen_embeds):
                sel = scen_idx == s
                if sel.any():
                    t1[sel] = lin(scen_x[sel])
            tokens = [t1.unsqueeze(1)]
            offset = N_HI
        elif self.drop_probe and self.hi_tokens == "category":
            tokens, start = [], 0
            for n, emb in zip(self.cat_sizes, self.cat_embeds):
                tokens.append(emb(x[:, start: start + n]).unsqueeze(1))   # (B, 1, d)
                start += n
            offset = N_HI
        elif self.drop_probe:
            scen_x = x[:, :N_HI]                              # (B, 64) — probe_x 블록 자체가 없음
            t1 = self.scen_embed(scen_x).unsqueeze(1)         # (B, 1, d)
            tokens = [t1]
            offset = N_HI
        else:
            probe_x = x[:, :N_HI]                             # (B, 64)
            scen_x  = x[:, N_HI: 2 * N_HI]                    # (B, 64)
            t0 = self.probe_embed(probe_x).unsqueeze(1)       # (B, 1, d)
            t1 = self.scen_embed(scen_x).unsqueeze(1)         # (B, 1, d)
            tokens = [t0, t1]
            offset = 2 * N_HI

        if self.kernel_embed is not None:
            kernel_x = x[:, offset: offset + self.n_kernel_hi]   # (B, n_kernel_hi)
            offset += self.n_kernel_hi
            tokens.append(self.kernel_embed(kernel_x).unsqueeze(1))

        if self.with_raw_cnn:
            cnn_emb = x[:, offset: offset + _D_CNN]           # (B, 3)
            offset += _D_CNN
            tokens.append(self.cnn_embed(cnn_emb).unsqueeze(1))

        meta = x[:, offset:]                                  # (B, 2)
        tokens.append(self.meta_embed(meta).unsqueeze(1))

        if self.cls_token is not None:
            tokens.insert(0, self.cls_token.expand(x.size(0), -1, -1))
        tokens = torch.cat(tokens, dim=1)             # (B, T, d)
        mask = None
        if self.attn_off:   # True = 못 봄 — 대각선만 열어 각 토큰이 자기 자신만 보게 한다
            T = tokens.size(1)
            mask = ~torch.eye(T, dtype=torch.bool, device=x.device)
        out    = self.encoder(tokens, mask=mask)       # (B, T, d)
        pooled = out[:, 0] if self.cls_token is not None else out.mean(dim=1)   # (B, d)
        logits = self.output(pooled)
        return logits.squeeze(-1) if self.n_out == 1 else logits   # (B,) 또는 (B, n_out)


# ---------------------------------------------------------------------------
# 3. Inverted Transformer
# ---------------------------------------------------------------------------

class ITransformerHead(nn.Module):
    """
    Inverted Transformer (Liu et al., ICLR 2024 스타일 적용):
    130개 피처(probe 64 + scen 64 + direction/cap_init 2) 각각을, n_kernel_hi>0이면
    커널 융합 HI(kernel.py 산출물) n_kernel_hi개도 똑같이 개별
    스칼라로 취급해 전부를 독립 토큰으로 처리한다(feature-wise self-attention).
    커널 HI를 raw HI와 구분 없이 "그냥 피처 하나 더"로 넣는 설계(2026-09-10, 옵션1 —
    "59개를 하나로 뭉친 토큰" 대신 "59개를 각각 개별 토큰"으로 선택) — probe/scen/kernel
    구분 없이 attention이 자유롭게 어떤 조합이든 볼 수 있어, ITransformer 본래 취지
    (어떤 HI 조합이 중요한지 attention map으로 해석)와 가장 잘 맞는다.

    각 토큰 = scalar value projection (1→d_model) + 피처 ID embedding (learnable).
    → 어떤 HI 조합이 용량 예측에 중요한지 attention map으로 해석 가능.
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        with_raw_cnn: bool = False,
        n_kernel_hi: int = 0,
        drop_probe: bool = False,
    ):
        super().__init__()
        if with_raw_cnn:
            raise NotImplementedError(
                "i_transformer + with_raw_cnn은 아직 미구현입니다 — cnn_emb(64D)를 개별 "
                "스칼라 토큰 64개로 쪼갤지, 압축된 임베딩 하나로 넣을지 설계가 필요합니다 "
                "(REGRESSION_UPGRADE.md §5 표 참조). 현재는 mlp/transformer/resnet_tab만 "
                "with_raw_cnn을 지원합니다."
            )
        # drop_probe=True(2026-10-21): forward()는 컬럼 위치만으로 토큰화하므로(의미 구분
        # 없음) probe_x 블록이 입력에서 통째로 빠지면 n_feat만 N_HI만큼 줄이면 끝 —
        # TransformerHead처럼 별도 분기가 필요 없다.
        self.n_feat = _HEAD_IN + n_kernel_hi - (N_HI if drop_probe else 0)  # 130(-64) (+커널)
        self.value_proj = nn.Linear(1, d_model)             # scalar → d_model
        self.feat_emb   = nn.Embedding(self.n_feat, d_model)  # 피처 ID positional emb

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.output  = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_feat) — n_feat = 130 (+n_kernel_hi, 있으면)
        vals   = self.value_proj(x.unsqueeze(-1))                          # (B, n_feat, d)
        pos    = self.feat_emb(torch.arange(self.n_feat, device=x.device)) # (n_feat, d)
        tokens = vals + pos.unsqueeze(0)                                    # (B, n_feat, d)

        out    = self.encoder(tokens)   # (B, n_feat, d)
        pooled = out.mean(dim=1)        # (B, d)
        return self.output(pooled).squeeze(-1)  # (B,)


# ---------------------------------------------------------------------------
# 4. ResNet-Tab
# ---------------------------------------------------------------------------

class _ResBlock(nn.Module):
    """Pre-activation residual block: LN → Linear → ReLU → Dropout → Linear → Dropout → +x"""

    def __init__(self, d: int, d_hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ResNetTabHead(nn.Module):
    """
    ResNet for tabular data (Gorishniy et al., NeurIPS 2021).

    Architecture:
      Linear(_HEAD_IN → d) → [ResBlock × n_blocks] → LN → ReLU → Linear(d → 1)

    L0 gate로 이미 피처 선택이 된 sparse 130-dim 입력에서
    skip connection이 gradient 흐름을 안정화하고 depth를 높임.

    yaml 설정:
      regression_model: resnet_tab
      resnet_n_blocks: 4          # 기본값
      resnet_d_hidden_factor: 2.0 # d_hidden = d_head × factor
    """

    def __init__(
        self,
        d: int = 128,
        d_hidden_factor: float = 2.0,
        n_blocks: int = 4,
        dropout: float = 0.1,
        head_in: int = _HEAD_IN,
    ):
        super().__init__()
        d_hidden = int(d * d_hidden_factor)
        self.input_proj = nn.Linear(head_in, d)
        self.blocks = nn.ModuleList(
            [_ResBlock(d, d_hidden, dropout) for _ in range(n_blocks)]
        )
        self.norm   = nn.LayerNorm(d)
        self.output = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 130)
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        x = torch.relu(self.norm(x))
        return self.output(x).squeeze(-1)  # (B,)


# ---------------------------------------------------------------------------
# 5. FT-Transformer + CLS token + Sparse Attention Mask
# ---------------------------------------------------------------------------

class FTTransformerHead(nn.Module):
    """
    FT-Transformer (Feature Tokenizer + Transformer) with [CLS] aggregation
    and sparse attention masking (Gorishniy et al., NeurIPS 2021).

    iTransformerHead 대비 두 가지 핵심 차이:
      1. 학습 가능한 [CLS] 토큰을 시퀀스 앞에 붙이고, out[:,0]으로 집약
         (mean pool 대신 CLS가 전체 피처 정보를 선택적으로 수집)
      2. src_key_padding_mask: L0 게이트로 0이 된 HI 위치를 어텐션에서 제외
         → 어텐션 budget을 실제 활성 HI에만 집중

    입력 구조 (130-dim):
      x[:, :N_HI*2] = probe_x ∥ scen_x  — L0 게이트 후 0=비활성
      x[:, -2:]     = direction + cap_init — 항상 유효 (마스킹 제외)

    yaml 설정:
      regression_model: ft_transformer
      tr_n_heads  : 4
      tr_n_layers : 2
      tr_d_ff     : 256
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        with_raw_cnn: bool = False,
    ):
        super().__init__()
        if with_raw_cnn:
            raise NotImplementedError(
                "ft_transformer + with_raw_cnn은 아직 미구현입니다 — cnn_emb(64D)를 sparse "
                "attention mask(L0 게이트 0=비활성) 체계에 어떻게 편입할지 설계가 필요합니다 "
                "(cnn_emb는 게이트로 걸러지는 값이 아니라 항상 유효하므로 mask 규칙이 달라짐). "
                "현재는 mlp/transformer/resnet_tab만 with_raw_cnn을 지원합니다."
            )
        self.n_feat     = _HEAD_IN                                   # 130
        self.n_hi       = N_HI * 2                                   # 128 (probe+scen)
        self.value_proj = nn.Linear(1, d_model)                      # scalar → d_model
        self.feat_emb   = nn.Embedding(_HEAD_IN, d_model)            # 피처 ID 임베딩
        self.cls_token  = nn.Parameter(torch.zeros(1, 1, d_model))   # 학습 가능한 CLS

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,    # Pre-LN: 학습 안정성
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.output  = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 130)
        B = x.size(0)
        dev = x.device

        # ── 피처 토크나이제이션 ──────────────────────────────────────────
        vals   = self.value_proj(x.unsqueeze(-1))                    # (B, 130, d)
        pos    = self.feat_emb(torch.arange(self.n_feat, device=dev))  # (130, d)
        tokens = vals + pos.unsqueeze(0)                             # (B, 130, d)

        # ── [CLS] 토큰 prepend ───────────────────────────────────────────
        cls    = self.cls_token.expand(B, -1, -1)                    # (B, 1, d)
        tokens = torch.cat([cls, tokens], dim=1)                     # (B, 131, d)

        # ── Sparse attention mask ────────────────────────────────────────
        # probe_x + scen_x (128-dim): 0 = L0 게이트 비활성 → 어텐션 제외
        # direction + cap_init (2-dim): 항상 유효
        # CLS (1-dim): 항상 유효
        hi_pad   = (x[:, :self.n_hi] == 0)                          # (B, 128) bool
        meta_pad = torch.zeros(B, 2, dtype=torch.bool, device=dev)  # (B, 2)  항상 False
        cls_pad  = torch.zeros(B, 1, dtype=torch.bool, device=dev)  # (B, 1)  항상 False
        pad_mask = torch.cat([cls_pad, hi_pad, meta_pad], dim=1)    # (B, 131)

        # ── Encoder + CLS 집약 ───────────────────────────────────────────
        out = self.encoder(tokens, src_key_padding_mask=pad_mask)    # (B, 131, d)
        return self.output(out[:, 0]).squeeze(-1)                    # (B,)


# ---------------------------------------------------------------------------
# 팩토리
# ---------------------------------------------------------------------------

def build_cap_head(model_cfg: dict, d_head: int = 128, dropout: float = 0.1,
                    n_kernel_hi: int = 0, n_scenarios: int = 0) -> nn.Module:
    """
    model_cfg 의 regression_model 값에 따라 적절한 헤드를 반환한다.
    model_cfg 가 비어 있거나 키가 없으면 MLPHead (Phase 1 기본 동작).

    Args:
        model_cfg   : cfg["model"] 딕셔너리 (scr.yaml의 model: 섹션)
        d_head      : MLP hidden dim 또는 Transformer d_model / ResNet block width
        dropout     : dropout rate (yaml model.dropout)
        n_kernel_hi : kernel.py의 커널 융합 HI 블록 폭(0=없음).
                      mlp/transformer/resnet_tab/i_transformer 지원(i_transformer는
                      2026-09-10 추가 — 커널 HI를 개별 토큰으로 넣음, 옵션1). ft_transformer는
                      아직 미지원 — 에러(설계 미정, 위 NotImplementedError 참고).
    """
    rtype = model_cfg.get("regression_model", "mlp").lower().replace("-", "_")

    n_heads  = model_cfg.get("tr_n_heads",  4)
    n_layers = model_cfg.get("tr_n_layers", 2)
    d_ff     = model_cfg.get("tr_d_ff",     d_head * 2)

    with_raw_cnn  = bool(model_cfg.get("with_raw_cnn", False))
    if n_kernel_hi > 0 and rtype not in ("mlp", "transformer", "resnet_tab",
                                          "i_transformer", "itransformer"):
        raise NotImplementedError(
            f"n_kernel_hi(커널 융합 HI 블록)는 아직 mlp/transformer/resnet_tab/i_transformer만 "
            f"지원합니다 (rtype={rtype}). ft_transformer는 전체 피처를 개별 스칼라 토큰으로 "
            "다루는 구조라(feature-wise attention) 커널 블록을 같은 방식(n_kernel_hi개 토큰 "
            "추가 vs 1개 토큰으로 뭉치기)으로 넣을지 설계가 더 필요합니다."
        )

    # drop_probe_from_regression(2026-10-14 추가, 2026-10-21 transformer/i_transformer
    # 지원 확장) — cap_head 입력에서 probe_x(N_HI칸)를 제외. MLPHead/ResNetTabHead는
    # head_in을 그냥 생성자 인자로 받아 쓰므로 차원만 줄이면 되고, TransformerHead/
    # ITransformerHead도 이제 drop_probe 인자를 받아 probe 토큰을 아예 안 만든다(아래
    # 생성자 호출 참고). FTTransformerHead는 probe+scen을 하나의 연속 128-dim sparse-mask
    # 블록으로 전제(self.n_hi = N_HI*2 고정, hi_pad 슬라이싱)하는 구조라 아직 미지원.
    # probe_union_into_scen(2026-10-28)도 회귀 입력의 raw HI 블록이 N_HI칸 하나라 같은 경로를 쓴다
    # (scr_model.py forward()가 x·OR(z_probe, z_scen)을 그 한 블록에 넣음).
    drop_probe = bool(model_cfg.get("drop_probe_from_regression", False)) or \
        bool(model_cfg.get("probe_union_into_scen", False))
    if drop_probe and rtype not in ("mlp", "resnet_tab", "transformer",
                                     "i_transformer", "itransformer"):
        raise NotImplementedError(
            f"drop_probe_from_regression/probe_union_into_scen=True는 아직 mlp/resnet_tab/transformer/"
            f"i_transformer만 지원합니다 (rtype={rtype}). ft_transformer는 probe_x를 "
            "scen_x와 함께 하나의 연속 sparse-mask 블록으로 구조에 박아뒀어서(self.n_hi) "
            "probe_x 제거 시 함께 수정이 필요합니다."
        )
    # soc_ref_to_regression(ACTIVE_SOC_REF_TO_REGRESSION, 2026-10-20) — cap_head 입력에
    # q_ref(참조용량, z-scored) 스칼라 1칸을 추가. drop_probe와 같은 이유로 토큰/임베딩
    # 폭이 하드코딩된 Transformer류는 아직 미지원 — mlp/resnet_tab만 (head_in을 생성자
    # 인자로 그냥 받아 쓰는 구조라 +1만 하면 끝).
    soc_ref = bool(model_cfg.get("soc_ref_to_regression", False))
    if soc_ref and rtype not in ("mlp", "resnet_tab"):
        raise NotImplementedError(
            f"soc_ref_to_regression=True는 아직 mlp/resnet_tab만 지원합니다 (rtype={rtype}). "
            "다른 헤드는 입력 폭이 구조에 하드코딩돼 있어(TransformerHead 등) 스칼라 1칸을 "
            "추가하려면 함께 수정이 필요합니다."
        )

    # HL-Gauss(2026-11-07): 회귀 헤드가 스칼라 대신 칸별 logit(hl_n_bins개)을 낸다 — 기댓값
    # 변환은 scr_model.py forward()가 한다. 지금은 transformer 헤드만 지원.
    n_out = int(model_cfg.get("hl_n_bins", 1)) if model_cfg.get("reg_loss", "mse") == "hl_gauss" else 1
    if n_out > 1 and rtype != "transformer":
        raise NotImplementedError(f"reg_loss='hl_gauss'는 아직 transformer 헤드만 지원합니다 (rtype={rtype}).")

    # scen_head_embed(2026-12-02): raw HI 블록 투영을 시나리오별로 — transformer·block 토큰만.
    scen_head_embed = bool(model_cfg.get("scen_head_embed", False))
    if scen_head_embed:
        if rtype != "transformer" or model_cfg.get("tr_hi_tokens", "block") != "block":
            raise NotImplementedError("scen_head_embed=True는 transformer 헤드(tr_hi_tokens='block')만 지원합니다.")
        if n_scenarios <= 0:
            raise ValueError("scen_head_embed=True면 build_cap_head에 n_scenarios를 넘겨야 합니다.")

    head_in = (_HEAD_IN_WITH_CNN if with_raw_cnn else _HEAD_IN) + n_kernel_hi
    if drop_probe:
        head_in -= N_HI
    if soc_ref:
        head_in += 1

    if rtype == "mlp":
        return MLPHead(d_head=d_head, dropout=dropout,
                       mlp_hidden_dims=model_cfg.get("mlp_hidden_dims"),
                       head_in=head_in)

    if rtype == "transformer":
        return TransformerHead(
            d_model=d_head, n_heads=n_heads,
            n_layers=n_layers, d_ff=d_ff, dropout=dropout,
            with_raw_cnn=with_raw_cnn,
            n_kernel_hi=n_kernel_hi,
            drop_probe=drop_probe,
            hi_tokens=model_cfg.get("tr_hi_tokens", "block"),
            readout=model_cfg.get("tr_readout", "mean"),
            attn_off=bool(model_cfg.get("tr_attn_off", False)),
            n_out=n_out,
            n_scen_embed=n_scenarios if scen_head_embed else 0,
        )

    if rtype in ("i_transformer", "itransformer"):
        return ITransformerHead(
            d_model=d_head, n_heads=n_heads,
            n_layers=n_layers, d_ff=d_ff, dropout=dropout,
            with_raw_cnn=with_raw_cnn, n_kernel_hi=n_kernel_hi,
            drop_probe=drop_probe,
        )

    if rtype == "resnet_tab":
        return ResNetTabHead(
            d=d_head,
            d_hidden_factor=model_cfg.get("resnet_d_hidden_factor", 2.0),
            n_blocks=model_cfg.get("resnet_n_blocks", 4),
            dropout=dropout,
            head_in=head_in,
        )

    if rtype in ("ft_transformer", "fttransformer"):
        return FTTransformerHead(
            d_model=d_head, n_heads=n_heads,
            n_layers=n_layers, d_ff=d_ff, dropout=dropout,
            with_raw_cnn=with_raw_cnn,
        )

    raise ValueError(
        f"Unknown regression_model: '{rtype}'. "
        "Choose from: mlp / transformer / i_transformer / resnet_tab / ft_transformer"
    )
