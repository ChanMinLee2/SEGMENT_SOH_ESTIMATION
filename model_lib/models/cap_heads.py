"""
cap_heads.py — Capacity Head 팩토리.

Phase 2에서 yaml의 model.regression_model 값에 따라 회귀 헤드를 교체한다.
Phase 1은 항상 MLPHead (build_cap_head 호출 시 model_cfg 미전달).

지원 모델:
  mlp            : 기본 MLP 2-hidden-layer
  transformer    : Transformer Encoder — HI/meta semantic 토큰
  i_transformer  : Inverted Transformer — 입력 피처(+n_kernel_hi>0이면 커널 융합 HI도
                   각각 개별 토큰으로 추가) 전부가 독립 토큰 (feature-wise attention)
  resnet_tab     : ResNet for tabular (Gorishniy et al., NeurIPS 2021) — skip-connection blocks

입력 = 방향 게이트를 통과한 raw HI 블록(N_HI) [+ 커널 HI] [+ cnn] + direction + cap_init [+ q_ref].
"""

from __future__ import annotations

import torch
import torch.nn as nn

from utils.hi_schema import N_HI, get_hi_category_counts

_HEAD_IN = N_HI + 1 + 1  # raw HI 블록 + direction + cap_init
_D_CNN = 3  # RawCNN 출력 차원 — 3개 의미고정 스칼라 [h_scen,h_intensity,h_soh]
            # (docs/260803_RESULTS.md §10, 이전 d_out=64 "HI와 정렬" 설계에서 전환)
_HEAD_IN_WITH_CNN = N_HI + _D_CNN + 1 + 1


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
        # x: (B, head_in)  →  (B,)
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# 2. Transformer
# ---------------------------------------------------------------------------

class TransformerHead(nn.Module):
    """
    입력을 semantic 토큰으로 분할해 Transformer Encoder에 입력한다.
      Token 0: scen_x   (N_HI)  — 방향 게이트 출력(raw HI 블록)
      Token 1: (n_kernel_hi>0) kernel_x (n_kernel_hi-dim) — kernel.py
               산출물(그룹당 RBF 커널 융합값), 통째로 한 토큰으로 선형 투영
      Token 2: (with_raw_cnn=True) cnn_emb (3-dim) — raw V/I/t CNN 임베딩
               [h_scen,h_intensity,h_soh], 쪼개지 않고 통째로 한 토큰(docs/260803_RESULTS.md §10)
      마지막 Token: meta (2-dim) — direction + cap_init

    각 토큰을 d_model로 선형 투영 후 TransformerEncoder → mean pool → 스칼라 출력.

    2026-11-07 옵션(기본값이면 기존과 100% 동일, state_dict 키도 같음):
      hi_tokens="category": raw HI 블록을 한 토큰 대신 HI 카테고리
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
        if attn_off and readout == "cls":
            raise ValueError("tr_attn_off=True는 tr_readout='mean'과만 쓸 수 있습니다(CLS가 다른 토큰을 못 봄).")
        self.with_raw_cnn = with_raw_cnn
        self.n_kernel_hi = n_kernel_hi
        self.hi_tokens = hi_tokens
        self.readout = readout
        self.attn_off = attn_off
        self.n_out = n_out
        if hi_tokens == "category":
            self.cat_sizes = [n for _, n in get_hi_category_counts()]
            self.scen_embed = None
            self.cat_embeds = nn.ModuleList([nn.Linear(n, d_model) for n in self.cat_sizes])
        elif n_scen_embed > 0:
            # 2026-12-02 scen_head_embed: raw HI 블록 투영을 시나리오별로 둔다(scen_embeds[s]).
            # 게이트 서브셋만 시나리오별이고 투영 가중치는 공유이던 구조에서, 서브셋과 가중치를
            # 함께 시나리오별로 만든다. 모두 같은 값으로 초기화해 공유 헤드에서 출발하게 한다.
            # 꺼져 있으면(0) 이 분기를 안 타서 state_dict 키(scen_embed)가 기존과 같다.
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
        # 커널 융합 HI 블록(kernel.py 산출물) — raw HI 블록과 마찬가지로
        # 별도 semantic 토큰 1개로 투영한다. scr_model.py의 concat 순서(scen‖kernel‖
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
        # x: (B, N_HI [+n_kernel_hi] [+3] + 2)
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
        elif self.hi_tokens == "category":
            tokens, start = [], 0
            for n, emb in zip(self.cat_sizes, self.cat_embeds):
                tokens.append(emb(x[:, start: start + n]).unsqueeze(1))   # (B, 1, d)
                start += n
            offset = N_HI
        else:
            scen_x = x[:, :N_HI]                              # (B, N_HI)
            t1 = self.scen_embed(scen_x).unsqueeze(1)         # (B, 1, d)
            tokens = [t1]
            offset = N_HI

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
    입력 피처(raw HI N_HI + direction/cap_init 2) 각각을, n_kernel_hi>0이면
    커널 융합 HI(kernel.py 산출물) n_kernel_hi개도 똑같이 개별
    스칼라로 취급해 전부를 독립 토큰으로 처리한다(feature-wise self-attention).
    커널 HI를 raw HI와 구분 없이 "그냥 피처 하나 더"로 넣는 설계(2026-09-10, 옵션1 —
    "59개를 하나로 뭉친 토큰" 대신 "59개를 각각 개별 토큰"으로 선택) — raw/kernel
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
    ):
        super().__init__()
        if with_raw_cnn:
            raise NotImplementedError(
                "i_transformer + with_raw_cnn은 아직 미구현입니다 — cnn_emb(64D)를 개별 "
                "스칼라 토큰 64개로 쪼갤지, 압축된 임베딩 하나로 넣을지 설계가 필요합니다 "
                "(REGRESSION_UPGRADE.md §5 표 참조). 현재는 mlp/transformer/resnet_tab만 "
                "with_raw_cnn을 지원합니다."
            )
        self.n_feat = _HEAD_IN + n_kernel_hi  # raw HI + meta 2 (+커널)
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
        # x: (B, n_feat)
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

    L0 gate로 이미 피처 선택이 된 sparse 입력에서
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
        # x: (B, head_in)
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        x = torch.relu(self.norm(x))
        return self.output(x).squeeze(-1)  # (B,)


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
    """
    rtype = model_cfg.get("regression_model", "mlp").lower().replace("-", "_")

    n_heads  = model_cfg.get("tr_n_heads",  4)
    n_layers = model_cfg.get("tr_n_layers", 2)
    d_ff     = model_cfg.get("tr_d_ff",     d_head * 2)

    with_raw_cnn  = bool(model_cfg.get("with_raw_cnn", False))

    # soc_ref_to_regression(ACTIVE_SOC_REF_TO_REGRESSION, 2026-10-20) — cap_head 입력에
    # q_ref(참조용량, z-scored) 스칼라 1칸을 추가. 토큰/임베딩 폭이 하드코딩된
    # Transformer류는 아직 미지원 — mlp/resnet_tab만 (head_in을 생성자 인자로 그냥 받아
    # 쓰는 구조라 +1만 하면 끝).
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
        )

    if rtype == "resnet_tab":
        return ResNetTabHead(
            d=d_head,
            d_hidden_factor=model_cfg.get("resnet_d_hidden_factor", 2.0),
            n_blocks=model_cfg.get("resnet_n_blocks", 4),
            dropout=dropout,
            head_in=head_in,
        )

    raise ValueError(
        f"Unknown regression_model: '{rtype}'. "
        "Choose from: mlp / transformer / i_transformer / resnet_tab"
    )
