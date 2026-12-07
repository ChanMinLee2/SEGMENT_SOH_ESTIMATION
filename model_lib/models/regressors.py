"""회귀기(regressor)와 그 팩토리.

build_regressor()가 model_cfg["regression_model"] 값으로 회귀기를 고른다.
parameters.py의 MODEL_CONFIG는 transformer를 쓴다.

지원 회귀기:
  mlp            : MLP. 은닉층 구성은 mlp_hidden_dims로 정한다.
  transformer    : Transformer Encoder. HI 토큰과 메타 토큰을 입력으로 쓴다.
  i_transformer  : Inverted Transformer. 입력 피처 하나하나가 토큰이다.
  resnet_tab     : 표 데이터용 ResNet (Gorishniy et al., NeurIPS 2021).

모든 회귀기의 입력은 (B, N_HI + 2)다. 방향 게이트를 통과한 HI N_HI개 뒤에 direction과
cap_init이 붙는다. 출력은 (B,) SOH 비율이다.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from utils.hi_schema import N_HI, get_hi_category_counts

_HEAD_IN = N_HI + 1 + 1  # HI 블록 + direction + cap_init


# ---------------------------------------------------------------------------
# 1. MLP (baseline)
# ---------------------------------------------------------------------------

class MLPRegressor(nn.Module):
    """은닉층 구성을 바꿀 수 있는 MLP 회귀기.

    mlp_hidden_dims가 None이면 [d_head, d_head // 2] 두 층을 쓴다.
    [256, 128, 64]처럼 주면 그 폭대로 층을 쌓는다.
    dropout은 은닉층 사이에만 넣고 마지막 은닉층 뒤에는 넣지 않는다.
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
            if i < len(hidden) - 1:   # 마지막 은닉층 뒤에는 dropout을 넣지 않는다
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

class TransformerRegressor(nn.Module):
    """입력을 의미 단위 토큰으로 나눠 Transformer Encoder에 넣는 회귀기.

    기본 토큰은 두 개다.
      HI 토큰   : 방향 게이트를 통과한 HI 블록 (N_HI차원)
      메타 토큰 : direction + cap_init (2차원)
    각 토큰을 d_model로 선형 투영하고 인코더를 거친 뒤, 토큰 평균을 스칼라로 읽는다.

    Args:
        hi_tokens: "block"이면 HI 블록 전체가 토큰 하나다. "category"면 HI 카테고리
            (stat/diff/lfp/morph, hi_schema.get_hi_category_counts)마다 토큰 하나로 나눈다.
        readout: "mean"이면 토큰 평균으로 읽는다. "cls"면 학습되는 CLS 토큰을 맨 앞에
            붙이고 그 출력으로 읽는다.
        attn_off: True면 각 토큰이 자기 자신만 보도록 attention을 막는다. 토큰 간
            상호작용을 없애는 어블레이션용이다. CLS는 다른 토큰을 못 보면 의미가 없으므로
            readout="mean"과만 쓸 수 있다.
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        hi_tokens: str = "block",
        readout: str = "mean",
        attn_off: bool = False,
    ):
        super().__init__()
        if hi_tokens not in ("block", "category"):
            raise ValueError(f"tr_hi_tokens은 'block' | 'category' (받은 값: {hi_tokens!r})")
        if readout not in ("mean", "cls"):
            raise ValueError(f"tr_readout은 'mean' | 'cls' (받은 값: {readout!r})")
        if attn_off and readout == "cls":
            raise ValueError("tr_attn_off=True는 tr_readout='mean'과만 쓸 수 있습니다(CLS가 다른 토큰을 못 봄).")
        self.hi_tokens = hi_tokens
        self.readout = readout
        self.attn_off = attn_off
        if hi_tokens == "category":
            self.cat_sizes = [n for _, n in get_hi_category_counts()]
            self.scen_embed = None
            self.cat_embeds = nn.ModuleList([nn.Linear(n, d_model) for n in self.cat_sizes])
        else:
            self.scen_embed = nn.Linear(N_HI, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02) if readout == "cls" else None
        self.meta_embed  = nn.Linear(2, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,     # Pre-LN. 학습이 더 안정적이다
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.output  = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N_HI + 2)
        if self.hi_tokens == "category":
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

        meta = x[:, offset:]                                  # (B, 2)
        tokens.append(self.meta_embed(meta).unsqueeze(1))

        if self.cls_token is not None:
            tokens.insert(0, self.cls_token.expand(x.size(0), -1, -1))
        tokens = torch.cat(tokens, dim=1)             # (B, T, d)
        mask = None
        if self.attn_off:   # mask에서 True는 "못 봄"이다. 대각선만 열어 자기 자신만 보게 한다
            T = tokens.size(1)
            mask = ~torch.eye(T, dtype=torch.bool, device=x.device)
        out    = self.encoder(tokens, mask=mask)       # (B, T, d)
        pooled = out[:, 0] if self.cls_token is not None else out.mean(dim=1)   # (B, d)
        return self.output(pooled).squeeze(-1)       # (B,)


# ---------------------------------------------------------------------------
# 3. Inverted Transformer
# ---------------------------------------------------------------------------

class ITransformerRegressor(nn.Module):
    """입력 피처 하나하나를 토큰으로 쓰는 Inverted Transformer 회귀기 (Liu et al., ICLR 2024 방식).

    HI N_HI개와 direction, cap_init을 각각 스칼라 토큰으로 보고 피처 간 self-attention을 한다.
    각 토큰은 스칼라 값의 선형 투영(1→d_model)에 학습되는 피처 ID 임베딩을 더한 것이다.
    어떤 HI 조합이 용량 예측에 중요한지 attention map으로 볼 수 있다.
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_feat = _HEAD_IN  # HI N_HI개 + 메타 2개
        self.value_proj = nn.Linear(1, d_model)             # 스칼라 → d_model
        self.feat_emb   = nn.Embedding(self.n_feat, d_model)  # 피처 ID 임베딩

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
    """Pre-activation 잔차 블록: LN → Linear → ReLU → Dropout → Linear → Dropout → +x."""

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


class ResNetTabRegressor(nn.Module):
    """표 데이터용 ResNet 회귀기 (Gorishniy et al., NeurIPS 2021).

    구조:
      Linear(head_in → d) → [_ResBlock × n_blocks] → LN → ReLU → Linear(d → 1)

    게이트로 이미 피처가 걸러진 희소한 입력에서 skip connection이 gradient 흐름을
    안정시켜 층을 깊게 쌓을 수 있다.

    설정 키(model 섹션):
      regression_model: resnet_tab
      resnet_n_blocks: 4          # 블록 수
      resnet_d_hidden_factor: 2.0 # 블록 안쪽 폭 = d_head × factor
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

def build_regressor(model_cfg: dict, d_head: int = 128, dropout: float = 0.1) -> nn.Module:
    """model_cfg["regression_model"]에 맞는 회귀기를 만든다.

    키가 없으면 MLPRegressor를 만든다. 이름의 대소문자와 하이픈/밑줄 차이는 무시한다.

    Args:
        model_cfg: 설정의 model 섹션(parameters.py의 MODEL_CONFIG["model"]).
        d_head: MLP 은닉 폭, Transformer의 d_model, ResNet 블록 폭으로 쓴다.
        dropout: dropout 비율.

    Raises:
        ValueError: regression_model이 지원하지 않는 값일 때.
    """
    rtype = model_cfg.get("regression_model", "mlp").lower().replace("-", "_")

    n_heads  = model_cfg.get("tr_n_heads",  4)
    n_layers = model_cfg.get("tr_n_layers", 2)
    d_ff     = model_cfg.get("tr_d_ff",     d_head * 2)

    if rtype == "mlp":
        return MLPRegressor(d_head=d_head, dropout=dropout,
                       mlp_hidden_dims=model_cfg.get("mlp_hidden_dims"))

    if rtype == "transformer":
        return TransformerRegressor(
            d_model=d_head, n_heads=n_heads,
            n_layers=n_layers, d_ff=d_ff, dropout=dropout,
            hi_tokens=model_cfg.get("tr_hi_tokens", "block"),
            readout=model_cfg.get("tr_readout", "mean"),
            attn_off=bool(model_cfg.get("tr_attn_off", False)),
        )

    if rtype in ("i_transformer", "itransformer"):
        return ITransformerRegressor(
            d_model=d_head, n_heads=n_heads,
            n_layers=n_layers, d_ff=d_ff, dropout=dropout,
        )

    if rtype == "resnet_tab":
        return ResNetTabRegressor(
            d=d_head,
            d_hidden_factor=model_cfg.get("resnet_d_hidden_factor", 2.0),
            n_blocks=model_cfg.get("resnet_n_blocks", 4),
            dropout=dropout,
        )

    raise ValueError(
        f"Unknown regression_model: '{rtype}'. "
        "Choose from: mlp / transformer / i_transformer / resnet_tab"
    )
