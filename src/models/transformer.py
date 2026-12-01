"""Transformer encoder (família de atenção) para detecção de voz fake.

Ideia: self-attention relaciona qualquer par de frames diretamente, sem o
processamento passo a passo da RNN nem o campo receptivo local da CNN.

Contrato (ver src/models/__init__.py):
    entrada x: (batch, n_features, n_frames)
    saída:     (batch,) logits, positivo = spoof

Teste rápido do contrato:
    python -m scripts.check_model --model transformer
"""
import torch
import torch.nn as nn


class TransformerClassifier(nn.Module):
    def __init__(self, n_features: int, n_frames: int,
                 d_model: int = 128, n_heads: int = 4, num_layers: int = 3,
                 dim_feedforward: int = 256, dropout: float = 0.1):
        super().__init__()
        self.n_frames = n_frames

        # Normaliza as features por frame antes da projeção (estabiliza o treino)
        self.input_norm = nn.LayerNorm(n_features)

        # Projeção linear n_features -> d_model, aplicada em cada frame
        self.input_proj = nn.Linear(n_features, d_model)

        # Token [CLS] aprendido (agregador da sequência)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))

        # Codificação posicional aprendida: n_frames posições + 1 do CLS
        self.pos_embedding = nn.Parameter(torch.zeros(1, n_frames + 1, d_model))

        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,   # pre-LN: treina mais estável
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )

        # Cabeça de classificação -> 1 logit
        self.head = nn.Linear(d_model, 1)

        self._init_parameters()

    def _init_parameters(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F, T) -> (B, T, F)
        x = x.transpose(1, 2)

        x = self.input_norm(x)
        x = self.input_proj(x)                          # (B, T, d_model)

        # Prepend do token CLS
        cls = self.cls_token.expand(x.size(0), -1, -1)  # (B, 1, d_model)
        x = torch.cat([cls, x], dim=1)                  # (B, T+1, d_model)

        # Soma da codificação posicional (corta caso T real seja menor)
        x = x + self.pos_embedding[:, : x.size(1), :]
        x = self.dropout(x)

        x = self.encoder(x)                             # (B, T+1, d_model)

        cls_out = x[:, 0]                               # (B, d_model)
        return self.head(cls_out).squeeze(-1)           # (B,)