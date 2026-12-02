"""Residual 1D CNN -> temporal Transformer -> learnable attention pooling."""
import math
import torch
from torch import nn


class ResidualStage(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=7, stride=2, dropout=0.1):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, stride, kernel_size // 2, bias=False),
            nn.BatchNorm1d(out_channels), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, 1, kernel_size // 2, bias=False),
            nn.BatchNorm1d(out_channels))
        self.shortcut = (nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 1, stride, bias=False),
            nn.BatchNorm1d(out_channels)) if in_channels != out_channels or stride != 1 else nn.Identity())
        self.activation = nn.GELU()

    def forward(self, x):
        return self.activation(self.main(x) + self.shortcut(x))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_length=1000):
        super().__init__()
        position = torch.arange(max_length).unsqueeze(1)
        rate = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        encoding = torch.zeros(max_length, d_model)
        encoding[:, 0::2] = torch.sin(position * rate)
        encoding[:, 1::2] = torch.cos(position * rate[:d_model // 2])
        self.register_buffer('encoding', encoding.unsqueeze(0))

    def forward(self, x):
        if x.shape[1] > self.encoding.shape[1]:
            raise ValueError('Sequence exceeds configured positional encoding length')
        return x + self.encoding[:, :x.shape[1]].to(dtype=x.dtype)


class AttentionPooling(nn.Module):
    """One learned temporal score per token; softmax only along time."""
    def __init__(self, d_model):
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(self, x, return_weights=False):
        weights = self.score(x).squeeze(-1).float().softmax(dim=1).to(x.dtype)
        pooled = torch.sum(x * weights.unsqueeze(-1), dim=1)
        return (pooled, weights) if return_weights else pooled


class ECGCNNTransformer(nn.Module):
    def __init__(self, in_channels=12, channels=(32, 64, 128), kernel_size=7,
                 strides=(2, 2, 2), d_model=128, nhead=4, num_layers=3,
                 dim_feedforward=256, dropout=0.1, num_classes=5, max_length=1000):
        super().__init__()
        if len(channels) != 3 or len(strides) != 3:
            raise ValueError('Exactly three residual CNN stages are required')
        if any(c < 1 for c in channels) or any(s < 1 for s in strides):
            raise ValueError('Channels and strides must be positive')
        if d_model < 1 or nhead < 1 or d_model % nhead:
            raise ValueError('Embedding dimension must be divisible by attention heads')
        if kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError('Use a positive odd kernel size for aligned residual paths')
        if num_layers < 1 or num_classes != 5:
            raise ValueError('At least one Transformer layer and exactly five labels are required')
        self.in_channels = in_channels
        stages = []
        for out_channels, stride in zip(channels, strides):
            stages.append(ResidualStage(in_channels, out_channels, kernel_size, stride, dropout))
            in_channels = out_channels
        self.encoder = nn.Sequential(*stages)
        self.projection = nn.Linear(channels[-1], d_model) if channels[-1] != d_model else nn.Identity()
        self.position = PositionalEncoding(d_model, max_length)
        self.embedding_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout,
                                           activation='gelu', batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers, norm=nn.LayerNorm(d_model),
                                                 enable_nested_tensor=False)
        # Reinitialize cloned layers independently; keep LayerNorm's unit scale.
        for block in self.transformer.layers:
            for parameter in block.parameters():
                if parameter.dim() > 1:
                    nn.init.xavier_uniform_(parameter)
        self.pool = AttentionPooling(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, num_classes))

    def forward(self, x, return_attention=False):
        if x.ndim != 3 or x.shape[1] != self.in_channels or x.shape[-1] < 8:
            raise ValueError(f'Expected [batch,{self.in_channels},time>=8]')
        x = self.encoder(x).transpose(1, 2)  # [B,128,125] -> [B,125,128]
        x = self.embedding_dropout(self.position(self.projection(x)))
        x = self.transformer(x)
        pooled, attention = self.pool(x, return_weights=True)
        logits = self.head(pooled)  # [B,5], deliberately no sigmoid or softmax
        return (logits, attention) if return_attention else logits
