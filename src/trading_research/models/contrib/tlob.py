"""Dual-axis order-book attention inspired by TLOB (arXiv:2502.15757)."""

from __future__ import annotations

from typing import Any

from trading_research.models.sequence import _Sequence
from trading_research.models.tcn import _import_torch
from trading_research.plugins import register_model


@register_model("tlob", check_params={"max_epochs": 3, "window": 16, "channels": 16})
class DualAttentionClassifier(_Sequence):
    """Attend over time steps and feature histories, then fuse both summaries.

    Both branches receive the same trailing window. The temporal branch keeps
    the last token and the feature branch pools one token per input column.
    Weights are fitted from scratch with the shared sequence training loop.
    """

    model_name = "tlob"
    inputs: tuple[str, ...] = ()
    target = "classification"

    def __init__(self, *, heads: int = 4, levels: int = 2, **params: Any) -> None:
        super().__init__(levels=levels, **params)
        if heads < 1 or self.channels < 1 or self.channels % heads:
            raise ValueError("positive heads must divide channels")
        if self.window < 1 or levels < 1:
            raise ValueError("window and levels must be positive")
        self.heads = heads
        self.lookback = self.window - 1

    def _network(self, n_features: int, n_classes: int) -> Any:
        torch, nn = _import_torch()
        width, heads, levels = self.channels, self.heads, self.levels
        window, dropout = self.window, self.dropout

        def encoder() -> Any:
            return nn.Sequential(
                *(
                    nn.TransformerEncoderLayer(
                        width, heads, 2 * width, dropout, batch_first=True, norm_first=True
                    )
                    for _ in range(levels)
                ),
                nn.LayerNorm(width),
            )

        class Net(nn.Module):  # type: ignore[misc,name-defined,unused-ignore]
            def __init__(self) -> None:
                super().__init__()
                self.time_proj = nn.Linear(n_features, width)
                self.feature_proj = nn.Linear(window, width)
                self.time_position = nn.Parameter(torch.empty(1, window, width))
                self.feature_identity = nn.Parameter(torch.empty(1, n_features, width))
                nn.init.normal_(self.time_position, std=0.02)
                nn.init.normal_(self.feature_identity, std=0.02)
                self.time_encoder = encoder()
                self.feature_encoder = encoder()
                self.head = nn.Linear(2 * width, n_classes)

            def forward(self, x: Any) -> Any:
                if self.training:
                    return self.classify(x)
                # Fixed batch shapes keep CPU/MPS kernels consistent when the
                # caller scores one window instead of an entire replay.
                size = 128
                chunks = []
                for batch in x.split(size):
                    padded = nn.functional.pad(batch, (0, 0, 0, 0, 0, size - len(batch)))
                    chunks.append(self.classify(padded)[: len(batch)])
                return torch.cat(chunks, dim=0)

            def classify(self, x: Any) -> Any:
                time_tokens = self.time_proj(x.transpose(1, 2)) + self.time_position
                feature_tokens = self.feature_proj(x) + self.feature_identity
                time_summary = self.time_encoder(time_tokens)[:, -1]
                feature_summary = self.feature_encoder(feature_tokens).mean(dim=1)
                return self.head(torch.cat((time_summary, feature_summary), dim=1))

        return Net()

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "heads": self.heads}
