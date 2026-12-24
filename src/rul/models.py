import torch
from torch import nn

from .config import Config
from .data import SENSORS


class Teacher(nn.Module):
    """Encode [B,T,C] windows into [B] normalized RUL and final directional states."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        n_layers: int,
        dropout: float,
        bid: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.bid = bid
        self.encoder = nn.LSTM(
            input_dim,
            hidden_dim,
            n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bid,
        )
        out_dim = hidden_dim + hidden_dim * int(bid)
        self.regressor = nn.Sequential(
            nn.Linear(out_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.feature_dim = out_dim

    def forward(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, (h, _) = self.encoder(src)
        features = torch.cat((h[-2], h[-1]), 1) if self.bid else h[-1]
        predictions = self.regressor(features)
        return predictions.squeeze(-1), features


class RecentPool(nn.Module):
    """Keep both the peak and the latest temporal activation per channel."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.amax(dim=-1, keepdim=True) + x[..., -1:]) * 0.5


class Student(nn.Module):
    """Multi-scale CNN mapping [B,T,C] to normalized [B] RUL and [B,D] hints."""

    def __init__(self, c: Config, *, recent: bool = False) -> None:
        super().__init__()
        channels = len(SENSORS)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(
                        channels,
                        channels,
                        c.kernel,
                        stride=c.stride,
                        padding=c.kernel // 2,
                    ),
                    nn.LeakyReLU(),
                    nn.Conv1d(
                        channels,
                        channels,
                        k,
                        stride=c.stride,
                        dilation=d,
                        padding=d * (k // 2),
                    ),
                    nn.LeakyReLU(),
                    RecentPool() if recent else nn.AdaptiveMaxPool1d(1),
                    nn.Flatten(),
                )
                for k, d in c.branches
            ]
        )
        self.adapter = nn.Linear(channels * len(self.branches), 2 * c.hidden)
        self.regressor = nn.Sequential(
            nn.Linear(2 * c.hidden, c.student_width),
            nn.ReLU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.student_width, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hint = self.adapter(
            torch.cat([branch(x.transpose(1, 2)) for branch in self.branches], 1)
        )
        return self.regressor(hint).squeeze(-1), hint


class DuelingDDQN(nn.Module):
    """Batch states to per-teacher values with centered advantages."""

    def __init__(self, state_dim: int, num_actions: int, width: int) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(state_dim, width), nn.ReLU())
        self.value = nn.Linear(width, 1)
        self.advantage = nn.Linear(width, num_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(x)
        a = self.advantage(h)
        return self.value(h) + a - a.mean(1, keepdim=True)
