from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DeltaNetState:
    """Memory state for Gated DeltaNet: a single weight matrix W per head."""

    W: torch.Tensor  # (batch, n_heads, d_k, d_v)

    @classmethod
    def init(
        cls,
        batch_size: int,
        n_heads: int,
        d_k: int,
        d_v: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> DeltaNetState:
        acc_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        W = torch.zeros((batch_size, n_heads, d_k, d_v), device=device, dtype=acc_dtype)
        return cls(W=W)

    def fork(self, detach: bool = False) -> DeltaNetState:
        if detach:
            return DeltaNetState(W=self.W.detach().clone())
        return DeltaNetState(W=self.W.clone())

    def delta_since(self, base: DeltaNetState) -> torch.Tensor:
        """Record the weight change `W - base.W` over an episode."""
        return self.W - base.W

    @classmethod
    def merge_task_arithmetic(
        cls, base: DeltaNetState, branches: Sequence[DeltaNetState]
    ) -> DeltaNetState:
        """Best-effort DeltaNet merge #1: `W_0 + sum_b (W_b - W_0)`."""
        W_m = base.W.clone()
        for br in branches:
            W_m = W_m + (br.W - base.W)
        return cls(W=W_m)

    @classmethod
    def merge_average(cls, branches: Sequence[DeltaNetState]) -> DeltaNetState:
        """Best-effort DeltaNet merge #2: simple average of all branch weights."""
        W_avg = torch.stack([br.W for br in branches], dim=0).mean(dim=0)
        return cls(W=W_avg)

    def revert(self, bad_delta: torch.Tensor) -> DeltaNetState:
        """Best-effort DeltaNet unlearning: subtract the saved weight delta."""
        return DeltaNetState(W=self.W - bad_delta)


class GatedDeltaNetLayer(nn.Module):
    """Matched-interface Gated DeltaNet layer for head-to-head benchmarking.

    Update rule at each token `t`:
        pred_t = k_t^T @ W_{t-1}
        W_t    = W_{t-1} + beta_t * k_t @ (v_t^T - pred_t)
    where `||k_t|| = 1` and `beta_t in (0, 1)`.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_k: int = 64,
        d_v: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v

        self.W_q = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.W_k = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.W_v = nn.Linear(d_model, n_heads * d_v, bias=False)
        self.W_beta = nn.Linear(d_model, n_heads, bias=True)
        self.W_o = nn.Linear(n_heads * d_v, d_model, bias=False)

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> DeltaNetState:
        if device is None:
            device = self.W_q.weight.device
        if dtype is None:
            dtype = self.W_q.weight.dtype
        return DeltaNetState.init(batch_size, self.n_heads, self.d_k, self.d_v, device, dtype)

    def _project_qkvb(self, x: torch.Tensor):
        B, T, _ = x.shape
        q = F.normalize(self.W_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2), dim=-1)
        k = F.normalize(self.W_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2), dim=-1)
        v = self.W_v(x).view(B, T, self.n_heads, self.d_v).transpose(1, 2)
        beta = torch.sigmoid(self.W_beta(x)).transpose(1, 2)  # (B, H, T) in (0, 1)
        return q, k, v, beta

    def ingest(
        self,
        x: torch.Tensor,
        state: DeltaNetState | None = None,
    ) -> DeltaNetState:
        """Sequentially apply the Delta Rule across every token in `x`."""
        B, T, _ = x.shape
        if state is None:
            state = self.init_state(B, device=x.device, dtype=x.dtype)

        _, k, v, beta = self._project_qkvb(x)
        acc_dtype = state.W.dtype
        k_f, v_f, b_f = k.to(acc_dtype), v.to(acc_dtype), beta.to(acc_dtype)
        W = state.W

        for t in range(T):
            k_t = k_f[:, :, t, :]                           # (B, H, d_k)
            v_t = v_f[:, :, t, :]                           # (B, H, d_v)
            b_t = b_f[:, :, t].unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)

            # Check what W currently predicts on k_t, then nudge by (target - prediction)
            pred_t = (k_t.unsqueeze(-2) @ W).squeeze(-2)    # (B, H, d_v)
            err_t = v_t - pred_t                            # (B, H, d_v)
            W = W + b_t * (k_t.unsqueeze(-1) @ err_t.unsqueeze(-2))

        return DeltaNetState(W=W)

    def read(
        self,
        x: torch.Tensor,
        state: DeltaNetState,
        return_uncertainty: bool = False,
    ):
        """Query `state.W` with `x`. (DeltaNet has no Lambda, so proxy uncertainty = -||head_out||.)"""
        B, T, _ = x.shape
        q = F.normalize(self.W_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2), dim=-1)
        head_out = (q.to(state.W.dtype) @ state.W).to(x.dtype)  # (B, H, T, d_v)
        merged = head_out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v)
        y = self.W_o(merged)
        if not return_uncertainty:
            return y
        # Best heuristic DeltaNet has without Lambda: smaller output norm = less confident
        proxy_uncertainty = -head_out.float().norm(dim=-1)      # (B, H, T)
        return y, proxy_uncertainty