from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from infomem.state import InfoMemState
from infomem.functional import (
    infomem_chunkwise,
    infomem_step_reference,
    ingest_tokens,
    query_state,
)


class InfoMemLayer(nn.Module):
    """Learnable multi-head Information-Form Fast-Weight memory layer."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_k: int = 64,
        d_v: int = 64,
        lam0: float = 0.05,
        shift_kv: bool = False,
        qk_bias: bool = False,
        norm_qk_input: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.lam0 = float(lam0)
        self.shift_kv = shift_kv
        self.norm_qk_input = norm_qk_input

        # Learnable projections from hidden states (d_model) -> queries, keys, values
        self.W_q = nn.Linear(d_model, n_heads * d_k, bias=qk_bias)
        self.W_k = nn.Linear(d_model, n_heads * d_k, bias=qk_bias)
        self.W_v = nn.Linear(d_model, n_heads * d_v, bias=False)

        # Learnable importance gate: 1 positive score per head per token
        self.W_beta = nn.Linear(d_model, n_heads, bias=True)

        # Output projection: maps concatenated head readouts back to `d_model`
        self.W_o = nn.Linear(n_heads * d_v, d_model, bias=False)

        # Cached unit-normalized q/k during training ONLY (for unsupervised QK spread loss)
        self.last_q: torch.Tensor | None = None
        self.last_k: torch.Tensor | None = None

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> InfoMemState:
        """Create a fresh empty InfoMemState matching this layer's head sizes & device."""
        if device is None:
            device = self.W_q.weight.device
        if dtype is None:
            dtype = self.W_q.weight.dtype
        return InfoMemState.init(
            batch_size=batch_size,
            n_heads=self.n_heads,
            d_k=self.d_k,
            d_v=self.d_v,
            lam0=self.lam0,
            device=device,
            dtype=dtype,
        )

    def _project_qkvb(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Turn `(B, T, d_model)` hidden states into `(q, k, v, beta)` split by head."""
        B, T, _ = x.shape
        x_qk = F.normalize(x, dim=-1) if self.norm_qk_input else x
        q = self.W_q(x_qk).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_k(x_qk).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        q = F.normalize(q, p=2, dim=-1)
        k = F.normalize(k, p=2, dim=-1)
        v = self.W_v(x).view(B, T, self.n_heads, self.d_v).transpose(1, 2)
        beta = F.softplus(self.W_beta(x)).transpose(1, 2)
        return q, k, v, beta

    def forward(
        self,
        x: torch.Tensor,
        state: InfoMemState | None = None,
        chunk_size: int = 64,
        use_reference_loop: bool = False,
    ) -> tuple[torch.Tensor, InfoMemState]:
        """Standard sequence forward pass: writes each token and reads its memory output."""
        B, T, _ = x.shape
        if state is None:
            state = self.init_state(batch_size=B, device=x.device, dtype=x.dtype)

        q, k, v, beta = self._project_qkvb(x)

        if use_reference_loop:
            head_out, new_state = infomem_step_reference(q, k, v, beta, state)
        else:
            head_out, new_state = infomem_chunkwise(
                q, k, v, beta, state, chunk_size=chunk_size
            )

        merged = head_out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v)
        return self.W_o(merged), new_state

    def ingest(
        self,
        x: torch.Tensor,
        state: InfoMemState | None = None,
    ) -> InfoMemState:
        """Fast write-only pass: deposit a whole document/chunk without reading answers yet."""
        B = x.shape[0]
        if state is None:
            state = self.init_state(batch_size=B, device=x.device, dtype=x.dtype)

        if self.shift_kv:
            if x.shape[1] < 2:
                return state
            x_k = x[:, :-1, :]
            x_v = x[:, 1:, :]
        else:
            x_k = x
            x_v = x

        _, T, _ = x_k.shape
        x_k_in = F.normalize(x_k, dim=-1) if self.norm_qk_input else x_k
        k = self.W_k(x_k_in).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = F.normalize(k, p=2, dim=-1)
        v = self.W_v(x_v).view(B, T, self.n_heads, self.d_v).transpose(1, 2)
        beta = F.softplus(self.W_beta(x_k)).transpose(1, 2)

        if self.training:
            self.last_k = k  # (B, H, T, d_k)

        return ingest_tokens(k, v, beta, state)

    def read(
        self,
        x: torch.Tensor,
        state: InfoMemState,
        return_uncertainty: bool = False,
    ):
        """Read-only pass: query an existing (or merged/reverted) memory `state` using `x`."""
        B, T, _ = x.shape
        x_q_in = F.normalize(x, dim=-1) if self.norm_qk_input else x
        q = self.W_q(x_q_in).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        q = F.normalize(q, p=2, dim=-1)

        if self.training:
            self.last_q = q  # (B, H, T, d_k)

        if not return_uncertainty:
            head_out = query_state(q, state, return_uncertainty=False)
            merged = head_out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v)
            return self.W_o(merged)

        head_out, uncertainty = query_state(q, state, return_uncertainty=True)
        merged = head_out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v)
        return self.W_o(merged), uncertainty