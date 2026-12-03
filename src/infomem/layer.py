from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from infomem.state import InfoMemState
from infomem.functional import (
    ingest_tokens,
    infomem_chunkwise,
    infomem_step_reference,
    query_state,
)

class InfoMemLayer(nn.Module):
    """Learnable multi-head Information-Form Fast-Weight memory layer.
    Takes standard Transformer hidden states `x` of shape `(batch, seq_len, d_model)`
    and turns them into `(q, k, v, beta)` across `n_heads` independent memory heads.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_k: int = 64,
        d_v: int = 64,
        lam0: float = 0.05,
        shift_kv: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.lam0 = float(lam0)
        self.shift_kv = shift_kv

        #Learnable translators from word embedding (d_model) -> queries, keys, values
        self.W_q = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.W_k = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.W_v = nn.Linear(d_model, n_heads * d_v, bias=False)

        #Learnable importanc gate: outputs 1 raw score per head per word
        self.W_beta = nn.Linear(d_model, n_heads, bias=True)

        #Final output translator: maps glued head answers back to d_model
        self.W_o = nn.Linear(n_heads * d_v, d_model, bias=False)

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None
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

    def _project_qkvb(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Turn `(B, T, d_model)` word vectors into `(q, k, v, beta)` split by head."""
        B, T, _ = x.shape
        q = F.normalize(self.W_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2), dim=-1)
        k = F.normalize(self.W_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2), dim=-1)
        v = self.W_v(x).view(B, T, self.n_heads, self.d_v).transpose(1, 2)  # (B, H, T, d_v)

        # Softplus guarantees every importance weight beta_t > 0
        beta = F.softplus(self.W_beta(x)).transpose(1, 2)   # (B, H, T)
        return q, k, v, beta

    def forward(
        self,
        x: torch.Tensor,
        state: InfoMemState | None = None,
        chunk_size: int = 64,
        use_reference_loop: bool = False,
    ) -> tuple[torch.Tensor, InfoMemState]:
        
        """Standard sequence forward pass: writes each token and reads its memory output.
        Args:
            x:                  Input word vectors of shape `(B, T, d_model)`.
            state:              Optional starting `InfoMemState` (starts blank if `None`).
            chunk_size:         Chunk size for fast parallel mode (default 64).
            use_reference_loop: If `True`, uses the slow 1-by-1 token loop for testing.
        Returns:
            (y, new_state) where `y` has shape `(B, T, d_model)`.
        """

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
        
        # Glue all `n_heads` answers back into one `(B, T, n_heads * d_v)` vector per word
        merged = head_out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v)
        y = self.W_o(merged)  # (B, T, d_model)
        return y, new_state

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
            # Key & write-weight come from token t-1 ("about to see the answer");
            # Value comes from token t (the actual answer token).
            if x.shape[1] < 2:
                return state
            x_k = x[:, :-1, :]   # all tokens except the last
            x_v = x[:, 1:, :]    # all tokens except the first
        else:
            x_k = x
            x_v = x

        B, T, _ = x_k.shape
        k = self.W_k(x_k).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = F.normalize(k, p=2, dim=-1)
        v = self.W_v(x_v).view(B, T, self.n_heads, self.d_v).transpose(1, 2)
        beta = F.softplus(self.W_beta(x_k)).transpose(1, 2)
        return ingest_tokens(k, v, beta, state)
    
    def read(
        self,
        x: torch.Tensor,
        state: InfoMemState,
        return_uncertainty: bool = False,
    ):
        """Read-only pass: query an existing (or merged/reverted) memory `state` using `x`.
        Returns:
            `y` of shape `(B, T, d_model)`, or `(y, uncertainty)` where `uncertainty`
            has shape `(B, n_heads, T)` (high = never seen, low = known or contradicted).
        """

        B, T, _ = x.shape
        q = F.normalize(self.W_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2), dim=-1)

        if not return_uncertainty:
            head_out = query_state(q, state, return_uncertainty=False)
            merged = head_out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v)
            return self.W_o(merged)
        
        head_out, uncertainty = query_state(q, state, return_uncertainty=True)
        merged = head_out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v)
        return self.W_o(merged), uncertainty