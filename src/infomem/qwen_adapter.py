from __future__ import annotations

from typing import Sequence
import torch
import torch.nn as nn

from infomem.state import InfoMemDelta, InfoMemState
from infomem.layer import InfoMemLayer

# Type aliases for a dictionary of states/deltas keyed by Qwen layer index (e.g. 18, 22, 26, 30)
BankState = dict[int, InfoMemState]
BankDelta = dict[int, InfoMemDelta]


def fork_bank(bank: BankState, detach: bool = False) -> BankState:
    """Fork every layer's InfoMemState in the bank at once."""
    return {idx: st.fork(detach=detach) for idx, st in bank.items()}


def delta_bank(now: BankState, base: BankState) -> BankDelta:
    """Print receipts (InfoMemDelta) for every layer in the bank since checkpoint `base`."""
    return {idx: now[idx].delta_since(base[idx]) for idx in base}


def merge_banks(base: BankState, branches: Sequence[BankState]) -> BankState:
    """Exact O(1) parallel merge across all tapped layers simultaneously."""
    return {
        idx: InfoMemState.merge(base[idx], [br[idx] for br in branches])
        for idx in base
    }


def revert_bank(bank: BankState, bad_delta: BankDelta, clamp_psd: bool = True) -> BankState:
    """Surgically revert a bad episode across all tapped layers simultaneously."""
    return {
        idx: bank[idx].revert(bad_delta[idx], clamp_psd=clamp_psd)
        for idx in bank
    }


def _get_decoder_layers(lm: nn.Module) -> nn.ModuleList:
    """Find the list of Transformer decoder layers on either raw Qwen or LoRA-wrapped Qwen."""
    if hasattr(lm, "model") and hasattr(lm.model, "layers"):
        return lm.model.layers
    if hasattr(lm, "base_model") and hasattr(lm.base_model, "model"):
        inner = lm.base_model.model
        if hasattr(inner, "model") and hasattr(inner.model, "layers"):
            return inner.model.layers
    raise AttributeError("Could not find `.model.layers` on the provided language model.")


class QwenInfoMemWrapper(nn.Module):
    """Wraps a pretrained Qwen2.5 model with path-independent InfoMem working-memory banks.

    How it works:
      - `ingest(doc_ids)`: runs frozen Qwen on `doc_ids` with NO memory injected, tapping
        the hidden states at `tap_layers` (e.g. [18, 22, 26, 30]) into independent
        InfoMemLayer banks. Because Qwen's pass only sees `doc_ids`, `merge` and `revert`
        are 100% mathematically exact across all banks.
      - `forward_with_memory(...)` / `generate_with_memory(...)`: injects retrieved memory
        into `tap_layers` via zero-initialized `tanh(alpha)` residual gates.
    """

    def __init__(
        self,
        lm: nn.Module,
        tap_layers: Sequence[int] = (18, 22, 26, 30),
        n_heads: int = 32,
        d_k: int = 64,
        d_v: int = 64,
        lam0: float = 0.01,
    ) -> None:
        super().__init__()
        self.lm = lm
        self.tap_layers = tuple(int(i) for i in tap_layers)
        d_model = int(lm.config.hidden_size)

        # Create one trainable InfoMemLayer + one zero-init gate `alpha` per tapped layer
        self.mem_layers = nn.ModuleDict()
        for idx in self.tap_layers:
            layer = InfoMemLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_k=d_k,
                d_v=d_v,
                lam0=lam0,
                shift_kv=True,
                qk_bias =True,
                norm_qk_input=True,
            )
            # Start write gates quiet (softplus(-2.0) ≈ 0.13) so filler tokens
            # don't flood the 64-slot memory on Step 1.
            nn.init.constant_(layer.W_beta.bias, -2.0)
            self.mem_layers[str(idx)] = layer
        self.gates = nn.ParameterDict({
            str(idx): nn.Parameter(torch.zeros(1)) for idx in self.tap_layers
        })

    def init_bank(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> BankState:
        """Create a fresh empty BankState across all tapped layers."""
        return {
            idx: self.mem_layers[str(idx)].init_state(batch_size, device=device, dtype=dtype)
            for idx in self.tap_layers
        }

    def ingest(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        bank: BankState | None = None,
    ) -> BankState:
        """Read `input_ids` with unmodified frozen Qwen and deposit into all InfoMem banks."""
        layers = _get_decoder_layers(self.lm)
        captured: dict[int, torch.Tensor] = {}
        handles = []

        def make_capture_hook(layer_idx: int):
            def hook(_module, _inputs, output):
                h = output[0] if isinstance(output, tuple) else output
                captured[layer_idx] = h.detach()
            return hook

        try:
            for idx in self.tap_layers:
                handles.append(layers[idx].register_forward_hook(make_capture_hook(idx)))
            # Run frozen Qwen with no_grad to save ~10x GPU VRAM during document reading
            with torch.no_grad():
                self.lm(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        # Deposit captured hidden states into InfoMem (gradients ON for InfoMem weights!)
        new_bank: BankState = {}
        for idx in self.tap_layers:
            prev = None if bank is None else bank[idx]
            h_l = layers[idx + 1].input_layernorm(captured[idx])
            # Match InfoMem weight dtype (e.g. bfloat16 or float32)
            mem_dtype = self.mem_layers[str(idx)].W_k.weight.dtype
            new_bank[idx] = self.mem_layers[str(idx)].ingest(h_l.to(mem_dtype), state=prev)
        return new_bank

    def _register_read_hooks(self, bank: BankState) -> list:
        """Attach read hooks to `tap_layers` that add `tanh(alpha) * InfoMem.read(h)`."""
        layers = _get_decoder_layers(self.lm)
        handles = []

        def make_read_hook(layer_idx: int):
            key = str(layer_idx)
            mem_layer = self.mem_layers[key]
            gate = self.gates[key]

            def hook(_module, _inputs, output):
                is_tuple = isinstance(output, tuple)
                h = output[0] if is_tuple else output
                mem_dtype = mem_layer.W_q.weight.dtype
                h_in = layers[layer_idx + 1].input_layernorm(h)
                mem_out = mem_layer.read(h_in.to(mem_dtype), bank[layer_idx]).to(h.dtype)
                h_new = h + torch.tanh(gate).to(h.dtype) * mem_out
                return (h_new, *output[1:]) if is_tuple else h_new

            return hook

        for idx in self.tap_layers:
            handles.append(layers[idx].register_forward_hook(make_read_hook(idx)))
        return handles

    def forward_with_memory(
        self,
        input_ids: torch.Tensor,
        bank: BankState,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ):
        """Run Qwen on a question/answer prompt while reading from `bank`."""
        handles = self._register_read_hooks(bank)
        try:
            return self.lm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                use_cache=False,
            )
        finally:
            for h in handles:
                h.remove()

    @torch.no_grad()
    def generate_with_memory(
        self,
        input_ids: torch.Tensor,
        bank: BankState,
        attention_mask: torch.Tensor | None = None,
        **gen_kwargs,
    ):
        """Generate text answers with HuggingFace `.generate()` while reading from `bank`."""
        handles = self._register_read_hooks(bank)
        try:
            return self.lm.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **gen_kwargs,
            )
        finally:
            for h in handles:
                h.remove()