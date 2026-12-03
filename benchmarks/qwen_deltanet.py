from __future__ import annotations

from typing import Sequence
import torch
import torch.nn as nn

from benchmarks.baselines import DeltaNetState, GatedDeltaNetLayer
from infomem.qwen_adapter import _get_decoder_layers

# Type aliases mirroring BankState / BankDelta in infomem.qwen_adapter
DeltaBankState = dict[int, DeltaNetState]
DeltaBankDelta = dict[int, torch.Tensor]


def fork_delta_bank(bank: DeltaBankState, detach: bool = False) -> DeltaBankState:
    """Fork every layer's DeltaNetState in the bank at once."""
    return {idx: st.fork(detach=detach) for idx, st in bank.items()}


def delta_delta_bank(now: DeltaBankState, base: DeltaBankState) -> DeltaBankDelta:
    """Record the weight delta `W_now - W_base` for every tapped layer."""
    return {idx: now[idx].delta_since(base[idx]) for idx in base}


def merge_delta_banks_ta(
    base: DeltaBankState, branches: Sequence[DeltaBankState]
) -> DeltaBankState:
    """Best-effort DeltaNet merge #1 (Task Arithmetic): `W_0 + sum_b (W_b - W_0)`."""
    return {
        idx: DeltaNetState.merge_task_arithmetic(base[idx], [br[idx] for br in branches])
        for idx in base
    }


def merge_delta_banks_avg(branches: Sequence[DeltaBankState]) -> DeltaBankState:
    """Best-effort DeltaNet merge #2 (Average): simple mean of branch weight matrices."""
    if not branches:
        raise ValueError("merge_delta_banks_avg requires at least one branch.")
    return {
        idx: DeltaNetState.merge_average([br[idx] for br in branches])
        for idx in branches[0]
    }


def revert_delta_bank(
    bank: DeltaBankState, bad_delta: DeltaBankDelta
) -> DeltaBankState:
    """Best-effort DeltaNet unlearning: subtract the saved episode weight delta."""
    return {
        idx: bank[idx].revert(bad_delta[idx])
        for idx in bank
    }


class QwenDeltaNetWrapper(nn.Module):
    """Matched-state Gated DeltaNet wrapper for head-to-head Qwen2.5 benchmarking.

    Mirrors `QwenInfoMemWrapper` in every architectural detail:
      - Taps the exact same `tap_layers` (e.g. `(18, 24)`).
      - Applies `layers[idx + 1].input_layernorm` before both `ingest` and `read`.
      - Uses `shift_kv=True`, `qk_bias=True`, `norm_qk_input=True`, `W_beta.bias = -2.0`.
      - Matches InfoMem's exact working-memory float budget by using 2x heads
        (`16 * (64*64) = 65,536` floats/bank vs. InfoMem's `8 * (64*64 + 64*64) = 65,536`).
    """

    def __init__(
        self,
        lm: nn.Module,
        tap_layers: Sequence[int] = (18, 24),
        n_heads: int = 16,
        d_k: int = 64,
        d_v: int = 64,
    ) -> None:
        super().__init__()
        self.lm = lm
        self.tap_layers = tuple(int(i) for i in tap_layers)
        d_model = int(lm.config.hidden_size)

        self.mem_layers = nn.ModuleDict()
        for idx in self.tap_layers:
            layer = GatedDeltaNetLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_k=d_k,
                d_v=d_v,
                shift_kv=True,
                qk_bias=True,
                norm_qk_input=True,
            )
            # Start write gates quiet (sigmoid(-2.0) ≈ 0.12), matching InfoMem's softplus(-2.0) ≈ 0.13
            nn.init.constant_(layer.W_beta.bias, -2.0)
            self.mem_layers[str(idx)] = layer

        self.gates = nn.ParameterDict({
            str(idx): nn.Parameter(torch.zeros(1)) for idx in self.tap_layers
        })

    def state_num_floats(self) -> int:
        """Total working-memory state floats per batch item across all tapped banks."""
        return sum(ml.n_heads * ml.d_k * ml.d_v for ml in self.mem_layers.values())

    def init_bank(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> DeltaBankState:
        """Create a fresh empty DeltaBankState across all tapped layers."""
        return {
            idx: self.mem_layers[str(idx)].init_state(batch_size, device=device, dtype=dtype)
            for idx in self.tap_layers
        }

    def ingest(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        bank: DeltaBankState | None = None,
    ) -> DeltaBankState:
        """Read `input_ids` with unmodified frozen Qwen and update all DeltaNet banks."""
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
            with torch.no_grad():
                self.lm(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        new_bank: DeltaBankState = {}
        for idx in self.tap_layers:
            prev = None if bank is None else bank[idx]
            h_l = layers[idx + 1].input_layernorm(captured[idx])
            mem_dtype = self.mem_layers[str(idx)].W_k.weight.dtype
            new_bank[idx] = self.mem_layers[str(idx)].ingest(h_l.to(mem_dtype), state=prev)
        return new_bank

    def _register_read_hooks(self, bank: DeltaBankState) -> list:
        """Attach read hooks to `tap_layers` that add `tanh(alpha) * DeltaNet.read(h)`."""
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
        bank: DeltaBankState,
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
        bank: DeltaBankState,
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