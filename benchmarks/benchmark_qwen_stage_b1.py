import argparse
from pathlib import Path
import random
import sys
import time
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from infomem.functional import ingest_tokens, query_state
from infomem.layer import InfoMemLayer
from infomem.qwen_adapter import _get_decoder_layers
from benchmarks.baselines import DeltaNetState, GatedDeltaNetLayer
from benchmarks.qwen_deltanet import merge_delta_banks_avg
from benchmarks.benchmark_qwen_head_to_head import (
    BankOps,
    DELTANET_OPS,
    INFOMEM_OPS,
    load_shared_qwen,
)
from scripts.train_qwen_stage_a import (
    FILLER_LINES,
    compute_chunk_k_spread,
    compute_q_spread,
    get_single_token_values,
)

# 80 training entities (seen during training)
TRAIN_ENTITIES = [
    "auth", "billing", "search", "ingest", "mailer", "ledger", "cache", "proxy",
    "router", "parser", "broker", "worker", "kernel", "driver", "socket", "stream",
    "buffer", "tensor", "matrix", "vector", "scalar", "cipher", "beacon", "radar",
    "sensor", "portal", "bridge", "tunnel", "vault", "shield", "sentry", "oracle",
    "phoenix", "apollo", "atlas", "orion", "zenith", "vertex", "nexus", "prism",
    "quartz", "cobalt", "copper", "nickel", "carbon", "helium", "neon", "argon",
    "xenon", "titan", "lunar", "solar", "comet", "nebula", "pulsar", "quasar",
    "vortex", "cyclone", "glacier", "canyon", "summit", "harbor", "meadow", "forest",
    "desert", "tundra", "island", "lagoon", "delta", "ridge", "spire", "anvil",
    "hammer", "chisel", "lathe", "pulley", "piston", "turbine", "dynamo", "magnet",
]

# 40 completely held-out unseen entities (NEVER seen during training!)
UNSEEN_ENTITIES = [
    "diode", "relay", "switch", "circuit", "signal", "packet", "frame", "header",
    "footer", "schema", "table", "index", "cursor", "query", "shard", "replica",
    "cluster", "fabric", "mesh", "fleet", "squad", "guild", "cohort", "council",
    "archive", "library", "catalog", "journal", "almanac", "compass", "sextant", "chronos",
    "aegis", "trident", "griffin", "pegasus", "sphinx", "hydra", "horizon", "meridian",
]

TRAIN_INGEST_TEMPLATES = [
    "[CONFIG] Service {ent} is assigned codeword {word}.",
    "Registry note: {ent} currently uses codeword {word}.",
    "Ops log confirms {ent} is linked to codeword {word}.",
    "Manifest entry: {ent} maps directly to codeword {word}.",
    "Audit summary: {ent} has active codeword {word}.",
]

UNSEEN_INGEST_TEMPLATES = [
    "System record: {ent} has been configured with codeword {word}.",
    "Incident report shows {ent} now carries codeword {word}.",
]

TRAIN_QA_TEMPLATES = [
    "Question: What codeword is assigned to {ent}?\nAnswer:",
    "Query: Which codeword belongs to {ent}?\nAnswer:",
    "Lookup the active codeword for {ent}.\nAnswer:",
]

UNSEEN_QA_TEMPLATES = [
    "Report the current codeword configured for {ent}.\nAnswer:",
]

assert len(set(TRAIN_ENTITIES) & set(UNSEEN_ENTITIES)) == 0, "Train/unseen entity overlap!"


class CausalKeyRouter(nn.Module):
    """Chunk-local causal attention (O(T * window)) that routes entity hidden states
    into the key/query position using value = identity (h_s), preserving Qwen's native
    template-invariant entity subspace!
    """

    def __init__(self, d_model: int, d_route: int = 64, window: int = 10) -> None:
        super().__init__()
        self.d_route = d_route
        self.window = window
        self.W_rq = nn.Linear(d_model, d_route, bias=True)
        self.W_rk = nn.Linear(d_model, d_route, bias=True)
        self.rel_bias = nn.Parameter(torch.zeros(window))

    def reset_parameters(self) -> None:
        self.W_rq.reset_parameters()
        self.W_rk.reset_parameters()
        nn.init.zeros_(self.rel_bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, _ = h.shape
        h_n = F.normalize(h, dim=-1)
        rq = self.W_rq(h_n)  # (B, T, d_route)
        rk = self.W_rk(h_n)  # (B, T, d_route)
        scores = torch.einsum("btd,bsd->bts", rq, rk) / (self.d_route ** 0.5)

        idx = torch.arange(T, device=h.device)
        diff = idx[:, None] - idx[None, :]  # (T, T)
        valid = (diff >= 0) & (diff < self.window)
        scores = scores + self.rel_bias[diff.clamp(0, self.window - 1)].unsqueeze(0)
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        return torch.einsum("bts,bsd->btd", attn, h)


class RoutedQwenMemoryWrapper(nn.Module):
    """Unified matched-state wrapper supporting BOTH InfoMem (8H) and DeltaNet (16H)
    with an identical CausalKeyRouter and tied W_q = W_k for open-set entity addressing.
    """

    def __init__(
        self,
        lm: nn.Module,
        arch: str,
        tap_layers: Sequence[int] = (18, 24),
        d_k: int = 64,
        d_v: int = 64,
        lam0: float = 0.01,
        window: int = 10,
    ) -> None:
        super().__init__()
        assert arch in ("infomem", "deltanet")
        self.lm = lm
        self.arch = arch
        self.tap_layers = tuple(int(i) for i in tap_layers)
        self.window = window
        d_model = int(lm.config.hidden_size)

        self.mem_layers = nn.ModuleDict()
        self.routers = nn.ModuleDict()
        for idx in self.tap_layers:
            if arch == "infomem":
                layer = InfoMemLayer(
                    d_model=d_model, n_heads=8, d_k=d_k, d_v=d_v, lam0=lam0,
                    shift_kv=True, qk_bias=True, norm_qk_input=True,
                )
            else:
                layer = GatedDeltaNetLayer(
                    d_model=d_model, n_heads=16, d_k=d_k, d_v=d_v,
                    shift_kv=True, qk_bias=True, norm_qk_input=True,
                )
            # Tie W_q = W_k so routed entity vectors stay in one shared coordinate space!
            layer.W_q = layer.W_k
            nn.init.constant_(layer.W_beta.bias, -2.0)
            if layer.W_k.bias is not None:
                nn.init.zeros_(layer.W_k.bias)
            self.mem_layers[str(idx)] = layer
            self.routers[str(idx)] = CausalKeyRouter(d_model=d_model, d_route=64, window=window)

        self.gates = nn.ParameterDict({
            str(idx): nn.Parameter(torch.full((1,), 0.5)) for idx in self.tap_layers
        })

    def state_num_floats(self) -> int:
        if self.arch == "infomem":
            return sum(ml.n_heads * (ml.d_k * ml.d_k + ml.d_k * ml.d_v) for ml in self.mem_layers.values())
        return sum(ml.n_heads * ml.d_k * ml.d_v for ml in self.mem_layers.values())

    def init_bank(self, batch_size: int, device=None, dtype=None):
        return {
            idx: self.mem_layers[str(idx)].init_state(batch_size, device=device, dtype=dtype)
            for idx in self.tap_layers
        }

    def ingest(self, input_ids: torch.Tensor, attention_mask=None, bank=None):
        layers = _get_decoder_layers(self.lm)
        captured: dict[int, torch.Tensor] = {}
        handles = []

        def make_capture_hook(layer_idx: int):
            def hook(_m, _in, out):
                captured[layer_idx] = (out[0] if isinstance(out, tuple) else out).detach()
            return hook

        try:
            for idx in self.tap_layers:
                handles.append(layers[idx].register_forward_hook(make_capture_hook(idx)))
            with torch.no_grad():
                self.lm(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        new_bank = {}
        for idx in self.tap_layers:
            key = str(idx)
            ml = self.mem_layers[key]
            router = self.routers[key]
            mem_dtype = ml.W_k.weight.dtype
            h_l = layers[idx + 1].input_layernorm(captured[idx]).to(mem_dtype)

            B, T_full, _ = h_l.shape
            prev = ml.init_state(B, device=h_l.device, dtype=mem_dtype) if bank is None else bank[idx]
            if T_full < 2:
                new_bank[idx] = prev
                continue

            # Route keys causally; keep write gate (beta) on raw t-1 and value (v) on raw t!
            h_routed = router(h_l)
            x_k_routed = h_routed[:, :-1, :]
            x_k_raw = h_l[:, :-1, :]
            x_v_raw = h_l[:, 1:, :]
            T = x_k_raw.shape[1]

            k = ml.W_k(F.normalize(x_k_routed, dim=-1)).view(B, T, ml.n_heads, ml.d_k).transpose(1, 2)
            k = F.normalize(k, p=2, dim=-1)
            v = ml.W_v(x_v_raw).view(B, T, ml.n_heads, ml.d_v).transpose(1, 2)

            if ml.training:
                ml.last_k = k

            if self.arch == "infomem":
                beta = F.softplus(ml.W_beta(x_k_raw)).transpose(1, 2)
                new_bank[idx] = ingest_tokens(k, v, beta, prev)
            else:
                beta = torch.sigmoid(ml.W_beta(x_k_raw)).transpose(1, 2)
                acc_dtype = prev.W.dtype
                k_f, v_f, b_f = k.to(acc_dtype), v.to(acc_dtype), beta.to(acc_dtype)
                W = prev.W
                for t in range(T):
                    k_t = k_f[:, :, t, :]
                    v_t = v_f[:, :, t, :]
                    b_t = b_f[:, :, t].unsqueeze(-1).unsqueeze(-1)
                    pred_t = (k_t.unsqueeze(-2) @ W).squeeze(-2)
                    W = W + b_t * (k_t.unsqueeze(-1) @ (v_t - pred_t).unsqueeze(-2))
                new_bank[idx] = DeltaNetState(W=W)

        return new_bank

    def forward_with_memory(
        self,
        input_ids: torch.Tensor,
        bank,
        attention_mask=None,
        labels=None,
        return_uncertainty: bool = False,
    ):
        layers = _get_decoder_layers(self.lm)
        uncertainties: dict[int, float] = {}
        handles = []

        def make_read_hook(layer_idx: int):
            key = str(layer_idx)
            ml = self.mem_layers[key]
            router = self.routers[key]
            gate = self.gates[key]

            def hook(_m, _in, output):
                is_tuple = isinstance(output, tuple)
                h = output[0] if is_tuple else output
                mem_dtype = ml.W_q.weight.dtype
                h_in = layers[layer_idx + 1].input_layernorm(h).to(mem_dtype)
                h_routed = router(h_in)

                B, T, _ = h_routed.shape
                q = ml.W_q(F.normalize(h_routed, dim=-1)).view(B, T, ml.n_heads, ml.d_k).transpose(1, 2)
                q = F.normalize(q, p=2, dim=-1)
                if ml.training:
                    ml.last_q = q

                st = bank[layer_idx]
                if self.arch == "infomem":
                    if return_uncertainty:
                        head_out, u = query_state(q, st, return_uncertainty=True)
                        uncertainties[layer_idx] = float(u[0, :, -1].mean().item())
                    else:
                        head_out = query_state(q, st, return_uncertainty=False)
                else:
                    head_out = (q.to(st.W.dtype) @ st.W).to(mem_dtype)
                    if return_uncertainty:
                        u = -head_out.float().norm(dim=-1)
                        uncertainties[layer_idx] = float(u[0, :, -1].mean().item())

                merged = head_out.transpose(1, 2).contiguous().view(B, T, ml.n_heads * ml.d_v)
                mem_out = ml.W_o(merged).to(h.dtype)
                h_new = h + torch.tanh(gate).to(h.dtype) * mem_out
                return (h_new, *output[1:]) if is_tuple else h_new

            return hook

        try:
            for idx in self.tap_layers:
                handles.append(layers[idx].register_forward_hook(make_read_hook(idx)))
            out = self.lm(
                input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False
            )
        finally:
            for h in handles:
                h.remove()

        if return_uncertainty:
            return out, uncertainties
        return out


def build_routed_matched_wrappers(lm, device: str):
    im = RoutedQwenMemoryWrapper(lm, arch="infomem", tap_layers=(18, 24), window=10).to(device)
    dn = RoutedQwenMemoryWrapper(lm, arch="deltanet", tap_layers=(18, 24), window=10).to(device)
    im.mem_layers.float(); im.routers.float(); im.gates.float()
    dn.mem_layers.float(); dn.routers.float(); dn.gates.float()

    assert im.state_num_floats() == dn.state_num_floats() == 131072
    im_p = sum(p.numel() for p in set(im.mem_layers.parameters()) | set(im.routers.parameters()) | set(im.gates.parameters()))
    dn_p = sum(p.numel() for p in set(dn.mem_layers.parameters()) | set(dn.routers.parameters()) | set(dn.gates.parameters()))
    print(
        f"Matched State Verified: {im.state_num_floats():,} floats/example across L18 & L24 | "
        f"Routed + Tied-QK Params: InfoMem={im_p/1e6:.2f}M (8H) vs DeltaNet={dn_p/1e6:.2f}M (16H)",
        flush=True,
    )
    return im, dn


def compute_k_spread_windowed(wrapper: RoutedQwenMemoryWrapper, device: str, min_gap: int = 10) -> torch.Tensor:
    """Push keys from different facts (>= `min_gap` tokens apart) apart without fighting local routing."""
    k_spread = torch.tensor(0.0, device=device)
    for ml in wrapper.mem_layers.values():
        k_doc = ml.last_k[0]  # (H, T_k, d_k)
        T_k = k_doc.shape[1]
        if T_k <= min_gap:
            continue
        sim = torch.einsum("htd,hsd->hts", k_doc, k_doc)
        idx_t = torch.arange(T_k, device=device)
        mask = (idx_t[:, None] - idx_t[None, :]).abs() >= min_gap
        k_spread = k_spread + sim[:, mask].pow(2).mean() / len(wrapper.mem_layers)
    return k_spread


def sample_open_facts(
    n_facts: int,
    entity_pool: list[str],
    vocab: list[tuple[str, int]],
    ingest_templates: list[str],
    rng: random.Random,
    same_template: bool = False,
) -> list[dict]:
    ents = rng.sample(entity_pool, k=n_facts)
    vals = rng.sample(vocab, k=n_facts)
    shared_tmpl = rng.choice(ingest_templates) if same_template else None
    facts = []
    for ent, (word, tok_id) in zip(ents, vals):
        tmpl = shared_tmpl if shared_tmpl is not None else rng.choice(ingest_templates)
        facts.append({
            "entity": ent,
            "word": word,
            "tok_id": tok_id,
            "text": tmpl.format(ent=ent, word=word),
        })
    return facts


def build_doc_b1(facts: list[dict], filler_per_fact: int, rng: random.Random) -> str:
    lines = [f["text"] for f in facts]
    for _ in range(len(facts) * filler_per_fact):
        lines.append(rng.choice(FILLER_LINES))
    rng.shuffle(lines)
    return "\n".join(lines)


def format_question(entity: str, qa_templates: list[str], rng: random.Random) -> str:
    return rng.choice(qa_templates).format(ent=entity)


def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    p = torch.tensor(pos_scores, dtype=torch.float64)
    n = torch.tensor(neg_scores, dtype=torch.float64)
    wins = (p.unsqueeze(1) > n.unsqueeze(0)).float() + 0.5 * (p.unsqueeze(1) == n.unsqueeze(0)).float()
    return float(wins.mean().item())


@torch.no_grad()
def predict_word(wrapper, tokenizer, question: str, bank, device: str) -> tuple[str, int]:
    q_ids = tokenizer.encode(question, return_tensors="pt").to(device)
    out = wrapper.forward_with_memory(q_ids, bank=bank)
    pred_id = int(out.logits[0, -1, :].argmax().item())
    return tokenizer.decode([pred_id]).strip(), pred_id


def train_stage_b1(
    wrapper: RoutedQwenMemoryWrapper,
    ops: BankOps,
    tokenizer,
    vocab: list[tuple[str, int]],
    optimizer: torch.optim.Optimizer,
    all_params: list[torch.nn.Parameter],
    n_facts: int,
    n_steps: int,
    grad_accum: int,
    filler_per_fact: int,
    spread_weight: float,
    rng: random.Random,
    device: str,
    stage_name: str,
    target_acc: float = 100.0,
    chunked_prob: float = 0.0,
):
    print(
        f"\n--- [{ops.name}] {stage_name}: n_facts={n_facts}, steps={n_steps}, "
        f"filler={filler_per_fact}, spread={spread_weight}, chunked_prob={chunked_prob} ---",
        flush=True,
    )
    wrapper.train()
    t0 = time.perf_counter()
    loss_sum, hits, total = 0.0, 0, 0

    for step in range(1, n_steps + 1):
        optimizer.zero_grad()
        for _ in range(grad_accum):
            facts = sample_open_facts(
                n_facts, TRAIN_ENTITIES, vocab, TRAIN_INGEST_TEMPLATES, rng, same_template=True
            )
            ep_qa_tmpl = rng.choice(TRAIN_QA_TEMPLATES)

            if chunked_prob > 0 and rng.random() < chunked_prob:
                use_prefix = (n_facts >= 3) and (rng.random() < 0.5)
                k_chunks = {k: [] for k in wrapper.mem_layers}
                if use_prefix:
                    p_doc = build_doc_b1([facts[0]], filler_per_fact=filler_per_fact, rng=rng)
                    base_bank = wrapper.ingest(tokenizer.encode(p_doc, return_tensors="pt").to(device))
                    if spread_weight > 0:
                        for k, ml in wrapper.mem_layers.items():
                            k_chunks[k].append(ml.last_k[0])
                    branch_facts = facts[1:]
                else:
                    base_bank = wrapper.init_bank(1, device=device, dtype=torch.float32)
                    branch_facts = facts

                branches = []
                for f in branch_facts:
                    c_doc = build_doc_b1([f], filler_per_fact=filler_per_fact, rng=rng)
                    br = wrapper.ingest(
                        tokenizer.encode(c_doc, return_tensors="pt").to(device),
                        bank=ops.fork(base_bank, detach=True),
                    )
                    branches.append(br)
                    if spread_weight > 0:
                        for k, ml in wrapper.mem_layers.items():
                            k_chunks[k].append(ml.last_k[0])
                bank = ops.merge_train(base_bank, branches)
                k_spread = compute_chunk_k_spread(k_chunks, device) if spread_weight > 0 else 0.0
            else:
                doc = build_doc_b1(facts, filler_per_fact=filler_per_fact, rng=rng)
                bank = wrapper.ingest(tokenizer.encode(doc, return_tensors="pt").to(device))
                k_spread = compute_k_spread_windowed(wrapper, device, min_gap=wrapper.window) if spread_weight > 0 else 0.0

            ep_loss = 0.0
            q_list = {k: [] for k in wrapper.mem_layers}
            for f in facts:
                q = ep_qa_tmpl.format(ent=f["entity"])
                q_ids = tokenizer.encode(q, return_tensors="pt").to(device)
                logits = wrapper.forward_with_memory(q_ids, bank=bank).logits[0, -1, :].float()
                target = torch.tensor([f["tok_id"]], device=device)
                ep_loss = ep_loss + F.cross_entropy(logits.unsqueeze(0), target) / n_facts
                hits += int(logits.argmax().item() == f["tok_id"])
                total += 1
                if spread_weight > 0:
                    for k, ml in wrapper.mem_layers.items():
                        q_list[k].append(ml.last_q[0, :, -1, :])

            q_spread = compute_q_spread(q_list, n_facts, device) if spread_weight > 0 else 0.0
            total_loss = ep_loss + spread_weight * (q_spread + k_spread)
            (total_loss / grad_accum).backward()
            loss_sum += ep_loss.item() / grad_accum

            for ml in wrapper.mem_layers.values():
                ml.last_q = None
                ml.last_k = None

        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        optimizer.step()
        with torch.no_grad():
            for g in wrapper.gates.values():
                g.clamp_(min=0.2)

        if step % 25 == 0 or step == n_steps:
            denom = 25 if (step % 25 == 0) else (step % 25)
            acc_pct = 100 * hits / max(1, total)
            gates_str = ", ".join(
                f"L{k}:{torch.tanh(v).item():.2f}" for k, v in wrapper.gates.items()
            )
            print(
                f"[{ops.name}] {stage_name} Step {step:3d}/{n_steps} | loss={loss_sum/denom:.4f} | "
                f"top1_acc={acc_pct:5.1f}% | gates=[{gates_str}] | {(time.perf_counter()-t0)/60:.1f}m",
                flush=True,
            )
            loss_sum, hits, total = 0.0, 0, 0
            if acc_pct >= target_acc:
                print(
                    f"  -> [{ops.name}] {stage_name} reached {acc_pct:.1f}% >= {target_acc:.0f}%, advancing!",
                    flush=True,
                )
                break


def train_or_load_b1(
    wrapper: RoutedQwenMemoryWrapper,
    ops: BankOps,
    tokenizer,
    vocab: list[tuple[str, int]],
    ckpt_path: str,
    save_path: str,
    args,
    device: str,
):
    loaded = False
    if ckpt_path:
        ckpt = torch.load(ckpt_path, map_location=device)
        wrapper.mem_layers.load_state_dict(ckpt["mem_layers"])
        wrapper.routers.load_state_dict(ckpt["routers"])
        wrapper.gates.load_state_dict(ckpt["gates"])
        loaded = True
        print(f"[{ops.name}] Loaded B1 checkpoint from {ckpt_path}", flush=True)
        if not args.finetune_s3:
            return

    rng = random.Random(42)

    # Deduplicated parameter groups (W_q is tied to W_k!)
    qk_params, other_params = [], []
    for k_str, ml in wrapper.mem_layers.items():
        qk_params += list(ml.W_k.parameters()) + list(wrapper.routers[k_str].parameters())
        other_params += (
            list(ml.W_v.parameters()) + list(ml.W_o.parameters()) + list(ml.W_beta.parameters())
        )
    other_params += list(wrapper.gates.parameters())
    all_params = qk_params + other_params

    if not loaded:
        opt1 = torch.optim.AdamW(all_params, lr=2e-3, weight_decay=0.0)
        train_stage_b1(
            wrapper, ops, tokenizer, vocab, opt1, all_params,
            n_facts=1, n_steps=args.steps_s1, grad_accum=args.grad_accum,
            filler_per_fact=0, spread_weight=0.0, rng=rng, device=device,
            stage_name="B1-Stage1", target_acc=60.0,
        )
        with torch.no_grad():
            for k_str, ml in wrapper.mem_layers.items():
                ml.W_k.reset_parameters()
                if ml.W_k.bias is not None:
                    ml.W_k.bias.zero_()
                wrapper.routers[k_str].reset_parameters()

    opt2 = torch.optim.AdamW([
        {"params": qk_params, "lr": 3e-3, "weight_decay": 0.0},
        {"params": other_params, "lr": 2e-3, "weight_decay": 0.0},
    ])

    if not loaded:
        train_stage_b1(
            wrapper, ops, tokenizer, vocab, opt2, all_params,
            n_facts=2, n_steps=args.steps_s2, grad_accum=args.grad_accum,
            filler_per_fact=0, spread_weight=2.0, rng=rng, device=device,
            stage_name="B1-Stage2", target_acc=80.0,
        )

    train_stage_b1(
        wrapper, ops, tokenizer, vocab, opt2, all_params,
        n_facts=4, n_steps=args.steps_s3, grad_accum=args.grad_accum,
        filler_per_fact=args.filler_per_fact, spread_weight=0.5, rng=rng, device=device,
        stage_name="B1-Stage3", target_acc=92.0, chunked_prob=0.5,
    )

    torch.save(
        {
            "mem_layers": wrapper.mem_layers.state_dict(),
            "routers": wrapper.routers.state_dict(),
            "gates": wrapper.gates.state_dict(),
        },
        save_path,
    )
    print(f"[{ops.name}] Saved B1 checkpoint to {save_path}", flush=True)


@torch.no_grad()
def eval_b1_1_open_set(
    wrapper, ops: BankOps, tokenizer, vocab, device: str, filler_per_fact: int, n_trials: int
) -> dict:
    """Test B1.1: Seen entities/phrasing vs. 100% Unseen entities + Unseen phrasing (4-fact doc)."""
    wrapper.eval()
    out = {}
    for label, ents, i_tmpls, q_tmpls, seed in [
        ("seen", TRAIN_ENTITIES, TRAIN_INGEST_TEMPLATES, TRAIN_QA_TEMPLATES, 101),
        ("unseen", UNSEEN_ENTITIES, UNSEEN_INGEST_TEMPLATES, UNSEEN_QA_TEMPLATES, 202),
    ]:
        rng = random.Random(seed)
        hits, total = 0, 0
        for _ in range(n_trials):
            facts = sample_open_facts(4, ents, vocab, i_tmpls, rng)
            doc = build_doc_b1(facts, filler_per_fact=filler_per_fact, rng=rng)
            bank = wrapper.ingest(tokenizer.encode(doc, return_tensors="pt").to(device))
            for f in facts:
                q = format_question(f["entity"], q_tmpls, rng)
                _, pred_id = predict_word(wrapper, tokenizer, q, bank, device)
                hits += int(pred_id == f["tok_id"])
                total += 1
        out[label] = 100.0 * hits / total
    print(
        f"  [{ops.name}] B1.1 4-Fact Open-Set Retrieval: "
        f"Seen={out['seen']:5.1f}% | Unseen Entities + Unseen Phrasing={out['unseen']:5.1f}%",
        flush=True,
    )
    return out


@torch.no_grad()
def eval_b1_2_shared_prefix_merge(
    wrapper,
    ops: BankOps,
    tokenizer,
    vocab,
    device: str,
    n_prefix: int = 4,
    branch_counts: tuple[int, ...] = (2, 4, 8, 16),
    filler_per_fact: int = 0,
    n_trials: int = 10,
) -> dict:
    """Test B1.2: Shared-prefix (4 facts) -> fork N parallel subagents -> merge (all UNSEEN entities!)."""
    wrapper.eval()
    results = {}
    is_dn = ops.name == "DeltaNet"

    for n_br in branch_counts:
        rng = random.Random(300 + n_br)
        ta_hits, avg_hits, total = 0, 0, 0
        ta_ms = 0.0
        n_total = n_prefix + n_br

        for _ in range(n_trials):
            facts = sample_open_facts(
                n_total, UNSEEN_ENTITIES, vocab, UNSEEN_INGEST_TEMPLATES, rng
            )
            prefix_facts, branch_facts = facts[:n_prefix], facts[n_prefix:]

            prefix_doc = build_doc_b1(prefix_facts, filler_per_fact=filler_per_fact, rng=rng)
            base_bank = wrapper.ingest(tokenizer.encode(prefix_doc, return_tensors="pt").to(device))

            branches = []
            for f in branch_facts:
                doc = build_doc_b1([f], filler_per_fact=filler_per_fact, rng=rng)
                branches.append(
                    wrapper.ingest(
                        tokenizer.encode(doc, return_tensors="pt").to(device),
                        bank=ops.fork(base_bank, detach=True),
                    )
                )

            t0 = time.perf_counter()
            merged_main = ops.merge_train(base_bank, branches)
            ta_ms += (time.perf_counter() - t0) * 1000.0
            merged_avg = merge_delta_banks_avg(branches) if is_dn else None

            for f in facts:
                q = format_question(f["entity"], UNSEEN_QA_TEMPLATES, rng)
                _, pred_main = predict_word(wrapper, tokenizer, q, merged_main, device)
                ta_hits += int(pred_main == f["tok_id"])
                if is_dn:
                    _, pred_avg = predict_word(wrapper, tokenizer, q, merged_avg, device)
                    avg_hits += int(pred_avg == f["tok_id"])
                total += 1

        results[n_br] = {
            "main_acc": 100.0 * ta_hits / total,
            "avg_acc": (100.0 * avg_hits / total) if is_dn else None,
            "main_ms": ta_ms / n_trials,
        }
        if is_dn:
            print(
                f"  [{ops.name}] B1.2 Prefix({n_prefix})+{n_br:2d}-Branch ({n_total:2d} unseen facts): "
                f"TA={ta_hits}/{total} ({results[n_br]['main_acc']:5.1f}%, {results[n_br]['main_ms']:.2f}ms) | "
                f"Avg={avg_hits}/{total} ({results[n_br]['avg_acc']:5.1f}%)",
                flush=True,
            )
        else:
            print(
                f"  [{ops.name}]  B1.2 Prefix({n_prefix})+{n_br:2d}-Branch ({n_total:2d} unseen facts): "
                f"Exact={ta_hits}/{total} ({results[n_br]['main_acc']:5.1f}%, {results[n_br]['main_ms']:.2f}ms)",
                flush=True,
            )
    return results


@torch.no_grad()
def eval_b1_3_high_overlap_revert(
    wrapper,
    ops: BankOps,
    tokenizer,
    vocab,
    device: str,
    n_pre: int = 4,
    n_post: int = 6,
    poison_reps: int = 5,
    filler_per_fact: int = 0,
    n_trials: int = 10,
) -> dict:
    """Test B1.3: 4 pre-poison unseen facts -> poison(f1) x5 -> 6 post-poison unseen facts -> revert."""
    wrapper.eval()
    rng = random.Random(555)
    poison_hit, restore_hit, pre_keep, pre_tot, post_keep, post_tot = 0, 0, 0, 0, 0, 0

    for _ in range(n_trials):
        facts = sample_open_facts(
            n_pre + n_post, UNSEEN_ENTITIES, vocab, UNSEEN_INGEST_TEMPLATES, rng
        )
        f1 = facts[0]
        pre_others = facts[1:n_pre]
        post_facts = facts[n_pre:]
        used_words = {f["word"] for f in facts}
        poison_word, poison_id = rng.choice([v for v in vocab if v[0] not in used_words])

        d_pre = build_doc_b1([f1] + pre_others, filler_per_fact=filler_per_fact, rng=rng)
        s = wrapper.ingest(tokenizer.encode(d_pre, return_tensors="pt").to(device))

        s_pre = ops.fork(s, detach=True)
        poison_text = UNSEEN_INGEST_TEMPLATES[0].format(ent=f1["entity"], word=poison_word)
        poison_ids = tokenizer.encode(poison_text, return_tensors="pt").to(device)
        for _ in range(poison_reps):
            s = wrapper.ingest(poison_ids, bank=s)
        bad_delta = ops.delta(s, s_pre)

        for pf in post_facts:
            d_post = build_doc_b1([pf], filler_per_fact=filler_per_fact, rng=rng)
            s = wrapper.ingest(tokenizer.encode(d_post, return_tensors="pt").to(device), bank=s)

        q1 = format_question(f1["entity"], UNSEEN_QA_TEMPLATES, rng)
        _, id_before = predict_word(wrapper, tokenizer, q1, s, device)
        s_clean = ops.revert(s, bad_delta)
        _, id_after1 = predict_word(wrapper, tokenizer, q1, s_clean, device)

        poison_hit += int(id_before == poison_id)
        restore_hit += int(id_after1 == f1["tok_id"])

        for f in pre_others:
            q = format_question(f["entity"], UNSEEN_QA_TEMPLATES, rng)
            _, pid = predict_word(wrapper, tokenizer, q, s_clean, device)
            pre_keep += int(pid == f["tok_id"])
            pre_tot += 1

        for pf in post_facts:
            q = format_question(pf["entity"], UNSEEN_QA_TEMPLATES, rng)
            _, pid = predict_word(wrapper, tokenizer, q, s_clean, device)
            post_keep += int(pid == pf["tok_id"])
            post_tot += 1

    res = {
        "poison_pct": 100.0 * poison_hit / n_trials,
        "restore_pct": 100.0 * restore_hit / n_trials,
        "pre_pct": 100.0 * pre_keep / max(1, pre_tot),
        "post_pct": 100.0 * post_keep / max(1, post_tot),
    }
    print(
        f"  [{ops.name}] B1.3 High-Overlap Revert ({n_pre} pre + poison x{poison_reps} + {n_post} post): "
        f"Poison={res['poison_pct']:5.1f}% | Restored f1={res['restore_pct']:5.1f}% | "
        f"Kept pre={res['pre_pct']:5.1f}% | Kept post={res['post_pct']:5.1f}%",
        flush=True,
    )
    return res


@torch.no_grad()
def eval_b1_4_epistemic_auroc(
    wrapper: RoutedQwenMemoryWrapper, ops: BankOps, tokenizer, vocab, device: str, n_trials: int = 10
) -> dict:
    """Test B1.4: Real-LLM Ignorance vs. Contradiction AUROC on UNSEEN entities."""
    wrapper.eval()
    rng = random.Random(666)
    unseen_scores_mean, contra_scores_mean = [], []
    unseen_scores_l24, contra_scores_l24 = [], []

    for _ in range(n_trials):
        ents = rng.sample(UNSEEN_ENTITIES, k=8)
        contra_ents, ignorant_ents = ents[:4], ents[4:]
        words_a = rng.sample(vocab, k=4)
        rem_vocab = [v for v in vocab if v not in words_a]
        words_b = rng.sample(rem_vocab, k=4)

        bank = wrapper.init_bank(1, device=device, dtype=torch.float32)
        for ent, (wa, _), (wb, _) in zip(contra_ents, words_a, words_b):
            t_a = UNSEEN_INGEST_TEMPLATES[0].format(ent=ent, word=wa)
            t_b = UNSEEN_INGEST_TEMPLATES[1].format(ent=ent, word=wb)
            bank = wrapper.ingest(tokenizer.encode(t_a, return_tensors="pt").to(device), bank=bank)
            bank = wrapper.ingest(tokenizer.encode(t_b, return_tensors="pt").to(device), bank=bank)

        for ent in contra_ents:
            q = format_question(ent, UNSEEN_QA_TEMPLATES, rng)
            _, u = wrapper.forward_with_memory(
                tokenizer.encode(q, return_tensors="pt").to(device), bank=bank, return_uncertainty=True
            )
            contra_scores_mean.append(sum(u.values()) / len(u))
            contra_scores_l24.append(u[max(u.keys())])

        for ent in ignorant_ents:
            q = format_question(ent, UNSEEN_QA_TEMPLATES, rng)
            _, u = wrapper.forward_with_memory(
                tokenizer.encode(q, return_tensors="pt").to(device), bank=bank, return_uncertainty=True
            )
            unseen_scores_mean.append(sum(u.values()) / len(u))
            unseen_scores_l24.append(u[max(u.keys())])

    auroc_mean_dir = compute_auroc(unseen_scores_mean, contra_scores_mean)
    auroc_l24_dir = compute_auroc(unseen_scores_l24, contra_scores_l24)
    auroc_mean = auroc_mean_dir if ops.name == "InfoMem" else max(auroc_mean_dir, 1.0 - auroc_mean_dir)
    auroc_l24 = auroc_l24_dir if ops.name == "InfoMem" else max(auroc_l24_dir, 1.0 - auroc_l24_dir)

    print(
        f"  [{ops.name}] B1.4 Epistemic AUROC (Unseen vs Contradicted): "
        f"Mean={auroc_mean:.4f} (L24={auroc_l24:.4f}) | "
        f"u_unseen={sum(unseen_scores_l24)/len(unseen_scores_l24):.3f} vs "
        f"u_contra={sum(contra_scores_l24)/len(contra_scores_l24):.3f}",
        flush=True,
    )
    return {"auroc_mean": auroc_mean, "auroc_l24": auroc_l24}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--only", choices=("both", "infomem", "deltanet"), default="both")
    parser.add_argument("--steps-s1", type=int, default=150)
    parser.add_argument("--steps-s2", type=int, default=600)
    parser.add_argument("--steps-s3", type=int, default=600)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--filler-per-fact", type=int, default=0)
    parser.add_argument("--poison-reps", type=int, default=5)
    parser.add_argument("--n-trials", type=int, default=10)
    parser.add_argument("--infomem-ckpt", default="")
    parser.add_argument("--deltanet-ckpt", default="")
    parser.add_argument("--save-infomem", default="infomem_qwen_stage_b1.pt")
    parser.add_argument("--save-deltanet", default="deltanet_qwen_stage_b1.pt")
    parser.add_argument("--finetune-s3", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lm, tokenizer = load_shared_qwen(args.model, device)
    vocab = get_single_token_values(tokenizer)
    print(
        f"Stage B1 (CausalKeyRouter + Tied-QK): {len(TRAIN_ENTITIES)} train entities | "
        f"{len(UNSEEN_ENTITIES)} UNSEEN test entities | {len(vocab)} codewords (chance={100/len(vocab):.1f}%)",
        flush=True,
    )

    im_wrapper, dn_wrapper = build_routed_matched_wrappers(lm, device)
    run_im = args.only in ("both", "infomem")
    run_dn = args.only in ("both", "deltanet")

    if run_im:
        train_or_load_b1(
            im_wrapper, INFOMEM_OPS, tokenizer, vocab,
            args.infomem_ckpt, args.save_infomem, args, device,
        )
    if run_dn:
        train_or_load_b1(
            dn_wrapper, DELTANET_OPS, tokenizer, vocab,
            args.deltanet_ckpt, args.save_deltanet, args, device,
        )

    summary = {}
    print("\n" + "=" * 80, flush=True)
    print("STAGE B1 BENCHMARK: OPEN-SET UNSEEN ENTITIES + SHARED-PREFIX MERGE + AUROC", flush=True)
    print("=" * 80, flush=True)

    for run_flag, wrapper, ops in [
        (run_im, im_wrapper, INFOMEM_OPS),
        (run_dn, dn_wrapper, DELTANET_OPS),
    ]:
        if not run_flag:
            continue
        print(f"\n>>> Evaluating {ops.name} (Stage B1, filler={args.filler_per_fact}) <<<", flush=True)
        b1_1 = eval_b1_1_open_set(wrapper, ops, tokenizer, vocab, device, args.filler_per_fact, args.n_trials)
        b1_2 = eval_b1_2_shared_prefix_merge(
            wrapper, ops, tokenizer, vocab, device,
            n_prefix=4, branch_counts=(2, 4, 8, 16),
            filler_per_fact=args.filler_per_fact, n_trials=args.n_trials,
        )
        b1_3 = eval_b1_3_high_overlap_revert(
            wrapper, ops, tokenizer, vocab, device,
            n_pre=4, n_post=6, poison_reps=args.poison_reps,
            filler_per_fact=args.filler_per_fact, n_trials=args.n_trials,
        )
        b1_4 = eval_b1_4_epistemic_auroc(wrapper, ops, tokenizer, vocab, device, n_trials=args.n_trials)
        summary[ops.name] = {"open": b1_1, "merge": b1_2, "rev": b1_3, "auroc": b1_4}

    if "InfoMem" in summary and "DeltaNet" in summary:
        im, dn = summary["InfoMem"], summary["DeltaNet"]
        print("\n" + "=" * 80, flush=True)
        print("STAGE B1 FINAL SUMMARY TABLE (Matched 131,072-Float State, UNSEEN Entities)", flush=True)
        print("=" * 80, flush=True)
        print(f"{'Stage B1 Benchmark Metric':<40} | {'InfoMem (8H)':>12} | {'DeltaNet TA':>12} | {'DeltaNet Avg':>12}", flush=True)
        print("-" * 80, flush=True)
        print(f"{'B1.1 Seen Entities + Seen Phrasing':<40} | {im['open']['seen']:11.1f}% | {dn['open']['seen']:11.1f}% | {'N/A':>12}", flush=True)
        print(f"{'B1.1 UNSEEN Entities + UNSEEN Phrasing':<40} | {im['open']['unseen']:11.1f}% | {dn['open']['unseen']:11.1f}% | {'N/A':>12}", flush=True)
        for n_br in (2, 4, 8, 16):
            tot = 4 + n_br
            print(
                f"{f'B1.2 Prefix(4)+{n_br:2d}-Branch ({tot:2d} unseen)':<40} | "
                f"{im['merge'][n_br]['main_acc']:11.1f}% | "
                f"{dn['merge'][n_br]['main_acc']:11.1f}% | "
                f"{dn['merge'][n_br]['avg_acc']:11.1f}%",
                flush=True,
            )
        print(f"{'B1.3 Revert (10 unseen): Poison Override':<40} | {im['rev']['poison_pct']:11.1f}% | {dn['rev']['poison_pct']:11.1f}% | {'N/A':>12}", flush=True)
        print(f"{'B1.3 Revert (10 unseen): Restored f1':<40} | {im['rev']['restore_pct']:11.1f}% | {dn['rev']['restore_pct']:11.1f}% | {'N/A':>12}", flush=True)
        print(f"{'B1.3 Revert (10 unseen): Kept Pre (3)':<40} | {im['rev']['pre_pct']:11.1f}% | {dn['rev']['pre_pct']:11.1f}% | {'N/A':>12}", flush=True)
        print(f"{'B1.3 Revert (10 unseen): Kept Post (6)':<40} | {im['rev']['post_pct']:11.1f}% | {dn['rev']['post_pct']:11.1f}% | {'N/A':>12}", flush=True)
        print(f"{'B1.4 Epistemic AUROC (Mean L18+L24)':<40} | {im['auroc']['auroc_mean']:12.4f} | {dn['auroc']['auroc_mean']:12.4f} | {'N/A':>12}", flush=True)
        print(f"{'B1.4 Epistemic AUROC (L24)':<40} | {im['auroc']['auroc_l24']:12.4f} | {dn['auroc']['auroc_l24']:12.4f} | {'N/A':>12}", flush=True)


if __name__ == "__main__":
    main()