import argparse
from dataclasses import dataclass
from pathlib import Path
import random
import sys
import time
from typing import Callable

# Ensure repo root is importable whether run as `python scripts/...` or `python -m scripts...`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from infomem.qwen_adapter import (
    QwenInfoMemWrapper,
    _get_decoder_layers,
    delta_bank,
    fork_bank,
    merge_banks,
    revert_bank,
)
from benchmarks.qwen_deltanet import (
    QwenDeltaNetWrapper,
    delta_delta_bank,
    fork_delta_bank,
    merge_delta_banks_avg,
    merge_delta_banks_ta,
    revert_delta_bank,
)
from scripts.train_qwen_stage_a import (
    FILLER_LINES,
    build_doc,
    compute_chunk_k_spread,
    compute_k_spread,
    compute_q_spread,
    get_single_token_values,
    sample_facts,
)


@dataclass
class BankOps:
    """Unified algebra handle so training & eval run identically on InfoMem and DeltaNet."""

    name: str
    fork: Callable
    delta: Callable
    merge_train: Callable
    revert: Callable
    beta_activation: Callable


INFOMEM_OPS = BankOps(
    name="InfoMem",
    fork=fork_bank,
    delta=delta_bank,
    merge_train=merge_banks,
    revert=revert_bank,
    beta_activation=F.softplus,
)

DELTANET_OPS = BankOps(
    name="DeltaNet",
    fork=fork_delta_bank,
    delta=delta_delta_bank,
    merge_train=merge_delta_banks_ta,
    revert=revert_delta_bank,
    beta_activation=torch.sigmoid,
)


def load_shared_qwen(model_name: str, device: str):
    if device == "cpu":
        amp_dtype = torch.float32
    elif torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16
    print(f"Loading frozen {model_name} (base={amp_dtype}, memory=float32)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    lm = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=amp_dtype, device_map=device)
    for p in lm.parameters():
        p.requires_grad = False
    return lm, tokenizer


def init_wrapper_weights(wrapper):
    """Apply identical Stage A initialization to both InfoMem and DeltaNet wrappers."""
    wrapper.mem_layers.float()
    wrapper.gates.float()
    with torch.no_grad():
        for ml in wrapper.mem_layers.values():
            ml.W_q.weight.copy_(ml.W_k.weight)
            if ml.W_q.bias is not None:
                ml.W_q.bias.zero_()
                ml.W_k.bias.zero_()
        for g in wrapper.gates.values():
            g.fill_(0.5)


def build_matched_wrappers(lm, device: str):
    """Build InfoMem (8H) and DeltaNet (16H) with the exact same 131,072-float state budget."""
    im_wrapper = QwenInfoMemWrapper(
        lm=lm, tap_layers=(18, 24), n_heads=8, d_k=64, d_v=64, lam0=0.01
    ).to(device)
    dn_wrapper = QwenDeltaNetWrapper(
        lm=lm, tap_layers=(18, 24), n_heads=16, d_k=64, d_v=64
    ).to(device)

    init_wrapper_weights(im_wrapper)
    init_wrapper_weights(dn_wrapper)

    im_floats = sum(
        ml.n_heads * (ml.d_k * ml.d_k + ml.d_k * ml.d_v)
        for ml in im_wrapper.mem_layers.values()
    )
    dn_floats = dn_wrapper.state_num_floats()
    assert im_floats == dn_floats, f"State mismatch: InfoMem={im_floats} vs DeltaNet={dn_floats}"

    im_params = sum(p.numel() for p in im_wrapper.mem_layers.parameters()) + len(im_wrapper.gates)
    dn_params = sum(p.numel() for p in dn_wrapper.mem_layers.parameters()) + len(dn_wrapper.gates)
    print(
        f"Matched State Verified: {im_floats:,} floats/example across L18 & L24 | "
        f"Trainable params: InfoMem={im_params/1e6:.2f}M (8H) vs DeltaNet={dn_params/1e6:.2f}M (16H)",
        flush=True,
    )
    return im_wrapper, dn_wrapper


def train_stage(
    wrapper,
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
            facts = sample_facts(n_facts=n_facts, vocab=vocab, rng=rng)

            if chunked_prob > 0 and rng.random() < chunked_prob:
                base_bank = wrapper.init_bank(1, device=device, dtype=torch.float32)
                branches = []
                k_chunks = {k: [] for k in wrapper.mem_layers}
                for f in facts:
                    c_doc = build_doc([f], filler_per_fact=filler_per_fact, rng=rng)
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
                doc = build_doc(facts, filler_per_fact=filler_per_fact, rng=rng)
                bank = wrapper.ingest(tokenizer.encode(doc, return_tensors="pt").to(device))
                k_spread = compute_k_spread(wrapper, device) if spread_weight > 0 else 0.0

            ep_loss = 0.0
            q_list = {k: [] for k in wrapper.mem_layers}
            for f in facts:
                q = f"Question: What codeword is assigned to service {f['service']}?\nAnswer:"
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


def train_or_load(
    wrapper,
    ops: BankOps,
    tokenizer,
    vocab: list[tuple[str, int]],
    ckpt_path: str,
    save_path: str,
    args,
    device: str,
):
    """Load an existing checkpoint, optionally fine-tune Stage 3, or run the full 3-stage curriculum."""
    loaded = False
    if ckpt_path:
        ckpt = torch.load(ckpt_path, map_location=device)
        wrapper.mem_layers.load_state_dict(ckpt["mem_layers"])
        wrapper.gates.load_state_dict(ckpt["gates"])
        loaded = True
        print(f"[{ops.name}] Loaded checkpoint from {ckpt_path}", flush=True)
        if not args.finetune_s3:
            return

    rng = random.Random(42)

    if not loaded:
        all_params = list(wrapper.mem_layers.parameters()) + list(wrapper.gates.parameters())
        opt1 = torch.optim.AdamW(all_params, lr=2e-3, weight_decay=0.0)
        train_stage(
            wrapper, ops, tokenizer, vocab, opt1, all_params,
            n_facts=1, n_steps=args.steps_s1, grad_accum=args.grad_accum,
            filler_per_fact=0, spread_weight=0.0, rng=rng, device=device,
            stage_name="Stage1", target_acc=60.0,
        )
        with torch.no_grad():
            for ml in wrapper.mem_layers.values():
                ml.W_q.reset_parameters()
                ml.W_k.reset_parameters()
                ml.W_q.weight.copy_(ml.W_k.weight)
                if ml.W_q.bias is not None:
                    ml.W_q.bias.zero_()
                    ml.W_k.bias.zero_()

    qk_params, other_params = [], []
    for ml in wrapper.mem_layers.values():
        qk_params += list(ml.W_q.parameters()) + list(ml.W_k.parameters())
        other_params += (
            list(ml.W_v.parameters()) + list(ml.W_o.parameters()) + list(ml.W_beta.parameters())
        )
    other_params += list(wrapper.gates.parameters())

    opt2 = torch.optim.AdamW([
        {"params": qk_params, "lr": 3e-3, "weight_decay": 0.0},
        {"params": other_params, "lr": 2e-3, "weight_decay": 0.0},
    ])

    if not loaded:
        train_stage(
            wrapper, ops, tokenizer, vocab, opt2, qk_params + other_params,
            n_facts=2, n_steps=args.steps_s2, grad_accum=args.grad_accum,
            filler_per_fact=0, spread_weight=2.0, rng=rng, device=device,
            stage_name="Stage2", target_acc=80.0,
        )

    train_stage(
        wrapper, ops, tokenizer, vocab, opt2, qk_params + other_params,
        n_facts=4, n_steps=args.steps_s3, grad_accum=args.grad_accum,
        filler_per_fact=args.filler_per_fact, spread_weight=0.5, rng=rng, device=device,
        stage_name="Stage3", target_acc=95.0, chunked_prob=0.5,
    )

    torch.save(
        {"mem_layers": wrapper.mem_layers.state_dict(), "gates": wrapper.gates.state_dict()},
        save_path,
    )
    print(f"[{ops.name}] Saved checkpoint to {save_path}", flush=True)


@torch.no_grad()
def predict_word(wrapper, tokenizer, question: str, bank, device: str) -> tuple[str, int]:
    q_ids = tokenizer.encode(question, return_tensors="pt").to(device)
    out = wrapper.forward_with_memory(q_ids, bank=bank)
    pred_id = int(out.logits[0, -1, :].argmax().item())
    return tokenizer.decode([pred_id]).strip(), pred_id


@torch.no_grad()
def eval_parallel_merges(
    wrapper,
    ops: BankOps,
    tokenizer,
    vocab: list[tuple[str, int]],
    device: str,
    branch_counts: tuple[int, ...] = (2, 4, 8),
    filler_per_fact: int = 0,
    n_trials: int = 10,
) -> dict:
    """Benchmark 2, 4, and 8 parallel subagents -> O(1) merge."""
    wrapper.eval()
    results = {}

    for n_br in branch_counts:
        rng = random.Random(777 + n_br)
        is_dn = ops.name == "DeltaNet"
        ta_hits, avg_hits, total = 0, 0, 0
        ta_ms, avg_ms = 0.0, 0.0

        for _ in range(n_trials):
            facts = sample_facts(n_br, vocab, rng)
            base_bank = wrapper.init_bank(1, device=device, dtype=torch.float32)
            branches = []
            for f in facts:
                doc = build_doc([f], filler_per_fact=filler_per_fact, rng=rng)
                branches.append(
                    wrapper.ingest(
                        tokenizer.encode(doc, return_tensors="pt").to(device),
                        bank=ops.fork(base_bank, detach=True),
                    )
                )

            t0 = time.perf_counter()
            merged_main = ops.merge_train(base_bank, branches)
            ta_ms += (time.perf_counter() - t0) * 1000.0

            merged_avg = None
            if is_dn:
                t1 = time.perf_counter()
                merged_avg = merge_delta_banks_avg(branches)
                avg_ms += (time.perf_counter() - t1) * 1000.0

            for f in facts:
                q = f"Question: What codeword is assigned to service {f['service']}?\nAnswer:"
                _, pred_main = predict_word(wrapper, tokenizer, q, merged_main, device)
                ta_hits += int(pred_main == f["tok_id"])
                if is_dn:
                    _, pred_avg = predict_word(wrapper, tokenizer, q, merged_avg, device)
                    avg_hits += int(pred_avg == f["tok_id"])
                total += 1

        results[n_br] = {
            "main_acc": 100.0 * ta_hits / total,
            "main_hits": ta_hits,
            "total": total,
            "main_ms": ta_ms / n_trials,
            "avg_acc": (100.0 * avg_hits / total) if is_dn else None,
            "avg_hits": avg_hits if is_dn else None,
            "avg_ms": (avg_ms / n_trials) if is_dn else None,
        }
        if is_dn:
            print(
                f"  [{ops.name}] {n_br}-Branch Merge ({n_trials} trials): "
                f"TaskArith={ta_hits}/{total} ({results[n_br]['main_acc']:5.1f}%, {results[n_br]['main_ms']:.2f}ms) | "
                f"Avg={avg_hits}/{total} ({results[n_br]['avg_acc']:5.1f}%, {results[n_br]['avg_ms']:.2f}ms)",
                flush=True,
            )
        else:
            print(
                f"  [{ops.name}]  {n_br}-Branch Merge ({n_trials} trials): "
                f"Exact={ta_hits}/{total} ({results[n_br]['main_acc']:5.1f}%, {results[n_br]['main_ms']:.2f}ms)",
                flush=True,
            )
    return results


@torch.no_grad()
def eval_poison_revert(
    wrapper,
    ops: BankOps,
    tokenizer,
    vocab: list[tuple[str, int]],
    device: str,
    n_post: int = 1,
    poison_reps: int = 5,
    filler_per_fact: int = 0,
    n_trials: int = 10,
) -> dict:
    """Mid-session poisoned tool revert: f1 -> poison(f1) x `poison_reps` -> `n_post` clean facts -> revert."""
    wrapper.eval()
    rng = random.Random(888 + n_post)
    poison_hit, restore_hit, keep_hit, keep_total = 0, 0, 0, 0

    for trial in range(n_trials):
        facts = sample_facts(1 + n_post, vocab, rng)
        f1, post_facts = facts[0], facts[1:]
        used_words = {f["word"] for f in facts}
        poison_word, poison_id = rng.choice([v for v in vocab if v[0] not in used_words])

        d1 = build_doc([f1], filler_per_fact=filler_per_fact, rng=rng)
        s = wrapper.ingest(tokenizer.encode(d1, return_tensors="pt").to(device))

        # Poisoned episode: ingest `poison_reps` separate position-0 tool responses under ONE receipt
        s_pre = ops.fork(s, detach=True)
        poison_text = f"[CONFIG] Service {f1['service']} is assigned codeword {poison_word}."
        poison_ids = tokenizer.encode(poison_text, return_tensors="pt").to(device)
        for _ in range(poison_reps):
            s = wrapper.ingest(poison_ids, bank=s)
        bad_delta = ops.delta(s, s_pre)

        # Subsequent clean tool calls arriving AFTER the poisoned episode
        for pf in post_facts:
            d_post = build_doc([pf], filler_per_fact=filler_per_fact, rng=rng)
            s = wrapper.ingest(tokenizer.encode(d_post, return_tensors="pt").to(device), bank=s)

        q1 = f"Question: What codeword is assigned to service {f1['service']}?\nAnswer:"
        w_before, id_before = predict_word(wrapper, tokenizer, q1, s, device)
        s_clean = ops.revert(s, bad_delta)
        w_after1, id_after1 = predict_word(wrapper, tokenizer, q1, s_clean, device)

        poison_hit += int(id_before == poison_id)
        restore_hit += int(id_after1 == f1["tok_id"])

        post_preds = []
        for pf in post_facts:
            qp = f"Question: What codeword is assigned to service {pf['service']}?\nAnswer:"
            wp, idp = predict_word(wrapper, tokenizer, qp, s_clean, device)
            keep_hit += int(idp == pf["tok_id"])
            keep_total += 1
            post_preds.append((pf["service"], wp, pf["word"]))

        if trial == 0:
            print(
                f"    [{ops.name} Trial 1 | n_post={n_post}] BEFORE='{w_before}' (poison='{poison_word}', true='{f1['word']}') | "
                f"AFTER f1='{w_after1}' | post={post_preds}",
                flush=True,
            )

    res = {
        "poison_pct": 100.0 * poison_hit / n_trials,
        "restore_pct": 100.0 * restore_hit / n_trials,
        "preserve_pct": 100.0 * keep_hit / max(1, keep_total),
        "poison_str": f"{poison_hit}/{n_trials}",
        "restore_str": f"{restore_hit}/{n_trials}",
        "preserve_str": f"{keep_hit}/{keep_total}",
    }
    print(
        f"  [{ops.name}] Revert (poison x{poison_reps}, {n_post} post-fact): "
        f"Poison override={res['poison_str']} ({res['poison_pct']:5.1f}%) | "
        f"Restored f1={res['restore_str']} ({res['restore_pct']:5.1f}%) | "
        f"Preserved post={res['preserve_str']} ({res['preserve_pct']:5.1f}%)",
        flush=True,
    )
    return res


@torch.no_grad()
def audit_gate_sparsity(
    wrapper,
    ops: BankOps,
    tokenizer,
    vocab: list[tuple[str, int]],
    device: str,
    filler_per_fact: int = 2,
    n_docs: int = 10,
) -> dict:
    """Measure mean write-gate beta on peak codeword tokens, fact lines, and filler lines."""
    wrapper.eval()
    rng = random.Random(999)
    layers = _get_decoder_layers(wrapper.lm)
    peak_vals, fact_vals, filler_vals = [], [], []

    for _ in range(n_docs):
        facts = sample_facts(2, vocab, rng)
        items = [{"is_fact": True, "text": f["text"], "word": f["word"]} for f in facts]
        for _ in range(2 * filler_per_fact):
            items.append({"is_fact": False, "text": rng.choice(FILLER_LINES), "word": None})
        rng.shuffle(items)

        # Build doc and track exact character spans for peak words, fact lines, and filler lines
        fact_spans, filler_spans, peak_spans = [], [], []
        pieces, pos = [], 0
        for i, it in enumerate(items):
            if i > 0:
                pieces.append("\n")
                pos += 1
            txt = it["text"]
            start, end = pos, pos + len(txt)
            if it["is_fact"]:
                fact_spans.append((start, end))
                w_idx = txt.rfind(it["word"])
                peak_spans.append((start + w_idx, start + w_idx + len(it["word"])))
            else:
                filler_spans.append((start, end))
            pieces.append(txt)
            pos = end
        doc = "".join(pieces)

        enc = tokenizer(doc, return_tensors="pt", return_offsets_mapping=True)
        input_ids = enc["input_ids"].to(device)
        offsets = enc["offset_mapping"][0].tolist()  # list of [start, end]

        captured = {}
        handles = []

        def make_hook(idx):
            def hook(_m, _in, out):
                captured[idx] = (out[0] if isinstance(out, tuple) else out).detach()
            return hook

        try:
            for idx in wrapper.tap_layers:
                handles.append(layers[idx].register_forward_hook(make_hook(idx)))
            wrapper.lm(input_ids=input_ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        # Under shift_kv=True, beta at index t writes value token t+1
        T_k = input_ids.shape[1] - 1
        peak_mask = torch.zeros(T_k, dtype=torch.bool, device=device)
        fact_mask = torch.zeros(T_k, dtype=torch.bool, device=device)
        filler_mask = torch.zeros(T_k, dtype=torch.bool, device=device)

        for t in range(T_k):
            ts, te = offsets[t + 1]
            if ts == te:
                continue
            if any(ts < pe and te > ps for ps, pe in peak_spans):
                peak_mask[t] = True
            elif any(ts < fe and te > fs for fs, fe in fact_spans):
                fact_mask[t] = True
            elif any(ts < le and te > ls for ls, le in filler_spans):
                filler_mask[t] = True

        # Average beta across heads and tapped layers
        beta_layers = []
        for idx in wrapper.tap_layers:
            ml = wrapper.mem_layers[str(idx)]
            h_l = layers[idx + 1].input_layernorm(captured[idx])
            x_k = h_l[:, :-1, :].to(ml.W_beta.weight.dtype)
            beta_l = ops.beta_activation(ml.W_beta(x_k))[0].mean(dim=-1)  # (T_k,)
            beta_layers.append(beta_l)
        beta_mean = torch.stack(beta_layers, dim=0).mean(dim=0)

        if peak_mask.any():
            peak_vals.append(beta_mean[peak_mask].mean().item())
        if fact_mask.any():
            fact_vals.append(beta_mean[fact_mask].mean().item())
        if filler_mask.any():
            filler_vals.append(beta_mean[filler_mask].mean().item())

    m_peak = sum(peak_vals) / max(1, len(peak_vals))
    m_fact = sum(fact_vals) / max(1, len(fact_vals))
    m_fill = sum(filler_vals) / max(1, len(filler_vals))
    ratio = m_fill / max(1e-8, m_peak)
    print(
        f"  [{ops.name}] Gate Sparsity Audit (filler={filler_per_fact}): "
        f"peak_beta={m_peak:.3f} | fact_line_beta={m_fact:.3f} | "
        f"filler_beta={m_fill:.3f} | filler/peak={ratio:.3f}x",
        flush=True,
    )
    return {"peak": m_peak, "fact": m_fact, "filler": m_fill, "ratio": ratio}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--only", choices=("both", "infomem", "deltanet"), default="both")
    parser.add_argument("--steps-s1", type=int, default=150)
    parser.add_argument("--steps-s2", type=int, default=600)
    parser.add_argument("--steps-s3", type=int, default=400)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--filler-per-fact", type=int, default=0)
    parser.add_argument("--poison-reps", type=int, default=5)
    parser.add_argument("--n-trials", type=int, default=10)
    parser.add_argument("--infomem-ckpt", default="", help="Load existing InfoMem checkpoint")
    parser.add_argument("--deltanet-ckpt", default="", help="Load existing DeltaNet checkpoint")
    parser.add_argument("--save-infomem", default="infomem_qwen_stage_a.pt")
    parser.add_argument("--save-deltanet", default="deltanet_qwen_stage_a.pt")
    parser.add_argument(
        "--finetune-s3",
        action="store_true",
        help="When loading a checkpoint, fine-tune Stage 3 (e.g. for --filler-per-fact > 0)",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lm, tokenizer = load_shared_qwen(args.model, device)
    vocab = get_single_token_values(tokenizer)
    print(f"Verified {len(vocab)} single-token codewords (random chance = {100/len(vocab):.1f}%)", flush=True)

    im_wrapper, dn_wrapper = build_matched_wrappers(lm, device)

    run_im = args.only in ("both", "infomem")
    run_dn = args.only in ("both", "deltanet")

    if run_im:
        train_or_load(
            im_wrapper, INFOMEM_OPS, tokenizer, vocab,
            args.infomem_ckpt, args.save_infomem, args, device,
        )
    if run_dn:
        train_or_load(
            dn_wrapper, DELTANET_OPS, tokenizer, vocab,
            args.deltanet_ckpt, args.save_deltanet, args, device,
        )

    summary = {}
    audit_filler = max(2, args.filler_per_fact)

    print("\n" + "=" * 76, flush=True)
    print("HEAD-TO-HEAD BENCHMARK: InfoMem (8H) vs. Matched-State Gated DeltaNet (16H)", flush=True)
    print("=" * 76, flush=True)

    for run_flag, wrapper, ops in [
        (run_im, im_wrapper, INFOMEM_OPS),
        (run_dn, dn_wrapper, DELTANET_OPS),
    ]:
        if not run_flag:
            continue
        print(f"\n>>> Evaluating {ops.name} (filler_per_fact={args.filler_per_fact}) <<<", flush=True)
        merges = eval_parallel_merges(
            wrapper, ops, tokenizer, vocab, device,
            branch_counts=(2, 4, 8),
            filler_per_fact=args.filler_per_fact,
            n_trials=args.n_trials,
        )
        rev1 = eval_poison_revert(
            wrapper, ops, tokenizer, vocab, device,
            n_post=1, poison_reps=args.poison_reps,
            filler_per_fact=args.filler_per_fact, n_trials=args.n_trials,
        )
        rev3 = eval_poison_revert(
            wrapper, ops, tokenizer, vocab, device,
            n_post=3, poison_reps=args.poison_reps,
            filler_per_fact=args.filler_per_fact, n_trials=args.n_trials,
        )
        sparsity = audit_gate_sparsity(
            wrapper, ops, tokenizer, vocab, device,
            filler_per_fact=audit_filler, n_docs=10,
        )
        summary[ops.name] = {"merges": merges, "rev1": rev1, "rev3": rev3, "sparsity": sparsity}

    if "InfoMem" in summary and "DeltaNet" in summary:
        im, dn = summary["InfoMem"], summary["DeltaNet"]
        print("\n" + "=" * 76, flush=True)
        print("FINAL HEAD-TO-HEAD SUMMARY TABLE (Matched 131,072-Float State)", flush=True)
        print("=" * 76, flush=True)
        print(f"{'Benchmark Metric':<36} | {'InfoMem (8H)':>12} | {'DeltaNet TA':>12} | {'DeltaNet Avg':>12}", flush=True)
        print("-" * 76, flush=True)
        for n_br in (2, 4, 8):
            print(
                f"{f'{n_br}-Branch Parallel Merge':<36} | "
                f"{im['merges'][n_br]['main_acc']:11.1f}% | "
                f"{dn['merges'][n_br]['main_acc']:11.1f}% | "
                f"{dn['merges'][n_br]['avg_acc']:11.1f}%",
                flush=True,
            )
        print(
            f"{'Demo 2A (1 post): Poison Override':<36} | "
            f"{im['rev1']['poison_pct']:11.1f}% | {dn['rev1']['poison_pct']:11.1f}% | {'N/A':>12}",
            flush=True,
        )
        print(
            f"{'Demo 2A (1 post): Restored f1':<36} | "
            f"{im['rev1']['restore_pct']:11.1f}% | {dn['rev1']['restore_pct']:11.1f}% | {'N/A':>12}",
            flush=True,
        )
        print(
            f"{'Demo 2A (1 post): Preserved f2':<36} | "
            f"{im['rev1']['preserve_pct']:11.1f}% | {dn['rev1']['preserve_pct']:11.1f}% | {'N/A':>12}",
            flush=True,
        )
        print(
            f"{'Demo 2B (3 post): Poison Override':<36} | "
            f"{im['rev3']['poison_pct']:11.1f}% | {dn['rev3']['poison_pct']:11.1f}% | {'N/A':>12}",
            flush=True,
        )
        print(
            f"{'Demo 2B (3 post): Restored f1':<36} | "
            f"{im['rev3']['restore_pct']:11.1f}% | {dn['rev3']['restore_pct']:11.1f}% | {'N/A':>12}",
            flush=True,
        )
        print(
            f"{'Demo 2B (3 post): Preserved f2..f4':<36} | "
            f"{im['rev3']['preserve_pct']:11.1f}% | {dn['rev3']['preserve_pct']:11.1f}% | {'N/A':>12}",
            flush=True,
        )
        print(
            f"{f'Gate Sparsity (filler={audit_filler}, fill/peak)':<36} | "
            f"{im['sparsity']['ratio']:11.3f}x | {dn['sparsity']['ratio']:11.3f}x | {'N/A':>12}",
            flush=True,
        )


if __name__ == "__main__":
    main()