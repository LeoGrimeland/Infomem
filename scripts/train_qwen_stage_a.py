import argparse
import random
import time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from infomem.qwen_adapter import (
    QwenInfoMemWrapper,
    delta_bank,
    fork_bank,
    merge_banks,
    revert_bank,
)

FILLER_LINES = [
    "[INFO] Healthcheck heartbeat OK on worker node; latency 12ms.",
    "[DEBUG] Garbage collector freed 42MB heap; no memory pressure detected.",
    "[INFO] TLS certificate rotation scheduled for next maintenance window.",
    "[DEBUG] Cache hit ratio 94.2% over the trailing 5-minute interval.",
    "[INFO] Metrics exporter flushed 1,280 counters to Prometheus endpoint.",
    "[DEBUG] Connection pool idle size steady at 16 open sockets.",
]

CANDIDATE_VALUES = [
    "Tokyo", "Paris", "Berlin", "London", "Madrid", "Rome", "Seoul", "Cairo",
    "Boston", "Miami", "Austin", "Denver", "Seattle", "Chicago", "Sydney", "Toronto",
    "Milan", "Vienna", "Prague", "Dublin", "Oslo", "Athens", "Lisbon", "Zurich",
    "Red", "Blue", "Green", "Gold", "Silver", "Amber", "Coral", "Jade",
    "Tiger", "Eagle", "Shark", "Wolf", "Panda", "Falcon", "Cobra", "Hawk",
]

SERVICE_NAMES = ["auth", "billing", "search", "ingest", "mailer", "ledger", "cache", "proxy"]


def get_single_token_values(tokenizer) -> list[tuple[str, int]]:
    """Keep only words that encode to literally 1 token with a leading space in Qwen."""
    valid = []
    for w in CANDIDATE_VALUES:
        ids = tokenizer.encode(" " + w, add_special_tokens=False)
        if len(ids) == 1:
            valid.append((w, ids[0]))
    assert len(valid) >= 20, f"Too few single-token values found: {len(valid)}"
    return valid


def sample_facts(n_facts: int, vocab: list[tuple[str, int]], rng: random.Random) -> list[dict]:
    svcs = rng.sample(SERVICE_NAMES, k=n_facts)
    vals = rng.sample(vocab, k=n_facts)
    facts = []
    for svc, (word, tok_id) in zip(svcs, vals):
        facts.append({
            "service": svc,
            "word": word,
            "tok_id": tok_id,
            "text": f"[CONFIG] Service {svc} is assigned codeword {word}.",
        })
    return facts


def build_doc(facts: list[dict], filler_per_fact: int, rng: random.Random) -> str:
    lines = [f["text"] for f in facts]
    for _ in range(len(facts) * filler_per_fact):
        lines.append(rng.choice(FILLER_LINES))
    rng.shuffle(lines)
    return "\n".join(lines)


def load_model(model_name: str, device: str):
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Loading {model_name} (frozen base={amp_dtype}, InfoMem=float32)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    lm = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=amp_dtype, device_map=device)
    for p in lm.parameters():
        p.requires_grad = False

    wrapper = QwenInfoMemWrapper(
        lm=lm,
        tap_layers=(18, 24),
        n_heads=8,
        d_k=64,
        d_v=64,
        lam0=0.01,
    ).to(device)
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

    return wrapper, tokenizer


def compute_k_spread(wrapper: QwenInfoMemWrapper, device: str) -> torch.Tensor:
    """Unsupervised key spread loss: push non-adjacent document keys apart."""
    k_spread = torch.tensor(0.0, device=device)
    for ml in wrapper.mem_layers.values():
        k_doc = ml.last_k[0]  # (H, T_k, d_k), already unit-normalized
        T_k = k_doc.shape[1]
        if T_k < 4:
            continue
        sim = torch.einsum("htd,hsd->hts", k_doc, k_doc)
        idx_t = torch.arange(T_k, device=device)
        mask = (idx_t[:, None] - idx_t[None, :]).abs() >= 3
        k_spread = k_spread + sim[:, mask].pow(2).mean() / len(wrapper.mem_layers)
    return k_spread

def compute_chunk_k_spread(k_chunks: dict[str, list[torch.Tensor]], device: str) -> torch.Tensor:
    """Unsupervised spread loss pushing keys from different position-0 chunks apart."""
    k_spread = torch.tensor(0.0, device=device)
    for chunks in k_chunks.values():
        chunk_ids = torch.cat([
            torch.full((c.shape[1],), idx, device=device) for idx, c in enumerate(chunks)
        ])
        K = torch.cat(chunks, dim=1)  # (H, T_total, d_k)
        sim = torch.einsum("htd,hsd->hts", K, K)
        mask = chunk_ids[:, None] != chunk_ids[None, :]
        k_spread = k_spread + sim[:, mask].pow(2).mean() / len(k_chunks)
    return k_spread


def compute_q_spread(q_list: dict[str, list[torch.Tensor]], n_facts: int, device: str) -> torch.Tensor:
    """Unsupervised query spread loss: prevent different queries from collapsing onto the template."""
    if n_facts < 2:
        return torch.tensor(0.0, device=device)
    q_spread = torch.tensor(0.0, device=device)
    off = ~torch.eye(n_facts, dtype=torch.bool, device=device)
    for qs in q_list.values():
        Q = torch.stack(qs, dim=1)  # (H, n_facts, d_k)
        q_sim = torch.einsum("hnd,hmd->hnm", Q, Q)
        q_spread = q_spread + q_sim[:, off].pow(2).mean() / len(q_list)
    return q_spread


def train_stage(
    wrapper: QwenInfoMemWrapper,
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
        f"\n--- {stage_name}: n_facts={n_facts}, steps={n_steps}, filler={filler_per_fact}, "
        f"spread={spread_weight}, chunked_prob={chunked_prob} ---",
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
                # Ingest each fact as its own position-0 chunk and O(1) merge them!
                base_bank = wrapper.init_bank(1, device=device, dtype=torch.float32)
                branches = []
                k_chunks = {k: [] for k in wrapper.mem_layers}
                for f in facts:
                    c_doc = build_doc([f], filler_per_fact=filler_per_fact, rng=rng)
                    br = wrapper.ingest(
                        tokenizer.encode(c_doc, return_tensors="pt").to(device),
                        bank=fork_bank(base_bank, detach=True),
                    )
                    branches.append(br)
                    if spread_weight > 0:
                        for k, ml in wrapper.mem_layers.items():
                            k_chunks[k].append(ml.last_k[0])
                bank = merge_banks(base_bank, branches)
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
            gates_str = ", ".join(f"L{k}:{torch.tanh(v).item():.2f}" for k, v in wrapper.gates.items())
            print(
                f"{stage_name} Step {step:3d}/{n_steps} | loss={loss_sum/denom:.4f} | "
                f"top1_acc={acc_pct:5.1f}% | gates=[{gates_str}] | {(time.perf_counter()-t0)/60:.1f}m",
                flush=True,
            )
            loss_sum, hits, total = 0.0, 0, 0
            if acc_pct >= target_acc:
                print(f"  -> {stage_name} reached {acc_pct:.1f}% >= {target_acc:.0f}%, advancing!", flush=True)
                break


@torch.no_grad()
def run_demos(
    wrapper: QwenInfoMemWrapper,
    tokenizer,
    vocab: list[tuple[str, int]],
    device: str,
    filler_per_fact: int = 0,
    n_trials: int = 10,
):
    wrapper.eval()
    rng = random.Random(777)

    def predict_word(question: str, bank) -> tuple[str, int]:
        q_ids = tokenizer.encode(question, return_tensors="pt").to(device)
        out = wrapper.forward_with_memory(q_ids, bank=bank)
        pred_id = int(out.logits[0, -1, :].argmax().item())
        return tokenizer.decode([pred_id]).strip(), pred_id

    # --- DEMO 1: 4 Parallel Subagents -> Exact O(1) Merge ---
    print(f"\n=== ZERO-SHOT DEMO 1: 4 Parallel Subagents -> O(1) Merge ({n_trials} trials) ===", flush=True)
    merge_hits, merge_total, merge_ms = 0, 0, 0.0
    for trial in range(n_trials):
        facts = sample_facts(4, vocab, rng)
        base_bank = wrapper.init_bank(1, device=device, dtype=torch.float32)
        branches = []
        for f in facts:
            doc = build_doc([f], filler_per_fact=filler_per_fact, rng=rng)
            branches.append(
                wrapper.ingest(
                    tokenizer.encode(doc, return_tensors="pt").to(device),
                    bank=fork_bank(base_bank, detach=True),
                )
            )

        t0 = time.perf_counter()
        merged = merge_banks(base_bank, branches)
        merge_ms += (time.perf_counter() - t0) * 1000.0

        for f in facts:
            q = f"Question: What codeword is assigned to service {f['service']}?\nAnswer:"
            w_mem, id_mem = predict_word(q, merged)
            ok = id_mem == f["tok_id"]
            merge_hits += int(ok)
            merge_total += 1
            if trial == 0:
                w_empty, _ = predict_word(q, base_bank)
                print(
                    f"  [Trial 1] {f['service']:8s} | True={f['word']:8s} | "
                    f"InfoMem='{w_mem:8s}' ({'OK' if ok else 'X'}) | Empty='{w_empty}'",
                    flush=True,
                )
    print(
        f"Zero-Shot 4-Subagent Merge Accuracy: {merge_hits}/{merge_total} "
        f"({100*merge_hits/merge_total:.1f}%) | Avg merge time: {merge_ms/n_trials:.2f} ms",
        flush=True,
    )

    # --- DEMO 2: Mid-Session Poisoned Tool Revert ---
    print(f"\n=== ZERO-SHOT DEMO 2: Mid-Session Poisoned Tool Revert ({n_trials} trials) ===", flush=True)
    poison_hit, restore_hit, keep_hit = 0, 0, 0
    for trial in range(n_trials):
        facts = sample_facts(2, vocab, rng)
        f1, f2 = facts[0], facts[1]
        poison_word, poison_id = [v for v in vocab if v[0] not in (f1["word"], f2["word"])][0]
        d1 = build_doc([f1], filler_per_fact=filler_per_fact, rng=rng)
        d_bad = "\n".join(
            [f"[CONFIG] Service {f1['service']} is assigned codeword {poison_word}."] * 3
        )
        d2 = build_doc([f2], filler_per_fact=filler_per_fact, rng=rng)

        s = wrapper.ingest(tokenizer.encode(d1, return_tensors="pt").to(device))
        s_pre = fork_bank(s, detach=True)
        s = wrapper.ingest(tokenizer.encode(d_bad, return_tensors="pt").to(device), bank=s)
        bad_delta = delta_bank(s, s_pre)
        s = wrapper.ingest(tokenizer.encode(d2, return_tensors="pt").to(device), bank=s)

        q1 = f"Question: What codeword is assigned to service {f1['service']}?\nAnswer:"
        q2 = f"Question: What codeword is assigned to service {f2['service']}?\nAnswer:"
        w_before, id_before = predict_word(q1, s)
        s_clean = revert_bank(s, bad_delta)
        w_after1, id_after1 = predict_word(q1, s_clean)
        w_after2, id_after2 = predict_word(q2, s_clean)

        poison_hit += int(id_before == poison_id)
        restore_hit += int(id_after1 == f1["tok_id"])
        keep_hit += int(id_after2 == f2["tok_id"])

        if trial == 0:
            print(f"  [Trial 1] BEFORE revert -> {f1['service']}: '{w_before}' (poison='{poison_word}', true='{f1['word']}')", flush=True)
            print(f"  [Trial 1] AFTER  revert -> {f1['service']}: '{w_after1}' (true='{f1['word']}')", flush=True)
            print(f"  [Trial 1] AFTER  revert -> {f2['service']}: '{w_after2}' (true='{f2['word']}')", flush=True)

    print(
        f"Zero-Shot Revert Summary ({n_trials} trials): "
        f"Poison took effect={poison_hit}/{n_trials} | "
        f"Restored f1={restore_hit}/{n_trials} ({100*restore_hit/n_trials:.1f}%) | "
        f"Preserved f2={keep_hit}/{n_trials} ({100*keep_hit/n_trials:.1f}%)",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--steps-s1", type=int, default=150)
    parser.add_argument("--steps-s2", type=int, default=600)
    parser.add_argument("--steps-s3", type=int, default=400)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--filler-per-fact", type=int, default=0)
    parser.add_argument("--save-path", default="infomem_qwen_stage_a.pt")
    parser.add_argument("--resume", default="", help="Optional checkpoint to resume directly at Stage 3")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    wrapper, tokenizer = load_model(args.model, device)
    vocab = get_single_token_values(tokenizer)
    print(f"Verified {len(vocab)} single-token codewords (random chance = {100/len(vocab):.1f}%)", flush=True)

    rng = random.Random(42)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        wrapper.mem_layers.load_state_dict(ckpt["mem_layers"])
        wrapper.gates.load_state_dict(ckpt["gates"])
        print(f"Resumed weights from {args.resume} -> jumping straight to Stage 3!", flush=True)
    else:
        all_params = list(wrapper.mem_layers.parameters()) + list(wrapper.gates.parameters())
        opt1 = torch.optim.AdamW(all_params, lr=2e-3, weight_decay=0.0)
        train_stage(
            wrapper, tokenizer, vocab, opt1, all_params,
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
        other_params += list(ml.W_v.parameters()) + list(ml.W_o.parameters()) + list(ml.W_beta.parameters())
    other_params += list(wrapper.gates.parameters())

    opt2 = torch.optim.AdamW([
        {"params": qk_params, "lr": 3e-3, "weight_decay": 0.0},
        {"params": other_params, "lr": 2e-3, "weight_decay": 0.0},
    ])

    if not args.resume:
        train_stage(
            wrapper, tokenizer, vocab, opt2, qk_params + other_params,
            n_facts=2, n_steps=args.steps_s2, grad_accum=args.grad_accum,
            filler_per_fact=0, spread_weight=2.0, rng=rng, device=device,
            stage_name="Stage2", target_acc=80.0,
        )

    # Stage 3: Mix 50% single-doc + 50% separate-chunk merge so W_k is RoPE position-0 invariant!
    train_stage(
        wrapper, tokenizer, vocab, opt2, qk_params + other_params,
        n_facts=4, n_steps=args.steps_s3, grad_accum=args.grad_accum,
        filler_per_fact=args.filler_per_fact, spread_weight=0.5, rng=rng, device=device,
        stage_name="Stage3", target_acc=95.0, chunked_prob=0.5,
    )

    torch.save(
        {"mem_layers": wrapper.mem_layers.state_dict(), "gates": wrapper.gates.state_dict()},
        args.save_path,
    )
    print(f"\nSaved Stage A checkpoint to {args.save_path}", flush=True)

    run_demos(wrapper, tokenizer, vocab, device, filler_per_fact=args.filler_per_fact, n_trials=10)


if __name__ == "__main__":
    main()