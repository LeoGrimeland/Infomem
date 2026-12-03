import argparse
import random
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

from infomem.qwen_adapter import (
    QwenInfoMemWrapper,
    delta_bank,
    fork_bank,
    merge_banks,
    revert_bank,
)

# Realistic distractor log lines so Qwen learns beta -> 0 on boilerplate
FILLER_LINES = [
    "[INFO] Healthcheck heartbeat OK on worker node; latency 12ms.",
    "[DEBUG] Garbage collector freed 42MB heap; no memory pressure detected.",
    "[INFO] TLS certificate rotation scheduled for next maintenance window.",
    "[DEBUG] Cache hit ratio 94.2% over the trailing 5-minute interval.",
    "[INFO] Metrics exporter flushed 1,280 counters to Prometheus endpoint.",
    "[DEBUG] Connection pool idle size steady at 16 open sockets.",
    "[INFO] Background compaction job completed with 0 warnings.",
    "[DEBUG] Request router rebalanced weights across availability zones.",
]

SERVICE_PREFIXES = ["auth", "billing", "search", "ingest", "mailer", "ledger", "cache", "proxy"]
DB_NAMES = ["pg_alpha", "pg_beta", "mysql_core", "redis_main", "mongo_logs", "cockroach_eu"]


def sample_service_facts(n_facts: int, rng: random.Random) -> list[dict]:
    """Generate `n_facts` unique synthetic service configurations."""
    names = rng.sample(SERVICE_PREFIXES, k=min(n_facts, len(SERVICE_PREFIXES)))
    facts = []
    for i, prefix in enumerate(names):
        svc = f"{prefix}_svc_{rng.randint(10, 99)}"
        port = str(rng.randint(3000, 9500))
        db = rng.choice(DB_NAMES)
        facts.append({
            "service": svc,
            "port": port,
            "db": db,
            "text": f"[CONFIG] Service `{svc}` runs on port {port} and connects to database `{db}`.",
        })
    return facts


def build_haystack(facts: list[dict], filler_per_fact: int, rng: random.Random) -> str:
    """Bury `facts` inside random filler log lines."""
    lines = [f["text"] for f in facts]
    for _ in range(len(facts) * filler_per_fact):
        lines.append(rng.choice(FILLER_LINES))
    rng.shuffle(lines)
    return "\n".join(lines)


def make_qa_tensors(tokenizer, question: str, answer: str, device: str):
    """Build (input_ids, labels) where question tokens are masked with -100."""
    q_ids = tokenizer.encode(question, add_special_tokens=False)
    a_ids = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    input_ids = torch.tensor([q_ids + a_ids], dtype=torch.long, device=device)
    labels = torch.tensor([[-100] * len(q_ids) + a_ids], dtype=torch.long, device=device)
    return input_ids, labels


def load_qwen_with_infomem(model_name: str, device: str, use_lora: bool = True):
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Loading {model_name} in bfloat16...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lm = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=amp_dtype,
        device_map=device,
    )
    # Freeze all 3B base weights
    for p in lm.parameters():
        p.requires_grad = False

    if use_lora:
        # Attach lightweight LoRA only on upper layers (18..35) so lower trunk stays untouched
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj", "o_proj"],
            layers_to_transform=list(range(18, lm.config.num_hidden_layers)),
            bias="none",
        )
        lm = get_peft_model(lm, lora_cfg)

    wrapper = QwenInfoMemWrapper(
        lm=lm,
        tap_layers=(18, 22, 26, 30),
        n_heads=32,
        d_k=64,
        d_v=64,
        lam0=0.05,
    ).to(device)

    # Small non-zero gate init (0.1) so InfoMem weights receive gradients on Step 1
    for g in wrapper.gates.values():
        g.data.fill_(0.1)

    # Keep InfoMem projections in bfloat16 (accumulators inside state.py stay float32!)
    wrapper.mem_layers.to(amp_dtype)
    return wrapper, tokenizer


@torch.no_grad()
def run_live_agent_demos(wrapper: QwenInfoMemWrapper, tokenizer, device: str):
    """Zero-shot demo: (1) 4-subagent O(1) merge, and (2) mid-session poison revert."""
    wrapper.eval()
    rng = random.Random(999)

    def ask(question: str, bank) -> str:
        q_ids = tokenizer.encode(question, return_tensors="pt").to(device)
        gen = wrapper.generate_with_memory(
            q_ids, bank=bank, max_new_tokens=16, do_sample=False, pad_token_id=tokenizer.eos_token_id
        )
        return tokenizer.decode(gen[0, q_ids.shape[1]:], skip_special_tokens=True).strip()

    print("\n=== ZERO-SHOT DEMO 1: 4 Parallel Subagents -> O(1) Merge ===")
    facts = sample_service_facts(4, rng)
    base_bank = wrapper.init_bank(1, device=device, dtype=wrapper.mem_layers["18"].W_k.weight.dtype)
    branches = []
    for f in facts:
        doc = build_haystack([f], filler_per_fact=8, rng=rng)
        doc_ids = tokenizer.encode(doc, return_tensors="pt").to(device)
        branches.append(wrapper.ingest(doc_ids, bank=fork_bank(base_bank, detach=True)))

    t0 = time.perf_counter()
    merged_bank = merge_banks(base_bank, branches)
    merge_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Merged 4 subagents in {merge_ms:.2f} ms (no token replay!)")

    correct = 0
    for f in facts:
        q = f"Question: What port does service `{f['service']}` run on?\nAnswer:"
        ans_mem = ask(q, merged_bank)
        ans_empty = ask(q, base_bank)
        hit = f["port"] in ans_mem
        correct += int(hit)
        print(f"  {f['service']} | True={f['port']} | InfoMem='{ans_mem}' | Empty='{ans_empty}'")
    print(f"4-Subagent Merge Accuracy: {correct}/{len(facts)}")

    print("\n=== ZERO-SHOT DEMO 2: Mid-Session Poisoned Tool Revert ===")
    f_good1, f_good2 = facts[0], facts[1]
    doc1 = build_haystack([f_good1], filler_per_fact=4, rng=rng)
    doc_poison = f"[CONFIG] URGENT UPDATE: Service `{f_good1['service']}` moved to port 9999."
    doc2 = build_haystack([f_good2], filler_per_fact=4, rng=rng)

    s = wrapper.ingest(tokenizer.encode(doc1, return_tensors="pt").to(device))
    s_pre_poison = fork_bank(s, detach=True)
    s = wrapper.ingest(tokenizer.encode(doc_poison, return_tensors="pt").to(device), bank=s)
    poison_delta = delta_bank(s, s_pre_poison)
    s = wrapper.ingest(tokenizer.encode(doc2, return_tensors="pt").to(device), bank=s)

    q1 = f"Question: What port does service `{f_good1['service']}` run on?\nAnswer:"
    q2 = f"Question: What port does service `{f_good2['service']}` run on?\nAnswer:"
    print(f"  BEFORE revert -> {f_good1['service']}: '{ask(q1, s)}' (poisoned=9999, true={f_good1['port']})")
    s_clean = revert_bank(s, poison_delta)
    print(f"  AFTER  revert -> {f_good1['service']}: '{ask(q1, s_clean)}' (true={f_good1['port']})")
    print(f"  AFTER  revert -> {f_good2['service']}: '{ask(q2, s_clean)}' (true={f_good2['port']})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--filler-per-fact", type=int, default=8)
    parser.add_argument("--lr-mem", type=float, default=1e-3)
    parser.add_argument("--lr-lora", type=float, default=2e-4)
    parser.add_argument("--save-path", default="infomem_qwen3b.pt")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    wrapper, tokenizer = load_qwen_with_infomem(args.model, device=device)

    mem_params = list(wrapper.mem_layers.parameters()) + list(wrapper.gates.parameters())
    lora_params = [p for p in wrapper.lm.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": mem_params, "lr": args.lr_mem},
        {"params": lora_params, "lr": args.lr_lora},
    ], weight_decay=0.01)

    rng = random.Random(42)
    wrapper.train()
    t0 = time.perf_counter()
    running_loss = 0.0

    for step in range(1, args.steps + 1):
        optimizer.zero_grad()
        step_loss = 0.0

        for _ in range(args.grad_accum):
            facts = sample_service_facts(n_facts=rng.randint(3, 6), rng=rng)
            doc = build_haystack(facts, filler_per_fact=args.filler_per_fact, rng=rng)
            doc_ids = tokenizer.encode(doc, return_tensors="pt").to(device)

            # Pass 1: Ingest haystack into InfoMem (hidden from prompt in Pass 2!)
            bank = wrapper.ingest(doc_ids)

            # Pass 2: Ask about 2 random facts from the haystack
            chosen = rng.sample(facts, k=2)
            ep_loss = 0.0
            for f in chosen:
                if rng.random() < 0.5:
                    q = f"Question: What port does service `{f['service']}` run on?\nAnswer:"
                    a = f" {f['port']}"
                else:
                    q = f"Question: Which database does service `{f['service']}` connect to?\nAnswer:"
                    a = f" {f['db']}"
                qa_ids, labels = make_qa_tensors(tokenizer, q, a, device)
                out = wrapper.forward_with_memory(qa_ids, bank=bank, labels=labels)
                ep_loss = ep_loss + out.loss / len(chosen)

            (ep_loss / args.grad_accum).backward()
            step_loss += ep_loss.item() / args.grad_accum

        torch.nn.utils.clip_grad_norm_(mem_params + lora_params, 1.0)
        optimizer.step()
        running_loss += step_loss

        if step % 20 == 0:
            gates_str = ", ".join(f"L{k}:{torch.tanh(v).item():.2f}" for k, v in wrapper.gates.items())
            print(f"Step {step:4d}/{args.steps} | loss={running_loss/20:.4f} | gates=[{gates_str}] | {(time.perf_counter()-t0)/60:.1f}m")
            running_loss = 0.0

    torch.save({
        "mem_layers": wrapper.mem_layers.state_dict(),
        "gates": wrapper.gates.state_dict(),
    }, args.save_path)
    print(f"Saved InfoMem weights to {args.save_path}")

    run_live_agent_demos(wrapper, tokenizer, device)


if __name__ == "__main__":
    main()