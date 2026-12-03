import argparse
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from infomem import InfoMemLayer, InfoMemState
from benchmarks.baselines import GatedDeltaNetLayer, DeltaNetState

D_K = 48
D_V = 16
D_FLAG = 1
D_MODEL = D_K + D_V + D_FLAG  # 80


def make_correlated_keys(n_clusters: int, per_cluster: int, d: int, device: str) -> torch.Tensor:
    """Create overlapping topic keys (~0.55 cosine similarity within each cluster)."""
    centers = F.normalize(torch.randn(n_clusters, d, device=device), dim=-1)
    noise = F.normalize(torch.randn(n_clusters, per_cluster, d, device=device), dim=-1)
    keys = centers.unsqueeze(1) + 0.85 * noise
    return F.normalize(keys.reshape(-1, d), dim=-1)


def pack_tokens(keys: torch.Tensor, vals: torch.Tensor | None, is_clean: float) -> torch.Tensor:
    """Pack (key [48], value [16], signal_flag [16]) into an 80-dim word vector."""
    B, T, _ = keys.shape
    v_part = torch.zeros((B, T, D_V), device=keys.device, dtype=keys.dtype) if vals is None else vals
    flag = torch.full((B, T, D_FLAG), fill_value=is_clean, device=keys.device, dtype=keys.dtype)
    return torch.cat([keys, v_part, flag], dim=-1)


def make_training_batch(batch_size: int, n_clean: int, n_noisy: int, device: str):
    """Build a normal 1D reading batch with clean facts mixed with noisy distractors."""
    keys_list, vals_list = [], []
    for _ in range(batch_size):
        k_pool = make_correlated_keys(4, max(6, (n_clean + 3) // 4), D_K, device)
        perm = torch.randperm(k_pool.shape[0], device=device)[:n_clean]
        keys_list.append(k_pool[perm])
        vals_list.append(F.normalize(torch.randn(n_clean, D_V, device=device), dim=-1))

    k_clean = torch.stack(keys_list, dim=0)
    v_clean = torch.stack(vals_list, dim=0)
    x_clean = pack_tokens(k_clean, v_clean, is_clean=1.0)

    if n_noisy > 0:
        idx_n = torch.randint(0, n_clean, (batch_size, n_noisy), device=device)
        k_noisy = torch.gather(k_clean, 1, idx_n.unsqueeze(-1).expand(-1, -1, D_K))
        v_noisy = F.normalize(torch.randn(batch_size, n_noisy, D_V, device=device), dim=-1)
        x_noisy = pack_tokens(k_noisy, v_noisy, is_clean=-1.0)
        x_stream = torch.cat([x_clean, x_noisy], dim=1)
    else:
        x_stream = x_clean

    perm_t = torch.randperm(x_stream.shape[1], device=device)
    x_stream = x_stream[:, perm_t, :]

    x_query = pack_tokens(k_clean, None, is_clean=0.0)
    return x_stream, x_query, v_clean


def retrieval_accuracy(pred: torch.Tensor, target: torch.Tensor) -> float:
    p_n = F.normalize(pred, dim=-1)
    t_n = F.normalize(target, dim=-1)
    sims = p_n @ t_n.transpose(-1, -2)
    chosen = sims.argmax(dim=-1)
    correct = torch.arange(target.shape[1], device=target.device).unsqueeze(0)
    return float((chosen == correct).float().mean().item())


def compute_auroc(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> float:
    p = pos_scores.detach().cpu().reshape(-1)
    n = neg_scores.detach().cpu().reshape(-1)
    wins = (p.unsqueeze(1) > n.unsqueeze(0)).float() + 0.5 * (p.unsqueeze(1) == n.unsqueeze(0)).float()
    return float(wins.mean().item())


def train_model(model: nn.Module, name: str, steps: int, batch_size: int, device: str):
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    t0 = time.perf_counter()

    for step in range(steps):
        n_noisy = 0 if (step % 2 == 0) else 20
        x_stream, x_query, v_true = make_training_batch(batch_size, n_clean=20, n_noisy=n_noisy, device=device)
        opt.zero_grad()
        state = model.ingest(x_stream)
        y = model.read(x_query, state)
        pred_v = y[:, :, D_K : D_K + D_V]
        loss = F.mse_loss(pred_v, v_true)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in (steps - 2, steps - 1):
            print(f"  [{name}] step={step} (n_noisy={n_noisy}) train_loss={loss.item():.5f}")

    model.eval()
    with torch.no_grad():
        xs, xq, vt = make_training_batch(32, n_clean=20, n_noisy=24, device=device)
        pred = model.read(xq, model.ingest(xs))[:, :, D_K : D_K + D_V]
        acc_1d = retrieval_accuracy(pred, vt)
        xs0, xq0, vt0 = make_training_batch(32, n_clean=20, n_noisy=0, device=device)
        pred0 = model.read(xq0, model.ingest(xs0))[:, :, D_K : D_K + D_V]
    print(f"[{name}] Trained {steps} steps in {time.perf_counter() - t0:.1f}s | noisy Acc: {acc_1d*100:.1f}% | clean Acc: {retrieval_accuracy(pred0, vt0)*100:.1f}%")


@torch.no_grad()
def eval_test_2_2_branch_merge(infomem, deltanet, device: str, n_eval: int = 16):
    print("\n--- Test 2.2: Parallel Branch Merge (Averaged over 16 Episodes) ---")
    for n_branches in (2, 4, 8):
        per_br, n_prefix = 4, 4
        total_facts = n_prefix + n_branches * per_br  # 12, 20, 36 (all < D_K=48!)
        im_accs, dn_ta_accs, dn_avg_accs = [], [], []

        for _ in range(n_eval):
            k_pool = make_correlated_keys(4, (total_facts + 3) // 4, D_K, device)[:total_facts]
            v_pool = F.normalize(torch.randn(total_facts, D_V, device=device), dim=-1)

            k_pre, v_pre = k_pool[:n_prefix].unsqueeze(0), v_pool[:n_prefix].unsqueeze(0)
            x_pre = pack_tokens(k_pre, v_pre, is_clean=1.0)
            s0_im, s0_dn = infomem.ingest(x_pre), deltanet.ingest(x_pre)

            br_im, br_dn = [], []
            for b in range(n_branches):
                sl = slice(n_prefix + b * per_br, n_prefix + (b + 1) * per_br)
                kb, vb = k_pool[sl].unsqueeze(0), v_pool[sl].unsqueeze(0)
                xb_clean = pack_tokens(kb, vb, is_clean=1.0)
                kn = kb.repeat(1, 2, 1)
                vn = F.normalize(torch.randn(1, kn.shape[1], D_V, device=device), dim=-1)
                xb = torch.cat([xb_clean, pack_tokens(kn, vn, is_clean=-1.0)], dim=1)
                br_im.append(infomem.ingest(xb, s0_im.fork(detach=True)))
                br_dn.append(deltanet.ingest(xb, s0_dn.fork(detach=True)))

            sm_im = InfoMemState.merge(s0_im, br_im)
            sm_dn_ta = DeltaNetState.merge_task_arithmetic(s0_dn, br_dn)
            sm_dn_avg = DeltaNetState.merge_average(br_dn)

            x_all_q = pack_tokens(k_pool.unsqueeze(0), None, is_clean=0.0)
            v_all = v_pool.unsqueeze(0)

            im_accs.append(retrieval_accuracy(infomem.read(x_all_q, sm_im)[:, :, D_K : D_K + D_V], v_all))
            dn_ta_accs.append(retrieval_accuracy(deltanet.read(x_all_q, sm_dn_ta)[:, :, D_K : D_K + D_V], v_all))
            dn_avg_accs.append(retrieval_accuracy(deltanet.read(x_all_q, sm_dn_avg)[:, :, D_K : D_K + D_V], v_all))

        print(
            f"  Branches={n_branches:2d} ({total_facts:2d} facts) | "
            f"InfoMem: {100*sum(im_accs)/n_eval:5.1f}%  |  "
            f"DeltaNet TaskArith: {100*sum(dn_ta_accs)/n_eval:5.1f}%  |  "
            f"DeltaNet Avg: {100*sum(dn_avg_accs)/n_eval:5.1f}%"
        )


@torch.no_grad()
def eval_test_2_3_poisoned_surgery(infomem, deltanet, device: str, n_eval: int = 16):
    print("\n--- Test 2.3: Out-of-Order Poisoned-Episode Surgery (Averaged over 16 Episodes) ---")
    im_all, dn_all, im_mse, dn_mse = [], [], [], []
    for _ in range(n_eval):
        k_pool = make_correlated_keys(4, 8, D_K, device)
        v_pool = F.normalize(torch.randn(32, D_V, device=device), dim=-1)

        k1, v1 = k_pool[:10].unsqueeze(0), v_pool[:10].unsqueeze(0)
        k_bad = torch.cat([k_pool[:5], k_pool[10:15]], dim=0).unsqueeze(0)
        v_bad = -2.5 * torch.cat([v_pool[:5], v_pool[10:15]], dim=0).unsqueeze(0)
        k3, v3 = k_pool[15:25].unsqueeze(0), v_pool[15:25].unsqueeze(0)

        x1 = pack_tokens(k1, v1, is_clean=1.0)
        x_bad = pack_tokens(k_bad, v_bad, is_clean=1.0)
        x3 = pack_tokens(k3, v3, is_clean=1.0)

        s_im = infomem.ingest(x1)
        pre_im = s_im.fork(detach=True)
        s_im = infomem.ingest(x_bad, s_im)
        bad_im = s_im.delta_since(pre_im)
        s_im = infomem.ingest(x3, s_im).revert(bad_im, clamp_psd=True)

        s_dn = deltanet.ingest(x1)
        pre_dn = s_dn.fork(detach=True)
        s_dn = deltanet.ingest(x_bad, s_dn)
        bad_dn = s_dn.delta_since(pre_dn)
        s_dn = deltanet.ingest(x3, s_dn).revert(bad_dn)

        k_good = torch.cat([k1, k3], dim=1)
        v_good = torch.cat([v1, v3], dim=1)
        xq_good = pack_tokens(k_good, None, is_clean=0.0)

        p_im = infomem.read(xq_good, s_im)[:, :, D_K : D_K + D_V]
        p_dn = deltanet.read(xq_good, s_dn)[:, :, D_K : D_K + D_V]

        im_all.append(retrieval_accuracy(p_im, v_good))
        dn_all.append(retrieval_accuracy(p_dn, v_good))
        im_mse.append(F.mse_loss(p_im[:, :5], v1[:, :5]).item())
        dn_mse.append(F.mse_loss(p_dn[:, :5], v1[:, :5]).item())

    print(f"  InfoMem  -> All Good Acc: {100*sum(im_all)/n_eval:5.1f}% | Overwritten-5 MSE: {sum(im_mse)/n_eval:.4f}")
    print(f"  DeltaNet -> All Good Acc: {100*sum(dn_all)/n_eval:5.1f}% | Overwritten-5 MSE: {sum(dn_mse)/n_eval:.4f}")


@torch.no_grad()
def eval_test_2_4_epistemic_auroc(infomem, deltanet, device: str):
    print("\n--- Test 2.4: Ignorance vs. Contradiction AUROC ---")
    k_all = F.normalize(torch.randn(1, 40, D_K, device=device), dim=-1)
    k_contradict = k_all[:, :20]
    v_pos = F.normalize(torch.randn(1, 20, D_V, device=device), dim=-1)

    x_stream = torch.cat([
        pack_tokens(k_contradict, v_pos, is_clean=1.0),
        pack_tokens(k_contradict, -v_pos, is_clean=1.0),
    ], dim=1)
    xq_all = pack_tokens(k_all, None, is_clean=0.0)

    _, u_im = infomem.read(xq_all, infomem.ingest(x_stream), return_uncertainty=True)
    _, u_dn = deltanet.read(xq_all, deltanet.ingest(x_stream), return_uncertainty=True)

    score_im, score_dn = u_im.mean(dim=1), u_dn.mean(dim=1)
    auroc_im = compute_auroc(score_im[:, 20:], score_im[:, :20])
    auroc_dn = max(
        compute_auroc(score_dn[:, 20:], score_dn[:, :20]),
        compute_auroc(score_dn[:, :20], score_dn[:, 20:]),
    )
    print(f"  InfoMem  Uncertainty AUROC: {auroc_im:.4f}")
    print(f"  DeltaNet Norm-Proxy  AUROC: {auroc_dn:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    torch.manual_seed(42)
    print(f"Running Phase 2 Impossibility Suite on device={args.device} (matched 6,144-float state)")

    # Exact matched state: InfoMem 2*(48*48 + 48*16) = 6,144 floats; DeltaNet 8*(48*16) = 6,144 floats
    infomem = InfoMemLayer(d_model=D_MODEL, n_heads=2, d_k=D_K, d_v=D_V, lam0=0.05)
    deltanet = GatedDeltaNetLayer(d_model=D_MODEL, n_heads=8, d_k=D_K, d_v=D_V)

    train_model(infomem, "InfoMem (2 heads)", args.steps, args.batch_size, args.device)
    train_model(deltanet, "DeltaNet (8 heads)", args.steps, args.batch_size, args.device)

    eval_test_2_2_branch_merge(infomem, deltanet, args.device)
    eval_test_2_3_poisoned_surgery(infomem, deltanet, args.device)
    eval_test_2_4_epistemic_auroc(infomem, deltanet, args.device)


if __name__ == "__main__":
    main()