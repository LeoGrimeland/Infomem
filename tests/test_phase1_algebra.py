import torch
from infomem import InfoMemLayer, InfoMemState, solve_weights


def test_1_1_merge_identity():
    """Parallel fork -> ingest -> merge must match sequential Prefix -> A -> B."""
    torch.manual_seed(0)
    layer = InfoMemLayer(d_model=32, n_heads=4, d_k=8, d_v=8, lam0=0.05)

    x_prefix = torch.randn(2, 10, 32)
    x_a = torch.randn(2, 12, 32)
    x_b = torch.randn(2, 15, 32)
    x_query = torch.randn(2, 6, 32)

    # Path 1: One single agent reads Prefix -> Branch A -> Branch B sequentially
    s_seq = layer.ingest(x_prefix)
    s_seq = layer.ingest(x_a, s_seq)
    s_seq = layer.ingest(x_b, s_seq)
    y_seq = layer.read(x_query, s_seq)

    # Path 2: Two parallel twins fork after Prefix, read A and B separately, then merge
    s_base = layer.ingest(x_prefix)
    s_a = layer.ingest(x_a, s_base.fork())
    s_b = layer.ingest(x_b, s_base.fork())
    s_merged = InfoMemState.merge(s_base, [s_a, s_b])
    y_merged = layer.read(x_query, s_merged)

    max_diff = (y_merged - y_seq).abs().max().item()
    assert max_diff < 1e-5, f"Merge mismatch too large: {max_diff}"


def test_1_2_revert_identity():
    """Excising Bad_Ep2 out-of-order from Ep1 -> Bad_Ep2 -> Ep3 must match Ep1 -> Ep3."""
    torch.manual_seed(1)
    layer = InfoMemLayer(d_model=32, n_heads=4, d_k=8, d_v=8, lam0=0.05)

    x_ep1 = torch.randn(2, 10, 32)
    x_bad = torch.randn(2, 12, 32) * 3.0  # Strong poisoned episode
    x_ep3 = torch.randn(2, 14, 32)
    x_query = torch.randn(2, 6, 32)

    # Clean oracle: only ever sees Ep1 -> Ep3
    s_clean = layer.ingest(x_ep1)
    s_clean = layer.ingest(x_ep3, s_clean)
    y_clean = layer.read(x_query, s_clean)

    # Poisoned run: Ep1 -> save checkpoint -> Bad_Ep2 -> print receipt -> Ep3 -> revert receipt
    s_run = layer.ingest(x_ep1)
    s_before_bad = s_run.fork()
    s_run = layer.ingest(x_bad, s_run)
    bad_receipt = s_run.delta_since(s_before_bad)
    s_run = layer.ingest(x_ep3, s_run)

    s_reverted = s_run.revert(bad_receipt, clamp_psd=True)
    y_reverted = layer.read(x_query, s_reverted)

    max_diff = (y_reverted - y_clean).abs().max().item()
    min_eig = torch.linalg.eigvalsh(s_reverted.Lambda).min().item()
    assert max_diff < 1e-5, f"Revert mismatch too large: {max_diff}"
    assert min_eig >= s_reverted.lam0 - 1e-5, f"Lambda lost positive-definiteness: {min_eig}"

    # Also verify noisy over-subtraction (1.5x receipt) stays PSD without crashing
    noisy_receipt = bad_receipt
    noisy_receipt.d_Lambda = bad_receipt.d_Lambda * 1.5
    s_noisy_rev = s_run.revert(noisy_receipt, clamp_psd=True, eps_floor=1e-4)
    y_noisy = layer.read(x_query, s_noisy_rev)
    assert torch.isfinite(y_noisy).all(), "Noisy revert produced NaN/Inf!"


def test_1_3_chunkwise_vs_loop_equivalence():
    """Fast chunkwise mode must match slow token loop on BOTH forward outputs & gradients."""
    torch.manual_seed(2)
    layer_loop = InfoMemLayer(d_model=24, n_heads=3, d_k=6, d_v=6, lam0=0.05)
    layer_chunk = InfoMemLayer(d_model=24, n_heads=3, d_k=6, d_v=6, lam0=0.05)
    # Copy identical weights into both layers
    layer_chunk.load_state_dict(layer_loop.state_dict())

    x_base = torch.randn(2, 20, 24)
    x1 = x_base.clone().requires_grad_(True)
    x2 = x_base.clone().requires_grad_(True)

    # Forward passes (chunk_size=7 intentionally leaves an uneven final chunk of 6 tokens)
    y_loop, s_loop = layer_loop(x1, use_reference_loop=True)
    y_chunk, s_chunk = layer_chunk(x2, chunk_size=7, use_reference_loop=False)

    out_diff = (y_loop - y_chunk).abs().max().item()
    state_diff = (s_loop.Lambda - s_chunk.Lambda).abs().max().item()
    assert out_diff < 1e-5, f"Forward output diff too large: {out_diff}"
    assert state_diff < 1e-5, f"Final state diff too large: {state_diff}"

    # Backward passes: check input gradient and every learnable weight gradient
    loss_loop = (y_loop ** 2).mean()
    loss_chunk = (y_chunk ** 2).mean()
    loss_loop.backward()
    loss_chunk.backward()

    assert (x1.grad - x2.grad).abs().max().item() < 1e-5, "Input grad mismatch!"
    for (n1, p1), (_, p2) in zip(layer_loop.named_parameters(), layer_chunk.named_parameters()):
        g_diff = (p1.grad - p2.grad).abs().max().item()
        assert g_diff < 1e-5, f"Weight grad mismatch on {n1}: {g_diff}"


def test_1_4_autograd_gradcheck():
    """Verify CholeskySolveImplicit and InfoMemLayer backward against float64 finite diffs."""
    torch.manual_seed(3)

    # Part A: Direct gradcheck on solve_weights(Lambda, J)
    A = torch.randn(1, 2, 4, 4, dtype=torch.float64)
    Lambda = (A @ A.transpose(-1, -2) + 0.2 * torch.eye(4, dtype=torch.float64)).requires_grad_(True)
    J = torch.randn(1, 2, 4, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(solve_weights, (Lambda, J), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Part B: End-to-end gradcheck through InfoMemLayer forward (small dims so it runs fast)
    layer = InfoMemLayer(d_model=6, n_heads=2, d_k=3, d_v=3, lam0=0.1).double()
    x = torch.randn(1, 4, 6, dtype=torch.float64, requires_grad=True)

    def run_layer(inp):
        y, _ = layer(inp, chunk_size=2)
        return y

    assert torch.autograd.gradcheck(run_layer, (x,), eps=1e-6, atol=1e-5, rtol=1e-4)