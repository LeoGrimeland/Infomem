import time
import torch
from infomem import InfoMemState, ingest_tokens, query_state


def run_500k_drift_test():
    torch.manual_seed(0)
    t_start = time.perf_counter()

    # 500 chunks x 1,000 tokens = 500,000 tokens total
    B, H, d_k, d_v = 1, 4, 16, 16
    n_chunks = 500
    chunk_len = 1000
    n_reverts = 50

    # Pick 50 random chunk indices (out of 500) that we will later revert out-of-order
    revert_indices = set(torch.randperm(n_chunks)[:n_reverts].tolist())

    # 1. Gold-standard float64 oracle
    s_fp64 = InfoMemState.init(B, H, d_k, d_v, lam0=0.05, dtype=torch.float64)

    # 2. Our real InfoMem (passing bfloat16 automatically upgrades buckets to float32!)
    s_fp32 = InfoMemState.init(B, H, d_k, d_v, lam0=0.05, dtype=torch.bfloat16)

    # 3. Naive mistake: force Lambda and J to stay in low-precision bfloat16
    s_bf16 = InfoMemState(
        Lambda=s_fp32.Lambda.to(torch.bfloat16),
        J=s_fp32.J.to(torch.bfloat16),
        lam0=0.05,
    )

    receipts_64, receipts_32, receipts_16 = [], [], []

    # Turn off PyTorch's "flight recorder" since we are only testing inference stability
    with torch.no_grad():
        for c in range(n_chunks):
            # Generate 1,000 random bfloat16 tokens (keys, values, and importance gates)
            k = (torch.randn(B, H, chunk_len, d_k) / (d_k ** 0.5)).to(torch.bfloat16)
            v = torch.randn(B, H, chunk_len, d_v).to(torch.bfloat16)
            beta = torch.rand(B, H, chunk_len).to(torch.bfloat16)

            # If this chunk is one of our 50 "bad episodes", snapshot before reading it
            if c in revert_indices:
                pre_64 = s_fp64.fork(detach=True)
                pre_32 = s_fp32.fork(detach=True)
                pre_16 = s_bf16.fork(detach=True)

            # Deposit all 1,000 tokens into all three memories
            s_fp64 = ingest_tokens(k, v, beta, s_fp64)
            s_fp32 = ingest_tokens(k, v, beta, s_fp32)
            s_bf16 = ingest_tokens(k, v, beta, s_bf16)

            # Print and save the receipt for this bad chunk
            if c in revert_indices:
                receipts_64.append(s_fp64.delta_since(pre_64))
                receipts_32.append(s_fp32.delta_since(pre_32))
                receipts_16.append(s_bf16.delta_since(pre_16))

        # Now at token 500,000: surgically revert all 50 bad chunks out-of-order!
        for d64, d32, d16 in zip(receipts_64, receipts_32, receipts_16):
            s_fp64 = s_fp64.revert(d64, clamp_psd=True)
            s_fp32 = s_fp32.revert(d32, clamp_psd=True)
            s_bf16 = s_bf16.revert(d16, clamp_psd=False)

        # Ask 16 random questions to all three memories
        q = torch.randn(B, H, 16, d_k)
        y_fp64 = query_state(q.double(), s_fp64)
        y_fp32 = query_state(q.float(), s_fp32)

        # Cast naive bfloat16 buckets to float32 right at read time so Cholesky can run
        s_bf16_as_fp32 = InfoMemState(s_bf16.Lambda.float(), s_bf16.J.float(), s_bf16.lam0)
        y_bf16 = query_state(q.float(), s_bf16_as_fp32)

    drift_fp32 = (y_fp32.double() - y_fp64).abs().max().item()
    drift_bf16 = (y_bf16.double() - y_fp64).abs().max().item()
    elapsed = time.perf_counter() - t_start

    print(f"Streamed {n_chunks * chunk_len:,} tokens + {n_reverts} reverts in {elapsed:.2f}s")
    print(f"InfoMem (fp32 buckets) finite: {bool(torch.isfinite(y_fp32).all())} | max drift vs fp64: {drift_fp32:.2e}")
    print(f"Naive   (bf16 buckets) finite: {bool(torch.isfinite(y_bf16).all())} | max drift vs fp64: {drift_bf16:.2e}")

    assert torch.isfinite(y_fp32).all(), "FAIL: InfoMem produced NaN or Inf!"
    assert drift_fp32 < 1e-3, f"FAIL: InfoMem drift {drift_fp32} exceeded 1e-3!"
    print("PASS: Test 2.1 (500k-Token Mixed-Precision Drift) PASSED!")


if __name__ == "__main__":
    run_500k_drift_test()