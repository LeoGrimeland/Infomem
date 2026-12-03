from __future__ import annotations
import torch
from infomem.state import InfoMemState

class CholeskySolveImplicit(torch.autograd.Function):
    """Divides J by Lambda (solves `Lambda @ W = J`) with a fast training shortcut.
    Why wrap this in `torch.autograd.Function`:
      - `forward` runs when the AI reads from memory: it computes `W = Lambda^{-1} J`.
      - `backward` runs when the AI is training and PyTorch rewinds its "flight recorder":
        instead of re-solving from scratch, it reuses `L_chol` saved during `forward`.
    """

    @staticmethod
    def forward(ctx, Lambda: torch.Tensor, J: torch.Tensor) -> torch.Tensor:
        #Mirror symmetry:
        L_sym = 0.5 * (Lambda + Lambda.transpose(-1, -2))

        #Build staircase table and factor elements of lambda:
        L_chol, info = torch.linalg.cholesky_ex(L_sym)

        #If one of the squae roots did not compute cleanly, this is the safety net.
        if bool((info != 0).any()):
            #Grab the last dimension of lambda to get the width of the table:
            d_k = L_sym.shape[-1]
            eye = torch.eye(d_k, device=L_sym.device, dtype=L_sym.dtype)

            #Safety cushions:
            for jitter in (1e-5, 1e-4, 1e-3, 1e-2):
                L_chol, info = torch.linalg.cholesky_ex(L_sym + jitter * eye)
                #Stop when no sqrt errors remain
                if not bool((info != 0).any()):
                    break

        #Cholesky solver dividing J by Lambda to get lookup table W (as W @ Lambda = J)
        W = torch.cholesky_solve(J, L_chol, upper=False)
        #Pin L_chol and W to context (ctx) so the backward pass does not have to recompute them
        ctx.save_for_backward(L_chol, W)
        return W

    @staticmethod
    def backward(ctx, grad_W: torch.Tensor):
        L_chol, W = ctx.saved_tensors

        #grad_W/Lambda = grad_J
        U = torch.cholesky_solve(grad_W, L_chol, upper=False)
        grad_J = U

        UWt = U @ W.transpose(-1, -2)
        #Nudging lambda makes W smaller, as J = W/Lambda, hence the negative sign.
        #grad_lambda must also be kept mirror symmetric.
        grad_lambda = -0.5 * (UWt + UWt.transpose(-1, -2))
        return grad_lambda, grad_J

def solve_weights(Lambda: torch.Tensor, J: torch.Tensor) -> torch.Tensor:
    return CholeskySolveImplicit.apply(Lambda, J)

def ingest_tokens(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    state: InfoMemState,
) -> InfoMemState:
    """Bulk-deposit a whole block of tokens into `state` WITHOUT computing per-token reads.
    Used when a subagent reads a file/document into memory first and only answers questions
    at the end (zero Cholesky solves needed while reading!).
    Shapes:
        k:    (batch, n_heads, seq_len, d_k)
        v:    (batch, n_heads, seq_len, d_v)
        beta: (batch, n_heads, seq_len)      -- non-negative importance weight per token
    """
    acc_dtype = state.Lambda.dtype
    k_f = k.to(acc_dtype)
    v_f = v.to(acc_dtype)
    b_f = beta.to(acc_dtype).unsqueeze(-1)

    kb = k_f * b_f
    d_Lambda = kb.transpose(-1, -2) @ k_f
    d_J = kb.transpose(-1, -2) @ v_f

    L_new = state.Lambda + d_Lambda
    L_new = 0.5 * (L_new  + L_new.transpose(-1, -2))
    J_new = state.J + d_J
    return InfoMemState(Lambda=L_new, J=J_new, lam0=state.lam0)

def query_state(
    q: torch.Tensor,
    state: InfoMemState,
    return_uncertainty: bool = False,
):
    #Ensure q has the same shape regardless if one or many questions is asked.
    squeeze_time = q.ndim == 3
    if squeeze_time:
        q = q.unsqueeze(2)

    #Get W by J/Lambda and take dot product with query to get an answer.
    acc_dtype = state.Lambda.dtype
    q_f = q.to(acc_dtype)
    W = solve_weights(state.Lambda, state.J)
    answer = (q_f @ W).to(q.dtype)

    #If uncertainty is not asked for, return the answer straight away.
    if not return_uncertainty:
        return answer.squeeze(2) if squeeze_time else answer

    #Divide q by Lambda, multiply by q_f and collapse into single number by summing over 
    #key values to get uncertainty.
    #Big uncertainty: Lambda count was tiny, need more data.
    #Small uncertainty: Lambda count big and we have the data we need.
    L_inv_qT = solve_weights(state.Lambda, q_f.transpose(-1, -2))
    uncertainty = (q_f * L_inv_qT.transpose(-1, -2)).sum(dim=-1)
    if squeeze_time:
        return answer.squeeze(2), uncertainty.squeeze(2)
    return answer, uncertainty

def infomem_step_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    state: InfoMemState,
) -> tuple[torch.Tensor, InfoMemState]:
    """Slow, crystal-clear token-by-token loop (`for t in range(T)`).
    At each token `t`:
      1. Deposit token `t`'s `(k_t, v_t)` weighted by `beta_t` into `(Lambda, J)`.
      2. Divide `J` by `Lambda` and answer token `t`'s query `q_t`.
    """
    acc_dtype = state.Lambda.dtype
    q_f = q.to(acc_dtype)
    k_f = k.to(acc_dtype)
    v_f = v.to(acc_dtype)
    b_f = beta.to(acc_dtype)

    #Grabs slot 3 of q, (batch, heads, T_words, d_k), total number words T.
    #L_cur and J_cur are the running totals as we step word by word
    T = q.shape[2]
    L_cur = state.Lambda
    J_cur = state.J
    outputs = []

    for t in range(T):
        #Extract key, value and importance paramter for word t.
        k_t = k_f[:, :, t, :]
        v_t = v_f[:, :, t, :]
        b_t = b_f[:, :, t].unsqueeze(-1).unsqueeze(-1) #(B, H, 1, 1)

        dL_t = b_t * (k_t.unsqueeze(-1) @ k_t.unsqueeze(-2))
        dJ_t = b_t * (k_t.unsqueeze(-1) @ v_t.unsqueeze(-2))
        L_cur = L_cur + dL_t
        J_cur = J_cur + dJ_t

        #Right after depositing word t, divides J_cur by L_cur to get W_t, and then mutliplies
        #word t's question q_t @ W_t to get out_t, and then appends that to the output list.
        W_t = solve_weights(L_cur, J_cur)
        q_t = q_f[:, :, t, :].unsqueeze(-2)
        out_t = (q_t @ W_t).squeeze(-2)
        outputs.append(out_t)

    L_cur = 0.5 * (L_cur + L_cur.transpose(-1, -2))
    out_all = torch.stack(outputs, dim=2).to(q.dtype)
    return out_all, InfoMemState(Lambda=L_cur, J=J_cur, lam0=state.lam0)

def infomem_chunkwise(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    state: InfoMemState,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, InfoMemState]:
    """Fast GPU version: processes `chunk_size` tokens at once in parallel (no token loop).
    Gives the EXACT same outputs and gradients as `infomem_step_reference`, using
    `torch.cumsum` to compute all running totals inside each chunk simultaneously.
    """
    acc_dtype = state.Lambda.dtype
    q_f = q.to(acc_dtype)
    k_f = k.to(acc_dtype)
    v_f = v.to(acc_dtype)
    b_f = beta.to(acc_dtype)

    T = q.shape[2]
    L_cur = state.Lambda
    J_cur = state.J
    out_chunks = []

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)

        q_c = q_f[:, :, start:end, :]                            # (B, H, C, d_k)
        k_c = k_f[:, :, start:end, :]                            # (B, H, C, d_k)
        v_c = v_f[:, :, start:end, :]                            # (B, H, C, d_v)
        b_c = b_f[:, :, start:end].unsqueeze(-1).unsqueeze(-1)   # (B, H, C, 1, 1)

        # 1. Build all C deposit grids in parallel
        dL_all = b_c * (k_c.unsqueeze(-1) @ k_c.unsqueeze(-2))   # (B, H, C, d_k, d_k)
        dJ_all = b_c * (k_c.unsqueeze(-1) @ v_c.unsqueeze(-2))   # (B, H, C, d_k, d_v)

        # 2. Running sum across the C tokens, starting from L_cur / J_cur
        L_seq = L_cur.unsqueeze(2) + torch.cumsum(dL_all, dim=2) # (B, H, C, d_k, d_k)
        J_seq = J_cur.unsqueeze(2) + torch.cumsum(dJ_all, dim=2) # (B, H, C, d_k, d_v)

        # 3. Divide J_seq by L_seq for all C tokens in one batched GPU call
        W_seq = solve_weights(L_seq, J_seq)                      # (B, H, C, d_k, d_v)

        # 4. Multiply each token's query q_c by its matching W_seq
        out_c = (q_c.unsqueeze(-2) @ W_seq).squeeze(-2)          # (B, H, C, d_v)
        out_chunks.append(out_c)

        # 5. Carry the last token's totals (`index -1`) forward as the start of next chunk
        L_cur = L_seq[:, :, -1, :, :]
        L_cur = 0.5 * (L_cur + L_cur.transpose(-1, -2))
        J_cur = J_seq[:, :, -1, :, :]

    out_all = torch.cat(out_chunks, dim=2).to(q.dtype)           # (B, H, T, d_v)
    return out_all, InfoMemState(Lambda=L_cur, J=J_cur, lam0=state.lam0)






    


    



