from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import torch

def accumulator_dtype(dtype: torch.dtype) -> torch.dtype:
    """Use float32 for half/bfloat16 inputs, but preserve float64 for gradcheck."""
    if dtype == torch.float64:
        return torch.float64
    return torch.float32

@dataclass
class InfoMemDelta:
    d_Lambda: torch.Tensor
    d_J: torch.Tensor

@dataclass
class InfoMemState:
    Lambda: torch.Tensor #shape: (batch, n_heads, d_k, d_k)
    J: torch.Tensor #shape: (batch, n_heads, d_k, d_v)
    lam0: float = 0.05 #safety cushion preventing 0 division

    @classmethod
    def init(
        cls,
        batch_size: int,
        n_heads: int,
        d_k: int,
        d_v: int,
        lam0: float = 0.05,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> InfoMemState:
        
        #Prevent 0 division
        if lam0 <= 0.0:
            raise ValueError(f"lam0 must be positive, got {lam0}")
        
        #Atleast float32 accuracy
        acc_dtype = accumulator_dtype(dtype)

        #Create d_k * d_k identity matrix, 0.05 along diagonal.
        eye = torch.eye(d_k, device = device, dtype=acc_dtype) * lam0

        #Expand dim=4 with lambda[0] = batch_size, lambda[1] = n_heads etc...
        Lambda = eye.view(1, 1, d_k, d_k).expand(batch_size, n_heads, d_k, d_k).clone()

        J = torch.zeros((batch_size, n_heads, d_k, d_v), device=device, dtype=acc_dtype)

        #Return (Lambda, J) as a InfoMemState object
        return cls(Lambda=Lambda, J=J, lam0=float(lam0))

    def fork(self, detach: bool = False) -> InfoMemState:
        "Create seperate forks for agents to ensure they dont overwrite each other"

        #No gradient tape
        if detach:
            return InfoMemState(
                Lambda=self.Lambda.detach().clone(),
                J=self.J.detach().clone(),
                lam0=self.lam0, 
            )
        #Gradient tape
        return InfoMemState(
            Lambda=self.Lambda.clone(),
            J=self.J.clone(),
            lam0=self.lam0,
        )

    def delta_since(self, base: InfoMemState) -> InfoMemDelta:
        "Records change between steps in a session"
        return InfoMemDelta(
            d_Lambda=self.Lambda - base.Lambda,
            d_J=self.J - base.J,
        )

    @classmethod
    def merge(
        cls,
        base: InfoMemState,
        branches: Sequence[InfoMemState],
    ) -> InfoMemState:

        #Counts how many branches are created, if it 0 just returns a fresh copy of base
        if len(branches) == 0:
            return base.fork()

        #Start each merge with a copy of the shared starting memory base.
        L_merged = base.Lambda.clone()
        J_merged = base.J.clone()

        for br in branches:
            L_merged = L_merged + (br.Lambda - base.Lambda)
            J_merged = J_merged + (br.J - base.J)

        L_merged = 0.5 * (L_merged + L_merged.transpose(-1, -2))

        return cls(Lambda=L_merged, J=J_merged, lam0=base.lam0)

    def revert(
        self,
        bad_delta: InfoMemDelta,
        clamp_psd: bool = True,
        eps_floor: float = 1e-4,
    ) -> InfoMemState:

        L_rev = self.Lambda - bad_delta.d_Lambda
        L_rev = 0.5 * (L_rev + L_rev.transpose(-1, -2))
        J_rev = self.J - bad_delta.d_J

        if clamp_psd:
            evals, evecs = torch.linalg.eigh(L_rev)
            if bool((evals < eps_floor).any()):
                evals_clamped = torch.clamp(evals, min=eps_floor)
                L_rev = (evecs * evals_clamped.unsqueeze(-2)) @ evecs.transpose(-1, -2)
                L_rev = 0.5 * (L_rev + L_rev.transpose(-1, -2))

        return InfoMemState(Lambda=L_rev, J=J_rev, lam0=self.lam0)

    





