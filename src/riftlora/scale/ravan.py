"""RAVAN multi-head operator (arXiv:2506.05568, Eqs. 7-8).

The asynchronous interpolation below is an explicit protocol adaptation.
It is not RAVAN's synchronous round-wise client average.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
from torch import nn

from riftlora.scale.peft_bridge import named_peft_lora_modules


def head_budget(client_ranks: Sequence[int], heads: int) -> list[int]:
    if not client_ranks or heads < 1 or any(r < 1 for r in client_ranks):
        raise ValueError("positive ranks and heads required")
    counts = [heads * r / max(client_ranks) for r in client_ranks]
    if any(not k.is_integer() or k < 1 for k in counts):
        raise ValueError("client rank ratios must map exactly to integer head counts")
    return [int(k) for k in counts]


def budget_rank(in_features: int, out_features: int, *, heads: int,
                lora_rank: int, active_heads: int) -> int:
    if min(in_features, out_features, heads, lora_rank, active_heads) < 1:
        raise ValueError("positive dimensions required")
    if active_heads > heads:
        raise ValueError("active heads exceed total")
    # Count both the r*r core and its trainable scalar; cap for orthogonal bases.
    budget = lora_rank * (in_features + out_features)
    rank = min(math.isqrt(max(0, budget // active_heads - 1)),
               in_features // heads, out_features // heads)
    if rank < 1:
        raise ValueError("insufficient dimensions/budget for orthogonal heads")
    return rank


class RavanHeads(nn.Module):
    def __init__(self, in_features: int, out_features: int, *, heads: int,
                 rank: int, seed: int, device=None):
        super().__init__()
        if min(heads, rank) < 1 or heads * rank > min(in_features, out_features):
            raise ValueError("orthogonal heads exceed layer dimensions")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        left = torch.linalg.qr(torch.randn(out_features, heads * rank, generator=generator), mode="reduced").Q
        right = torch.linalg.qr(torch.randn(in_features, heads * rank, generator=generator), mode="reduced").Q
        self.register_buffer("left", left.to(device=device))
        self.register_buffer("right", right.to(device=device))
        self.cores = nn.ParameterList([nn.Parameter(torch.zeros(rank, rank, device=device)) for _ in range(heads)])
        self.scales = nn.ParameterList([nn.Parameter(torch.ones((), device=device)) for _ in range(heads)])
        self.rank, self.heads = rank, heads

    def forward(self, x):
        projected = x.float() @ self.right
        pieces = [self.scales[i] * (projected[..., i*self.rank:(i+1)*self.rank] @ core.T)
                  for i, core in enumerate(self.cores)]
        return torch.cat(pieces, dim=-1) @ self.left.T

    @torch.no_grad()
    def state(self):
        return torch.stack([s * h for s, h in zip(self.scales, self.cores)]).float().cpu().clone()

    @torch.no_grad()
    def load(self, state, selected: Sequence[int] = ()):
        if state.shape != (self.heads, self.rank, self.rank) or not torch.isfinite(state).all():
            raise ValueError("invalid RAVAN product state")
        selected = set(selected)
        if not selected.issubset(range(self.heads)):
            raise ValueError("invalid selected head")
        for i, (core, scale) in enumerate(zip(self.cores, self.scales)):
            core.copy_(state[i])
            scale.fill_(1)
            core.requires_grad_(i in selected)
            scale.requires_grad_(i in selected)
            core.grad = scale.grad = None


class RavanAdapter:
    """Attach zero-initialized heads to the same PEFT target layers as v3.

    Standard LoRA branches must be zero and are frozen, never trained or merged.
    Hooks run during checkpoint recomputation as well as the original forward.
    """
    def __init__(self, model, *, client_ranks: Sequence[int], heads: int, seed: int):
        counts = head_budget(client_ranks, heads)
        self.layers, self.handles, self.budgets = {}, [], {}
        modules = named_peft_lora_modules(model)
        specs = []
        for offset, (name, module) in enumerate(modules.items()):
            a, b = module.lora_A["default"].weight, module.lora_B["default"].weight
            if torch.count_nonzero(b).item():
                raise ValueError("RAVAN must start from a zero standard LoRA branch")
            if hasattr(module, "ravan_heads"):
                raise ValueError("RAVAN already installed")
            rank = budget_rank(a.shape[1], b.shape[0], heads=heads,
                               lora_rank=min(client_ranks), active_heads=min(counts))
            specs.append((name, module, rank, offset, a.shape[1], b.shape[0], a.device))
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for name, module, rank, offset, inputs, outputs, device in specs:
            layer = RavanHeads(inputs, outputs, heads=heads, rank=rank, seed=seed + offset, device=device)
            module.add_module("ravan_heads", layer)
            self.layers[name] = layer
            self.handles.append(module.register_forward_hook(
                lambda mod, args, result: result + mod.ravan_heads(args[0]).to(result.dtype)))
            self.budgets[name] = {
                "head_rank": rank, "heads": heads, "effective_rank_bound": heads * rank,
                "client_trainable_parameters": [k * (rank * rank + 1) for k in counts],
                "reference_lora_parameters": [r * (inputs + outputs) for r in client_ranks],
                "client_upload_bytes_fp32": [4 * k * rank * rank for k in counts],
                "frozen_basis_parameters": (inputs + outputs) * heads * rank,
            }
        self.load(self.state())

    def state(self):
        return {name: layer.state() for name, layer in self.layers.items()}

    def load(self, state: Mapping[str, torch.Tensor], selected=()):
        if set(state) != set(self.layers):
            raise ValueError("RAVAN layer mismatch")
        for name, layer in self.layers.items():
            layer.load(state[name], selected)

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def aggregate_products(states: Sequence[torch.Tensor], selections: Sequence[Sequence[int]],
                       current: torch.Tensor) -> torch.Tensor:
    """Paper Eq. 8: mean of sH for participants in each head; retain unused heads."""
    if len(states) != len(selections):
        raise ValueError("states/selections mismatch")
    if not torch.isfinite(current).all():
        raise ValueError("nonfinite current state")
    output = current.clone()
    for state, selection in zip(states, selections):
        if state.shape != current.shape or not torch.isfinite(state).all():
            raise ValueError("invalid client product state")
        if len(set(selection)) != len(selection) or not set(selection).issubset(range(len(current))):
            raise ValueError("invalid selected heads")
    for head in range(len(current)):
        participating = [state[head] for state, selected in zip(states, selections) if head in selected]
        if participating:
            output[head] = torch.stack(participating).mean(0)
    return output


def async_interpolate(current, returned, selected, *, weight: float):
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("weight must be in [0, 1]")
    if set(current) != set(returned):
        raise ValueError("RAVAN layer mismatch")
    output = {}
    for name, state in current.items():
        target = aggregate_products([returned[name]], [selected], state)
        output[name] = state + weight * (target - state)
        if not torch.isfinite(output[name]).all():
            raise ValueError("nonfinite aggregated core")
    return output


def async_add_delta(current, returned, base, selected, *, weight: float):
    """Async adaptation: add selected client innovations without stale rollback."""
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("weight must be in [0, 1]")
    if set(current) != set(returned) or set(current) != set(base):
        raise ValueError("RAVAN layer mismatch")
    output = {}
    for name, state in current.items():
        # Reuse Eq.8 validation and keep inactive heads exactly unchanged.
        client = aggregate_products([returned[name]], [selected], state)
        origin = aggregate_products([base[name]], [selected], state)
        output[name] = state + weight * (client - origin)
        if not torch.isfinite(output[name]).all():
            raise ValueError("nonfinite aggregated core")
    return output


def update_diagnostics(current, returned, base, updated, selected):
    """Norms in fixed orthonormal bases equal Frobenius norms of dense updates."""
    local_sq = drift_sq = step_sq = state_sq = 0.0
    for name, state in current.items():
        local_sq += float((returned[name][selected] - base[name][selected]).square().sum())
        drift_sq += float((base[name][selected] - state[selected]).square().sum())
        step_sq += float((updated[name] - state).square().sum())
        state_sq += float(updated[name].square().sum())
    return {"local_delta_norm": math.sqrt(local_sq), "stale_drift_norm": math.sqrt(drift_sq),
            "server_step_norm": math.sqrt(step_sq), "server_state_norm": math.sqrt(state_sq)}
