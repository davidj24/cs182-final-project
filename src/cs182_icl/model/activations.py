"""Residual-stream activations of PushGPT, for probing (final-report probe of the cube estimate).

No forward hooks: the function repeats PushGPT.forward step by step and keeps the residual stream
after the input embedding (layer 0) and after each block (layers 1..n_layer). Layer n_layer is what
ln_f and the linear head read, so head(ln_f(acts[:, -1])) equals model(tokens) (tested).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from cs182_icl.model.gpt2 import PushGPT


@torch.no_grad()
def residual_stream(model: PushGPT, tokens: torch.Tensor, positions: Sequence[int] | None = None) -> torch.Tensor:
    """tokens (B, L, dim) -> activations (n_layer + 1, B, P, n_embd), float32.

    positions: token positions to keep (default: all L). Layer 0 is the embedding (input projection
    plus position embedding), layer i the output of block i. By causality the activation at position t
    depends only on tokens 0..t.
    """
    t = tokens.shape[1]
    pos = list(range(t)) if positions is None else list(positions)
    x = model.inp(tokens) + model.pos(torch.arange(t, device=tokens.device))
    out = [x[:, pos]]
    for blk in model.blocks:
        x = blk(x)
        out.append(x[:, pos])
    return torch.stack(out).float()
