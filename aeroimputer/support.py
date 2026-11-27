"""Support geometry measured from the visible set, never from the target mask.

Distances run to the nearest *visible* step of the same variate inside the
window. A query next to natural-missing or excluded cells therefore measures to
the real anchors, and a variate with no anchor says so.
"""

from __future__ import annotations

import torch
from torch import Tensor

N_SUPPORT = 6


def window_neighbors(visible: Tensor) -> tuple[Tensor, Tensor]:
    """Nearest earlier and later visible step inside each window, -1 where absent.

    ``visible`` is [B, T, V]; the scan runs along T and never crosses a window.
    """
    steps = visible.shape[1]
    index = torch.arange(steps, device=visible.device).view(1, steps, 1).expand_as(visible)
    previous = torch.cummax(torch.where(visible, index, torch.full_like(index, -1)), dim=1).values
    later = torch.where(visible, index, torch.full_like(index, steps + 10))
    following = torch.flip(torch.cummin(torch.flip(later, [1]), dim=1).values, [1])
    following = torch.where(following >= steps, torch.full_like(following, -1), following)
    return previous, following


def support_features(observed: Tensor, query: Tensor) -> Tensor:
    """[B, T, V, 6]: log distance to the previous / next visible step, whether each
    exists, log span between the two anchors (all zero outside ``query``), and the
    visible fraction of the column (every cell).
    """
    observed, query = observed.bool(), query.bool()
    if observed.shape != query.shape or (observed & query).any():
        raise ValueError("observed and query must be disjoint masks of one shape")
    previous, following = window_neighbors(observed)
    steps = observed.shape[1]
    index = torch.arange(steps, device=observed.device).view(1, steps, 1)
    has_previous, has_following = previous >= 0, following >= 0
    both = has_previous & has_following
    to_previous = (index - previous).clamp(min=0).to(torch.float32) * has_previous
    to_following = (following - index).clamp(min=0).to(torch.float32) * has_following
    span = (following - previous).clamp(min=0).to(torch.float32) * both
    local = torch.stack(
        [
            torch.log1p(to_previous),
            torch.log1p(to_following),
            has_previous.to(torch.float32),
            has_following.to(torch.float32),
            torch.log1p(span),
        ],
        dim=-1,
    ) * query.unsqueeze(-1)
    ratio = observed.to(torch.float32).mean(dim=1, keepdim=True).expand_as(observed)
    return torch.cat([local, ratio.unsqueeze(-1)], dim=-1)
