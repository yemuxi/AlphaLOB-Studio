"""LSTM Actor-Critic policy network for grammar-masked RPN expression generation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

__all__ = [
    "RPNPolicyNet",
]

_ILLEGAL_LOGIT: float = -1e9


class RPNPolicyNet(nn.Module):
    """PyTorch LSTM actor-critic network with strict `-1e9` illegal-action masking.

    A learned beginning-of-sequence (`<BOS>`) embedding is prepended to every
    token prefix so empty prefixes (`len == 0`) are processed uniformly without
    special-case branching.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        if vocab_size < 2:
            raise ValueError(f"vocab_size must be >= 2, got {vocab_size}.")
        if embed_dim < 1 or hidden_dim < 1:
            raise ValueError(f"embed_dim and hidden_dim must be >= 1, got {embed_dim}, {hidden_dim}.")

        self.vocab_size: int = int(vocab_size)
        self.embed_dim: int = int(embed_dim)
        self.hidden_dim: int = int(hidden_dim)
        self.bos_id: int = int(vocab_size)

        # +1 index reserved for learned <BOS> token at index `vocab_size`
        self.embedding = nn.Embedding(self.vocab_size + 1, self.embed_dim)
        self.lstm = nn.LSTM(self.embed_dim, self.hidden_dim, batch_first=True)
        self.policy_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, self.vocab_size),
        )
        self.value_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.1)
        for name, param in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
        for head, gain in ((self.policy_head, 0.01), (self.value_head, 1.0)):
            linears = [m for m in head if isinstance(m, nn.Linear)]
            for idx, lin in enumerate(linears):
                is_last = idx == len(linears) - 1
                nn.init.orthogonal_(lin.weight, gain=gain if is_last else float(np.sqrt(2.0)))
                nn.init.zeros_(lin.bias)

    def forward(
        self,
        token_ids: torch.Tensor | Sequence[int],
        valid_mask: torch.Tensor | np.ndarray,
        lengths: torch.Tensor | None = None,
    ) -> tuple[Categorical, torch.Tensor]:
        """Compute masked action distribution and state value estimate.

        Parameters
        ----------
        token_ids : torch.Tensor | Sequence[int]
            Either a 1D prefix `(L,)` (including `L == 0`) or a padded 2D batch `(B, L)`.
        valid_mask : torch.Tensor | np.ndarray
            Boolean legality mask of shape `(vocab_size,)` (for 1D input) or
            `(B, vocab_size)` (for 2D batch input).
        lengths : torch.Tensor | None, default None
            Optional 1D integer tensor of actual prefix lengths `(B,)` for padded
            2D batches. If omitted for a 2D batch, every row is assumed to have
            length `L`.

        Returns
        -------
        tuple[Categorical, torch.Tensor]
            `(dist, value)` where `dist` is a `Categorical` distribution with
            illegal actions masked to `-1e9`, and `value` is a scalar tensor
            (unbatched) or shape `(B,)` tensor (batched).
        """
        device = self.embedding.weight.device

        if not isinstance(token_ids, torch.Tensor):
            tok_t = torch.tensor(list(token_ids), dtype=torch.long, device=device)
        else:
            tok_t = token_ids.to(device=device, dtype=torch.long)

        unbatched = tok_t.ndim == 1
        if unbatched:
            tok_2d = tok_t.unsqueeze(0)  # (1, L)
            B, L = tok_2d.shape
            len_t = torch.full((1,), L, dtype=torch.long, device=device)
        elif tok_t.ndim == 2:
            tok_2d = tok_t
            B, L = tok_2d.shape
            if lengths is None:
                len_t = torch.full((B,), L, dtype=torch.long, device=device)
            else:
                len_t = lengths.to(device=device, dtype=torch.long)
        else:
            raise ValueError(f"Expected 1D or 2D token_ids, got shape {tuple(tok_t.shape)}.")

        if isinstance(valid_mask, np.ndarray):
            mask_t = torch.as_tensor(valid_mask, dtype=torch.bool, device=device)
        else:
            mask_t = valid_mask.to(device=device, dtype=torch.bool)

        if unbatched:
            if mask_t.ndim == 1:
                mask_2d = mask_t.unsqueeze(0)
            elif mask_t.ndim == 2 and mask_t.shape[0] == 1:
                mask_2d = mask_t
            else:
                raise ValueError(
                    f"Expected 1D mask of shape ({self.vocab_size},) for unbatched input, "
                    f"got {tuple(mask_t.shape)}."
                )
        else:
            if mask_t.ndim != 2 or mask_t.shape != (B, self.vocab_size):
                raise ValueError(
                    f"Expected mask of shape ({B}, {self.vocab_size}), got {tuple(mask_t.shape)}."
                )
            mask_2d = mask_t

        if not bool(mask_2d.any(dim=-1).all().item()):
            raise ValueError("valid_mask contains a row with no legal actions.")

        # Prepend learned <BOS> token so index `k` corresponds to state after `k` expression tokens
        bos = torch.full((B, 1), self.bos_id, dtype=torch.long, device=device)
        seq = torch.cat([bos, tok_2d], dim=1)  # (B, L + 1)

        emb = self.embedding(seq)  # (B, L + 1, embed_dim)
        out, _ = self.lstm(emb)  # (B, L + 1, hidden_dim)
        batch_idx = torch.arange(B, device=device)
        h_last = out[batch_idx, len_t]  # (B, hidden_dim)

        logits = self.policy_head(h_last)  # (B, vocab_size)
        masked_logits = logits.masked_fill(~mask_2d, _ILLEGAL_LOGIT)
        values = self.value_head(h_last).squeeze(-1)  # (B,)

        if unbatched:
            return Categorical(logits=masked_logits.squeeze(0)), values.squeeze(0)
        return Categorical(logits=masked_logits), values
