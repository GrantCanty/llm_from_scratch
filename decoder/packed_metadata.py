"""Shared packed-sequence metadata built once per forward pass.

Used by varlen FlashAttention (cu_seqlens/max_seqlen), Flash Linear Attention
(cu_seqlens), SDPA/FlexAttention (document_ids/attention_mask), and sparse
attention layers without recomputing boundaries inside every transformer block.
"""
from dataclasses import dataclass
from typing import Any, Optional

import torch


@dataclass
class PackedMetadata:
    """Per-batch sequence layout reused across every mixer layer in a forward pass."""
    position_ids: torch.Tensor
    attention_mask: Optional[torch.Tensor] = None
    document_ids: Optional[torch.Tensor] = None
    cu_seqlens: Optional[torch.Tensor] = None
    max_seqlen: Optional[int] = None
    valid_indices: Optional[torch.Tensor] = None
    num_valid_tokens: Optional[int] = None
    block_mask: Optional[Any] = None


def build_packed_metadata(
    in_idx: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    document_ids: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.Tensor] = None,
) -> PackedMetadata:
    """Validate masks/document_ids once and build cu_seqlens + position_ids."""
    bsz, seq_len = in_idx.shape
    device = in_idx.device

    if attention_mask is not None:
        if attention_mask.shape != in_idx.shape:
            raise ValueError("attention_mask must have the same shape as input IDs")
        attention_mask = attention_mask.to(device=device, dtype=torch.bool)
        if not attention_mask[:, 0].all():
            raise ValueError("Use nonempty, right-padded sequences")

    cu_seqlens = None
    max_seqlen = None
    valid_indices = None
    num_valid_tokens = bsz * seq_len

    if document_ids is not None:
        document_ids = document_ids.to(device)
        if document_ids.shape != in_idx.shape:
            raise ValueError("document_ids must have the same shape as input IDs")
        valid = attention_mask if attention_mask is not None else torch.ones_like(in_idx, dtype=torch.bool)
        if (document_ids[valid] < 0).any() or ((document_ids[:, 1:] < document_ids[:, :-1]) & valid[:, 1:]).any():
            raise ValueError("Valid document_ids must be nonnegative and nondecreasing")
        if attention_mask is not None and ((~attention_mask[:, :-1]) & attention_mask[:, 1:]).any():
            raise ValueError("Use nonempty, right-padded sequences")

        offsets = torch.arange(seq_len, device=device).expand_as(in_idx)
        starts = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
        starts[:, 1:] = document_ids[:, 1:] != document_ids[:, :-1]
        expected_pos = offsets - torch.where(starts, offsets, 0).cummax(1).values
        expected_pos = expected_pos.masked_fill(~valid, 0)
        if position_ids is not None and not torch.equal(position_ids.to(device), expected_pos):
            raise ValueError("position_ids must reset at each visible document segment")
        position_ids = expected_pos

        # Compute cumulative segment lengths across all valid tokens in one vectorized pass.
        if attention_mask is None:
            flat_starts = starts.flatten()
            start_positions = torch.nonzero(flat_starts, as_tuple=False).flatten()
            total = bsz * seq_len
            cu_seqlens = torch.cat([
                start_positions,
                torch.tensor([total], device=device, dtype=start_positions.dtype),
            ]).to(torch.int32)
            num_valid_tokens = total
            valid_indices = None
        else:
            flat_valid = valid.flatten()
            valid_indices = torch.nonzero(flat_valid, as_tuple=False).flatten()
            num_valid_tokens = int(valid_indices.numel())
            if num_valid_tokens == bsz * seq_len:
                flat_starts = starts.flatten()
                start_positions = torch.nonzero(flat_starts, as_tuple=False).flatten()
                cu_seqlens = torch.cat([
                    start_positions,
                    torch.tensor([num_valid_tokens], device=device, dtype=start_positions.dtype),
                ]).to(torch.int32)
                valid_indices = None
            else:
                valid_starts = (starts & valid).flatten()[valid_indices]
                start_positions = torch.nonzero(valid_starts, as_tuple=False).flatten()
                cu_seqlens = torch.cat([
                    start_positions,
                    torch.tensor([num_valid_tokens], device=device, dtype=start_positions.dtype),
                ]).to(torch.int32)

        if cu_seqlens.numel() >= 2:
            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
        else:
            max_seqlen = 0
    elif position_ids is None:
        position_ids = torch.arange(seq_len, device=device)
    else:
        position_ids = position_ids.to(device)

    return PackedMetadata(
        position_ids=position_ids,
        attention_mask=attention_mask,
        document_ids=document_ids,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        valid_indices=valid_indices,
        num_valid_tokens=num_valid_tokens,
    )
