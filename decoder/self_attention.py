import math
import torch

_COMPILED_FLEX_ATTENTION = None


def _get_flex_attention(device_type):
    global _COMPILED_FLEX_ATTENTION
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch flex_attention requires torch.nn.attention.flex_attention (PyTorch >= 2.5)"
        ) from exc
    if device_type == "cuda" and not torch.compiler.is_compiling():
        if _COMPILED_FLEX_ATTENTION is None:
            _COMPILED_FLEX_ATTENTION = torch.compile(flex_attention, dynamic=True)
        return _COMPILED_FLEX_ATTENTION, create_block_mask
    return flex_attention, create_block_mask

class SelfAttentionV1(torch.nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.d_out = d_out
        self.W_query = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
        self.W_key = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
        self.W_value = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
    
    def forward(self, x):
        keys = x @ self.W_key
        queries = x @ self.W_query
        values = x @ self.W_value

        attn_scores = queries @ keys.T
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        context_vec = attn_weights @ values
        return context_vec
    

class SelfAttentionV2(torch.nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.d_out = d_out
        self.W_query = torch.nn.Linear(d_in, d_out, bias='qkv_bias')
        self.W_key = torch.nn.Linear(d_in, d_out, bias='qkv_bias')
        self.W_value = torch.nn.Linear(d_in, d_out, bias='qkv_bias')
    
    def forward(self, x):
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(-2, -1)
        attn_weights = torch.softmax(attn_scores / attn_scores.shape[-1]**.5, dim=-1)
        context_vec = attn_weights @ values

        return context_vec
    

class CausalSelfAttention(torch.nn.Module):
    def __init__(self, d_in, d_out, context_len, dropout):
        super().__init__()
        torch.manual_seed(123)
        self.d_out = d_out
        self.W_query = torch.nn.Linear(d_in, d_out, bias=False)
        self.W_key = torch.nn.Linear(d_in, d_out, bias=False)
        self.W_value = torch.nn.Linear(d_in, d_out, bias=False)
        self.dropout = torch.nn.Dropout(dropout)
        self.register_buffer(
            'mask',
            torch.tril(torch.ones(context_len, context_len), diagonal=0)
        )

    def forward(self, x):
        
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(1, 2)
        masked = attn_scores.masked_fill_(~self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)
        attn_weights = torch.softmax(masked / keys.shape[-1]**.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = attn_weights @ values
        return context_vec


class MultiHeadedAttentionWrapper(torch.nn.Module):
    def __init__(self, d_in, d_out, context_len, dropout, num_heads):
        super().__init__()
        self.heads = [CausalSelfAttention(d_in, d_out, context_len, dropout) for _ in range(num_heads)]
    
    def forward(self, x):
        return torch.cat([head(x) for head in self.heads], dim=-1)


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class RotaryEmbedding(torch.nn.Module):
    """Precomputed NeoX-style rotary position embeddings for (B, T, H, D) tensors."""

    def __init__(self, head_dim, context_len, theta=10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires an even head_dim, got {head_dim}")
        if isinstance(theta, bool) or not isinstance(theta, (int, float)) or not math.isfinite(theta) or theta <= 0:
            raise ValueError(f"rope_theta must be a positive finite number, got {theta!r}")
        inv_freq = 1.0 / (float(theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(context_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, queries, keys, position_ids=None):
        num_tokens = queries.size(1)
        if position_ids is None:
            cos = self.cos_cached[:num_tokens].unsqueeze(0).unsqueeze(2)
            sin = self.sin_cached[:num_tokens].unsqueeze(0).unsqueeze(2)
        elif position_ids.ndim == 1:
            cos = self.cos_cached[position_ids].unsqueeze(0).unsqueeze(2)
            sin = self.sin_cached[position_ids].unsqueeze(0).unsqueeze(2)
        elif position_ids.ndim == 2:
            cos = self.cos_cached[position_ids].unsqueeze(2)
            sin = self.sin_cached[position_ids].unsqueeze(2)
        else:
            raise ValueError("position_ids must be 1D or 2D")
        work_dtype = torch.float32 if queries.dtype in (torch.float16, torch.bfloat16) else queries.dtype
        cos = cos.to(work_dtype)
        sin = sin.to(work_dtype)
        q_work = queries.to(work_dtype)
        k_work = keys.to(work_dtype)
        q_rot = (q_work * cos + _rotate_half(q_work) * sin).to(queries.dtype)
        k_rot = (k_work * cos + _rotate_half(k_work) * sin).to(keys.dtype)
        return q_rot, k_rot


class MultiHeadedAttention(torch.nn.Module):
    def __init__(self, d_in, d_out, context_len, dropout, num_heads, qkv_bias=False,
                 attention_backend="sdpa", flash_attn_func=None, flash_attn_varlen_func=None,
                 use_rope=False, rope_theta=10000.0):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        if attention_backend not in ("sdpa", "fa4", "flex"):
            raise ValueError("attention_backend must be 'sdpa', 'fa4', or 'flex'")
        if attention_backend == "fa4" and not (callable(flash_attn_func) or callable(flash_attn_varlen_func)):
            raise ValueError("Pass flash_attn_func or flash_attn_varlen_func for the fa4 backend")
        self.attention_backend = attention_backend
        self.flash_attn_func = flash_attn_func
        self.flash_attn_varlen_func = flash_attn_varlen_func
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = torch.nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = torch.nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = torch.nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = torch.nn.Linear(d_out, d_out)
        self.dropout = torch.nn.Dropout(dropout)
        self.rotary_emb = RotaryEmbedding(self.head_dim, context_len, theta=rope_theta) if use_rope else None
        self.register_buffer(
            'mask',
            torch.tril(torch.ones(context_len, context_len), diagonal=0)
        )
    
    def forward(self, x, attention_mask=None, document_ids=None, seq_meta=None, position_ids=None):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        if num_tokens > self.mask.size(0):
            raise ValueError("Input sequence exceeds the attention context length")
        if self.rotary_emb is not None:
            rope_pos = seq_meta.position_ids if seq_meta is not None else position_ids
            if rope_pos is not None:
                rope_pos = rope_pos.to(x.device)
            queries, keys = self.rotary_emb(queries, keys, position_ids=rope_pos)
        if seq_meta is not None:
            valid_keys = seq_meta.attention_mask
            document_ids = seq_meta.document_ids
        else:
            valid_keys = None
            if attention_mask is not None:
                if attention_mask.shape != (b, num_tokens):
                    raise ValueError("attention_mask must have shape [batch, tokens]")
                valid_keys = attention_mask.to(device=x.device, dtype=torch.bool)
            if document_ids is not None:
                if document_ids.shape != (b, num_tokens):
                    raise ValueError("document_ids must have shape [batch, tokens]")
                document_ids = document_ids.to(x.device)
        dropout_p = self.dropout.p if self.training else 0.0
        if self.attention_backend == "fa4":
            if queries.device.type != "cuda" or queries.dtype not in (torch.float16, torch.bfloat16):
                raise ValueError("FA4 requires CUDA and FP16/BF16 queries; use BF16 autocast")
            context_vec = self._fa4_attention(
                queries, keys, values, valid_keys, dropout_p, document_ids, seq_meta=seq_meta
            )
        elif self.attention_backend == "flex":
            context_vec = self._flex_attention(
                queries, keys, values, valid_keys, document_ids, seq_meta=seq_meta
            )
        else:
            allowed = None
            if valid_keys is not None or document_ids is not None:
                causal = self.mask[:num_tokens, :num_tokens].bool()
                allowed = causal[None, None, :, :]
                if valid_keys is not None:
                    allowed = allowed & valid_keys[:, None, None, :]
                    if document_ids is not None:
                        allowed = allowed & valid_keys[:, None, :, None]
                if document_ids is not None:
                    allowed = allowed & (document_ids[:, None, :, None] == document_ids[:, None, None, :])
            context_vec = torch.nn.functional.scaled_dot_product_attention(
                queries.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2),
                attn_mask=allowed,
                is_causal=allowed is None,
                dropout_p=dropout_p,
            ).transpose(1, 2)

        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)
        return context_vec

    def _fa4_attention(self, queries, keys, values, valid_keys, dropout_p, document_ids=None, seq_meta=None):
        if document_ids is not None:
            # Fast path: single batched varlen FA4 call using hoisted cu_seqlens.
            if callable(self.flash_attn_varlen_func):
                if seq_meta is None or seq_meta.cu_seqlens is None:
                    from .packed_metadata import build_packed_metadata
                    seq_meta = build_packed_metadata(
                        queries[:, :, 0, 0], attention_mask=valid_keys, document_ids=document_ids,
                    )
                bsz, num_tokens, n_heads, head_dim = queries.shape
                q_flat = queries.contiguous().view(bsz * num_tokens, n_heads, head_dim)
                k_flat = keys.contiguous().view(bsz * num_tokens, n_heads, head_dim)
                v_flat = values.contiguous().view(bsz * num_tokens, n_heads, head_dim)
                if seq_meta.valid_indices is not None:
                    idx = seq_meta.valid_indices
                    q_in = q_flat.index_select(0, idx)
                    k_in = k_flat.index_select(0, idx)
                    v_in = v_flat.index_select(0, idx)
                else:
                    q_in, k_in, v_in = q_flat, k_flat, v_flat
                kwargs = {}
                if dropout_p > 0:
                    kwargs["dropout_seed"] = torch.randint(
                        0, torch.iinfo(torch.int64).max, (1,),
                        dtype=torch.int64, device="cpu",
                    ).item()
                out_flat, _ = self.flash_attn_varlen_func(
                    q_in, k_in, v_in,
                    cu_seqlens_q=seq_meta.cu_seqlens,
                    cu_seqlens_k=seq_meta.cu_seqlens,
                    max_seqlen_q=seq_meta.max_seqlen,
                    max_seqlen_k=seq_meta.max_seqlen,
                    causal=True,
                    dropout_p=dropout_p,
                    **kwargs,
                )
                if seq_meta.valid_indices is not None:
                    out = torch.zeros_like(q_flat)
                    out.index_copy_(0, seq_meta.valid_indices, out_flat)
                    return out.view(bsz, num_tokens, n_heads, head_dim)
                return out_flat.view(bsz, num_tokens, n_heads, head_dim)

            # Legacy dense-only fallback when no varlen kernel is provided.
            outputs = []
            for row in range(queries.size(0)):
                valid = (valid_keys[row] if valid_keys is not None else
                         torch.ones(queries.size(1), dtype=torch.bool, device=queries.device))
                if not valid[0] or ((~valid[:-1]) & valid[1:]).any():
                    raise ValueError("FA4 supports only nonempty, right-padded masks here")
                length = int(valid.sum())
                ids = document_ids[row, :length]
                boundaries = [0] + (torch.nonzero(ids[1:] != ids[:-1]).flatten() + 1).tolist() + [length]
                pieces = [self._fa4_attention(
                    queries[row:row+1, start:end], keys[row:row+1, start:end],
                    values[row:row+1, start:end], None, dropout_p)
                    for start, end in zip(boundaries, boundaries[1:])]
                pieces.append(queries[row:row+1, length:] * 0)
                outputs.append(torch.cat(pieces, dim=1))
            return torch.cat(outputs, dim=0)
        # Dense causal attention is equivalent at valid positions for right padding.
        # Padded query outputs are discarded through labels=-100 in the loss.
        if valid_keys is not None:
            right_padded = valid_keys[:, 0].all() & ~(~valid_keys[:, :-1] & valid_keys[:, 1:]).any()
            if not right_padded:
                raise ValueError("FA4 supports only nonempty, right-padded masks here")
        kwargs = {}
        if dropout_p > 0:
            # Some SM120 builds generate seeds with an overflowing high=2**63.
            # Supply a fresh representable seed, also reproducible via manual_seed.
            kwargs["dropout_seed"] = torch.randint(
                0, torch.iinfo(torch.int64).max, (1,),
                dtype=torch.int64, device="cpu",
            ).item()
        output, _ = self.flash_attn_func(
            queries.contiguous(), keys.contiguous(), values.contiguous(),
            causal=True, dropout_p=dropout_p, **kwargs,
        )
        return output

    def _flex_attention(self, queries, keys, values, valid_keys, document_ids=None, seq_meta=None):
        flex_fn, create_block_mask = _get_flex_attention(queries.device.type)
        bsz, num_tokens, _, _ = queries.shape
        block_mask = seq_meta.block_mask if seq_meta is not None else None
        if block_mask is None:
            if document_ids is not None:
                effective_doc_ids = (
                    document_ids.masked_fill(~valid_keys, -1)
                    if valid_keys is not None else document_ids
                )

                def doc_causal(b, h, q_idx, kv_idx):
                    return (q_idx >= kv_idx) & (effective_doc_ids[b, q_idx] == effective_doc_ids[b, kv_idx])

                block_mask = create_block_mask(
                    doc_causal, B=bsz, H=None, Q_LEN=num_tokens, KV_LEN=num_tokens,
                    device=queries.device,
                )
            else:
                if valid_keys is not None:
                    right_padded = valid_keys[:, 0].all() & ~(~valid_keys[:, :-1] & valid_keys[:, 1:]).any()
                    if not right_padded:
                        raise ValueError("FlexAttention supports only nonempty, right-padded masks here")

                def causal_only(b, h, q_idx, kv_idx):
                    return q_idx >= kv_idx

                block_mask = create_block_mask(
                    causal_only, B=None, H=None, Q_LEN=num_tokens, KV_LEN=num_tokens,
                    device=queries.device,
                )
            if seq_meta is not None:
                seq_meta.block_mask = block_mask
        out = flex_fn(
            queries.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2),
            block_mask=block_mask,
        ).transpose(1, 2)
        if valid_keys is not None and document_ids is not None and (
            seq_meta is None or seq_meta.valid_indices is not None
        ):
            out = out.masked_fill(~valid_keys[:, :, None, None], 0)
        return out
