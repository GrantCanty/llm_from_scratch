from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


_CE_CHUNK_SIZE = 4096
_LIGER_CE_CACHE = None


def _get_liger_fused_ce():
    """Return a cached LigerFusedLinearCrossEntropyLoss instance on CUDA if installed."""
    global _LIGER_CE_CACHE
    if _LIGER_CE_CACHE is not None:
        return _LIGER_CE_CACHE or None
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
        _LIGER_CE_CACHE = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="mean")
    except Exception:
        _LIGER_CE_CACHE = False
    return _LIGER_CE_CACHE or None


def autocast_context(device):
    """Enable bfloat16 mixed precision on CUDA devices that support it."""
    target = torch.device(device)
    if target.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def unpack_batch(batch):
    """Accept notebook dictionaries and existing (inputs, targets) loaders."""
    if isinstance(batch, dict):
        return batch["input_ids"], batch["labels"], batch.get("attention_mask"), batch.get("document_ids"), batch.get("position_ids")
    input_batch, target_batch = batch
    return input_batch, target_batch, None, None, None


def _to_device(tensor, device):
    """Transfer CPU tensors to CUDA via pinned memory with non_blocking=True."""
    target = torch.device(device)
    if target.type == "cuda" and tensor.device.type == "cpu":
        if not tensor.is_pinned():
            tensor = tensor.pin_memory()
        return tensor.to(target, non_blocking=True)
    return tensor.to(target)


def _chunked_cross_entropy(hidden, targets, out_head, device, chunk_size=_CE_CHUNK_SIZE):
    """Compute mean token cross-entropy in chunks without materializing full [B*T, V] logits."""
    flat_hidden = hidden.reshape(-1, hidden.size(-1))
    flat_targets = targets.reshape(-1)
    valid_count = (flat_targets != -100).sum().clamp_min(1)
    total_loss_sum = torch.zeros((), dtype=torch.float32, device=device)

    def _chunk_loss_sum(h_chunk, t_chunk):
        with autocast_context(device):
            chunk_logits = out_head(h_chunk)
        return F.cross_entropy(chunk_logits.float(), t_chunk, ignore_index=-100, reduction="sum")

    for start in range(0, flat_hidden.size(0), chunk_size):
        h_chunk = flat_hidden[start:start + chunk_size]
        t_chunk = flat_targets[start:start + chunk_size]
        if torch.is_grad_enabled() and h_chunk.requires_grad:
            total_loss_sum = total_loss_sum + checkpoint(
                _chunk_loss_sum, h_chunk, t_chunk, use_reentrant=False
            )
        else:
            total_loss_sum = total_loss_sum + _chunk_loss_sum(h_chunk, t_chunk)

    return total_loss_sum / valid_count


def calc_loss_batch(input_batch, target_batch, model, device, attention_mask=None, return_logits=False, document_ids=None, position_ids=None, ce_chunk_size=_CE_CHUNK_SIZE):
    input_batch, target_batch = _to_device(input_batch, device), _to_device(target_batch, device)
    
    kwargs = {name: _to_device(value, device) for name, value in
              (("attention_mask", attention_mask), ("document_ids", document_ids),
               ("position_ids", position_ids)) if value is not None}

    if (not return_logits and ce_chunk_size is not None
            and hasattr(model, "out_head") and hasattr(model, "_forward")):
        if ce_chunk_size == "fused":
            liger_ce = _get_liger_fused_ce() if torch.device(device).type == "cuda" else None
            if liger_ce is not None:
                with autocast_context(device):
                    hidden = model(input_batch, return_hidden=True, **kwargs)
                    flat_hidden = hidden.reshape(-1, hidden.size(-1))
                    weight = model.out_head.weight.to(flat_hidden.dtype)
                    bias = model.out_head.bias.to(flat_hidden.dtype) if model.out_head.bias is not None else None
                    return liger_ce(weight, flat_hidden, target_batch.reshape(-1), bias=bias)
            # Fallback to chunked CE when liger-kernel or CUDA is unavailable.
            effective_chunk = _CE_CHUNK_SIZE
        else:
            effective_chunk = ce_chunk_size
        if effective_chunk > 0 and target_batch.numel() > effective_chunk:
            with autocast_context(device):
                hidden = model(input_batch, return_hidden=True, **kwargs)
            return _chunked_cross_entropy(hidden, target_batch, model.out_head, device, chunk_size=effective_chunk)

    with autocast_context(device):
        logits = model(input_batch, **kwargs)

    targets = target_batch
    token_losses = F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)),  # [8 * 256, 50257]
        targets.reshape(-1),                # [8 * 256]
        ignore_index=-100,
        reduction="none",
    ).reshape_as(targets)
    valid = targets != -100
    counts = valid.sum(dim=0)
    loss_sums = token_losses.masked_fill(~valid, 0).sum(dim=0)

    if position_ids is not None:
        positions = _to_device(position_ids, device)
        context_length = getattr(model, "context_length", None) or model.pos_emb.num_embeddings
        counts = torch.zeros(context_length, dtype=torch.long, device=device)
        loss_sums = torch.zeros(context_length, device=device)
        counts.scatter_add_(0, positions.flatten(), valid.long().flatten())
        loss_sums.scatter_add_(0, positions.flatten(), token_losses.flatten())
    loss = token_losses.sum() / valid.sum().clamp_min(1)

    if return_logits:
        return (loss, loss_sums, counts, logits)
    
    return loss

def calc_loss_loader(data_loader, model, device, num_batches=None, ce_chunk_size=_CE_CHUNK_SIZE):
    metrics = calc_metrics_loader(data_loader, model, device, num_batches, ce_chunk_size=ce_chunk_size)
    
    tmp = {}
    tmp['loss'] = metrics['loss']
    tmp['loss_by_pos'] = metrics['loss_by_pos']

    return tmp


@torch.no_grad()
def calc_metrics_loader(data_loader, model, device, num_batches=None, ce_chunk_size=_CE_CHUNK_SIZE):
    """Calculate token-weighted loss and accuracy; caller selects eval mode."""
    total_loss, total_correct, total_tokens = 0.0, 0, 0
    context_length = getattr(model, "context_length", None) or model.pos_emb.num_embeddings

    pos_loss_sums = torch.zeros(context_length, device=device)
    pos_counts = torch.zeros(context_length, dtype=torch.long, device=device)
    
    for i, batch in enumerate(data_loader):
        if num_batches is not None and i >= num_batches:
            break
        input_batch, target_batch, attention_mask, document_ids, position_ids = unpack_batch(batch)
        targets = _to_device(target_batch, device)
        valid = targets != -100
        count = valid.sum().item()
        if count == 0:
            continue
        eval_chunk = _CE_CHUNK_SIZE if ce_chunk_size == "fused" else ce_chunk_size
        if (eval_chunk is not None and eval_chunk > 0
                and hasattr(model, "out_head") and hasattr(model, "_forward")
                and targets.numel() > eval_chunk):
            kwargs = {name: _to_device(value, device) for name, value in
                      (("attention_mask", attention_mask), ("document_ids", document_ids),
                       ("position_ids", position_ids)) if value is not None}
            with autocast_context(device):
                hidden = model(_to_device(input_batch, device), return_hidden=True, **kwargs)
            flat_hidden = hidden.reshape(-1, hidden.size(-1))
            flat_targets = targets.reshape(-1)
            token_losses = torch.empty_like(flat_targets, dtype=torch.float32)
            preds_correct = 0
            for start in range(0, flat_hidden.size(0), eval_chunk):
                h_chunk = flat_hidden[start:start + eval_chunk]
                t_chunk = flat_targets[start:start + eval_chunk]
                with autocast_context(device):
                    c_logits = model.out_head(h_chunk)
                token_losses[start:start + eval_chunk] = F.cross_entropy(
                    c_logits.float(), t_chunk, ignore_index=-100, reduction="none"
                )
                preds_correct += ((c_logits.argmax(dim=-1) == t_chunk) & (t_chunk != -100)).sum().item()
            token_losses = token_losses.reshape_as(targets)
            loss_sums = token_losses.masked_fill(~valid, 0).sum(dim=0)
            counts_vec = valid.sum(dim=0)
            if position_ids is not None:
                positions = position_ids.to(device)
                counts_vec = torch.zeros(context_length, dtype=torch.long, device=device)
                loss_sums = torch.zeros(context_length, device=device)
                counts_vec.scatter_add_(0, positions.flatten(), valid.long().flatten())
                loss_sums.scatter_add_(0, positions.flatten(), token_losses.flatten())
            width = loss_sums.size(0)
            pos_loss_sums[:width] += loss_sums
            pos_counts[:width] += counts_vec
            total_loss += token_losses.sum().item()
            total_correct += preds_correct
            total_tokens += count
            continue
        loss, batch_pos_sums, batch_pos_counts, logits = calc_loss_batch(
            input_batch, targets, model, device, attention_mask, return_logits=True,
            document_ids=document_ids, position_ids=position_ids
        )
        width = batch_pos_sums.size(0)

        pos_loss_sums[:width] += batch_pos_sums
        pos_counts[:width] += batch_pos_counts

        total_loss += loss.item() * count
        total_correct += ((logits.argmax(dim=-1) == targets) & valid).sum().item()
        total_tokens += count
    
    mean_loss_by_pos = pos_loss_sums / pos_counts.clamp_min(1)
    
    # Positions with no observations have no meaningful average.
    mean_loss_by_pos[pos_counts == 0] = float("nan")
    return {
        "loss": total_loss / total_tokens if total_tokens else float('nan'),
        "loss_by_pos": mean_loss_by_pos,
        "position_counts": pos_counts,
        "scored_tokens": total_tokens,
        "accuracy": total_correct / total_tokens if total_tokens else float('nan'),
        "token_accuracy": total_correct / total_tokens if total_tokens else float('nan'),
    }

def generate_text_simple(model, idx, max_new_tokens, context_size, temperature=1.0, top_k=None, eos_id=None):
    start_idx_len = len(idx.squeeze(0))
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]
        if top_k is not None:
            top_logs, _ = torch.topk(logits, top_k)
            min_val = top_logs[:, -1]
            logits = torch.where(
                logits < min_val,
                torch.tensor(float('-inf')).to(logits.device),
                logits
            )
            
        if temperature > 0.0:
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            #dx = torch.cat((idx, idx_next), dim=-1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        if idx_next == eos_id:
            break
        idx = torch.cat((idx, idx_next), dim=1)
    #idx = idx.squeeze(0)[start_idx_len:].unsqueeze(0)
    idx = idx[:, start_idx_len:]
    return idx

def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor

def token_ids_to_text(tokens, tokenizer):
    flat = tokens.squeeze(0)
    return tokenizer.decode(flat.tolist())
