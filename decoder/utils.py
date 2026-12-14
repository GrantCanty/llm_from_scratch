from contextlib import nullcontext

import torch
import torch.nn.functional as F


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


def calc_loss_batch(input_batch, target_batch, model, device, attention_mask=None, return_logits=False, document_ids=None, position_ids=None):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    
    kwargs = {name: value.to(device) for name, value in
              (("attention_mask", attention_mask), ("document_ids", document_ids),
               ("position_ids", position_ids)) if value is not None}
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
        positions = position_ids.to(device)
        counts = torch.zeros(model.pos_emb.num_embeddings, dtype=torch.long, device=device)
        loss_sums = torch.zeros(model.pos_emb.num_embeddings, device=device)
        counts.scatter_add_(0, positions.flatten(), valid.long().flatten())
        loss_sums.scatter_add_(0, positions.flatten(), token_losses.flatten())
    loss = token_losses.sum() / valid.sum().clamp_min(1)

    if return_logits:
        return (loss, loss_sums, counts, logits)
    
    return loss

def calc_loss_loader(data_loader, model, device, num_batches=None):
    metrics = calc_metrics_loader(data_loader, model, device, num_batches)
    
    tmp = {}
    tmp['loss'] = metrics['loss']
    tmp['loss_by_pos'] = metrics['loss_by_pos']

    return tmp


@torch.no_grad()
def calc_metrics_loader(data_loader, model, device, num_batches=None):
    """Calculate token-weighted loss and accuracy; caller selects eval mode."""
    total_loss, total_correct, total_tokens = 0.0, 0, 0
    context_length = model.pos_emb.num_embeddings

    pos_loss_sums = torch.zeros(context_length, device=device)
    pos_counts = torch.zeros(context_length, dtype=torch.long, device=device)
    
    for i, batch in enumerate(data_loader):
        if num_batches is not None and i >= num_batches:
            break
        input_batch, target_batch, attention_mask, document_ids, position_ids = unpack_batch(batch)
        targets = target_batch.to(device)
        valid = targets != -100
        count = valid.sum().item()
        if count == 0:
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
