import torch
from . import transformer
from . import utils
from .optimizers import optimizer_group_metadata
from .checkpoint import (rng_state, loader_generator_state, loader_spec, replay_epoch, direct_epoch, cpu_snapshot, epoch_is_complete)
from .training_controls import AdaptiveGradientClipper, scored_microbatch_groups, validate_accumulation_steps
from .schedules import LearningRateSchedule
from .evaluation import evaluate_bpb
from .sampling import resumable_sampler, evaluation_view, commit_loader_position
from .streaming import streaming_loader
from .update_metrics import snapshot_parameters, measure_updates
import numpy as np
import math
import time
from numbers import Integral


class GPTModel(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attention_backend = cfg.get("attention_backend", "sdpa")
        self.context_length = cfg['context_length']
        self.pos_encoding = cfg.get("pos_encoding", "learned")
        if self.pos_encoding not in ("learned", "rope"):
            raise ValueError(f"Unsupported pos_encoding: {self.pos_encoding!r} (expected 'learned' or 'rope')")
        self.tok_emb = torch.nn.Embedding(cfg['vocab_size'], cfg['emb_dim'])
        self.pos_emb = (
            torch.nn.Embedding(cfg['context_length'], cfg['emb_dim'])
            if self.pos_encoding == "learned" else None
        )
        self.drop_emb = torch.nn.Dropout(0)
        self.trf_blocks = torch.nn.Sequential(
            *[transformer.TransformerBlock(cfg) for _ in range(cfg['n_layers'])])
        self.final_norm = build_norm(cfg)
        self.out_head = torch.nn.Linear(
            cfg['emb_dim'], cfg['vocab_size'], bias=False
        )
    
    def forward(self, in_idx, attention_mask=None, document_ids=None, position_ids=None, return_hidden=False):
        # Build packed metadata outside torch.compile so .item() calls never cause graph breaks.
        from .packed_metadata import build_packed_metadata
        seq_meta = build_packed_metadata(
            in_idx, attention_mask=attention_mask,
            document_ids=document_ids, position_ids=position_ids,
        )
        # Keep master parameters in FP32; autocast covers training, eval and generation.
        fn = self._compiled_forward if (self.training and getattr(self, "_compiled_forward", None) is not None) else self._forward
        if self.attention_backend == "fa4":
            if in_idx.device.type != "cuda":
                raise ValueError("The fa4 backend requires a CUDA device")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                return fn(in_idx, attention_mask, document_ids, position_ids, return_hidden=return_hidden, seq_meta=seq_meta)
        if self.attention_backend == "flex" and in_idx.device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                return fn(in_idx, attention_mask, document_ids, position_ids, return_hidden=return_hidden, seq_meta=seq_meta)
        return fn(in_idx, attention_mask, document_ids, position_ids, return_hidden=return_hidden, seq_meta=seq_meta)

    def _forward(self, in_idx, attention_mask=None, document_ids=None, position_ids=None, return_hidden=False, seq_meta=None):
        batch_size, seq_len = in_idx.shape
        if seq_len > self.context_length:
            raise ValueError("Input sequence exceeds the model context length")
        if seq_meta is None:
            from .packed_metadata import build_packed_metadata
            seq_meta = build_packed_metadata(
                in_idx, attention_mask=attention_mask,
                document_ids=document_ids, position_ids=position_ids,
            )
        x = self.tok_emb(in_idx)
        if self.pos_emb is not None:
            x = x + self.pos_emb(seq_meta.position_ids)
        x = self.drop_emb(x)
        for block in self.trf_blocks:
            x = block(x, attention_mask=seq_meta.attention_mask,
                      document_ids=seq_meta.document_ids, seq_meta=seq_meta)
        x = self.final_norm(x)
        if return_hidden:
            return x
        logits = self.out_head(x)
        return logits
    

class LayerNorm(torch.nn.LayerNorm):
    """Native LayerNorm with the baseline epsilon and legacy weight loading."""

    def __init__(self, emb_dim):
        super().__init__(emb_dim, eps=1e-8)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Earlier weight exports used scale/shift instead of weight/bias.
        for old, new in (("scale", "weight"), ("shift", "bias")):
            old_key, new_key = prefix + old, prefix + new
            if old_key in state_dict:
                if new_key not in state_dict:
                    state_dict[new_key] = state_dict[old_key]
                del state_dict[old_key]
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class RMSNorm(torch.nn.RMSNorm):
    """Native RMSNorm over the last embedding dimension."""

    def __init__(self, emb_dim, eps=1e-6):
        super().__init__(emb_dim, eps=eps)


def build_norm(cfg):
    """Construct the configured normalization layer for a block or final norm."""
    norm_type = cfg.get("norm_type", "layernorm")
    if norm_type == "layernorm":
        return LayerNorm(cfg["emb_dim"])
    if norm_type == "rmsnorm":
        return RMSNorm(cfg["emb_dim"], eps=cfg.get("norm_eps", 1e-6))
    raise ValueError(f"Unsupported norm_type: {norm_type!r} (expected 'layernorm' or 'rmsnorm')")


class GELU(torch.nn.GELU):
    """Native GELU using the baseline tanh approximation."""

    def __init__(self):
        super().__init__(approximate="tanh")


class FeedForward(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(cfg['emb_dim'], 4 * cfg['emb_dim']),
            GELU(),
            torch.nn.Linear(4 * cfg['emb_dim'], cfg['emb_dim'])
        )
    
    def forward(self, x):
        return self.layers(x)
    

def train_model_simple_function(model, train_loader, val_loader, optimizer, device, num_epochs, eval_iter,
                                *, warmup_steps=0, warmup_tokens=0, update_history=None, update_norm_interval=100,
                                accumulation_steps=1, adaptive_clip=False, clip_window=100,
                                clip_multiplier=3., clip_min_history=20, training_state=None,
                                resume_state=None, max_updates=None, max_tokens=None, lr_decay='constant',
                                decay_steps=0, decay_tokens=0, min_lr_ratio=.1,
                                lr_sustain_steps=0, lr_sustain_tokens=0,
                                eval_tokens=None, ce_chunk_size=4096, compile_model=False,
                                bpb_eval=None, on_evaluation=None, checkpoint_lr_milestones=False):
    """Linear warmup with optional cosine decay; existing result tuple is preserved.

    Warmup uses either optimizer updates or non-ignored targets. Each update uses
    the LR at its ending progress (first update: peak / warmup_steps, or
    peak * batch_scored_tokens / warmup_tokens). Empty-target batches do not
    advance the schedule. Accumulation uses the group's scored-token mean,
    flushing partial groups at epoch end. Clipping follows normalization, once
    across both optimizers. Fresh calls reset progress; resume_state restores it.
    """
    if not isinstance(checkpoint_lr_milestones, bool):
        raise ValueError('checkpoint_lr_milestones must be a boolean')
    if bpb_eval is not None:
        texts, tokenizer = bpb_eval
        bpb_eval = tuple(texts), tokenizer
    schedule = LearningRateSchedule(warmup_steps=warmup_steps, warmup_tokens=warmup_tokens,
                                    lr_decay=lr_decay, decay_steps=decay_steps,
                                    decay_tokens=decay_tokens, min_lr_ratio=min_lr_ratio,
                                    lr_sustain_steps=lr_sustain_steps, lr_sustain_tokens=lr_sustain_tokens)
    if (isinstance(update_norm_interval, bool) or
            not isinstance(update_norm_interval, Integral) or update_norm_interval < 0):
        raise ValueError("update_norm_interval must be a nonnegative integer")
    validate_accumulation_steps(accumulation_steps)
    clipper = AdaptiveGradientClipper(adaptive_clip, clip_window, clip_multiplier, clip_min_history)
    if max_updates is not None and (isinstance(max_updates, bool) or
            not isinstance(max_updates, Integral) or max_updates < 1):
        raise ValueError('max_updates must be a positive integer or None')
    if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, Integral) or max_tokens < 1):
        raise ValueError('max_tokens must be a positive integer or None')
    if eval_tokens is not None and (isinstance(eval_tokens, bool) or not isinstance(eval_tokens, Integral) or eval_tokens < 1):
        raise ValueError('eval_tokens must be a positive integer or None')
    if ce_chunk_size is not None and ce_chunk_size != 'fused' and (
            isinstance(ce_chunk_size, bool) or not isinstance(ce_chunk_size, Integral) or ce_chunk_size < 1):
        raise ValueError("ce_chunk_size must be 'fused', a positive integer, or None")
    if not isinstance(compile_model, bool):
        raise ValueError('compile_model must be a boolean')
    if training_state is None and (resumable_sampler(train_loader) is not None or streaming_loader(train_loader) is not None or on_evaluation is not None):
        training_state = {}
    prior = cpu_snapshot(resume_state) if resume_state is not None else None
    microbatches_seen = 0
    peak_lrs = [group['lr'] for group in optimizer.param_groups]
    train_losses, val_losses, val_perplexities, track_tokens_seen = [], [], [], []
    train_loss_by_pos_list, val_loss_by_pos_list = [], []
    val_accuracies = []
    peak_reserves = []
    tokens_seen, global_step = 0, -1
    cuda_device = torch.device(device) if torch.device(device).type == 'cuda' else None
    if (compile_model and cuda_device is not None
            and hasattr(model, '_forward')
            and getattr(model, 'attention_backend', None) != 'fa4'
            and getattr(model, '_compiled_forward', None) is None):
        model._compiled_forward = torch.compile(model._forward, dynamic=False)
    start_epoch = 0
    if prior is not None:
        if not prior.get('checkpoint_safe'):
            raise ValueError('Cannot resume an incomplete optimizer update')
        if (prior['warmup']['steps'], prior['warmup']['tokens']) != (warmup_steps, warmup_tokens):
            raise ValueError('Warmup configuration differs from checkpoint')
        saved_schedule = prior.get('lr_schedule')
        if ((saved_schedule is not None and not schedule.matches_state(saved_schedule)) or
                (saved_schedule is None and lr_decay != 'constant')):
            raise ValueError('Learning-rate schedule differs from checkpoint')
        clipper.load_state_dict(prior['adaptive_clipping'])
        microbatches_seen = prior['microbatches_seen']
        tokens_seen, global_step = prior['scored_tokens'], prior['updates'] - 1
        peak_lrs = prior['warmup']['peak_lrs']
        start_epoch = prior['epoch'] + int(prior['epoch_complete'])
        previous_results = prior.get('evaluation_results')
        if previous_results is not None:
            (train_losses, train_loss_by_pos_list, val_losses, val_loss_by_pos_list,
             val_perplexities, val_accuracies, track_tokens_seen, previous_peak) = cpu_snapshot(previous_results)
            if previous_peak is not None:
                peak_reserves.append(previous_peak)
    stop_update = global_step + 1 + max_updates if max_updates is not None else None
    stop_tokens = tokens_seen + max_tokens if max_tokens is not None else None
    if eval_tokens is not None:
        saved_next = prior.get('next_eval_tokens') if prior is not None else None
        if saved_next is not None and prior.get('eval_tokens') == eval_tokens:
            next_eval_tokens = saved_next
        else:
            next_eval_tokens = ((tokens_seen // eval_tokens) + 1) * eval_tokens
    else:
        next_eval_tokens = None

    def results():
        values = (train_losses, train_loss_by_pos_list, val_losses, val_loss_by_pos_list,
                  val_perplexities, val_accuracies, track_tokens_seen,
                  max((peak for peak in peak_reserves if peak is not None), default=None))
        if training_state is not None:
            training_state['evaluation_results'] = values
        return values

    if training_state is not None:
        training_state.update(status='running', checkpoint_safe=True, updates=global_step + 1,
                              scored_tokens=tokens_seen, microbatches_seen=microbatches_seen,
                              epoch=start_epoch, epoch_complete=False,
                              batches_consumed_epoch=(prior['batches_consumed_epoch']
                                  if prior and not prior['epoch_complete'] else 0),
                              warmup=dict(steps=warmup_steps, tokens=warmup_tokens,
                                          peak_lrs=peak_lrs),
                              lr_schedule=schedule.state_dict(),
                              adaptive_clipping=clipper.state_dict(),
                              loader_specs=dict(train=loader_spec(train_loader), val=loader_spec(val_loader)),
                              examples_consumed=prior.get('examples_consumed', 0) if prior else 0,
                              evaluation_history=cpu_snapshot(prior.get('evaluation_history', [])) if prior else [],
                              evaluation_count=(prior.get('evaluation_count', sum(
                                  'eval_batches' in row for row in prior.get('evaluation_history', []))) if prior else 0),
                              last_evaluated_update=prior.get('last_evaluated_update', -1) if prior else -1,
                              lr_checkpoint_updates=cpu_snapshot(prior.get('lr_checkpoint_updates', {})) if prior else {})
        results()

    last_observation = update_history[-1] if update_history else {}

    def run_evaluation(reasons=()):
        update = global_step + 1
        already_evaluated = (training_state is not None and
                             training_state.get('last_evaluated_update') == update)
        if not already_evaluated:
            with evaluation_view(train_loader), evaluation_view(val_loader):
                train_loss, train_loss_by_pos, val_loss, val_loss_by_pos, val_perplexity, val_accuracy = evaluate_model(model, train_loader, val_loader, device, eval_iter, ce_chunk_size=ce_chunk_size)
            val_bpb = None
            if bpb_eval is not None:
                texts, tokenizer = bpb_eval
                val_bpb = evaluate_bpb(model, texts, tokenizer)
                if update_history is not None:
                    update_history[-1]['val_bpb'] = val_bpb
                print(f'val_bpb: {val_bpb:.4f}')

            train_losses.append(train_loss)
            val_losses.append(val_loss)
            val_perplexities.append(val_perplexity)
            val_accuracies.append(val_accuracy)

            track_tokens_seen.append(tokens_seen)

            train_loss_by_pos_list.append(train_loss_by_pos.detach().cpu())

            val_loss_by_pos_list.append(val_loss_by_pos.detach().cpu())

            if training_state is not None:
                training_state['evaluation_history'].append({
                    'split': 'validation', 'epoch': epoch,
                    'update': global_step + 1, 'scored_tokens': tokens_seen,
                    'train_loss': train_loss,
                    'train_perplexity': math.exp(train_loss),
                    'loss': val_loss, 'perplexity': val_perplexity,
                    'accuracy': val_accuracy, 'token_accuracy': val_accuracy, 'bits_per_byte': val_bpb,
                    'train_loss_by_pos': train_loss_by_pos.detach().cpu().clone(),
                    'loss_by_pos': val_loss_by_pos.detach().cpu().clone(),
                    'eval_batches': eval_iter,
                })
            if update_history is not None:
                update_history[-1].update(
                    train_loss=train_loss, val_loss=val_loss,
                    val_perplexity=val_perplexity, val_accuracy=val_accuracy)
            reserved = last_observation.get('peak_memory_reserved_bytes')
            allocated = last_observation.get('peak_memory_allocated_bytes')
            peak_reserves.append(reserved)
            observed_norm = last_observation.get('grad_norm', float('nan'))
            observed_clip = last_observation.get('clip_factor', float('nan'))
            observed_rate = last_observation.get('tokens_per_second', 0.)

            lr_summary = ', '.join(
                f"{group.get('optimizer_name', type(optimizer).__name__)}[{index}]={group['lr']:.3g}"
                for index, group in enumerate(optimizer.param_groups))
            eval_number = (training_state['evaluation_count'] + 1) if training_state is not None else len(train_losses)
            print(f'epoch {epoch+1} (eval {eval_number} | step {global_step:06d} - tokens seen {tokens_seen})\ntrain_loss: {train_loss:.3f} val_loss: {val_loss:.3f} val_perplexity: {val_perplexity:.2f} val_accuracy: {val_accuracy:.2%} grad_norm: {observed_norm:.2f} clip_factor: {observed_clip:.3f} lr: {lr_summary}')
            memory = (f'{allocated / 2**30:.2f} GiB allocated, '
                      f'{reserved / 2**30:.2f} GiB reserved'
                      if allocated is not None else 'N/A (non-CUDA)')
            print(f'last update: {observed_rate:,.0f} scored tokens/s | peak memory: {memory}')
            results()

            if training_state is not None:
                training_state['evaluation_count'] += 1
                training_state['last_evaluated_update'] = update
        if training_state is not None:
            training_state['loader_generators'] = loader_generator_state(train_loader)
            training_state['val_loader_generators'] = loader_generator_state(val_loader)
            val_sampler = resumable_sampler(val_loader)
            if val_sampler is not None:
                training_state['val_sampler_state'] = val_sampler.state_dict()
            previous_milestones = dict(training_state['lr_checkpoint_updates'])
            for reason in reasons:
                if reason in ('first_peak', 'last_peak', 'first_cooldown', 'first_floor'):
                    training_state['lr_checkpoint_updates'][reason] = update
        if on_evaluation is not None:
            current_factor, current_phase = schedule.at(updates=update, tokens=tokens_seen)
            try:
                on_evaluation(dict(reasons=list(reasons), update=update,
                                   evaluation=training_state['evaluation_count'],
                                   lr_factor=current_factor, lr_phase=current_phase))
            except BaseException:
                training_state['lr_checkpoint_updates'] = previous_milestones
                raise

    # Release local snapshots/graphs even when a notebook retains a traceback.
    # External optimizer ownership is unchanged for this lower-level API.
    try:
        for epoch in range(start_epoch, num_epochs):
            model.train()
            replaying = prior is not None and epoch == start_epoch and not prior['epoch_complete']
            if replaying:
                if prior.get('stream_state') is not None:
                    epoch_loader = direct_epoch(train_loader, prior['stream_state'], device)
                elif prior.get('sampler_state') is not None:
                    epoch_loader = direct_epoch(train_loader, prior['sampler_state'], device)
                else:
                    epoch_loader = replay_epoch(train_loader, prior, device)
                if training_state is not None:
                    training_state.update(epoch=epoch, epoch_start_rng=prior['epoch_start_rng'],
                        epoch_start_loader_generators=prior.get('epoch_start_loader_generators', {}))
            else:
                stream = streaming_loader(train_loader)
                if stream is not None:
                    stream.set_epoch(epoch, reset=(prior is None and epoch == 0))
                sampler = resumable_sampler(train_loader)
                if sampler is not None:
                    sampler.set_epoch(epoch, reset=(prior is None and epoch == 0))
                epoch_loader = train_loader
                if training_state is not None:
                    training_state.update(epoch=epoch, epoch_complete=False, batches_consumed_epoch=0,
                                          epoch_start_rng=rng_state(device),
                                          epoch_start_loader_generators=loader_generator_state(train_loader))
            groups = iter(scored_microbatch_groups(epoch_loader, accumulation_steps, training_state))
            while True:
                # Fetch/count the next group without applying its gradients. If it
                # starts cooldown, save the previous committed peak-LR weights.
                committed_batches = training_state.get('batches_consumed_epoch', 0) if training_state is not None else 0
                try:
                    microbatches = next(groups)
                except StopIteration:
                    break
                scored_tokens = sum(count for _, count in microbatches)
                next_factor, next_phase = schedule.at(updates=global_step + 2,
                                                      tokens=tokens_seen + scored_tokens)
                entering_floor = (next_phase == 'minimum' and
                    (global_step < 0 or schedule.at(updates=global_step + 1, tokens=tokens_seen)[1] != 'minimum'))
                entering_cooldown = (next_phase in ('decay', 'minimum') and
                    (global_step < 0 or schedule.at(updates=global_step + 1, tokens=tokens_seen)[1]
                     not in ('decay', 'minimum')))
                if on_evaluation is not None and checkpoint_lr_milestones and global_step >= 0:
                    previous_factor, previous_phase = schedule.at(updates=global_step + 1, tokens=tokens_seen)
                    if previous_factor == 1. and previous_phase in ('warmup', 'sustain', 'constant'):
                        pending_batches = training_state['batches_consumed_epoch']
                        training_state.update(batches_consumed_epoch=committed_batches, checkpoint_safe=True)
                        if 'first_peak' not in training_state['lr_checkpoint_updates']:
                            run_evaluation(('first_peak',))
                        if (next_phase in ('decay', 'minimum') and
                                'last_peak' not in training_state['lr_checkpoint_updates']):
                            run_evaluation(('last_peak',))
                        # Only restore the pending cursor after a successful save;
                        # failure leaves a safe, resumable committed boundary.
                        training_state.update(batches_consumed_epoch=pending_batches, checkpoint_safe=False)
                # Measure complete updates, excluding loader/evaluation time. Resetting
                # peaks retains live allocations (weights, gradients, optimizer state).
                if cuda_device is not None:
                    torch.cuda.synchronize(cuda_device)
                    torch.cuda.reset_peak_memory_stats(cuda_device)
                step_start = time.perf_counter()
                optimizer.zero_grad()
                loss_value = 0.0
                for unpacked, count in microbatches:
                    input_batch, target_batch, attention_mask, document_ids, position_ids = unpacked
                    loss = utils.calc_loss_batch(input_batch, target_batch, model, device, attention_mask,
                                                 document_ids=document_ids, position_ids=position_ids,
                                                 ce_chunk_size=ce_chunk_size)
                    if not torch.isfinite(loss).item():
                        raise FloatingPointError('Non-finite training loss; optimizer update aborted')
                    weight = count / scored_tokens
                    (loss * weight).backward()
                    loss_value += loss.detach().item() * weight
                    del loss
                clipping = clipper.apply(model.parameters())
                grad_norm = clipping['grad_norm']

                factor, lr_phase = next_factor, next_phase
                for group, peak_lr in zip(optimizer.param_groups, peak_lrs):
                    group['lr'] = peak_lr * factor
                sample_update = (update_history is not None and update_norm_interval > 0
                                 and ((global_step + 2) == 1 or
                                      (global_step + 2) % update_norm_interval == 0))
                snapshot = snapshot_parameters(model, optimizer) if sample_update else None
                optimizer.step()
                commit_loader_position(train_loader, training_state)
                if training_state is not None:
                    training_state.update(checkpoint_safe=True, updates=global_step + 2,
                                          scored_tokens=tokens_seen + scored_tokens,
                                          microbatches_seen=microbatches_seen + len(microbatches),
                                          adaptive_clipping=clipper.state_dict(),
                                          loader_generators=loader_generator_state(train_loader))
                if cuda_device is not None:
                    torch.cuda.synchronize(cuda_device)
                step_seconds = time.perf_counter() - step_start
                tokens_per_second = scored_tokens / step_seconds
                peak_allocated = (torch.cuda.max_memory_allocated(cuda_device)
                                  if cuda_device is not None else None)
                peak_reserved = (torch.cuda.max_memory_reserved(cuda_device)
                                 if cuda_device is not None else None)
                update_norms = measure_updates(snapshot, optimizer) if snapshot is not None else None
                del snapshot
                microbatches_seen += len(microbatches)
                tokens_seen += scored_tokens
                global_step += 1
                if update_history is not None:
                    update_history.append({
                        'update_norms': update_norms,
                        'update': global_step + 1, 'scored_tokens': tokens_seen,
                        'optimizer_groups': optimizer_group_metadata(optimizer),
                        'learning_rates': [group['lr'] for group in optimizer.param_groups],
                        'lr_factor': factor, 'lr_phase': lr_phase,
                        **clipping, 'loss': loss_value,
                        'microbatches': len(microbatches), 'microbatches_seen': microbatches_seen,
                        'scored_tokens_per_update': scored_tokens,
                        'examples_consumed': (training_state.get('examples_consumed')
                                              if training_state is not None else None),
                        'examples_consumed_epoch': (training_state.get('examples_consumed_epoch')
                                                    if training_state is not None else None),
                        'accumulation_steps': accumulation_steps,
                        'adaptive_clip': adaptive_clip, 'clip_window': clip_window,
                        'clip_multiplier': clip_multiplier, 'clip_min_history': clip_min_history,
                        'step_seconds': step_seconds,
                        'tokens_per_second': tokens_per_second,
                        'peak_memory_allocated_bytes': peak_allocated,
                        'peak_memory_reserved_bytes': peak_reserved,
                    })

                last_observation = dict(grad_norm=grad_norm, clip_factor=clipping['clip_factor'],
                    peak_memory_allocated_bytes=peak_allocated, peak_memory_reserved_bytes=peak_reserved,
                    tokens_per_second=tokens_per_second)
                first_peak = (on_evaluation is not None and checkpoint_lr_milestones and factor == 1.
                              and lr_phase in ('warmup', 'sustain', 'constant')
                              and 'first_peak' not in training_state['lr_checkpoint_updates'])
                first_cooldown = (on_evaluation is not None and checkpoint_lr_milestones
                                  and entering_cooldown
                                  and 'first_cooldown' not in training_state['lr_checkpoint_updates'])
                first_floor = (on_evaluation is not None and checkpoint_lr_milestones and entering_floor
                               and 'first_floor' not in training_state['lr_checkpoint_updates'])
                reasons = (('first_peak',) if first_peak else ()) + (('first_cooldown',) if first_cooldown else ()) + (('first_floor',) if first_floor else ())
                if eval_tokens is not None:
                    token_due = (global_step == 0) or (tokens_seen >= next_eval_tokens)
                    if tokens_seen >= next_eval_tokens:
                        while next_eval_tokens <= tokens_seen:
                            next_eval_tokens += eval_tokens
                    should_eval = token_due or bool(reasons)
                    if training_state is not None:
                        training_state['eval_tokens'] = eval_tokens
                        training_state['next_eval_tokens'] = next_eval_tokens
                else:
                    should_eval = bool(reasons)
                if should_eval:
                    run_evaluation(reasons[:1])
                    for reason in reasons[1:]:
                        run_evaluation((reason,))

                if ((stop_update is not None and global_step + 1 >= stop_update)
                        or (stop_tokens is not None and tokens_seen >= stop_tokens)):
                    if training_state is not None:
                        training_state['status'] = 'stopped'
                        training_state['epoch_complete'] = epoch_is_complete(training_state)
                    return results()

            commit_loader_position(train_loader, training_state)
            if training_state is not None:
                training_state.update(epoch_complete=True, checkpoint_safe=True,
                                      loader_generators=loader_generator_state(train_loader))
        if training_state is not None:
            training_state['status'] = 'complete'
        return results()
    finally:
        if training_state is not None:
            training_state['loader_generators'] = loader_generator_state(train_loader)
            training_state['val_loader_generators'] = loader_generator_state(val_loader)
            val_sampler = resumable_sampler(val_loader)
            if val_sampler is not None:
                training_state['val_sampler_state'] = val_sampler.state_dict()
        loss = snapshot = microbatches = unpacked = epoch_loader = groups = None
        input_batch = target_batch = attention_mask = document_ids = position_ids = None
        train_loss_by_pos = val_loss_by_pos = None


def evaluate_model(model, train_loader, val_loader, device, eval_iter, ce_chunk_size=4096):
    model.eval()
    with torch.no_grad():
        train_loss = utils.calc_loss_loader(train_loader, model, device, num_batches=eval_iter, ce_chunk_size=ce_chunk_size)
        val_metrics = utils.calc_metrics_loader(val_loader, model, device, num_batches=eval_iter, ce_chunk_size=ce_chunk_size)
    model.train()

    train_loss_by_pos = train_loss['loss_by_pos']
    train_loss = train_loss['loss']

    val_loss = val_metrics["loss"]
    val_loss_by_pos = val_metrics['loss_by_pos']
    val_perplexity = math.exp(val_loss)
    val_accuracy = val_metrics["accuracy"]

    return train_loss, train_loss_by_pos, val_loss, val_loss_by_pos, val_perplexity, val_accuracy

def generate_and_print_sample(model, tokenizer, device, start_context, max_new_tokens=15, top_k=25, temperature=1):
    model.eval()
    context_size = getattr(model, "context_length", None) or model.pos_emb.weight.shape[0]
    encoded = utils.text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = utils.generate_text_simple(
            model,
            idx=encoded,
            max_new_tokens=max_new_tokens,
            context_size=context_size,
            top_k=top_k,
            temperature=temperature,
            eos_id=getattr(tokenizer, "eot_token", None),
        )
        decoded_text = utils.token_ids_to_text(token_ids, tokenizer)
        #print(decoded_text.replace('\n', ' '))
    model.train()
    t = decoded_text.replace('\n', ' ')
    return t

def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}")
    return torch.nn.Parameter(torch.tensor(right))

def load_weights(gpt, params):
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params['wpe'])
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params['wte'])
    for b in range(len(params["blocks"])):
        q_w, k_w, v_w = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["w"], 3, axis=-1)
        gpt.trf_blocks[b].att.W_query.weight = assign(
            gpt.trf_blocks[b].att.W_query.weight, q_w.T)
        gpt.trf_blocks[b].att.W_key.weight = assign(
            gpt.trf_blocks[b].att.W_key.weight, k_w.T)
        gpt.trf_blocks[b].att.W_value.weight = assign(
            gpt.trf_blocks[b].att.W_value.weight, v_w.T)
        q_b, k_b, v_b = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["b"], 3, axis=-1)
        gpt.trf_blocks[b].att.W_query.bias = assign(
            gpt.trf_blocks[b].att.W_query.bias, q_b)
        gpt.trf_blocks[b].att.W_key.bias = assign(
            gpt.trf_blocks[b].att.W_key.bias, k_b)
        gpt.trf_blocks[b].att.W_value.bias = assign(
            gpt.trf_blocks[b].att.W_value.bias, v_b)
        gpt.trf_blocks[b].att.out_proj.weight = assign(
            gpt.trf_blocks[b].att.out_proj.weight,
            params["blocks"][b]["attn"]["c_proj"]["w"].T)
        gpt.trf_blocks[b].att.out_proj.bias = assign(
            gpt.trf_blocks[b].att.out_proj.bias,
            params["blocks"][b]["attn"]["c_proj"]["b"])
        gpt.trf_blocks[b].ff.layers[0].weight = assign(
            gpt.trf_blocks[b].ff.layers[0].weight,
            params["blocks"][b]["mlp"]["c_fc"]["w"].T)
        gpt.trf_blocks[b].ff.layers[0].bias = assign(
            gpt.trf_blocks[b].ff.layers[0].bias,
            params["blocks"][b]["mlp"]["c_fc"]["b"])
        gpt.trf_blocks[b].ff.layers[2].weight = assign(
            gpt.trf_blocks[b].ff.layers[2].weight,
            params["blocks"][b]["mlp"]["c_proj"]["w"].T)
        gpt.trf_blocks[b].ff.layers[2].bias = assign(
            gpt.trf_blocks[b].ff.layers[2].bias,
            params["blocks"][b]["mlp"]["c_proj"]["b"])
        gpt.trf_blocks[b].norm1.weight = assign(
            gpt.trf_blocks[b].norm1.weight,
            params["blocks"][b]["ln_1"]["g"])
        gpt.trf_blocks[b].norm1.bias = assign(
            gpt.trf_blocks[b].norm1.bias,
            params["blocks"][b]["ln_1"]["b"])
        gpt.trf_blocks[b].norm2.weight = assign(
            gpt.trf_blocks[b].norm2.weight,
            params["blocks"][b]["ln_2"]["g"])
        gpt.trf_blocks[b].norm2.bias = assign(
            gpt.trf_blocks[b].norm2.bias,
            params["blocks"][b]["ln_2"]["b"])
    gpt.final_norm.weight = assign(gpt.final_norm.weight, params["g"])
    gpt.final_norm.bias = assign(gpt.final_norm.bias, params["b"])
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte"])
