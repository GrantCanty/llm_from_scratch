"""Explicit checkpoint branches and comparable held-out evaluations.

Ordinary resume remains strict. Schedule changes are made only in a separate
fork file with lineage recorded, retaining optimizer moments, cursor and RNG.
"""
from copy import deepcopy
from pathlib import Path
import gc
import math

import torch

from .checkpoint import atomic_save, validate_resume_loader, epoch_is_complete
from .decoder import Decoder
from .model import GPTModel
from .schedules import LearningRateSchedule
from .training_session import continuation_plan, source_text_rows
from .source_cache import load_cached_source, load_legacy_source
from .packing import pack_dataset, CausalLMCollator, PACKING_SCHEMA_VERSION
from .sampling import ResumableBatchSampler
from .memory import collect_device_cache

SCHEDULE_FIELDS = ('warmup_steps', 'warmup_tokens', 'lr_sustain_steps', 'lr_sustain_tokens',
                   'lr_decay', 'decay_steps', 'decay_tokens', 'min_lr_ratio')
OVERRIDES = {'learning_rate', 'muon_learning_rate', 'min_lr_ratio',
             'decay_steps', 'decay_tokens', 'lr_sustain_steps', 'lr_sustain_tokens'}


def schedule_for(config):
    defaults = dict(warmup_steps=0, warmup_tokens=0, lr_sustain_steps=0, lr_sustain_tokens=0,
                    lr_decay='constant', decay_steps=0, decay_tokens=0, min_lr_ratio=.1)
    return LearningRateSchedule(**{key: config.get(key, defaults[key]) for key in SCHEDULE_FIELDS})


def checkpoint_summary(path):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('format') != 'llm_by_scratch.training_checkpoint' or payload.get('format_version') != 1:
        raise ValueError('Select a full training checkpoint, not weights only')
    state = payload['training_state']
    factor, phase = schedule_for(payload['training_config']).at(
        updates=state['updates'], tokens=state['scored_tokens'])
    return dict(model_config=deepcopy(payload['model_config']),
                training_config=deepcopy(payload['training_config']),
                metadata=deepcopy(payload.get('metadata', {})),
                updates=state['updates'], scored_tokens=state['scored_tokens'],
                epoch=state['epoch'], epoch_complete=epoch_is_complete(state),
                lr_factor=factor, lr_phase=phase,
                first_floor_update=state.get('lr_checkpoint_updates', {}).get('first_floor'),
                clipping=deepcopy(state.get('adaptive_clipping', {})),
                checkpoint_policy={key: state.get('automatic_checkpointing', {}).get(key)
                                   for key in ('every_evals', 'keep_recovery')},
                loader_specs=deepcopy(state.get('loader_specs', {})),
                sampler_progress={key: state.get('sampler_state', {}).get(key)
                                  for key in ('position', 'dataset_length', 'batch_size')},
                peak_learning_rates=deepcopy(state.get('warmup', {}).get('peak_lrs', [])),
                current_learning_rates=[group['lr'] for group in (
                    payload['optimizer_state_dict']['param_groups'] if 'param_groups' in payload['optimizer_state_dict'] else
                    [group for name in ('AdamW', 'Muon') for group in payload['optimizer_state_dict'][name]['param_groups']])])


def fork_checkpoint(source, destination, *, overrides, lineage):
    if Path(source).resolve() == Path(destination).resolve():
        raise ValueError('A branch must not overwrite its parent checkpoint')
    unknown = set(overrides) - OVERRIDES
    if unknown:
        raise ValueError(f'Unsupported branch overrides: {sorted(unknown)}')
    payload = torch.load(source, map_location='cpu', weights_only=True)
    if payload.get('format') != 'llm_by_scratch.training_checkpoint' or payload.get('format_version') != 1:
        raise ValueError('Branching requires a full checkpoint')
    state = payload['training_state']
    if not state.get('checkpoint_safe') or state['epoch_complete']:
        raise ValueError('Choose a safe, in-progress checkpoint such as last_peak')
    config = payload['training_config']
    config.update(overrides)
    schedule = schedule_for(config)
    if config.get('lr_decay') == 'cosine':
        start = (config.get('warmup_steps', 0) or config.get('warmup_tokens', 0)) + (config.get('lr_sustain_steps', 0) or config.get('lr_sustain_tokens', 0))
        end = config.get('decay_steps', 0) or config.get('decay_tokens', 0)
        if end <= start:
            raise ValueError('Cooldown endpoint must be after warmup and peak sustain')
    for key in ('learning_rate', 'muon_learning_rate'):
        value = config.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not math.isfinite(value) or value <= 0):
            raise ValueError(f'{key} must be a positive finite number')
    factor, _ = schedule.at(updates=state['updates'], tokens=state['scored_tokens'])
    optimizer = payload['optimizer_state_dict']
    groups = (optimizer['param_groups'] if 'param_groups' in optimizer else
              [group for name in ('AdamW', 'Muon') for group in optimizer[name]['param_groups']])
    peaks = []
    for group in groups:
        peak = (config.get('muon_learning_rate') if group.get('optimizer_name') == 'Muon'
                else config['learning_rate'])
        if peak is None:
            peak = config['learning_rate']
        peaks.append(peak)
        group['lr'] = peak * factor
    state['warmup']['peak_lrs'] = peaks
    state['lr_schedule'] = schedule.state_dict()
    state['lr_checkpoint_updates'] = {}
    state['automatic_checkpointing'] = {}
    payload.setdefault('metadata', {})['experiment'] = {**deepcopy(lineage), 'overrides': deepcopy(overrides)}
    atomic_save(payload, destination)
    return destination


def restore_tokenizer(recipe, model_config):
    from importlib.metadata import version
    from .tokenizers import ByteTokenizer
    spec = recipe['tokenizer']
    if recipe.get('preparation_versions', {}).get('datasets', version('datasets')) != version('datasets'):
        raise ValueError('Install the saved datasets version before recreating this data')
    if spec.get('library', 'tiktoken') == 'decoder.ByteTokenizer':
        tokenizer = ByteTokenizer(encoding=spec['encoding'], uppercase_marker=spec.get('uppercase_marker', False))
    elif spec.get('library', 'tiktoken') == 'tiktoken':
        import tiktoken
        if spec['library_version'] != version('tiktoken'):
            raise ValueError(f"Install tiktoken=={spec['library_version']} for this checkpoint")
        tokenizer = tiktoken.get_encoding(spec['encoding'])
    else:
        raise ValueError('Unsupported tokenizer library')
    packing = recipe['packing']
    if tokenizer.n_vocab != model_config['vocab_size'] or tokenizer.eot_token != packing['eot_id']:
        raise ValueError('Tokenizer differs from checkpoint vocabulary or packing')
    if packing['schema_version'] != PACKING_SCHEMA_VERSION:
        raise ValueError('Packing schema differs from this implementation')
    for key, value in dict(append_eot=True, window_overlap=1,
                           final_remainder='emit_if_at_least_two_tokens').items():
        if packing.get(key, value) != value:
            raise ValueError(f'Unsupported packing setting: {key}')
    if recipe['preprocessing'].get('allowed_special', 'all') != 'all':
        raise ValueError('Unsupported special-token preprocessing')
    return tokenizer


def _source(spec, cache_root, *, start_row, row_count, text_column, cached):
    if cached:
        return load_cached_source(spec, cache_root=cache_root, start_row=start_row,
                                  row_count=row_count, text_column=text_column)
    return load_legacy_source(spec, cache_root=cache_root, start_row=start_row,
                              row_count=row_count, text_column=text_column)


def _pack(raw, recipe, tokenizer, text_column, cache_root):
    return pack_dataset(raw, tokenizer, recipe['packing']['context_length'], text_column=text_column,
        eot_id=recipe['packing']['eot_id'],
        tokenization_batch_size=recipe['packing'].get('tokenization_batch_size', 1000),
        cache_dir=str(Path(cache_root) / 'packed'))


def prepare_branch(path, cache_root, legacy_recipe=None):
    from torch.utils.data import DataLoader
    payload = torch.load(path, map_location='cpu', weights_only=True)
    recipe, new_data = continuation_plan(payload, 1, legacy_recipe)
    if new_data:
        raise ValueError('Start from an in-progress checkpoint, not a completed source chunk')
    recipe.setdefault('source_cache', {'train': 0, 'validation': 0})
    tokenizer = restore_tokenizer(recipe, payload['model_config'])
    specs = payload['training_state']['loader_specs']
    del payload
    loading = recipe['loading']
    collator = CausalLMCollator(recipe['packing']['context_length'], tokenizer.eot_token)
    val = _source(recipe['validation'], cache_root, start_row=0,
        row_count=recipe['validation']['row_count'], text_column=recipe['validation']['text_column'],
        cached=recipe['source_cache']['validation'])
    val_packed = _pack(val, recipe, tokenizer, recipe['validation']['text_column'], cache_root)
    if loading.get('train_stream') is not None:
        from .streaming import ShuffledRowGroupLoader
        stream_cfg = loading['train_stream']
        train = ShuffledRowGroupLoader.from_source(
            stream_cfg['source'], tokenizer,
            cache_root=cache_root,
            start_row=stream_cfg['start_row'],
            row_count=stream_cfg['requested_row_count'],
            text_column=stream_cfg['text_column'],
            batch_size=stream_cfg['batch_size'],
            context_length=stream_cfg['context_length'],
            eot_id=stream_cfg['eot_id'],
            shuffle=stream_cfg['shuffle'],
            seed=stream_cfg['seed'],
            drop_last=stream_cfg['drop_last'],
            tokenization_batch_size=stream_cfg['tokenization_batch_size'],
            tokenizer_id=stream_cfg.get('tokenizer_id'),
        )
    else:
        raw = _source(recipe['dataset'], cache_root, **recipe['source_range'],
                      text_column=recipe['preprocessing']['text_column'], cached=recipe['source_cache']['train'])
        if len(raw) != recipe['source_range']['row_count']:
            raise ValueError('Recreated source range length differs from checkpoint')
        seed = recipe['preprocessing']['document_shuffle_seed']
        packed = _pack(raw if seed is None else raw.shuffle(seed=seed), recipe, tokenizer,
                       recipe['preprocessing']['text_column'], cache_root)
        train = DataLoader(packed, batch_sampler=ResumableBatchSampler(packed,
            **{key: value for key, value in loading['train_sampler'].items() if key != 'dataset_length'}),
            generator=torch.Generator().manual_seed(loading['train_generator_seed']) if loading['train_has_generator'] else None,
            collate_fn=collator, num_workers=0)
    validation = DataLoader(val_packed, batch_size=loading['validation_batch_size'],
        shuffle=loading['validation_shuffle'], drop_last=loading['validation_drop_last'],
        generator=torch.Generator().manual_seed(123) if loading['validation_has_generator'] else None,
        collate_fn=collator, num_workers=0)
    validate_resume_loader(train, specs['train'])
    validate_resume_loader(validation, specs['val'])
    return recipe, tokenizer, train, validation, val


def evaluation_loader(raw, reference_recipe, tokenizer, cache_root):
    from torch.utils.data import DataLoader
    text_column = reference_recipe['validation']['text_column']
    packed = _pack(raw, reference_recipe, tokenizer, text_column, cache_root)
    return DataLoader(packed, batch_size=reference_recipe['loading']['validation_batch_size'],
                      shuffle=False, num_workers=0,
                      collate_fn=CausalLMCollator(reference_recipe['packing']['context_length'], tokenizer.eot_token))


def model_for_evaluation(path, flash_attn_func=None, flash_attn_varlen_func=None):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    decoder = Decoder.__new__(Decoder)
    decoder.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    decoder.seed = payload['seed']
    decoder.GPT_CONFIG = dict(payload['model_config'])
    is_fa4 = decoder.GPT_CONFIG.get('attention_backend') == 'fa4'
    decoder.GPT_CONFIG['flash_attn_func'] = flash_attn_func if is_fa4 else None
    decoder.GPT_CONFIG['flash_attn_varlen_func'] = flash_attn_varlen_func if is_fa4 else None
    if is_fa4 and not (callable(flash_attn_func) or callable(flash_attn_varlen_func)):
        raise ValueError('Provide FA4 for this checkpoint')
    decoder.decoder_model = GPTModel(decoder.GPT_CONFIG)
    decoder.decoder_model.load_state_dict(payload['model_state_dict'])
    decoder.decoder_model = decoder.decoder_model.to(decoder.device)
    decoder.decoder_model.eval()
    decoder.optimizer = decoder.training_state = decoder.training_config = None
    decoder.training_history, decoder.training_results = [], None
    decoder.checkpoint_metadata = deepcopy(payload.get('metadata', {}))
    return decoder


def release_model(decoder):
    if getattr(decoder, 'decoder_model', None) is not None:
        decoder.cleanup_memory(empty_cache=False)
    else:
        decoder._discard_training_state()
    decoder.decoder_model = None
    gc.collect()
    collect_device_cache(decoder.device, empty_cache=True)


def run_experiments(*, baseline_path, parents, variants, output_directory, run_id,
                    cache_root, flash_attn_func, baseline_reference, evaluation_rows=1000,
                    flash_attn_varlen_func=None,
                    evaluation_batch_size=4, additional_updates=0, strict_token_budget=True,
                    every_evals=100, api=None, repo_id=None, code_revision=None,
                    legacy_recipe=None):
    """Run parent x variant branches sequentially on GPU, using one held-out reference.

    parents: [{'path': local checkpoint path, 'reference': immutable Hub identity}]
    additional_updates=0 matches the baseline's saved global update. Training
    stays within the parent's current prepared chunk; it never repeats an epoch
    or silently selects new source documents to fill an experiment budget.
    """
    from concurrent.futures import ThreadPoolExecutor
    import json
    import re
    import datasets
    from .automatic_checkpoints import AutomaticCheckpointer
    from .training_session import evaluate_split, write_run_metrics, upload_run

    if api is not None and not repo_id:
        raise ValueError('Provide a model repository for experiment uploads')
    if not parents or not variants:
        raise ValueError('Select at least one parent and one variant')
    names = [variant['name'] for variant in variants]
    if len(set(names)) != len(names) or any(not re.fullmatch(r'[A-Za-z0-9_-]+', name) for name in names):
        raise ValueError('Variant names must be unique and use letters, digits, underscores or hyphens')
    for variant in variants:
        if set(variant.get('overrides', {})) - OVERRIDES:
            raise ValueError(f'Unsupported overrides for {variant["name"]}')
    if evaluation_rows < 1 or evaluation_batch_size < 1 or additional_updates < 0:
        raise ValueError('Invalid evaluation size or training budget')
    baseline = checkpoint_summary(baseline_path)
    if baseline['lr_phase'] != 'minimum':
        raise ValueError('Select a baseline at the LR floor (first_floor), not the first cooldown update')
    recipe = deepcopy(baseline['metadata'])
    if legacy_recipe:
        for key, value in legacy_recipe.items():
            recipe.setdefault(key, deepcopy(value))
    tokenizer = restore_tokenizer(recipe, baseline['model_config'])
    if 'validation' not in recipe:
        raise ValueError('Baseline needs its validation source recipe for comparable evaluation')
    spec = deepcopy(recipe['validation'])
    spec['row_count'] = min(evaluation_rows, spec['row_count'])
    evaluation_data = load_cached_source(spec, cache_root=cache_root,
        row_count=spec['row_count'], text_column=spec['text_column'])
    if not len(evaluation_data):
        raise ValueError('Evaluation source is empty')
    recipe['validation'] = spec
    recipe['loading'] = {'validation_batch_size': evaluation_batch_size}
    loader = evaluation_loader(evaluation_data, recipe, tokenizer, cache_root)
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    report = dict(format='llm_by_scratch.experiment_comparison', format_version=1,
                  run_id=run_id, baseline=baseline_reference,
                  baseline_progress={key: baseline[key] for key in ('updates', 'scored_tokens', 'lr_phase')},
                  evaluation_source=spec, evaluation_documents=len(evaluation_data), cases=[])

    def numbers(metrics):
        result = {}
        for key in ('loss', 'accuracy', 'token_accuracy', 'perplexity', 'bits_per_byte'):
            value = metrics.get(key)
            result[key] = value if value is not None and math.isfinite(value) else None
        return result

    def persist():
        temporary = output / '.comparison.json.tmp'
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        temporary.replace(output / 'comparison.json')

    model = model_for_evaluation(baseline_path, flash_attn_func, flash_attn_varlen_func)
    try:
        metrics = evaluate_split(model, loader, evaluation_data[spec['text_column']], tokenizer)
        report['baseline_metrics'] = numbers(metrics)
        if report['baseline_metrics']['loss'] is None:
            raise ValueError('Baseline evaluation produced a nonfinite loss')
    finally:
        release_model(model)
    del model, loader, tokenizer
    persist()
    uploads = []
    import threading
    upload_lock = threading.Lock()
    class SerializedUploads:
        def upload_folder(self, **kwargs):
            with upload_lock:
                return api.upload_folder(**kwargs)
    upload_api = SerializedUploads() if api is not None else None
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='experiment-upload')
    try:
        for index, parent in enumerate(parents):
            summary = checkpoint_summary(parent['path'])
            target = (summary['updates'] + additional_updates if additional_updates else baseline['updates'])
            if target <= summary['updates']:
                raise ValueError('Parent is already at/after the baseline. Choose an earlier parent or an explicit extra-update budget')
            branch_recipe, branch_tokenizer, train, validation, raw_val = prepare_branch(
                parent['path'], cache_root, legacy_recipe)
            for variant in variants:
                case_id = f"parent_{index + 1:02d}_{variant['name']}"
                folder = output / case_id
                folder.mkdir(parents=True, exist_ok=True)
                lineage = dict(parent=parent['reference'], baseline=baseline_reference,
                               target_update=target, evaluation_source=spec,
                               parent_progress={key: summary[key] for key in ('updates', 'scored_tokens')})
                temporary = folder / '.fork_input.pth'
                model = None
                case_complete = False
                writer = AutomaticCheckpointer(folder, run_id=f'{run_id}/{case_id}',
                    every_evals=every_evals, metadata={**branch_recipe, 'experiment': {
                        **lineage, 'overrides': variant.get('overrides', {})}},
                    api=upload_api, repo_id=repo_id, code_revision=code_revision)
                try:
                    fork_checkpoint(parent['path'], temporary,
                                    overrides=variant.get('overrides', {}), lineage=lineage)
                    model = Decoder(n_layers=1, n_heads=1, emb_dim=8, context_length=2, vocab_size=4)
                    model.resume(temporary, train, validation,
                        flash_attn_func=flash_attn_func,
                        flash_attn_varlen_func=flash_attn_varlen_func,
                        num_epochs=summary['epoch'] + 1,
                        max_updates=target - summary['updates'], on_evaluation=writer,
                        checkpoint_lr_milestones=True,
                        bpb_eval=(raw_val[:64][branch_recipe['validation']['text_column']], branch_tokenizer))
                    if model.training_state['updates'] != target:
                        raise ValueError('The current source chunk ended before the target; reduce the budget or choose an earlier checkpoint')
                    matched_tokens = model.training_state['scored_tokens'] == baseline['scored_tokens']
                    if not additional_updates and strict_token_budget and not matched_tokens:
                        raise ValueError('Update budget matched but token exposure differs from baseline; choose the same training lineage or disable strict token matching explicitly')
                    eval_recipe = deepcopy(branch_recipe)
                    eval_recipe['validation'] = spec
                    eval_recipe['loading']['validation_batch_size'] = evaluation_batch_size
                    shared_loader = evaluation_loader(evaluation_data, eval_recipe, branch_tokenizer, cache_root)
                    metrics = evaluate_split(model, shared_loader, evaluation_data[spec['text_column']], branch_tokenizer)
                    model.record_evaluation(metrics, split='experiment_validation', metadata=spec)
                    writer.close(model)
                    checkpoint = model.save_checkpoint(folder / 'model.pth')
                    write_run_metrics(model, folder / 'metrics.json', run_id=f'{run_id}/{case_id}',
                                      status='experiment_evaluated', code_revision=code_revision)
                    from .plotting import save_training_figures
                    import matplotlib.pyplot as plt
                    figures = save_training_figures(model.training_history, model.training_results, folder,
                                                    title=case_id)
                    for figure in figures.values():
                        plt.close(figure)
                    measured = numbers(metrics)
                    final_factor, final_phase = schedule_for(model.training_config).at(
                        updates=model.training_state['updates'], tokens=model.training_state['scored_tokens'])
                    report['cases'].append(dict(name=case_id, parent=parent['reference'],
                        overrides=variant.get('overrides', {}), metrics=measured,
                        loss_delta=measured['loss'] - report['baseline_metrics']['loss'],
                        updates=model.training_state['updates'], scored_tokens=model.training_state['scored_tokens'],
                        matched_baseline_tokens=matched_tokens, lr_phase=final_phase, lr_factor=final_factor,
                        checkpoint=str(checkpoint)))
                    persist()
                    print(f"{case_id}: loss={measured['loss']:.4f}, delta={report['cases'][-1]['loss_delta']:+.4f}, "
                          f"token_accuracy={measured['token_accuracy']:.2%}, bits/byte={measured['bits_per_byte']:.4f}")
                    case_complete = True
                    if api is not None:
                        uploads.append(executor.submit(upload_run, upload_api, repo_id, folder, f'{run_id}/{case_id}'))
                except BaseException as exc:
                    report['cases'].append(dict(name=case_id, status='failed', error_type=type(exc).__name__))
                    persist()
                    raise
                finally:
                    if model is not None:
                        try:
                            if not case_complete and model.training_state and model.training_state.get('checkpoint_safe'):
                                model.save_checkpoint(folder / 'model.pth')
                        finally:
                            writer.close(model)
                            release_model(model)
                    temporary.unlink(missing_ok=True)
    finally:
        executor.shutdown(wait=True)
    for upload in uploads:
        upload.result()
    if api is not None:
        api.upload_file(repo_id=repo_id, repo_type='model', path_or_fileobj=str(output / 'comparison.json'),
                        path_in_repo=f'{run_id}/comparison.json', commit_message=f'Experiment comparison {run_id}')
    return report
