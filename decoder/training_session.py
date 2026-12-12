"""Data recipes for the interactive training notebook (no network at import)."""
from copy import deepcopy


def continuation_plan(checkpoint, next_rows, recipe_override=None):
    """Select the same source range for recovery, or the next range after completion.

    Overrides fill missing legacy fields only: saved provenance is authoritative.
    Returning a recipe does not advance the checkpoint's committed sampler cursor.
    """
    if checkpoint.get('format') != 'llm_by_scratch.training_checkpoint':
        raise ValueError('Select a full training checkpoint; weights-only files cannot resume training.')
    if checkpoint.get('format_version') != 1:
        raise ValueError('Unsupported checkpoint format version')
    state = checkpoint['training_state']
    if not state.get('checkpoint_safe'):
        raise ValueError('Checkpoint is not at a safe optimizer-update boundary')
    recipe = deepcopy(checkpoint.get('metadata', {}))

    def fill_missing(target, extra):
        for key, value in extra.items():
            if key not in target:
                target[key] = deepcopy(value)
            elif isinstance(target[key], dict) and isinstance(value, dict):
                fill_missing(target[key], value)
    fill_missing(recipe, recipe_override or {})
    required = {
        'source_range': ('start_row', 'row_count'),
        'dataset': ('repo', 'config', 'split', 'revision'),
        'tokenizer': ('encoding', 'library_version'),
        'preprocessing': ('document_shuffle_seed', 'text_column'),
        'packing': ('schema_version', 'context_length', 'eot_id'),
        'validation': ('repo', 'config', 'split', 'revision', 'row_count', 'text_column'),
    }
    missing = [f'{section}.{key}' for section, keys in required.items()
               for key in keys if key not in recipe.get(section, {})]
    if missing:
        raise ValueError('Checkpoint lacks data provenance: ' + ', '.join(missing)
                         + '. Supply the actual original settings in the legacy recipe JSON; '
                         'source document counts cannot be inferred from packed cursors.')
    for key in ('start_row', 'row_count'):
        value = recipe['source_range'][key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f'Invalid source_range.{key}')
    if recipe['packing']['context_length'] != checkpoint['model_config']['context_length']:
        raise ValueError('Packing context length differs from the saved model')
    from .checkpoint import epoch_is_complete
    new_data = epoch_is_complete(state)
    if new_data:
        if isinstance(next_rows, bool) or not isinstance(next_rows, int) or next_rows <= 0:
            raise ValueError('New source row count must be positive')
        recipe['source_range']['start_row'] += recipe['source_range']['row_count']
        recipe['source_range']['row_count'] = next_rows
        recipe.pop('prepared_dataset', None)
    specs = state.get('loader_specs', {})
    train = specs.get('train', {})
    val_spec = specs.get('val', {})
    if val_spec.get('sampler') not in ('SequentialSampler', 'RandomSampler'):
        raise ValueError('Unsupported saved validation sampler')
    if train.get('kind') == 'shuffled_row_group_stream':
        if val_spec.get('num_workers') != 0:
            raise ValueError('Exact notebook resume requires num_workers=0')
        recipe['loading'] = {
            'train_stream': deepcopy(train),
            'validation_batch_size': specs['val']['batch_size'],
            'validation_drop_last': specs['val']['drop_last'],
            'validation_shuffle': val_spec['sampler'] == 'RandomSampler',
            'train_has_generator': False,
            'validation_has_generator': 'loader' in state.get('val_loader_generators', {}),
            'train_generator_seed': recipe.get('loading', {}).get('train_generator_seed', 123),
        }
        return recipe, new_data
    sampler = train.get('resumable_batch_sampler')
    if sampler is None:
        raise ValueError('This notebook requires a checkpoint made with ShuffledRowGroupLoader or ResumableBatchSampler. '
                         'Recreate an older loader with its original notebook to resume it.')
    if val_spec.get('num_workers') != 0 or train.get('num_workers') != 0:
        raise ValueError('Exact notebook resume requires num_workers=0')
    recipe['loading'] = {
        'train_sampler': deepcopy(sampler),
        'validation_batch_size': specs['val']['batch_size'],
        'validation_drop_last': specs['val']['drop_last'],
        'validation_shuffle': val_spec['sampler'] == 'RandomSampler',
        'train_has_generator': 'loader' in state.get('loader_generators', {}),
        'validation_has_generator': 'loader' in state.get('val_loader_generators', {}),
        'train_generator_seed': recipe.get('loading', {}).get('train_generator_seed', 123),
    }
    return recipe, new_data


def source_text_rows(repo, config, split, revision, start_row, row_count, text_column):
    """Top-level generator so datasets can cache by the explicit source recipe."""
    import os
    import datasets
    token = os.getenv('HF_TOKEN_1') or os.getenv('HF_TOKEN')
    stream = datasets.load_dataset(repo, config, split=split, revision=revision,
                                   streaming=True, token=token)
    for row in stream.skip(start_row).take(row_count):
        yield {text_column: row[text_column]}


def evaluate_split(decoder, loader, texts, tokenizer, *, bpb_rows=64):
    """Evaluate without changing training RNG, loader generators, or model mode."""
    import math
    from .checkpoint import (rng_state, restore_rng_state, loader_generator_state,
                             restore_loader_generators)
    from .sampling import evaluation_view
    from .utils import calc_metrics_loader
    from .evaluation import evaluate_bpb

    before_rng = rng_state(decoder.device)
    before_generators = loader_generator_state(loader)
    was_training = decoder.decoder_model.training
    decoder.decoder_model.eval()
    try:
        with evaluation_view(loader):
            metrics = calc_metrics_loader(loader, decoder.decoder_model, decoder.device)
        metrics['perplexity'] = (math.exp(metrics['loss']) if metrics['loss'] < 709
                                 else float('inf'))
        metrics['bits_per_byte'] = evaluate_bpb(decoder.decoder_model, texts[:bpb_rows], tokenizer)
        metrics['bpb_documents'] = min(len(texts), bpb_rows)
        return metrics
    finally:
        decoder.decoder_model.train(was_training)
        restore_loader_generators(loader, before_generators)
        restore_rng_state(before_rng, decoder.device)


def write_run_metrics(decoder, path, *, run_id, status, code_revision=None):
    """Write portable strict JSON, including cumulative history from earlier runs."""
    import json
    import math
    import os
    import tempfile
    from pathlib import Path
    import numpy as np
    import torch

    def portable(value):
        if isinstance(value, torch.Tensor):
            return portable(value.detach().cpu().tolist())
        if isinstance(value, np.ndarray):
            return portable(value.tolist())
        if isinstance(value, np.generic):
            return portable(value.item())
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {str(key): portable(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [portable(item) for item in value]
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        raise TypeError(f'Unsupported metrics value: {type(value).__name__}')

    history = decoder.evaluation_history
    summary = {}
    fields = ('loss', 'accuracy', 'token_accuracy', 'perplexity', 'bits_per_byte', 'evaluated_tokens', 'bpb_documents')
    for record in history:
        summary[record['split']] = {key: record[key] for key in fields if key in record}
        if 'accuracy' in record:
            summary[record['split']]['token_accuracy'] = record.get('token_accuracy', record['accuracy'])
        if 'train_loss' in record:
            summary['train'] = {'loss': record['train_loss'],
                                'perplexity': record.get('train_perplexity')}
    state = decoder.training_state
    from .plotting import validation_extrema
    report = portable({
        'format': 'llm_by_scratch.run_metrics', 'format_version': 1,
        'run_id': run_id, 'status': status, 'code_revision': code_revision,
        'summary': summary,
        'best_validation': validation_extrema(decoder.training_results, history),
        'best_validation_scope': 'Scheduled training evaluations; final full-loader evaluation is separate',
        'progress': {key: state.get(key) for key in (
            'epoch', 'epoch_complete', 'updates', 'scored_tokens', 'examples_consumed')},
        'metadata': decoder.checkpoint_metadata,
        'model_config': {key: value for key, value in decoder.GPT_CONFIG.items()
                         if key not in ('flash_attn_func', 'flash_attn_varlen_func')},
        'training_config': decoder.training_config,
        'evaluation_history': history,
        'automatic_checkpointing': state.get('automatic_checkpointing', {}),
        'training_history': decoder.training_history,
        'legacy_evaluation_results': decoder.training_results,
        'nonfinite_values': 'NaN and infinity are represented as null',
    })
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False,
                                         encoding='utf-8') as file:
            temporary = file.name
            json.dump(report, file, indent=2, allow_nan=False, ensure_ascii=False)
            file.write('\n')
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    if 'test' in summary:
        test_payload = portable({
            'format': 'llm_by_scratch.test_metrics', 'format_version': 1,
            'run_id': run_id, 'status': status, 'code_revision': code_revision,
            'progress': report['progress'],
            'test': summary['test'],
            'validation': summary.get('validation'),
            'test_source': decoder.checkpoint_metadata.get('test'),
        })
        test_path = path.parent / 'test_metrics.json'
        temp_test = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False,
                                             encoding='utf-8') as file:
                temp_test = file.name
                json.dump(test_payload, file, indent=2, allow_nan=False, ensure_ascii=False)
                file.write('\n')
            os.replace(temp_test, test_path)
        finally:
            if temp_test and os.path.exists(temp_test):
                os.unlink(temp_test)
    return report


def upload_run(api, repo_id, run_directory, run_id):
    """Publish the checkpoint and metrics together in their own Hub run folder."""
    from pathlib import Path
    folder = Path(run_directory)
    for filename in ('model.pth', 'metrics.json'):
        if not (folder / filename).is_file():
            raise FileNotFoundError(folder / filename)
    return api.upload_folder(
        repo_id=repo_id, repo_type='model', folder_path=str(folder), path_in_repo=run_id,
        allow_patterns=['model.pth', 'metrics.json', 'test_metrics.json', 'milestone_references.json', '*.png'],
        commit_message=f'Save training run {run_id} with evaluation metrics',
    )


def continuation_checkpoint(source, destination, *, sustain_tokens=0, cooldown_tokens=0,
                            min_lr_ratio=.1, parent_reference=None):
    """Explicit new LR segment from the saved CURRENT rates, retaining all other state.

    Token progress remains cumulative. The new schedule uses that global offset
    to hold the current rate for sustain_tokens, then decay for cooldown_tokens.
    A zero cooldown holds current LR until the chosen budget/source range ends.
    """
    from pathlib import Path
    import math
    import torch
    from .checkpoint import atomic_save
    from .schedules import LearningRateSchedule
    if Path(source).resolve() == Path(destination).resolve():
        raise ValueError('Continuation schedule must not overwrite the source checkpoint')
    for key, value in (('sustain_tokens', sustain_tokens), ('cooldown_tokens', cooldown_tokens)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f'{key} must be a nonnegative integer')
    payload = torch.load(source, map_location='cpu', weights_only=True)
    if payload.get('format') != 'llm_by_scratch.training_checkpoint' or payload.get('format_version') != 1:
        raise ValueError('A continuation schedule requires a full training checkpoint')
    state, config = payload['training_state'], payload['training_config']
    if not state.get('checkpoint_safe'):
        raise ValueError('Cannot continue an incomplete optimizer update')
    start_tokens = state['scored_tokens']
    optimizer = payload['optimizer_state_dict']
    groups = (optimizer['param_groups'] if 'param_groups' in optimizer else
              [group for name in ('AdamW', 'Muon') for group in optimizer[name]['param_groups']])
    current_lrs = [float(group['lr']) for group in groups]
    if any(not math.isfinite(rate) or rate <= 0 for rate in current_lrs):
        raise ValueError('A new phase needs positive current LRs; use experiments to explicitly restart a zero LR')
    before_schedule = deepcopy(state.get('lr_schedule', {}))
    schedule = LearningRateSchedule(
        lr_decay='cosine' if cooldown_tokens else 'constant',
        lr_sustain_tokens=start_tokens+sustain_tokens if cooldown_tokens else 0,
        decay_tokens=start_tokens+sustain_tokens+cooldown_tokens if cooldown_tokens else 0,
        min_lr_ratio=min_lr_ratio,
    )
    config.update(schedule.state_dict())
    for group, rate in zip(groups, current_lrs):
        if group.get('optimizer_name') == 'Muon':
            config['muon_learning_rate'] = rate
        else:
            config['learning_rate'] = rate
    state['lr_schedule'] = schedule.state_dict()
    state['warmup'].update(steps=0, tokens=0, peak_lrs=current_lrs)
    state['lr_checkpoint_updates'] = {}
    state['automatic_checkpointing'] = {}
    payload.setdefault('metadata', {}).setdefault('continuation_schedules', []).append(dict(
        parent=parent_reference, start_update=state['updates'], start_scored_tokens=start_tokens,
        current_learning_rates=current_lrs, sustain_tokens=sustain_tokens,
        cooldown_tokens=cooldown_tokens, min_lr_ratio=min_lr_ratio, previous_schedule=before_schedule))
    atomic_save(payload, destination)
    return destination
