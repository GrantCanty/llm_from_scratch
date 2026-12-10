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
    new_data = bool(state['epoch_complete'])
    if new_data:
        if isinstance(next_rows, bool) or not isinstance(next_rows, int) or next_rows <= 0:
            raise ValueError('New source row count must be positive')
        recipe['source_range']['start_row'] += recipe['source_range']['row_count']
        recipe['source_range']['row_count'] = next_rows
        recipe.pop('prepared_dataset', None)
    specs = state.get('loader_specs', {})
    train = specs.get('train', {})
    sampler = train.get('resumable_batch_sampler')
    if sampler is None:
        raise ValueError('This notebook requires a checkpoint made with ResumableBatchSampler. '
                         'Recreate an older loader with its original notebook to resume it.')
    val_spec = specs.get('val', {})
    if val_spec.get('sampler') not in ('SequentialSampler', 'RandomSampler'):
        raise ValueError('Unsupported saved validation sampler')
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
