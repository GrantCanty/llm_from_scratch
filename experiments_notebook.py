# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.26.1", "torch", "datasets", "huggingface_hub",
#                 "tiktoken", "numpy", "matplotlib", "python-dotenv"]
# ///
import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import os
    import json
    import datetime
    import importlib
    import shutil
    import subprocess
    import sys
    from pathlib import Path
    from dotenv import load_dotenv
    from huggingface_hub import HfApi, hf_hub_download
    load_dotenv('/marimo/.env')
    return mo, os, json, datetime, importlib, shutil, subprocess, sys, Path, HfApi, hf_hub_download


@app.cell
def _(Path, importlib, shutil, subprocess, sys):
    code_repo = Path('/marimo/llm_from_scratch')
    if code_repo.is_symlink():
        code_repo.unlink()
    elif code_repo.exists():
        shutil.rmtree(code_repo)
    code_repo.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['git', 'clone', 'https://github.com/GrantCanty/llm_from_scratch.git', str(code_repo)], check=True)
    code_revision = subprocess.check_output(['git', '-C', str(code_repo), 'rev-parse', 'HEAD'], text=True).strip()
    for _name in list(sys.modules):
        if _name == 'decoder' or _name.startswith('decoder.'):
            del sys.modules[_name]
    sys.path.insert(0, str(code_repo))
    importlib.invalidate_caches()
    print(f'Experiment code: {code_revision}')
    return code_repo, code_revision


@app.cell
def _(code_repo):
    from decoder.experiments import run_experiments, checkpoint_summary
    from decoder.molab_runtime import install_fa4
    return run_experiments, checkpoint_summary, install_fa4


@app.cell
def _(mo):
    import textwrap as _textwrap
    mo.md(_textwrap.dedent('''
# Checkpoint branch experiments

Choose an earlier checkpoint (usually **last_peak**) and a baseline at
**first_floor**: the point where cooldown has finished and LR first reaches
its minimum. This is different from the first update that starts cooldown.

Select multiple parents and/or variants to compare them in one session.
Each branch restores its own optimizer moments, packed order, cursor and RNG.
Its endpoint matches the baseline's saved update; strict token matching is
enabled by default. All final scores use the same held-out source documents.
New LR settings create an explicit fork; ordinary training resume stays strict.

The shared local cache streams shuffled Parquet row groups and downloads only
missing groups in the background. Footers locate nonzero offsets without
downloading earlier document groups. Downloaded data is separate from exposure.
    '''))
    return


@app.cell
def _(mo):
    repository = mo.ui.text(value='cheoso/gpt_test', label='Hugging Face model repository (source and destination)')
    revision = mo.ui.text(value='main', label='Model repository revision')
    mo.vstack([repository, revision])
    return repository, revision


@app.cell
def _(HfApi, os, repository, revision):
    token = os.getenv('HF_TOKEN_1') or os.getenv('HF_TOKEN')
    api = HfApi(token=token)
    pinned_revision = api.model_info(repository.value, revision=revision.value).sha
    checkpoint_files = [name for name in api.list_repo_files(repository.value, revision=pinned_revision)
                        if name.endswith(('.pth', '.pt', '.bin', '.ckpt')) or name.rsplit('/', 1)[-1] == 'model']
    return api, token, pinned_revision, checkpoint_files


@app.cell
def _(checkpoint_files, mo):
    _floor_files = [name for name in checkpoint_files if 'first_floor' in name]
    experiment_setup = mo.ui.dictionary({
        'baseline': mo.ui.dropdown(checkpoint_files, value=_floor_files[-1] if _floor_files else None,
                                  label='Baseline checkpoint at full cooldown / LR floor'),
        'parents': mo.ui.multiselect(checkpoint_files, label='Starting checkpoints (one or more)'),
        'variants': mo.ui.text_area(value='[\n  {"name": "control", "overrides": {}},\n  {"name": "lower_floor", "overrides": {"min_lr_ratio": 0.1}}\n]',
                                   label='Variants JSON: each variant runs from every selected parent'),
        'additional_updates': mo.ui.number(start=0, value=0, label='Extra updates per parent; 0 = match baseline global update'),
        'strict_tokens': mo.ui.checkbox(value=True, label='Require matching baseline token progress when matching its update'),
        'evaluation_rows': mo.ui.number(start=1, value=1000, label='Common held-out validation documents'),
        'evaluation_batch_size': mo.ui.number(start=1, value=4, label='Evaluation batch size'),
        'every_evals': mo.ui.number(start=0, value=100, label='Recovery checkpoint every N evaluations; 0 disables'),
        'upload': mo.ui.checkbox(value=True, label='Upload branch checkpoints, metrics and comparison to Hugging Face'),
        'legacy_recipe': mo.ui.text_area(value='{}', label='Missing legacy source recipe JSON (only if needed)'),
        'cache_root': mo.ui.text(value='/marimo/.training-cache', label='Shared source/packing cache'),
        'output_root': mo.ui.text(value='/marimo/experiments', label='Local experiment output'),
    }).form(submit_button_label='Run experiment comparisons')
    mo.vstack([mo.md('Override keys: `learning_rate` (AdamW), `muon_learning_rate`, '
                    '`min_lr_ratio`, `decay_tokens`/`decay_steps` (cumulative endpoint), '
                    '`lr_sustain_tokens`/`lr_sustain_steps`. Tokenizer, data order and '
                    'accumulation stay unchanged within each branch.'), experiment_setup])
    return (experiment_setup,)


@app.cell
def _(checkpoint_summary, experiment_setup, hf_hub_download, json, mo, pinned_revision, repository, token):
    mo.stop(experiment_setup.value is None, mo.md('Choose checkpoints and accept the experiment setup.'))
    _settings = experiment_setup.value
    mo.stop(not _settings['parents'] or not _settings['baseline'], mo.md('Select a baseline and at least one parent.'))
    _repo = repository.value.strip()
    baseline_path = hf_hub_download(_repo, _settings['baseline'], revision=pinned_revision, token=token)
    baseline_reference = dict(repo=_repo, revision=pinned_revision, filename=_settings['baseline'])
    _baseline = checkpoint_summary(baseline_path)
    if _baseline['lr_phase'] != 'minimum':
        raise ValueError('The baseline must be at the LR floor, not the first cooldown update.')
    parents = []
    _rows = []
    for _filename in _settings['parents']:
        _path = hf_hub_download(_repo, _filename, revision=pinned_revision, token=token)
        _summary = checkpoint_summary(_path)
        parents.append(dict(path=_path, reference=dict(repo=_repo, revision=pinned_revision, filename=_filename)))
        _rows.append(dict(checkpoint=_filename, start_update=_summary['updates'],
                          start_tokens=_summary['scored_tokens'], source_range=_summary['metadata'].get('source_range'),
                          target_update=(_summary['updates'] + int(_settings['additional_updates'])
                                         if _settings['additional_updates'] else _baseline['updates'])))
    experiment_plan = dict(settings=_settings, repo=_repo, parents=parents, baseline_path=baseline_path,
                           baseline_reference=baseline_reference,
                           variants=json.loads(_settings['variants']),
                           legacy_recipe=json.loads(_settings['legacy_recipe'] or '{}'))
    mo.vstack([mo.md(f"**Baseline LR floor:** update {_baseline['updates']:,}, "
                    f"{_baseline['scored_tokens']:,} scored tokens."), mo.ui.table(_rows)])
    return (experiment_plan,)


@app.cell
def _(experiment_plan, install_fa4):
    fa4 = install_fa4()
    return (fa4,)


@app.cell
def _(Path, api, code_revision, datetime, experiment_plan, fa4, run_experiments):
    _settings = experiment_plan['settings']
    experiment_id = datetime.datetime.now(datetime.timezone.utc).strftime('experiment_%Y-%m-%d_%H-%M-%S-%f_UTC')
    experiment_directory = Path(_settings['output_root']) / experiment_id
    comparison = run_experiments(
        baseline_path=experiment_plan['baseline_path'], parents=experiment_plan['parents'],
        variants=experiment_plan['variants'], output_directory=experiment_directory,
        run_id=experiment_id, cache_root=_settings['cache_root'],
        flash_attn_func=fa4.flash_attn_func,
        flash_attn_varlen_func=getattr(fa4, 'flash_attn_varlen_func', None),
        baseline_reference=experiment_plan['baseline_reference'],
        evaluation_rows=int(_settings['evaluation_rows']), evaluation_batch_size=int(_settings['evaluation_batch_size']),
        additional_updates=int(_settings['additional_updates']), strict_token_budget=_settings['strict_tokens'],
        every_evals=int(_settings['every_evals']), api=api if _settings['upload'] else None,
        repo_id=experiment_plan['repo'], code_revision=code_revision,
        legacy_recipe=experiment_plan['legacy_recipe'],
    )
    return comparison, experiment_directory, experiment_id


@app.cell
def _(Path, comparison, experiment_directory, experiment_id, experiment_plan, mo):
    import matplotlib.pyplot as plt
    _rows = [{'model': 'baseline', **comparison['baseline_metrics'], 'loss_delta': 0.,
              'token_accuracy_percent': round(comparison['baseline_metrics']['token_accuracy'] * 100, 4)}]
    _rows.extend({'model': case['name'], **case['metrics'], 'loss_delta': case['loss_delta'],
                  'updates': case['updates'], 'scored_tokens': case['scored_tokens'],
                  'matched_baseline_tokens': case['matched_baseline_tokens'], 'lr_phase': case['lr_phase'],
                  'token_accuracy_percent': round(case['metrics']['token_accuracy'] * 100, 4)}
                 for case in comparison['cases'] if 'metrics' in case)
    _rows = [{key: value for key, value in row.items() if key not in ('accuracy', 'token_accuracy')}
             for row in _rows]
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for _axis, _metric, _title in zip(_axes, ['loss', 'bits_per_byte'], ['Validation loss', 'Bits per byte']):
        _axis.bar([row['model'] for row in _rows], [row[_metric] for row in _rows])
        _axis.set_title(_title)
        _axis.tick_params(axis='x', labelrotation=35)
    mo.output.append(mo.md(f'**Comparison saved:** `{experiment_directory / "comparison.json"}`\n\n'
                          'Negative loss delta means lower loss than the baseline. '
                          'Loss/accuracy are tokenizer-dependent; use BPB when comparing tokenizers.'))
    mo.output.append(mo.ui.table(_rows))
    mo.output.append(_fig)
    for _case in comparison['cases']:
        if 'checkpoint' not in _case:
            continue
        mo.output.append(mo.md(f"### {_case['name']} — validation and training diagnostics"))
        for _filename in ('validation_metrics.png', 'training_diagnostics.png', 'validation_loss_by_position.png'):
            _path = Path(_case['checkpoint']).parent / _filename
            if _path.exists():
                mo.output.append(mo.image(src=_path, caption=_filename))
    if experiment_plan['settings']['upload']:
        mo.output.append(mo.md(f"[Uploaded experiment](https://huggingface.co/{experiment_plan['repo']}/tree/main/{experiment_id})"))
    return


if __name__ == '__main__':
    app.run()
