# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.26.1", "torch", "datasets", "huggingface_hub",
#     "tiktoken", "numpy", "matplotlib",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import os
    import json
    import math
    import datetime
    import importlib
    import subprocess
    import sys
    from pathlib import Path
    from copy import deepcopy
    from importlib.metadata import version
    import torch
    import numpy as np
    import datasets
    import tiktoken
    import huggingface_hub as hub
    from torch.utils.data import DataLoader
    return (
        mo, os, json, math, datetime, importlib, subprocess, sys, Path,
        deepcopy, version, torch, np, datasets, tiktoken, hub, DataLoader,
    )


@app.cell
def _(Path, importlib, subprocess, sys):
    import shutil as _shutil

    # Molab can persist source files without .git between sessions.
    # Always replace this one checkout; caches/checkpoints live outside it.
    code_repo = Path("/marimo/llm_from_scratch")
    if code_repo.is_symlink():
        code_repo.unlink()
    elif code_repo.exists():
        _shutil.rmtree(code_repo)
    code_repo.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "https://github.com/GrantCanty/llm_from_scratch.git", str(code_repo)],
        check=True,
    )
    code_revision = subprocess.check_output(
        ["git", "-C", str(code_repo), "rev-parse", "HEAD"], text=True,
    ).strip()
    # Rerunning the cell must also replace already-imported Python modules.
    for _name in list(sys.modules):
        if (_name == "decoder" or _name.startswith("decoder.")
                or _name == "llm_from_scratch" or _name.startswith("llm_from_scratch.")):
            del sys.modules[_name]
    sys.path.insert(0, str(code_repo))
    importlib.invalidate_caches()
    print(f"Fresh training checkout: {code_repo} @ {code_revision}")
    return code_repo, code_revision


@app.cell
def _(code_repo):
    if not (code_repo / "decoder" / "training_session.py").is_file():
        raise RuntimeError("The GitHub checkout is missing decoder/training_session.py. "
                           "Commit and push the notebook support changes before running in Molab.")
    from decoder import Decoder
    from decoder.packing import pack_dataset, CausalLMCollator, PACKING_SCHEMA_VERSION
    from decoder.sampling import ResumableBatchSampler
    from decoder.training_session import (
        continuation_plan, source_text_rows, evaluate_split, write_run_metrics, upload_run, continuation_checkpoint,
    )
    from decoder.source_cache import load_cached_source, check_split_overlap
    from decoder.streaming import ShuffledRowGroupLoader
    from decoder.automatic_checkpoints import AutomaticCheckpointer
    from decoder.molab_runtime import install_fa4, install_liger
    from decoder.tokenizers import ByteTokenizer
    from decoder.utils import calc_metrics_loader
    from decoder.schedules import LearningRateSchedule
    from decoder.plotting import save_training_figures
    from decoder.experiments import checkpoint_summary
    return (
        Decoder, pack_dataset, CausalLMCollator, PACKING_SCHEMA_VERSION,
        ResumableBatchSampler, continuation_plan, source_text_rows,
        ByteTokenizer, calc_metrics_loader, LearningRateSchedule,
        evaluate_split, write_run_metrics, upload_run, load_cached_source,
        check_split_overlap, ShuffledRowGroupLoader, AutomaticCheckpointer,
        install_fa4, install_liger, save_training_figures, checkpoint_summary,
        continuation_checkpoint,
    )


@app.cell
def _(mo):
    mo.md("""
    # Train or continue a model

    Choose a fresh run or a full checkpoint from Hugging Face. Continuation
    restores the model, optimizer, metrics, tokenizer and data recipe. An
    interrupted chunk resumes at its committed packed-example cursor; a
    completed chunk advances to the next source documents for one pass.

    Source rows give an approximate token budget. Training streams shuffled
    Parquet row groups and saves each downloaded group to the persistent cache
    in the background so training begins as soon as the first group arrives.
    Resuming jumps straight to the saved `(group_order_idx, example_idx)`
    cursor without re-downloading earlier groups. Accept the setup to prepare
    validation data, stream-train, evaluate, save metrics and upload the run.
    """)
    return


@app.cell
def _(mo):
    mode = mo.ui.dropdown(["Start from scratch", "Continue training"],
                          value="Start from scratch", label="Training mode")
    repo_input = mo.ui.text(value="cheoso/gpt_test", label="Hugging Face model repository (load and upload)")
    model_revision = mo.ui.text(value="main", label="Model repository revision")
    mo.vstack([mode, repo_input, model_revision])
    return mode, repo_input, model_revision


@app.cell
def _(hub, mode, model_revision, os, repo_input):
    hf_token = os.getenv("HF_TOKEN_1") or os.getenv("HF_TOKEN")
    hf_api = hub.HfApi(token=hf_token)
    checkpoint_files = []
    checkpoint_revision = None
    if mode.value == "Continue training":
        checkpoint_revision = hf_api.model_info(
            repo_input.value, revision=model_revision.value).sha
        checkpoint_files = [
            name for name in hf_api.list_repo_files(
                repo_input.value, repo_type="model", revision=checkpoint_revision)
            if name.endswith((".pth", ".pt", ".bin", ".ckpt"))
            or name.rsplit("/", 1)[-1] == "model"
        ]
    return checkpoint_files, checkpoint_revision, hf_api, hf_token


@app.cell
def _(checkpoint_files, mo, mode):
    checkpoint_picker = mo.ui.dropdown(checkpoint_files, label="Full training checkpoint")
    legacy_recipe = mo.ui.text_area(
        value="{}", label="Missing legacy data recipe (JSON; leave empty for new checkpoints)")
    if mode.value == "Continue training":
        mo.output.append(mo.vstack([checkpoint_picker, legacy_recipe]))
        if not checkpoint_files:
            mo.output.append(mo.md("No checkpoint files found in this repository/revision."))
    return checkpoint_picker, legacy_recipe


@app.cell
def _(checkpoint_picker, checkpoint_revision, checkpoint_summary, hf_token, hub, mode, repo_input):
    selected_checkpoint_path = None
    selected_checkpoint = None
    if mode.value == "Continue training" and checkpoint_picker.value:
        selected_checkpoint_path = hub.hf_hub_download(
            repo_input.value, filename=checkpoint_picker.value,
            revision=checkpoint_revision, repo_type="model", token=hf_token)
        selected_checkpoint = checkpoint_summary(selected_checkpoint_path)
    return selected_checkpoint_path, selected_checkpoint


@app.cell
def _(mo, mode, selected_checkpoint):
    _common = {
        "checkpoint_every_evals": mo.ui.number(start=0, value=100, label="Recovery checkpoint every N evaluations; 0 disables"),
        "checkpoint_keep": mo.ui.number(start=1, value=3, label="Local recovery checkpoints to keep (milestones kept separately)"),
        "checkpoint_lr_milestones": mo.ui.checkbox(value=True, label="Checkpoint peak LR boundaries, cooldown start and LR floor"),
        "checkpoint_upload": mo.ui.checkbox(value=True, label="Upload automatic checkpoints to Hugging Face during training"),
        "cache_dir": mo.ui.text(value="/marimo/.training-cache", label="Persistent preparation cache"),
        "output_dir": mo.ui.text(value="/marimo/checkpoints", label="Saved checkpoint directory"),
        "prefetch_groups": mo.ui.number(start=0, value=2, label="Background Parquet row groups to prefetch ahead"),
    }
    if mode.value == "Continue training":
        mo.stop(selected_checkpoint is None, mo.md("Choose a checkpoint to load its saved training setup."))
        _saved = selected_checkpoint
        _cfg = _saved['training_config']
        _meta = _saved['metadata']
        _clip = _saved['clipping']
        _policy = _meta.get('checkpoint_policy', _saved.get('checkpoint_policy', {}))
        _common['checkpoint_every_evals'] = mo.ui.number(start=0, value=_policy.get('every_evals') if _policy.get('every_evals') is not None else 100,
            label="Recovery checkpoint every N evaluations; 0 disables")
        _common['checkpoint_keep'] = mo.ui.number(start=1, value=_policy.get('keep_recovery') or 3,
            label="Local recovery checkpoints to keep (milestones kept separately)")
        _common['checkpoint_lr_milestones'] = mo.ui.checkbox(value=_policy.get('lr_milestones', True), label="Checkpoint LR milestones")
        _common['checkpoint_upload'] = mo.ui.checkbox(value=_policy.get('upload', True), label="Upload automatic checkpoints during training")
        _sampler = _saved['loader_specs'].get('train', {}).get('resumable_batch_sampler', {})
        _description = "Continue from the saved model, tokenizer, batch/packing and clipping configuration."
        _readonly = [
            {"setting": "Tokenizer", "saved_value": str(_meta.get('tokenizer', {}))},
            {"setting": "Model", "saved_value": str(_saved['model_config'])},
            {"setting": "Source range", "saved_value": str(_meta.get('source_range', {}))},
            {"setting": "Updates / scored tokens", "saved_value": f"{_saved['updates']:,} / {_saved['scored_tokens']:,}"},
            {"setting": "Committed packed examples / dataset examples", "saved_value": str(_saved['sampler_progress'])},
            {"setting": "Batch size / accumulation", "saved_value": f"{_sampler.get('batch_size')} / {_cfg['accumulation_steps']}"},
            {"setting": "Optimizer / current learning rates", "saved_value": f"{_cfg['optimizer_type']} / {_saved['current_learning_rates']}"},
            {"setting": "Saved LR phase", "saved_value": _saved['lr_phase']},
            {"setting": "Gradient clipping", "saved_value": str({key: _cfg.get(key) for key in ('adaptive_clip', 'clip_multiplier', 'clip_window', 'clip_min_history')})},
            {"setting": "Clipping history restored", "saved_value": f"{len(_clip.get('norms', []))} norms; {_clip.get('updates', 0)} updates; {_clip.get('clipped_updates', 0)} clipped"},
        ]
        mo.output.append(mo.md("**Saved configuration (read-only)**"))
        mo.output.append(mo.ui.table(_readonly))
        _fields = {
            "max_tokens": mo.ui.number(start=0, value=0, label="Additional scored-token budget; 0 = finish this source chunk"),
            "max_updates": mo.ui.number(start=0, value=0, label="Additional optimizer-update cap; 0 = no extra cap"),
            "continuation_schedule": mo.ui.dropdown(
                ["Keep saved schedule", "Sustain then cooldown from current LR", "Hold current LR"],
                value="Keep saved schedule", label="Continuation LR policy"),
            "additional_sustain_tokens": mo.ui.number(start=0, value=0, label="New phase only: additional tokens at CURRENT LR"),
            "additional_cooldown_tokens": mo.ui.number(start=1, value=35_000_000, label="New phase only: additional cooldown tokens"),
            "continuation_min_lr_ratio": mo.ui.number(start=0, stop=1, value=_cfg.get('min_lr_ratio', .1), label="New phase only: final LR / CURRENT LR"),
        }
        if _saved['epoch_complete']:
            _fields['rows'] = mo.ui.number(start=1, value=_meta.get('source_range', {}).get('row_count', 1_500_000),
                label="Unseen source documents to prepare for the next chunk")
        else:
            mo.output.append(mo.md("This checkpoint is partway through its source chunk: its original range "
                                   "and packed cursor will be restored. No new source range is selected."))
        mo.output.append(mo.md("Token/update budgets stop at a completed optimizer update; the first cap or "
                               "the source chunk's end wins. A new LR phase starts from the saved CURRENT "
                               "rates, with no reset to the old peak or warmup. Keep saved schedule is the default."))
    else:
        _description = ("Choose fresh model/data settings. Muon + AdamW uses Muon for hidden weight "
                        "matrices and AdamW for embeddings, output head, biases and normalization; "
                        "their peak learning rates are independent.")
        _fields = {
            "rows": mo.ui.number(start=1, value=1_500_000, label="New source documents (roughly 1B tokens)"),
            "validation_rows": mo.ui.number(start=1, value=30_000, label="Validation documents (fresh only)"),
            "batch_size": mo.ui.number(start=1, value=16, label="Batch size (fresh only)"),
            "context_length": mo.ui.number(start=2, value=1024, label="Context length (fresh only)"),
            "emb_dim": mo.ui.number(start=8, value=768, label="Embedding width (fresh only)"),
            "n_heads": mo.ui.number(start=1, value=12, label="Attention heads (fresh only)"),
            "n_layers": mo.ui.number(start=1, value=14, label="Layers (fresh only)"),
            "tokenizer": mo.ui.dropdown(["gpt2", "byte-utf8"], value="gpt2", label="Tokenizer (fresh only)"),
            "optimizer_mode": mo.ui.dropdown(["Muon + AdamW", "AdamW only"], value="Muon + AdamW", label="Optimizer combination (fresh only)"),
            "adamw_learning_rate": mo.ui.number(start=0.000001, value=0.00085, label="AdamW peak learning rate (fresh only)"),
            "muon_learning_rate": mo.ui.number(start=0.000001, value=0.00085, label="Muon peak learning rate (fresh only; Muon + AdamW)"),
            "weight_decay": mo.ui.number(start=0, value=0.1, label="AdamW weight decay (fresh only)"),
            "muon_weight_decay": mo.ui.number(start=0, value=0.1, label="Muon weight decay (fresh only; Muon + AdamW)"),
            "lr_decay": mo.ui.dropdown(["cosine", "constant"], value="cosine", label="LR schedule (fresh only)"),
            "warmup_tokens": mo.ui.number(start=0, value=6_500_000, label="Warmup tokens; 0 disables (fresh only)"),
            "sustain_tokens": mo.ui.number(start=0, value=100_000_000, label="Tokens at peak LR after warmup; cosine only (fresh only)"),
            "cooldown_tokens": mo.ui.number(start=1, value=35_000_000, label="Cosine cooldown duration in tokens (fresh only)"),
            "min_lr_ratio": mo.ui.number(start=0, stop=1, step=0.01, value=1/3, label="Final LR / peak LR; cosine only (fresh only)"),
            "drop_rate": mo.ui.number(start=0, stop=0.99, step=0.01, value=0.1, label="Dropout (fresh only)"),
            "adaptive_clip": mo.ui.checkbox(value=True, label="Adaptive gradient clipping (fresh only)"),
            "clip_multiplier": mo.ui.number(start=0.01, value=3.0, label="Clipping multiplier (fresh only)"),
            "clip_window": mo.ui.number(start=1, value=100, label="Clipping history window (fresh only)"),
            "clip_min_history": mo.ui.number(start=1, value=20, label="Clipping minimum history (fresh only)"),
            "update_norm_interval": mo.ui.number(start=0, value=100, label="Parameter/gradient diagnostics every N updates; 0 disables (fresh only)"),
            "eval_tokens": mo.ui.number(start=0, value=1_000_000, label="Evaluate every N scored tokens; 0 disables periodic eval (fresh only)"),
            "eval_iter": mo.ui.number(start=1, value=1, label="Batches per evaluation (fresh only)"),
            "ce_chunk_size": mo.ui.dropdown(
                options=["4096", "8192", "16384", "32768", "0 (off)", "fused (liger)"],
                value="4096",
                label="Cross-entropy mode (4096 = low VRAM, 0 = unchunked max speed) (fresh only)",
            ),
            "compile_model": mo.ui.checkbox(value=True, label="Compile training backbone (torch.compile, static shapes; ~30-60s warmup on step 1) (fresh only)"),
            "accumulation_steps": mo.ui.number(start=1, value=1, label="Gradient accumulation (fresh only)"),
        }
    _fields.update(_common)
    settings = mo.ui.dictionary(_fields).form(submit_button_label="Accept setup and train")
    mo.vstack([mo.md(_description), settings])
    return (settings,)


@app.cell
def _(
    LearningRateSchedule, PACKING_SCHEMA_VERSION, checkpoint_picker, checkpoint_revision,
    continuation_plan, deepcopy, hf_api, hf_token, hub, json, legacy_recipe,
    mo, mode, repo_input, selected_checkpoint_path, settings, torch, version,
):
    mo.stop(settings.value is None, mo.md("Accept the setup to start training."))
    _settings = settings.value
    model_path = None
    new_data = False
    if mode.value == "Continue training":
        mo.stop(not checkpoint_picker.value, mo.md("Select a full training checkpoint."))
        model_path = selected_checkpoint_path
        _payload = torch.load(model_path, map_location="cpu", weights_only=True)
        data_recipe, new_data = continuation_plan(
            _payload, int(_settings.get("rows", 1)), json.loads(legacy_recipe.value or "{}"))
        model_config = deepcopy(_payload["model_config"])
        training_config = deepcopy(_payload["training_config"])
        saved_loader_specs = deepcopy(_payload["training_state"].get("loader_specs", {}))
        saved_progress = {
            key: _payload["training_state"].get(key)
            for key in ("updates", "scored_tokens", "epoch", "epoch_complete")
        }
        saved_progress['epoch_complete'] = new_data
        del _payload  # Release the RAM copy; the downloaded file stays on disk.
    else:
        _revision = hf_api.dataset_info("HuggingFaceFW/fineweb").sha
        _byte = _settings["tokenizer"] == "byte-utf8"
        data_recipe = {
            "dataset": {"repo": "HuggingFaceFW/fineweb", "config": "CC-MAIN-2013-20",
                        "split": "train", "revision": _revision},
            "source_range": {"start_row": 0, "row_count": int(_settings["rows"])},
            "validation": {"repo": "HuggingFaceFW/fineweb", "config": "CC-MAIN-2013-48",
                           "split": "train", "revision": _revision,
                           "row_count": int(_settings["validation_rows"]), "text_column": "text"},
            "tokenizer": ({"library": "decoder.ByteTokenizer", "encoding": "utf-8",
                           "uppercase_marker": False, "library_version": "1"} if _byte else
                          {"library": "tiktoken", "encoding": "gpt2",
                           "library_version": version("tiktoken")}),
            "preprocessing": {"document_shuffle_seed": 123, "text_column": "text",
                              "allowed_special": "all"},
            "packing": {"schema_version": PACKING_SCHEMA_VERSION,
                        "context_length": int(_settings["context_length"]),
                        "eot_id": 256 if _byte else 50256,
                        "tokenization_batch_size": 1000, "append_eot": True,
                        "window_overlap": 1,
                        "final_remainder": "emit_if_at_least_two_tokens"},
            "preparation_versions": {"datasets": version("datasets")},
            "loading": {
                "train_sampler": {"batch_size": int(_settings["batch_size"]),
                                  "shuffle": True, "seed": 123, "drop_last": False},
                "train_generator_seed": 123,
                "validation_batch_size": int(_settings["batch_size"]),
                "validation_drop_last": False,
            },
        }
        model_config = {key: int(_settings[key]) for key in
                        ("context_length", "emb_dim", "n_heads", "n_layers")}
        model_config.update(attention_backend="flex", vocab_size=257 if _byte else 50257)
        _cosine = _settings["lr_decay"] == "cosine"
        _warmup = int(_settings["warmup_tokens"])
        _sustain = int(_settings["sustain_tokens"]) if _cosine else 0
        _horizon = _warmup + _sustain + int(_settings["cooldown_tokens"]) if _cosine else 0
        training_config = {
            key: _settings[key] for key in (
                "weight_decay", "muon_learning_rate", "muon_weight_decay",
                "lr_decay", "min_lr_ratio", "drop_rate", "adaptive_clip", "clip_multiplier")
        }
        training_config.update({key: int(_settings[key]) for key in (
            "accumulation_steps", "clip_window", "clip_min_history", "eval_iter", "update_norm_interval")})
        training_config.update(
            learning_rate=_settings["adamw_learning_rate"],
            optimizer_type="muon" if _settings["optimizer_mode"] == "Muon + AdamW" else "adamw",
            warmup_tokens=_warmup, lr_sustain_tokens=_sustain, decay_tokens=_horizon,
            eval_tokens=(int(_settings["eval_tokens"]) or None),
            ce_chunk_size=("fused" if str(_settings["ce_chunk_size"]).startswith("fused")
                           else (int(str(_settings["ce_chunk_size"]).split()[0]) or None)),
            compile_model=bool(_settings["compile_model"]))
        LearningRateSchedule(**{key: training_config[key] for key in (
            "warmup_tokens", "lr_sustain_tokens", "decay_tokens", "lr_decay", "min_lr_ratio")})
        saved_progress = None
        saved_loader_specs = None
    # Older checkpoints retain their original source fingerprints for recovery.
    data_recipe.setdefault("source_cache", {"train": 0, "validation": 0} if model_path else
                           {"train": 1, "validation": 1})
    if new_data:
        data_recipe["source_cache"]["train"] = 1
    run_plan = {"recipe": data_recipe, "model_path": model_path, "new_data": new_data,
                "config": model_config, "training": training_config,
                "cache_dir": _settings["cache_dir"], "output_dir": _settings["output_dir"],
                "prefetch_groups": int(_settings.get("prefetch_groups", 2)),
                "upload_repo": repo_input.value.strip(),
                "parent_reference": {"repo": repo_input.value.strip(), "revision": checkpoint_revision,
                                     "filename": checkpoint_picker.value},
                "continuation": {"max_tokens": int(_settings.get("max_tokens", 0)),
                                 "max_updates": int(_settings.get("max_updates", 0)),
                                 "schedule": _settings.get("continuation_schedule", "Keep saved schedule"),
                                 "sustain_tokens": int(_settings.get("additional_sustain_tokens", 0)),
                                 "cooldown_tokens": int(_settings.get("additional_cooldown_tokens", 0)),
                                 "min_lr_ratio": _settings.get("continuation_min_lr_ratio", .1)},
                "checkpointing": {"every_evals": int(_settings["checkpoint_every_evals"]),
                                  "keep_recovery": int(_settings["checkpoint_keep"]),
                                  "lr_milestones": _settings["checkpoint_lr_milestones"],
                                  "upload": _settings["checkpoint_upload"]},
                "saved_loader_specs": saved_loader_specs,
                "resume_epoch_target": (saved_progress["epoch"] + 1 if saved_progress else None)}
    mo.md(f"**Plan:** {'next unseen chunk' if new_data else 'resume current chunk' if model_path else 'fresh run'}\n\n"
          f"Source rows: `{data_recipe['source_range']}`\n\nSaved progress: `{saved_progress}`\n\n"
          f"Optimizers: `{training_config['optimizer_type']}`; "
          f"AdamW peak LR: `{training_config['learning_rate']}`; "
          f"Muon peak LR: `{training_config.get('muon_learning_rate')}`\n\n"
          f"LR schedule: `{ {key: training_config.get(key) for key in ('lr_decay', 'warmup_tokens', 'lr_sustain_tokens', 'decay_tokens', 'min_lr_ratio')} }`\n\n"
          "Decay tokens above are the cumulative end of warmup + sustain + cooldown. "
          "Constant LR ignores sustain/cooldown. Saved configuration above is the starting point; "
          f"continuation policy: `{run_plan['continuation']}`.")
    return (run_plan,)


@app.cell
def _(ByteTokenizer, PACKING_SCHEMA_VERSION, run_plan, tiktoken, version):
    recipe = run_plan["recipe"]
    if recipe.get("preparation_versions", {}).get("datasets", version("datasets")) != version("datasets"):
        raise ValueError("Install the saved datasets library version before rebuilding this data recipe.")
    _spec = recipe["tokenizer"]
    if _spec.get("library", "tiktoken") == "decoder.ByteTokenizer":
        tokenizer = ByteTokenizer(encoding=_spec["encoding"],
                                  uppercase_marker=_spec.get("uppercase_marker", False))
    elif _spec.get("library", "tiktoken") == "tiktoken":
        if version("tiktoken") != _spec["library_version"]:
            raise ValueError(f"Install tiktoken=={_spec['library_version']} to reproduce this tokenizer.")
        tokenizer = tiktoken.get_encoding(_spec["encoding"])
    else:
        raise ValueError("Unsupported tokenizer library; restore its original implementation first.")
    if tokenizer.n_vocab != run_plan["config"]["vocab_size"]:
        raise ValueError("Tokenizer vocabulary differs from checkpoint")
    if tokenizer.eot_token != recipe["packing"]["eot_id"]:
        raise ValueError("Tokenizer EOT differs from saved packing")
    if recipe["packing"]["schema_version"] != PACKING_SCHEMA_VERSION:
        raise ValueError("Packing schema differs; use the checkpoint's original packing implementation.")
    for _key, _supported in {"append_eot": True, "window_overlap": 1,
                             "final_remainder": "emit_if_at_least_two_tokens"}.items():
        if recipe["packing"].get(_key, _supported) != _supported:
            raise ValueError(f"Unsupported saved packing setting: {_key}")
    if recipe["preprocessing"].get("allowed_special", "all") != "all":
        raise ValueError("This packing implementation requires allowed_special='all'.")
    return recipe, tokenizer


@app.cell
def _(Path, check_split_overlap, load_cached_source, recipe, run_plan):
    cache_root = Path(run_plan["cache_dir"]).expanduser()
    cache_root.mkdir(parents=True, exist_ok=True)
    check_split_overlap(
        recipe["dataset"], recipe["source_range"]["start_row"], recipe["source_range"]["row_count"],
        recipe["validation"], 0, recipe["validation"]["row_count"],
        name_a="train", name_b="validation",
    )
    val_data = load_cached_source(
        recipe["validation"], cache_root=cache_root, start_row=0,
        row_count=recipe["validation"]["row_count"],
        text_column=recipe["validation"]["text_column"],
    )
    if not len(val_data):
        raise ValueError("Validation range is empty")
    return cache_root, val_data


@app.cell
def _(CausalLMCollator, cache_root, pack_dataset, recipe, tokenizer, val_data):
    _packing = recipe["packing"]
    _context = _packing["context_length"]
    tokenized_val = pack_dataset(
        val_data, tokenizer,
        text_column=recipe["validation"]["text_column"],
        context_length=_context, eot_id=_packing["eot_id"],
        tokenization_batch_size=_packing.get("tokenization_batch_size", 1000),
        cache_dir=str(cache_root / "packed"),
    )
    collator = CausalLMCollator(_context, _packing["eot_id"])
    return collator, tokenized_val


@app.cell
def _(DataLoader, ShuffledRowGroupLoader, cache_root, collator, recipe, run_plan, tokenized_val, tokenizer, torch):
    _loading = recipe["loading"]
    _packing = recipe["packing"]
    _seed = recipe["preprocessing"]["document_shuffle_seed"]
    _sampler_cfg = _loading.get("train_stream") or _loading.get("train_sampler") or {}
    _batch_size = int(_sampler_cfg["batch_size"])
    _drop_last = bool(_sampler_cfg.get("drop_last", False))
    _shuffle = _seed is not None and bool(_sampler_cfg.get("shuffle", True))
    _stream_seed = int(_sampler_cfg.get("seed", 123 if _seed is None else _seed))
    _tokenizer_id = f"{recipe['tokenizer'].get('library', 'tiktoken')}:{recipe['tokenizer']['encoding']}:{recipe['tokenizer'].get('library_version', '')}"
    train_loader = ShuffledRowGroupLoader.from_source(
        recipe["dataset"], tokenizer,
        cache_root=cache_root,
        start_row=recipe["source_range"]["start_row"],
        row_count=recipe["source_range"]["row_count"],
        text_column=recipe["preprocessing"]["text_column"],
        batch_size=_batch_size,
        context_length=_packing["context_length"],
        eot_id=_packing["eot_id"],
        shuffle=_shuffle,
        seed=_stream_seed,
        drop_last=_drop_last,
        tokenization_batch_size=_packing.get("tokenization_batch_size", 1000),
        prefetch_groups=int(run_plan.get("prefetch_groups", 2)),
        tokenizer_id=_tokenizer_id,
    )
    if not run_plan["new_data"] and run_plan["model_path"] and train_loader.actual_row_count != recipe["source_range"]["row_count"]:
        raise ValueError("Recreated source range has a different document count")
    if train_loader.actual_row_count == 0:
        raise ValueError("No source data remains in the requested training range")
    val_loader = DataLoader(tokenized_val, batch_size=_loading["validation_batch_size"],
        shuffle=_loading.get("validation_shuffle", False),
        generator=(torch.Generator().manual_seed(123)
                   if _loading.get("validation_has_generator", False) else None),
        drop_last=_loading["validation_drop_last"], collate_fn=collator, num_workers=0)
    if run_plan["saved_loader_specs"]:
        from decoder.checkpoint import validate_resume_loader
        try:
            validate_resume_loader(val_loader, run_plan["saved_loader_specs"]["val"])
            if not run_plan["new_data"]:
                validate_resume_loader(train_loader, run_plan["saved_loader_specs"]["train"])
        except ValueError as exc:
            raise ValueError("Recreated data/loader differs from the saved checkpoint. "
                             "Use its original preparation code/cache; the notebook will not "
                             "silently change the dataset or bypass its fingerprint checks.") from exc
    return train_loader, val_loader


@app.cell
def _(mo, run_plan, train_loader):
    mo.output.append(mo.md(
        f"**Streaming ready:** {train_loader.actual_row_count:,} source documents across "
        f"{train_loader.num_groups:,} shuffled Parquet row groups "
        f"(prefetching {int(run_plan.get('prefetch_groups', 2))} ahead). "
        "Training starts as soon as the first row group downloads."
    ))
    return


@app.cell
def _(install_fa4, install_liger, run_plan, torch):
    fa4 = install_fa4() if run_plan["config"].get("attention_backend") == "fa4" else None
    if run_plan["training"].get("ce_chunk_size") == "fused" and torch.cuda.is_available():
        install_liger()
    return (fa4,)


@app.cell
def _(
    AutomaticCheckpointer, Decoder, Path, code_revision, continuation_checkpoint, datetime, deepcopy, fa4, hf_api,
    mo, recipe, run_plan, tokenizer, train_loader, val_data, val_loader, write_run_metrics,
):
    _cfg = run_plan["config"]
    _kernel = fa4.flash_attn_func if fa4 is not None else None
    _varlen_kernel = getattr(fa4, "flash_attn_varlen_func", None) if fa4 is not None else None
    if run_plan["model_path"] is None:
        model = Decoder(**{key: _cfg[key] for key in (
            "n_layers", "n_heads", "emb_dim", "context_length", "vocab_size", "attention_backend")},
            flash_attn_func=_kernel, flash_attn_varlen_func=_varlen_kernel, seed=42)
    else:
        # A tiny placeholder avoids allocating the full model twice on the GPU.
        # resume() loads the saved architecture and weights.
        model = Decoder(n_layers=1, n_heads=1, emb_dim=8, context_length=2, vocab_size=4)
    _recipe = deepcopy(recipe)
    _recipe["source_range"]["row_count"] = train_loader.actual_row_count
    _recipe["stream_plan"] = {"num_groups": train_loader.num_groups,
                              "actual_row_count": train_loader.actual_row_count}
    _recipe["bpb_eval"] = _recipe.get("bpb_eval", {"rows": 64})
    _bpb = (val_data[:_recipe["bpb_eval"]["rows"]][recipe["validation"]["text_column"]], tokenizer)
    _directory = Path(run_plan["output_dir"]).expanduser()
    _directory.mkdir(parents=True, exist_ok=True)
    run_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d_%H-%M-%S-%f_UTC")
    run_directory = _directory / run_id
    run_directory.mkdir(parents=True, exist_ok=True)
    checkpoint_path = str(run_directory / "model.pth")
    metrics_path = str(run_directory / "metrics.json")
    _policy = run_plan["checkpointing"]
    _continuation = run_plan["continuation"]
    _resume_path = run_plan["model_path"]
    _schedule_file = None
    if _resume_path is not None and _continuation['schedule'] != 'Keep saved schedule':
        _schedule_file = run_directory / '.continuation_input.pth'
        _new_phase = _continuation['schedule'] == 'Sustain then cooldown from current LR'
        continuation_checkpoint(_resume_path, _schedule_file,
            sustain_tokens=_continuation['sustain_tokens'] if _new_phase else 0,
            cooldown_tokens=_continuation['cooldown_tokens'] if _new_phase else 0,
            min_lr_ratio=_continuation['min_lr_ratio'], parent_reference=run_plan['parent_reference'])
        _resume_path = str(_schedule_file)
        # The modified checkpoint owns the appended schedule provenance.
        _recipe.pop('continuation_schedules', None)
    _recipe['continuation_budget'] = _continuation
    _recipe['checkpoint_policy'] = _policy
    _checkpointer = AutomaticCheckpointer(
        run_directory, run_id=run_id, every_evals=_policy["every_evals"],
        keep_recovery=_policy["keep_recovery"], metadata=_recipe, code_revision=code_revision,
        api=hf_api if _policy["upload"] else None, repo_id=run_plan["upload_repo"],
    )
    if run_plan["model_path"] is not None:
        _checkpointer.inherit_milestones(hf_api, run_plan['parent_reference'])
        _recipe['milestone_references'] = deepcopy(_checkpointer.milestone_references)
    try:
        if run_plan["model_path"] is not None:
            train_results = model.resume(
                _resume_path, train_loader, val_loader,
                max_tokens=_continuation['max_tokens'] or None,
                max_updates=_continuation['max_updates'] or None,
                new_data=run_plan["new_data"], flash_attn_func=_kernel,
                flash_attn_varlen_func=_varlen_kernel, bpb_eval=_bpb,
                on_evaluation=_checkpointer, checkpoint_lr_milestones=_policy["lr_milestones"],
                **({} if run_plan["new_data"] else {"num_epochs": run_plan["resume_epoch_target"]}))
        else:
            model.checkpoint_metadata = deepcopy(_recipe)
            train_results = model.train(
                train_loader, val_loader, num_epochs=1,
                bpb_eval=_bpb, on_evaluation=_checkpointer,
                checkpoint_lr_milestones=_policy["lr_milestones"], **run_plan["training"])
    finally:
        try:
            # Also retain the current source recipe on a safely interrupted run.
            if model.training_state:
                model.checkpoint_metadata.update(deepcopy(_recipe))
                if model.training_state.get("checkpoint_safe"):
                    model.save_checkpoint(checkpoint_path)
                    write_run_metrics(model, metrics_path, run_id=run_id,
                        status="training_complete" if model.training_state.get("epoch_complete") else "interrupted",
                        code_revision=code_revision)
                    print(f"Full checkpoint and metrics saved: {run_directory}")
                else:
                    print("Update was interrupted before a safe boundary. Resume the previous checkpoint.")
        finally:
            # Uploads overlap optimizer updates; only session exit waits for them.
            try:
                _checkpointer.close(model)
            finally:
                train_loader.close()
                if _schedule_file is not None:
                    _schedule_file.unlink(missing_ok=True)
                import gc as _gc
                _gc.collect()
                from decoder.streaming import _release_arrow_memory
                _release_arrow_memory()
    mo.md(f"Training finished. Full checkpoint: `{checkpoint_path}`")
    return checkpoint_path, metrics_path, model, run_directory, run_id, train_results


@app.cell
def _(final_report, model, mo, run_directory, run_id, save_training_figures, train_results):
    _parameters = sum(parameter.numel() for parameter in model.decoder_model.parameters())
    _cfg = model.training_config
    _title = (f"{run_id} — {_parameters / 1e6:.1f}M parameters, context {model.GPT_CONFIG['context_length']}"
              f"\nAccumulation {_cfg['accumulation_steps']} | AdamW peak LR {_cfg['learning_rate']:g} | "
              f"{('Muon peak LR ' + str(_cfg.get('muon_learning_rate') or _cfg['learning_rate'])) if _cfg['optimizer_type'] == 'muon' else 'AdamW only'}")
    _figures = save_training_figures(model.training_history, train_results, run_directory, title=_title)
    for _filename, _figure in _figures.items():
        mo.output.append(mo.md(f"**{_filename}**"))
        mo.output.append(_figure)
    mo.output.append(mo.md("Parameter gradients are sampled **after clipping**; update/weight ratios "
                          "measure actual optimizer updates. Best-value markers use scheduled validation evaluations; "
                          "final full-loader metrics are listed separately. Older checkpoints may lack gradient samples."))
    mo.output.append(mo.ui.table([
        {key: value for key, value in record.items()
         if key not in ("loss_by_pos", "train_loss_by_pos", "position_counts")}
        for record in model.evaluation_history
    ]))
    plot_artifacts = list(_figures)
    return (plot_artifacts,)


@app.cell
def _(
    CausalLMCollator, DataLoader, cache_root, check_split_overlap, checkpoint_path, code_revision,
    evaluate_split, hf_api, load_cached_source, metrics_path, mo, model,
    pack_dataset, recipe, run_id, tokenizer, val_data, val_loader, write_run_metrics,
):
    # Automatically evaluate validation and held-out test data after training.
    _spec = model.checkpoint_metadata.get("test") or {
        "repo": "PleIAs/common_corpus", "config": None, "split": "train",
        "revision": hf_api.dataset_info("PleIAs/common_corpus").sha,
        "language": "English", "row_count": 60_000, "text_column": "text",
    }
    check_split_overlap(
        recipe["dataset"], recipe["source_range"]["start_row"], recipe["source_range"]["row_count"],
        _spec, 0, _spec["row_count"], name_a="train", name_b="test",
    )
    _test_data = _packed = _loader = None
    try:
        _test_data = load_cached_source(
            _spec, cache_root=cache_root, row_count=_spec["row_count"],
            text_column=_spec["text_column"], filters={"language": _spec["language"]},
        )
        _packing = recipe["packing"]
        _packed = pack_dataset(_test_data, tokenizer, _packing["context_length"],
            eot_id=_packing["eot_id"], text_column=_spec["text_column"],
            tokenization_batch_size=_packing.get("tokenization_batch_size", 1000),
            cache_dir=str(cache_root / "packed"))
        _loader = DataLoader(_packed, batch_size=recipe["loading"]["validation_batch_size"],
            collate_fn=CausalLMCollator(_packing["context_length"], _packing["eot_id"]))
        _bpb_rows = model.checkpoint_metadata.get("bpb_eval", {}).get("rows", 64)
        for _split, _eval_loader, _data, _source in (
            ("validation", val_loader, val_data, recipe["validation"]),
            ("test", _loader, _test_data, _spec),
        ):
            print(f"Evaluating {_split} automatically...")
            _metrics = evaluate_split(model, _eval_loader,
                _data[_source["text_column"]], tokenizer, bpb_rows=_bpb_rows)
            model.record_evaluation(_metrics, split=_split, metadata=_source)
            print(f"{_split}: loss={_metrics['loss']:.4f}, "
                  f"token_accuracy={_metrics['token_accuracy']:.2%}, perplexity={_metrics['perplexity']:.2f}, "
                  f"bits/byte={_metrics['bits_per_byte']:.4f}")
        model.checkpoint_metadata["test"] = _spec
        model.save_checkpoint(checkpoint_path)
        final_report = write_run_metrics(model, metrics_path, run_id=run_id,
                                         status="evaluated", code_revision=code_revision)
    finally:
        _loader = _packed = _test_data = None
        model.cleanup_memory()
        import gc as _gc
        _gc.collect()
        from decoder.streaming import _release_arrow_memory
        _release_arrow_memory()
    mo.vstack([
        mo.md(f"**Final evaluation: loss and token accuracy** — results saved to `{metrics_path}`"),
        mo.ui.table([{"split": split, **{key: value for key, value in metrics.items() if key not in ('accuracy', 'token_accuracy')},
                      "token_accuracy_percent": (round(metrics['token_accuracy'] * 100, 4)
                                                  if metrics.get('token_accuracy') is not None else None)}
                     for split, metrics in final_report["summary"].items()]),
    ])
    return (final_report,)


@app.cell
def _(final_report, plot_artifacts, mo, run_directory, run_id, run_plan, hf_api, upload_run):
    # This cell can be retried on its own if the network upload fails.
    upload_commit = upload_run(hf_api, run_plan["upload_repo"], run_directory, run_id)
    mo.md(f"**Uploaded checkpoint and metrics:** "
          f"[{run_plan['upload_repo']}/{run_id}]"
          f"(https://huggingface.co/{run_plan['upload_repo']}/tree/main/{run_id})")
    return (upload_commit,)


if __name__ == "__main__":
    app.run()
