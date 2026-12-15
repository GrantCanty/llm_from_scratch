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
    import colorsys
    import datetime
    import gc
    import importlib
    import json
    import math
    import os
    import shutil
    import subprocess
    import sys
    from copy import deepcopy
    from importlib.metadata import version
    from pathlib import Path

    import datasets
    import huggingface_hub as hub
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    import marimo as mo
    import numpy as np
    import tiktoken
    import torch
    from torch.utils.data import DataLoader

    return (
        DataLoader, Path, colorsys, datasets, datetime, deepcopy, gc, hub,
        importlib, json, math, mcolors, mo, np, os, plt, shutil, subprocess,
        sys, tiktoken, torch, version,
    )


@app.cell
def _(Path, importlib, shutil, subprocess, sys):
    # Molab can persist source files without .git between sessions.
    # Always refresh this checkout; caches and outputs live outside it.
    code_repo = Path("/marimo/llm_from_scratch")
    if code_repo.is_symlink():
        code_repo.unlink()
    elif code_repo.exists():
        shutil.rmtree(code_repo)
    code_repo.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "https://github.com/GrantCanty/llm_from_scratch.git", str(code_repo)],
        check=True,
    )
    code_revision = subprocess.check_output(
        ["git", "-C", str(code_repo), "rev-parse", "HEAD"], text=True,
    ).strip()
    for _name in list(sys.modules):
        if (_name == "decoder" or _name.startswith("decoder.")
                or _name == "llm_from_scratch" or _name.startswith("llm_from_scratch.")):
            del sys.modules[_name]
    sys.path.insert(0, str(code_repo))
    importlib.invalidate_caches()
    print(f"Fresh grid-search checkout: {code_repo} @ {code_revision}")
    return code_repo, code_revision


@app.cell
def _(code_repo):
    if not (code_repo / "decoder" / "training_session.py").is_file():
        raise RuntimeError(
            "The GitHub checkout is missing decoder/training_session.py. "
            "Commit and push your changes before running in Molab."
        )
    from decoder import Decoder
    from decoder.molab_runtime import install_fa4, install_liger
    from decoder.packing import CausalLMCollator, PACKING_SCHEMA_VERSION, pack_dataset
    from decoder.schedules import LearningRateSchedule
    from decoder.source_cache import check_split_overlap, load_cached_source
    from decoder.streaming import ShuffledRowGroupLoader, _release_arrow_memory as release_arrow_memory
    from decoder.tokenizers import ByteTokenizer
    from decoder.training_session import evaluate_split, write_run_metrics

    return (
        ByteTokenizer, CausalLMCollator, Decoder, LearningRateSchedule,
        PACKING_SCHEMA_VERSION, ShuffledRowGroupLoader, release_arrow_memory,
        check_split_overlap, evaluate_split, install_fa4, install_liger, load_cached_source,
        pack_dataset, write_run_metrics,
    )


@app.cell
def _(mo):
    mo.md("""
    # Controlled Grid Search

    Edit `EXPERIMENTS` in the cell below to define **base** configs (`parent=None`)
    and **child** variants (`parent="<base_name>"`). Children automatically inherit
    their parent's `params` and only need to list overrides.

    Each config is trained on the exact same `runs_per_config` **sequential,
    disjoint row slices** (e.g., `rows_per_run=75_000` with `runs_per_config=4`
    runs `0–75k`, `75k–150k`, `150k–225k`, and `225k–300k`). Combined validation
    plots group every base and its children into the same color family with
    discernable shades and line styles.

    **Tip for cooldown tests:** set `rows_per_run` slightly larger than needed
    and set `max_tokens_per_run` to your exact target horizon
    (`warmup_tokens + lr_sustain_tokens + cooldown_tokens`) so every run finishes
    cooldown cleanly at the same token count.
    """)
    return


@app.cell
def _():
    # Edit this list to configure your grid search.
    # Use cooldown_tokens for convenience: decay_tokens is computed automatically as
    # warmup_tokens + lr_sustain_tokens + cooldown_tokens (when lr_decay == "cosine").
    EXPERIMENTS = [
        # 1) Top winner from run_1: AdamW=8e-4, Muon=1.6e-3 (2x)
        {
            "name": "high_muon_2x_warmup_0",
            "parent": None,
            "params": {
                "optimizer_type": "muon",
                "learning_rate": 0.0008,
                "muon_learning_rate": 0.0016,
                "muon_weight_decay": 0.1,
                "weight_decay": 0.1,
                "lr_decay": "cosine",
                "warmup_tokens": 0,
                "lr_sustain_tokens": 0,
                "cooldown_tokens": 0,
                "min_lr_ratio": 0.1,
                "adaptive_clip": True,
                "clip_multiplier": 2.0,
            },
        },
        {
            "name": "high_muon_2x_warmup_1.5M",
            "parent": "high_muon_2x_warmup_0",
            "params": {"warmup_tokens": 1_500_000},
        },
        {
            "name": "high_muon_2x_warmup_3M",
            "parent": "high_muon_2x_warmup_0",
            "params": {"warmup_tokens": 3_000_000},
        },
        {
            "name": "high_muon_2x_warmup_6M",
            "parent": "high_muon_2x_warmup_0",
            "params": {"warmup_tokens": 6_000_000},
        },

        # 2) Close #2 from run_1: AdamW=8e-4, Muon=1.2e-3 (1.5x)
        {
            "name": "high_muon_1.5x_warmup_0",
            "parent": None,
            "params": {
                "optimizer_type": "muon",
                "learning_rate": 0.0008,
                "muon_learning_rate": 0.0012,
                "muon_weight_decay": 0.1,
                "weight_decay": 0.1,
                "lr_decay": "cosine",
                "warmup_tokens": 0,
                "lr_sustain_tokens": 0,
                "cooldown_tokens": 0,
                "min_lr_ratio": 0.1,
                "adaptive_clip": True,
                "clip_multiplier": 2.0,
            },
        },
        {
            "name": "high_muon_1.5x_warmup_1.5M",
            "parent": "high_muon_1.5x_warmup_0",
            "params": {"warmup_tokens": 1_500_000},
        },
        {
            "name": "high_muon_1.5x_warmup_3M",
            "parent": "high_muon_1.5x_warmup_0",
            "params": {"warmup_tokens": 3_000_000},
        },
        {
            "name": "high_muon_1.5x_warmup_6M",
            "parent": "high_muon_1.5x_warmup_0",
            "params": {"warmup_tokens": 6_000_000},
        },

        # 3) #3 from run_1: AdamW=6e-4, Muon=1.5e-3 (2.5x)
        {
            "name": "mid_muon_2.5x_warmup_0",
            "parent": None,
            "params": {
                "optimizer_type": "muon",
                "learning_rate": 0.0006,
                "muon_learning_rate": 0.0015,
                "muon_weight_decay": 0.1,
                "weight_decay": 0.1,
                "lr_decay": "cosine",
                "warmup_tokens": 0,
                "lr_sustain_tokens": 0,
                "cooldown_tokens": 0,
                "min_lr_ratio": 0.1,
                "adaptive_clip": True,
                "clip_multiplier": 2.0,
            },
        },
        {
            "name": "mid_muon_2.5x_warmup_1.5M",
            "parent": "mid_muon_2.5x_warmup_0",
            "params": {"warmup_tokens": 1_500_000},
        },
        {
            "name": "mid_muon_2.5x_warmup_3M",
            "parent": "mid_muon_2.5x_warmup_0",
            "params": {"warmup_tokens": 3_000_000},
        },
        {
            "name": "mid_muon_2.5x_warmup_6M",
            "parent": "mid_muon_2.5x_warmup_0",
            "params": {"warmup_tokens": 6_000_000},
        },

        # 4) #4 from run_1: AdamW=8e-4, Muon=2.0e-3 (2.5x)
        {
            "name": "high_muon_2.5x_warmup_0",
            "parent": None,
            "params": {
                "optimizer_type": "muon",
                "learning_rate": 0.0008,
                "muon_learning_rate": 0.0020,
                "muon_weight_decay": 0.1,
                "weight_decay": 0.1,
                "lr_decay": "cosine",
                "warmup_tokens": 0,
                "lr_sustain_tokens": 0,
                "cooldown_tokens": 0,
                "min_lr_ratio": 0.1,
                "adaptive_clip": True,
                "clip_multiplier": 2.0,
            },
        },
        {
            "name": "high_muon_2.5x_warmup_1.5M",
            "parent": "high_muon_2.5x_warmup_0",
            "params": {"warmup_tokens": 1_500_000},
        },
        {
            "name": "high_muon_2.5x_warmup_3M",
            "parent": "high_muon_2.5x_warmup_0",
            "params": {"warmup_tokens": 3_000_000},
        },
        {
            "name": "high_muon_2.5x_warmup_6M",
            "parent": "high_muon_2.5x_warmup_0",
            "params": {"warmup_tokens": 6_000_000},
        },

        # 5) #5 from run_1: AdamW=6e-4, Muon=1.2e-3 (2x)
        {
            "name": "mid_muon_2x_warmup_0",
            "parent": None,
            "params": {
                "optimizer_type": "muon",
                "learning_rate": 0.0006,
                "muon_learning_rate": 0.0012,
                "muon_weight_decay": 0.1,
                "weight_decay": 0.1,
                "lr_decay": "cosine",
                "warmup_tokens": 0,
                "lr_sustain_tokens": 0,
                "cooldown_tokens": 0,
                "min_lr_ratio": 0.1,
                "adaptive_clip": True,
                "clip_multiplier": 2.0,
            },
        },
        {
            "name": "mid_muon_2x_warmup_1.5M",
            "parent": "mid_muon_2x_warmup_0",
            "params": {"warmup_tokens": 1_500_000},
        },
        {
            "name": "mid_muon_2x_warmup_3M",
            "parent": "mid_muon_2x_warmup_0",
            "params": {"warmup_tokens": 3_000_000},
        },
        {
            "name": "mid_muon_2x_warmup_6M",
            "parent": "mid_muon_2x_warmup_0",
            "params": {"warmup_tokens": 6_000_000},
        },
    ]
    return (EXPERIMENTS,)


@app.cell
def _(EXPERIMENTS, deepcopy):
    def resolve_experiments(specs):
        allowed_keys = {"name", "parent", "params"}
        by_name = {}
        resolved = []
        for spec in specs:
            name = spec["name"]
            unknown = set(spec) - allowed_keys
            if unknown:
                raise ValueError(
                    f"Experiment {name!r} has unknown top-level key(s) {sorted(unknown)}; "
                    "put training overrides inside 'params': {...}."
                )
            if name in by_name:
                raise ValueError(f"Duplicate experiment name: {name!r}")
            raw_params = spec.get("params", {})
            if not isinstance(raw_params, dict):
                raise ValueError(f"Experiment {name!r} 'params' must be a dict.")
            parent = spec.get("parent")
            if parent is None:
                params = deepcopy(raw_params)
                root = name
            else:
                if parent not in by_name:
                    raise ValueError(
                        f"Experiment {name!r} references parent {parent!r} "
                        "which must be defined earlier in EXPERIMENTS."
                    )
                params = deepcopy(by_name[parent]["params"])
                params.update(deepcopy(raw_params))
                root = by_name[parent]["root"]
            entry = {"name": name, "parent": parent, "root": root, "params": params}
            by_name[name] = entry
            resolved.append(entry)
        return resolved

    resolved_experiments = resolve_experiments(EXPERIMENTS)
    return (resolved_experiments,)


@app.cell
def _(mo):
    load_setup_path = mo.ui.text(
        value="",
        label="Load setup from previous grid_results.json (optional — pre-fills form below)",
        full_width=True,
    )
    load_setup_path
    return (load_setup_path,)


@app.cell
def _(Path, json, load_setup_path, mo, resolved_experiments):
    _prev = {}
    _status_msg = None
    _src = load_setup_path.value.strip()
    if _src:
        _path = Path(_src).expanduser()
        if not _path.is_file():
            _status_msg = f"⚠️ File not found: `{_path}` — using defaults."
        else:
            with open(_path, "r", encoding="utf-8") as _f:
                _payload = json.load(_f)
            if "form_settings" in _payload:
                _prev = _payload["form_settings"]
                _status_msg = (
                    f"Loaded setup from `{_path}` (grid_id: `{_payload.get('grid_id', 'unknown')}`). "
                    "`resume_grid_dir` left blank so this starts a new grid run."
                )
            else:
                _status_msg = f"⚠️ `{_path}` has no `form_settings` field (created before snapshot support) — using defaults."

    def _get(key, default):
        return _prev.get(key, default)

    _names = ", ".join(
        f"`{e['name']}`" + (f" (child of `{e['parent']}`)" if e["parent"] else " (base)")
        for e in resolved_experiments
    )
    settings = mo.ui.dictionary({
        "runs_per_config": mo.ui.number(start=1, value=_get("runs_per_config", 4), label="Sequential row-chunk runs per config"),
        "rows_per_run": mo.ui.number(start=1, value=_get("rows_per_run", 80_000), label="Training rows per run chunk"),
        "start_row": mo.ui.number(start=0, value=_get("start_row", 0), label="Starting source row offset"),
        "max_tokens_per_run": mo.ui.number(
            start=0, value=_get("max_tokens_per_run", 50_000_000),
            label="Optional exact token cap per run (0 = full chunk); overshoot rows_per_run for cooldown tests",
        ),
        "validation_rows": mo.ui.number(start=1, value=_get("validation_rows", 15_000), label="Validation rows (shared across all runs)"),
        "tokenizer": mo.ui.dropdown(options=["gpt2", "byte-utf8"], value=_get("tokenizer", "gpt2"), label="Tokenizer"),
        "attention_backend": mo.ui.dropdown(options=["flex", "sdpa", "fa4"], value=_get("attention_backend", "flex"), label="Attention backend"),
        "context_length": mo.ui.number(start=8, value=_get("context_length", 1024), label="Context length"),
        "emb_dim": mo.ui.number(start=16, value=_get("emb_dim", 768), label="Embedding dimension"),
        "n_heads": mo.ui.number(start=1, value=_get("n_heads", 12), label="Attention heads"),
        "n_layers": mo.ui.number(start=1, value=_get("n_layers", 14), label="Layers"),
        "batch_size": mo.ui.number(start=1, value=_get("batch_size", 32), label="Microbatch size"),
        "accumulation_steps": mo.ui.number(start=1, value=_get("accumulation_steps", 1), label="Gradient accumulation steps"),
        "ce_chunk_size": mo.ui.dropdown(
            options=["4096", "8192", "16384", "32768", "0 (off)", "fused (liger)"],
            value=str(_get("ce_chunk_size", "fused (liger)")),
            label="Cross-entropy mode (4096 = low VRAM, 0 = unchunked max speed)",
        ),
        "compile_model": mo.ui.checkbox(value=_get("compile_model", True), label="Compile training backbone (torch.compile, static shapes; ~30-60s warmup on step 1)"),
        "drop_rate": mo.ui.number(start=0, stop=0.99, step=0.01, value=_get("drop_rate", 0.1), label="Dropout"),
        "eval_tokens": mo.ui.number(start=1, value=_get("eval_tokens", 1_000_000), label="Evaluate every N scored tokens"),
        "eval_iter": mo.ui.number(start=1, value=_get("eval_iter", 1), label="Batches per evaluation"),
        "bpb_rows": mo.ui.number(start=1, value=_get("bpb_rows", 64), label="Validation docs scored for val_bpb"),
        "run_test_eval": mo.ui.checkbox(value=_get("run_test_eval", False), label="Run held-out test eval (PleIAs/common_corpus) after each run"),
        "test_rows": mo.ui.number(start=1, value=_get("test_rows", 60_000), label="Test rows (used when test eval is enabled)"),
        "update_norm_interval": mo.ui.number(start=0, value=_get("update_norm_interval", 0), label="Gradient/update diagnostics interval (0 disables)"),
        "seed": mo.ui.number(start=0, value=_get("seed", 42), label="Base model seed"),
        "increment_seed_per_chunk": mo.ui.checkbox(value=_get("increment_seed_per_chunk", False), label="Use seed + chunk_index across runs"),
        "prefetch_groups": mo.ui.number(start=0, value=_get("prefetch_groups", 4), label="Prefetched Parquet row groups"),
        "save_individual_plots": mo.ui.checkbox(value=_get("save_individual_plots", False), label="Keep per-run metrics.json files on disk"),
        "cache_dir": mo.ui.text(value=_get("cache_dir", "/cache/llm_by_scratch"), label="Persistent cache directory"),
        "output_dir": mo.ui.text(value=_get("output_dir", "/outputs/llm_by_scratch/grid_search"), label="Grid search output directory"),
        "resume_grid_dir": mo.ui.text(value="", label="Resume existing grid directory (optional; skips completed/diverged runs)"),
        "upload_to_hf": mo.ui.checkbox(value=_get("upload_to_hf", True), label="Upload grid results and plots to Hugging Face"),
        "upload_repo": mo.ui.text(value=_get("upload_repo", "cheoso/gpt_test"), label="Hugging Face model repository"),
    }).form(submit_button_label="Run grid search")

    _parts = [mo.md(f"**Loaded {len(resolved_experiments)} experiments:** {_names}")]
    if _status_msg:
        _parts.append(mo.md(_status_msg))
    _parts.append(settings)
    mo.vstack(_parts)
    return (settings,)


@app.cell
def _(
    ByteTokenizer, CausalLMCollator, DataLoader, Decoder,
    LearningRateSchedule, PACKING_SCHEMA_VERSION, Path,
    ShuffledRowGroupLoader, check_split_overlap, code_revision, datetime,
    deepcopy, evaluate_split, gc, hub, install_fa4, install_liger, json, mo, pack_dataset,
    release_arrow_memory, resolved_experiments, settings, tiktoken, torch,
    version, write_run_metrics,
):
    mo.stop(settings.value is None, mo.md("Configure and submit the form above to start the grid search."))
    _s = settings.value
    _runs = int(_s["runs_per_config"])
    _rows_per_run = int(_s["rows_per_run"])
    _start_row = int(_s["start_row"])
    _max_tokens = int(_s["max_tokens_per_run"]) or None
    _byte = _s["tokenizer"] == "byte-utf8"
    _context = int(_s["context_length"])
    _eot_id = 256 if _byte else 50256
    _batch_size = int(_s["batch_size"])
    _cache_root = Path(_s["cache_dir"]).expanduser()
    _cache_root.mkdir(parents=True, exist_ok=True)
    _hf_token = None
    _hf_api = hub.HfApi(token=_hf_token)
    _revision = _hf_api.dataset_info("HuggingFaceFW/fineweb").sha

    _dataset_spec = {
        "repo": "HuggingFaceFW/fineweb", "config": "CC-MAIN-2013-20",
        "split": "train", "revision": _revision,
    }
    _val_spec = {
        "repo": "HuggingFaceFW/fineweb", "config": "CC-MAIN-2013-48",
        "split": "train", "revision": _revision,
        "row_count": int(_s["validation_rows"]), "text_column": "text",
    }
    _total_rows = _runs * _rows_per_run
    check_split_overlap(
        _dataset_spec, _start_row, _total_rows,
        _val_spec, 0, _val_spec["row_count"],
        name_a="train_grid", name_b="validation",
    )

    if _byte:
        _tokenizer = ByteTokenizer(encoding="utf-8", uppercase_marker=False)
        _tokenizer_id = "decoder.ByteTokenizer:utf-8:1"
    else:
        _tokenizer = tiktoken.get_encoding("gpt2")
        _tokenizer_id = f"tiktoken:gpt2:{version('tiktoken')}"

    _val_data = load_cached_source(
        _val_spec, cache_root=_cache_root, start_row=0,
        row_count=_val_spec["row_count"], text_column="text",
    )
    _tokenized_val = pack_dataset(
        _val_data, _tokenizer, text_column="text",
        context_length=_context, eot_id=_eot_id,
        tokenization_batch_size=1000, cache_dir=str(_cache_root / "packed"),
    )
    _collator = CausalLMCollator(_context, _eot_id)
    _val_loader = DataLoader(
        _tokenized_val, batch_size=_batch_size, shuffle=False,
        drop_last=False, collate_fn=_collator, num_workers=0,
    )
    _bpb_texts = _val_data[:int(_s["bpb_rows"])]["text"]
    _bpb = (_bpb_texts, _tokenizer)

    _test_spec = None
    _test_data = None
    _packed_test = None
    _test_loader = None
    if _s["run_test_eval"]:
        _test_spec = {
            "repo": "PleIAs/common_corpus", "config": None, "split": "train",
            "revision": _hf_api.dataset_info("PleIAs/common_corpus").sha,
            "language": "English", "row_count": int(_s["test_rows"]), "text_column": "text",
        }
        check_split_overlap(
            _dataset_spec, _start_row, _total_rows,
            _test_spec, 0, _test_spec["row_count"],
            name_a="train_grid", name_b="test",
        )
        _test_data = load_cached_source(
            _test_spec, cache_root=_cache_root, row_count=_test_spec["row_count"],
            text_column=_test_spec["text_column"], filters={"language": _test_spec["language"]},
        )
        _packed_test = pack_dataset(
            _test_data, _tokenizer, _context,
            eot_id=_eot_id, text_column=_test_spec["text_column"],
            tokenization_batch_size=1000, cache_dir=str(_cache_root / "packed"),
        )
        _test_loader = DataLoader(
            _packed_test, batch_size=_batch_size, shuffle=False,
            drop_last=False, collate_fn=_collator, num_workers=0,
        )

    _backend = _s["attention_backend"]
    _fa4 = install_fa4() if _backend == "fa4" else None
    _kernel = _fa4.flash_attn_func if _fa4 is not None else None
    _varlen_kernel = getattr(_fa4, "flash_attn_varlen_func", None) if _fa4 is not None else None

    _base_model_cfg = {
        "n_layers": int(_s["n_layers"]),
        "n_heads": int(_s["n_heads"]),
        "emb_dim": int(_s["emb_dim"]),
        "context_length": _context,
        "vocab_size": 257 if _byte else 50257,
        "attention_backend": _backend,
    }

    _resume_dir = _s["resume_grid_dir"].strip()
    if _resume_dir:
        grid_dir = Path(_resume_dir).expanduser()
        _results_file = grid_dir / "grid_results.json"
        if not _results_file.is_file():
            raise FileNotFoundError(f"Resume grid_results.json not found: {_results_file}")
        with open(_results_file, "r", encoding="utf-8") as _f:
            grid_results = json.load(_f)
        grid_id = grid_results["grid_id"]
        print(f"Resuming grid search {grid_id} from {_results_file}")
    else:
        grid_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d_%H-%M-%S_UTC")
        grid_dir = Path(_s["output_dir"]).expanduser() / grid_id
        grid_dir.mkdir(parents=True, exist_ok=True)
        _results_file = grid_dir / "grid_results.json"
        grid_results = {
            "grid_id": grid_id,
            "code_revision": code_revision,
            "runs_per_config": _runs,
            "rows_per_run": _rows_per_run,
            "start_row": _start_row,
            "max_tokens_per_run": _max_tokens,
            "model_config": _base_model_cfg,
            "form_settings": dict(_s),
            "dataset_spec": _dataset_spec,
            "val_spec": _val_spec,
            "test_spec": _test_spec,
            "experiments": [],
        }

    def _build_train_kwargs(exp_name, exp_params):
        p = deepcopy(exp_params)
        lr_decay = p.get("lr_decay", "cosine")
        warmup_tokens = int(p.get("warmup_tokens", 0))
        sustain_tokens = int(p.get("lr_sustain_tokens", 0)) if lr_decay == "cosine" else 0
        if "decay_tokens" in p:
            decay_tokens = int(p["decay_tokens"])
        elif lr_decay == "cosine":
            cooldown_tokens = int(p.get("cooldown_tokens", 0))
            if cooldown_tokens > 0:
                decay_tokens = warmup_tokens + sustain_tokens + cooldown_tokens
            else:
                # No cooldown requested: run constant LR after warmup.
                lr_decay = "constant"
                sustain_tokens = 0
                decay_tokens = 0
        else:
            decay_tokens = 0
        p.pop("cooldown_tokens", None)
        eff_max_tokens = p.pop("max_tokens", _max_tokens)
        eff_max_tokens = int(eff_max_tokens) if eff_max_tokens else None
        schedule_horizon = max(decay_tokens, warmup_tokens + sustain_tokens)
        if eff_max_tokens is not None and schedule_horizon > eff_max_tokens:
            raise ValueError(
                f"Experiment {exp_name!r} schedule spans {schedule_horizon:,} tokens "
                f"(warmup={warmup_tokens:,}, sustain={sustain_tokens:,}, decay_end={decay_tokens:,}), "
                f"which exceeds max_tokens={eff_max_tokens:,}. Increase max_tokens_per_run (or set to 0) "
                "or shorten the schedule."
            )
        kwargs = {
            "num_epochs": 1,
            "eval_tokens": int(p.pop("eval_tokens", _s["eval_tokens"])),
            "eval_iter": int(p.pop("eval_iter", _s["eval_iter"])),
            "drop_rate": float(p.pop("drop_rate", _s["drop_rate"])),
            "accumulation_steps": int(p.pop("accumulation_steps", _s["accumulation_steps"])),
            "ce_chunk_size": (
                lambda v: None if v is None else (
                    "fused" if str(v).startswith("fused") else (int(str(v).split()[0]) or None)
                )
            )(p.pop("ce_chunk_size", _s["ce_chunk_size"])),
            "compile_model": bool(p.pop("compile_model", _s["compile_model"])),
            "update_norm_interval": int(p.pop("update_norm_interval", _s["update_norm_interval"])),
            "max_tokens": eff_max_tokens,
            "lr_decay": lr_decay,
            "warmup_tokens": warmup_tokens,
            "lr_sustain_tokens": sustain_tokens,
            "decay_tokens": decay_tokens,
            "min_lr_ratio": float(p.get("min_lr_ratio", 0.1)),
        }
        # Pass through any remaining optimizer/clipping/schedule overrides.
        for key, value in p.items():
            if key not in ("lr_decay", "warmup_tokens", "lr_sustain_tokens", "decay_tokens", "min_lr_ratio"):
                kwargs[key] = value
        # Validate schedule upfront before downloading/training.
        LearningRateSchedule(
            warmup_tokens=kwargs["warmup_tokens"],
            lr_sustain_tokens=kwargs["lr_sustain_tokens"],
            decay_tokens=kwargs["decay_tokens"],
            lr_decay=kwargs["lr_decay"],
            min_lr_ratio=kwargs["min_lr_ratio"],
        )
        return kwargs

    _planned_kwargs = {
        _exp["name"]: _build_train_kwargs(_exp["name"], _exp["params"])
        for _exp in resolved_experiments
    }
    if torch.cuda.is_available() and any(kw.get("ce_chunk_size") == "fused" for kw in _planned_kwargs.values()):
        install_liger()

    _existing_by_name = {entry["name"]: entry for entry in grid_results["experiments"]}
    _total_jobs = len(resolved_experiments) * _runs
    _job_idx = 0
    for _exp in resolved_experiments:
        if _exp["name"] in _existing_by_name:
            _exp_entry = _existing_by_name[_exp["name"]]
        else:
            _exp_entry = {
                "name": _exp["name"],
                "parent": _exp["parent"],
                "root": _exp["root"],
                "params": _exp["params"],
                "runs": [],
            }
            grid_results["experiments"].append(_exp_entry)
            _existing_by_name[_exp["name"]] = _exp_entry
        _completed_indices = {
            r["run_index"] for r in _exp_entry["runs"]
            if r.get("status", "complete") in ("complete", "diverged")
        }
        _train_kwargs = _planned_kwargs[_exp["name"]]

        for _r in range(_runs):
            _job_idx += 1
            if _r in _completed_indices:
                print(f"=== [{_job_idx}/{_total_jobs}] {_exp['name']} | run {_r + 1}/{_runs} — skipped (already done) ===")
                continue
            _chunk_start = _start_row + _r * _rows_per_run
            _chunk_seed = int(_s["seed"]) + (_r if _s["increment_seed_per_chunk"] else 0)
            print(
                f"\n=== [{_job_idx}/{_total_jobs}] {_exp['name']} | run {_r + 1}/{_runs} "
                f"| rows [{_chunk_start:,}, {_chunk_start + _rows_per_run:,}) | seed={_chunk_seed} ==="
            )
            _train_loader = None
            _model = None
            try:
                _train_loader = ShuffledRowGroupLoader.from_source(
                    _dataset_spec, _tokenizer,
                    cache_root=_cache_root,
                    start_row=_chunk_start,
                    row_count=_rows_per_run,
                    text_column="text",
                    batch_size=_batch_size,
                    context_length=_context,
                    eot_id=_eot_id,
                    shuffle=True,
                    seed=123,
                    drop_last=False,
                    tokenization_batch_size=1000,
                    prefetch_groups=int(_s["prefetch_groups"]),
                    tokenizer_id=_tokenizer_id,
                )
                _model = Decoder(
                    **_base_model_cfg,
                    flash_attn_func=_kernel,
                    flash_attn_varlen_func=_varlen_kernel,
                    seed=_chunk_seed,
                )
                _diverged = False
                _error_msg = None
                try:
                    _model.train(_train_loader, _val_loader, bpb_eval=_bpb, **_train_kwargs)
                except FloatingPointError as _exc:
                    _diverged = True
                    _error_msg = str(_exc)
                    print(f"!!! DIVERGED: {_exp['name']} run {_r + 1}: {_error_msg} — continuing grid search.")

                _history = _model.evaluation_history
                _obs_by_update = {
                    int(h["update"]): h for h in _model.training_history if "update" in h
                }
                _curve = []
                for row in _history:
                    if row.get("split") != "validation":
                        continue
                    _upd = int(row["update"])
                    _obs = _obs_by_update.get(_upd, {})
                    _curve.append({
                        "scored_tokens": int(row["scored_tokens"]),
                        "update": _upd,
                        "val_loss": float(row["loss"]),
                        "val_perplexity": float(row["perplexity"]),
                        "val_accuracy": float(row["accuracy"]),
                        "val_bpb": (float(row["bits_per_byte"]) if row.get("bits_per_byte") is not None else None),
                        "grad_norm": (float(_obs["grad_norm"]) if _obs.get("grad_norm") is not None else None),
                        "clip_factor": (float(_obs["clip_factor"]) if _obs.get("clip_factor") is not None else None),
                    })
                _tok_rates = [row["tokens_per_second"] for row in _model.training_history if row.get("tokens_per_second")]
                _clips = [row["clip_factor"] for row in _model.training_history if row.get("clip_factor") is not None]
                _tcfg = _model.training_config or {}
                _test_metrics = None
                if _test_loader is not None and not _diverged:
                    print(f"Evaluating held-out test split for {_exp['name']} run {_r + 1}...")
                    _raw_test = evaluate_split(
                        _model, _test_loader,
                        _test_data[_test_spec["text_column"]], _tokenizer,
                        bpb_rows=int(_s["bpb_rows"]),
                    )
                    _model.record_evaluation(_raw_test, split="test", metadata=_test_spec)
                    _test_metrics = {
                        "loss": float(_raw_test["loss"]),
                        "perplexity": float(_raw_test["perplexity"]),
                        "token_accuracy": float(_raw_test["token_accuracy"]),
                        "bits_per_byte": (
                            float(_raw_test["bits_per_byte"])
                            if _raw_test.get("bits_per_byte") is not None else None
                        ),
                    }
                    print(
                        f"  test: loss={_test_metrics['loss']:.4f}, "
                        f"acc={_test_metrics['token_accuracy']:.2%}, "
                        f"ppl={_test_metrics['perplexity']:.2f}, "
                        f"bpb={_test_metrics['bits_per_byte']:.4f}"
                    )

                _run_record = {
                    "run_index": _r,
                    "status": "diverged" if _diverged else "complete",
                    "error": _error_msg,
                    "start_row": _chunk_start,
                    "row_count": _rows_per_run,
                    "seed": _chunk_seed,
                    "scored_tokens": int(_model.training_state.get("scored_tokens", 0)),
                    "updates": int(_model.training_state.get("updates", 0)),
                    "mean_tokens_per_second": (sum(_tok_rates) / len(_tok_rates)) if _tok_rates else None,
                    "adaptive_clip": bool(_tcfg.get("adaptive_clip", False)),
                    "clip_multiplier": (float(_tcfg["clip_multiplier"]) if _tcfg.get("clip_multiplier") is not None else None),
                    "min_clip_factor": min(_clips) if _clips else None,
                    "mean_clip_factor": (sum(_clips) / len(_clips)) if _clips else None,
                    "test": _test_metrics,
                    "curve": _curve,
                }
                _exp_entry["runs"].append(_run_record)

                if _s["save_individual_plots"] and not _diverged:
                    _run_dir = grid_dir / _exp["name"] / f"run_{_r + 1}"
                    _run_dir.mkdir(parents=True, exist_ok=True)
                    write_run_metrics(
                        _model, _run_dir / "metrics.json",
                        run_id=f"{grid_id}_{_exp['name']}_run{_r + 1}",
                        status="grid_search_complete",
                        code_revision=code_revision,
                    )

                with open(_results_file, "w", encoding="utf-8") as _f:
                    json.dump(grid_results, _f, indent=2)
            finally:
                if _train_loader is not None:
                    _train_loader.close()
                if _model is not None:
                    _model.cleanup_memory()
                _train_loader = None
                _model = None
                gc.collect()
                release_arrow_memory()

    # Release shared validation and test datasets once all grid runs finish.
    _val_loader = _tokenized_val = _val_data = None
    _test_loader = _packed_test = _test_data = None
    gc.collect()
    release_arrow_memory()

    mo.md(f"Grid search complete! Results saved to `{_results_file}`.")
    return grid_dir, grid_results


@app.cell
def _(colorsys, grid_dir, grid_results, json, mcolors, mo, np, plt):
    _BASE_COLORS = [
        "tab:blue", "tab:orange", "tab:green", "tab:red",
        "tab:purple", "tab:brown", "tab:pink", "tab:cyan",
    ]
    _LINESTYLES = ["-", "--", "-.", ":"]

    def _family_colors(base_hex, count):
        """Return `count` discernable shades of `base_hex` (darkest for base)."""
        r, g, b = mcolors.to_rgb(base_hex)
        h, l, s = colorsys.rgb_to_hls(r, g, b)
        if count == 1:
            return [mcolors.to_hex((r, g, b))]
        lightnesses = np.linspace(max(0.28, l - 0.12), min(0.72, l + 0.24), count)
        saturations = np.linspace(min(1.0, s * 1.05), max(0.45, s * 0.78), count)
        return [
            mcolors.to_hex(colorsys.hls_to_rgb(h, float(li), float(si)))
            for li, si in zip(lightnesses, saturations)
        ]

    # Group experiments by root base so each family gets its own hue.
    _families = {}
    for _exp in grid_results["experiments"]:
        _families.setdefault(_exp["root"], []).append(_exp)

    _style_by_name = {}
    for _family_idx, (_root, _members) in enumerate(_families.items()):
        _base_color = _BASE_COLORS[_family_idx % len(_BASE_COLORS)]
        _shades = _family_colors(_base_color, len(_members))
        for _member_idx, _member in enumerate(_members):
            _style_by_name[_member["name"]] = {
                "color": _shades[_member_idx],
                "linestyle": _LINESTYLES[_member_idx % len(_LINESTYLES)],
                "linewidth": 2.4 if _member["parent"] is None else 1.8,
            }

    def _aggregate_curve(exp, metric_key):
        """Align runs onto a common token grid and compute mean ± std."""
        all_tokens = []
        all_vals = []
        for _run in exp["runs"]:
            if _run.get("status") == "diverged":
                continue
            pts = [
                (pt["scored_tokens"], pt[metric_key])
                for pt in _run["curve"]
                if pt.get(metric_key) is not None
            ]
            if not pts:
                continue
            pts.sort(key=lambda x: x[0])
            all_tokens.append(np.array([p[0] for p in pts], dtype=np.float64))
            all_vals.append(np.array([p[1] for p in pts], dtype=np.float64))
        if not all_tokens:
            return None, None, None, []
        # Interpolate onto the union grid clipped to the overlapping max token range.
        _lo = max(t[0] for t in all_tokens)
        _hi = min(t[-1] for t in all_tokens)
        if _hi <= _lo:
            return all_tokens[0], all_vals[0], np.zeros_like(all_vals[0]), list(zip(all_tokens, all_vals))
        _grid = np.unique(np.concatenate([t[(t >= _lo) & (t <= _hi)] for t in all_tokens]))
        if len(_grid) < 2:
            _grid = np.linspace(_lo, _hi, 20)
        _interp = np.stack([np.interp(_grid, t, v) for t, v in zip(all_tokens, all_vals)], axis=0)
        return _grid, _interp.mean(axis=0), _interp.std(axis=0), list(zip(all_tokens, all_vals))

    _metrics = [
        ("val_loss", "Validation Loss (nats)", False),
        ("val_bpb", "Validation BPB (bits/byte)", False),
        ("val_perplexity", "Validation Perplexity", False),
        ("val_accuracy", "Validation Accuracy", True),
        ("grad_norm", "Gradient Norm (raw)", False),
        ("clip_factor", "Adaptive Clip Factor", False),
    ]

    _figures = {}
    for _key, _ylabel, _is_pct in _metrics:
        _fig, _ax = plt.subplots(figsize=(10, 5.5))
        _has_data = False
        for _exp in grid_results["experiments"]:
            _xs, _mean, _std, _raw = _aggregate_curve(_exp, _key)
            if _xs is None:
                continue
            _has_data = True
            _st = _style_by_name[_exp["name"]]
            _scale = 100.0 if _is_pct else 1.0
            # Faint individual run lines show chunk-to-chunk variance.
            for _rx, _ry in _raw:
                _ax.plot(_rx / 1e6, _ry * _scale, color=_st["color"], alpha=0.18, linewidth=0.9)
            _ax.plot(
                _xs / 1e6, _mean * _scale,
                label=_exp["name"],
                color=_st["color"],
                linestyle=_st["linestyle"],
                linewidth=_st["linewidth"],
            )
            if len(_raw) > 1:
                _ax.fill_between(
                    _xs / 1e6,
                    (_mean - _std) * _scale,
                    (_mean + _std) * _scale,
                    color=_st["color"],
                    alpha=0.12,
                )
        if not _has_data:
            plt.close(_fig)
            continue
        _ax.set_xlabel("Scored tokens (M)")
        _ax.set_ylabel(_ylabel + (" (%)" if _is_pct else ""))
        _ax.set_title(f"{_ylabel} — mean ± 1 std across {grid_results['runs_per_config']} sequential chunks")
        _ax.grid(True, alpha=0.25)
        _ax.legend(loc="best", fontsize=9)
        _fig.tight_layout()
        _fig.savefig(grid_dir / f"grid_{_key}.png", dpi=150)
        _figures[_key] = _fig

    # Build summary table sorted by mean final val_loss, with paired deltas vs. parent.
    _exp_by_name = {e["name"]: e for e in grid_results["experiments"]}
    _summary_rows = []
    for _exp in grid_results["experiments"]:
        _complete = [r for r in _exp["runs"] if r.get("status", "complete") == "complete" and r["curve"]]
        _diverged_count = sum(1 for r in _exp["runs"] if r.get("status") == "diverged")
        _final_losses = [r["curve"][-1]["val_loss"] for r in _complete]
        _final_bpbs = [
            r["curve"][-1]["val_bpb"]
            for r in _complete
            if r["curve"][-1].get("val_bpb") is not None
        ]
        _final_accs = [r["curve"][-1]["val_accuracy"] for r in _complete]
        _best_losses = [min(pt["val_loss"] for pt in r["curve"]) for r in _complete]
        _rates = [r["mean_tokens_per_second"] for r in _complete if r.get("mean_tokens_per_second")]
        _mean_clips = [r["mean_clip_factor"] for r in _complete if r.get("mean_clip_factor") is not None]
        _min_clips = [r["min_clip_factor"] for r in _complete if r.get("min_clip_factor") is not None]

        # Paired chunk-by-chunk delta vs parent (negative loss delta = better).
        _delta_str = None
        _win_str = None
        _parent_name = _exp.get("parent")
        if _parent_name and _parent_name in _exp_by_name:
            _parent_by_idx = {
                r["run_index"]: r["curve"][-1]["val_loss"]
                for r in _exp_by_name[_parent_name]["runs"]
                if r.get("status", "complete") == "complete" and r["curve"]
            }
            _deltas = [
                r["curve"][-1]["val_loss"] - _parent_by_idx[r["run_index"]]
                for r in _complete
                if r["run_index"] in _parent_by_idx
            ]
            if _deltas:
                _arr = np.array(_deltas, dtype=np.float64)
                _delta_str = f"{_arr.mean():+.4f} ± {_arr.std():.4f}"
                _wins = int(np.sum(_arr < 0))
                _win_str = f"{_wins}/{len(_deltas)}"

        def _fmt(vals, scale=1.0, digits=4):
            if not vals:
                return None
            arr = np.array(vals, dtype=np.float64) * scale
            return f"{arr.mean():.{digits}f} ± {arr.std():.{digits}f}"

        _adaptive_clips = [r["adaptive_clip"] for r in _complete if "adaptive_clip" in r]
        _clip_mults = [r["clip_multiplier"] for r in _complete if r.get("clip_multiplier") is not None]
        _adaptive_clip_val = (_adaptive_clips[0] if _adaptive_clips else _exp.get("params", {}).get("adaptive_clip"))
        _clip_mult_val = (_clip_mults[0] if _clip_mults else _exp.get("params", {}).get("clip_multiplier"))
        _test_losses = [r["test"]["loss"] for r in _complete if r.get("test") and r["test"].get("loss") is not None]
        _test_bpbs = [r["test"]["bits_per_byte"] for r in _complete if r.get("test") and r["test"].get("bits_per_byte") is not None]
        _test_accs = [r["test"]["token_accuracy"] for r in _complete if r.get("test") and r["test"].get("token_accuracy") is not None]

        _summary_rows.append({
            "name": _exp["name"],
            "parent": _parent_name or "(base)",
            "ok": len(_final_losses),
            "diverged": _diverged_count,
            "final_val_loss": _fmt(_final_losses, digits=4),
            "delta_vs_parent": _delta_str,
            "wins": _win_str,
            "final_val_bpb": _fmt(_final_bpbs, digits=4),
            "final_val_acc_pct": _fmt(_final_accs, scale=100.0, digits=2),
            "test_loss": _fmt(_test_losses, digits=4),
            "test_bpb": _fmt(_test_bpbs, digits=4),
            "test_acc_pct": _fmt(_test_accs, scale=100.0, digits=2),
            "best_val_loss": _fmt(_best_losses, digits=4),
            "adaptive_clip": _adaptive_clip_val,
            "clip_multiplier": _clip_mult_val,
            "mean_clip": (round(float(np.mean(_mean_clips)), 3) if _mean_clips else None),
            "min_clip": (round(float(np.min(_min_clips)), 3) if _min_clips else None),
            "mean_tok_per_s": (round(float(np.mean(_rates)), 0) if _rates else None),
            "_sort_loss": (float(np.mean(_final_losses)) if _final_losses else float("inf")),
        })

    _summary_rows.sort(key=lambda r: r["_sort_loss"])
    for _row in _summary_rows:
        _row.pop("_sort_loss", None)

    with open(grid_dir / "grid_summary.json", "w", encoding="utf-8") as _f:
        json.dump(_summary_rows, _f, indent=2)

    mo.output.append(mo.md(f"## Grid Search Summary (`{grid_results['grid_id']}`)"))
    mo.output.append(mo.ui.table(_summary_rows))
    for _key, _fig in _figures.items():
        mo.output.append(mo.md(f"**grid_{_key}.png**"))
        mo.output.append(_fig)
    grid_artifacts = [f"grid_{k}.png" for k in _figures] + ["grid_results.json", "grid_summary.json"]
    return (grid_artifacts,)


@app.cell
def _(grid_artifacts, grid_dir, grid_results, hub, mo, os, settings):
    # Separate cell so uploads can be retried independently if the network blips.
    _repo = settings.value["upload_repo"].strip()
    if not settings.value["upload_to_hf"] or not _repo:
        mo.stop(True, mo.md("Hugging Face upload skipped."))
    _token = os.getenv("HF_TOKEN_1") or os.getenv("HF_TOKEN")
    _api = hub.HfApi(token=_token)
    _path_in_repo = f"grid_searches/{grid_results['grid_id']}"
    _api.upload_folder(
        repo_id=_repo,
        repo_type="model",
        folder_path=str(grid_dir),
        path_in_repo=_path_in_repo,
        allow_patterns=["grid_results.json", "grid_summary.json", "grid_*.png", "**/metrics.json"],
        commit_message=f"Save grid search {grid_results['grid_id']} ({len(grid_artifacts)} artifacts)",
    )
    mo.md(
        f"**Uploaded grid search results:** "
        f"[{_repo}/{_path_in_repo}](https://huggingface.co/{_repo}/tree/main/{_path_in_repo})"
    )
    return


if __name__ == "__main__":
    app.run()
