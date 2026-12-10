"""Shared, revision-pinned Parquet source cache independent of model progress.

Only source shards needed to satisfy a row range are downloaded. Later ranges,
filters, tokenizers and models reuse the complete local shards. Range snapshots
are disk-backed Arrow datasets; extending a source never changes older ranges.
"""
import hashlib
import json
import os
import tempfile
from pathlib import Path


CACHE_VERSION = 1


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _write_json(path, value):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as file:
            temporary = file.name
            json.dump(value, file, indent=2)
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def _source_manifest(source, directory, token):
    """Resolve the builder's exact file order once; no dataset preparation/download."""
    path = directory / 'manifest.json'
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest['source'] != source or manifest['version'] != CACHE_VERSION:
            raise ValueError('Source cache manifest does not match the requested dataset')
        return manifest
    import datasets
    from huggingface_hub import HfFileSystem

    builder = datasets.load_dataset_builder(
        source['repo'], source['config'], revision=source['revision'], token=token,
        cache_dir=str(directory / 'metadata'),
    )
    files = builder.config.data_files.get(source['split'])
    if not files:
        raise ValueError(f"No source files for split {source['split']!r}")
    filesystem = HfFileSystem(token=token)
    ordered = []
    for file in files:
        if not str(file).startswith('hf://'):
            raise ValueError('Shared source caching supports Hub-hosted Parquet datasets only')
        resolved = filesystem.resolve_path(str(file), revision=source['revision'])
        if (resolved.repo_type != 'dataset' or resolved.repo_id != source['repo']
                or resolved.revision != source['revision']):
            raise ValueError('Resolved source file differs from the pinned dataset revision')
        if not resolved.path_in_repo.endswith('.parquet'):
            raise ValueError('Shared source caching requires Parquet source shards')
        ordered.append({'filename': resolved.path_in_repo, 'rows': None})
    manifest = {'version': CACHE_VERSION, 'source': source, 'files': ordered}
    _write_json(path, manifest)
    return manifest


def _local_shard(source, filename, hub_cache, token):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    args = dict(repo_id=source['repo'], repo_type='dataset', filename=filename,
                revision=source['revision'], cache_dir=str(hub_cache), token=token)
    try:
        # Avoid even a remote HEAD request for a previously downloaded shard.
        return hf_hub_download(**args, local_files_only=True)
    except LocalEntryNotFoundError:
        print(f"Downloading source shard: {source['repo']}/{filename}")
        return hf_hub_download(**args)


def _iter_local_range(source, directory, hub_cache, start_row, row_count, text_column, filters):
    import pyarrow.parquet as pq

    directory = Path(directory)
    token = os.getenv('HF_TOKEN_1') or os.getenv('HF_TOKEN')
    manifest = json.loads((directory / 'manifest.json').read_text())
    remaining_skip, remaining_take = start_row, row_count
    columns = list(dict.fromkeys([text_column, *filters]))
    for entry in manifest['files']:
        if remaining_take == 0:
            return
        if not filters and entry['rows'] is not None and remaining_skip >= entry['rows']:
            remaining_skip -= entry['rows']
            continue
        shard = _local_shard(source, entry['filename'], hub_cache, token)
        parquet = pq.ParquetFile(shard)
        if entry['rows'] is None:
            entry['rows'] = parquet.metadata.num_rows
            _write_json(directory / 'manifest.json', manifest)
        if not filters and remaining_skip >= entry['rows']:
            remaining_skip -= entry['rows']
            continue
        missing = set(columns) - set(parquet.schema_arrow.names)
        if missing:
            raise ValueError(f'Source shard lacks required columns: {sorted(missing)}')
        for batch in parquet.iter_batches(columns=columns, batch_size=8192):
            for row in batch.to_pylist():
                if any(row[key] != value for key, value in filters.items()):
                    continue
                if remaining_skip:
                    remaining_skip -= 1
                    continue
                yield {text_column: row[text_column]}
                remaining_take -= 1
                if remaining_take == 0:
                    return


def load_cached_source(spec, *, cache_root, start_row=0, row_count, text_column='text', filters=None):
    """Return a local row range, downloading only missing whole source shards.

    Offsets/counts apply AFTER exact-match filters, in the builder's source order.
    Raw shard storage is shared across ranges, columns and filters. Checkpoints
    continue to track consumed training examples independently of this cache.
    """
    import datasets
    from filelock import FileLock

    for name, value in (('start_row', start_row), ('row_count', row_count)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f'{name} must be a nonnegative integer')
    source = {key: spec[key] for key in ('repo', 'config', 'split', 'revision')}
    import re
    if not re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', source['revision'] or ''):
        raise ValueError('Pin the dataset revision to a full commit hash before caching source data')
    filters = dict(filters or {})
    root = Path(cache_root).expanduser().resolve()
    directory = root / 'source-shards' / _digest(source)
    directory.mkdir(parents=True, exist_ok=True)
    hub_cache = root / 'hub'
    selection = {'version': CACHE_VERSION, 'source': source, 'start_row': start_row,
                 'row_count': row_count, 'text_column': text_column, 'filters': filters}
    identity = _digest(selection)
    snapshot = directory / 'ranges' / identity
    with FileLock(str(directory / '.lock')):
        alias = directory / 'ranges' / f'{identity}.json'
        if alias.exists():
            snapshot = directory / 'ranges' / json.loads(alias.read_text())['range']
        if snapshot.exists():
            print(f'Using local source range: {start_row:,} + {row_count:,} rows')
            return datasets.load_from_disk(str(snapshot))
        token = os.getenv('HF_TOKEN_1') or os.getenv('HF_TOKEN')
        _source_manifest(source, directory, token)
        features = datasets.Features({text_column: datasets.Value('large_string')})
        if row_count == 0:
            data = datasets.Dataset.from_dict({text_column: []}, features=features)
        else:
            try:
                data = datasets.Dataset.from_generator(
                    _iter_local_range, features=features, cache_dir=str(root / 'source-ranges'),
                    gen_kwargs=dict(source=source, directory=str(directory), hub_cache=str(hub_cache),
                                    start_row=start_row, row_count=row_count,
                                    text_column=text_column, filters=filters),
                )
            except ValueError as exc:
                if 'corresponds to no data!' not in str(exc):
                    raise
                data = datasets.Dataset.from_dict({text_column: []}, features=features)
        requested_identity = identity
        if len(data) != row_count:
            # Canonicalize a short EOF range to its actual length, which is what
            # checkpoint source_range records and uses again during recovery.
            identity = _digest({**selection, 'row_count': len(data)})
            snapshot = directory / 'ranges' / identity
        # Semantic identity includes the pinned source/order/range/filter recipe.
        # It deliberately excludes cache location and unrelated downloaded shards.
        data = data.select(range(len(data)), new_fingerprint=identity)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        if not snapshot.exists():
            temporary = Path(tempfile.mkdtemp(prefix='.range-', dir=snapshot.parent))
            try:
                data.save_to_disk(str(temporary))
                os.replace(temporary, snapshot)
            finally:
                if temporary.exists():
                    import shutil
                    shutil.rmtree(temporary)
        if requested_identity != identity:
            _write_json(directory / 'ranges' / f'{requested_identity}.json', {'range': identity})
        print(f'Cached source range: {len(data):,} rows selected from local shards')
        return datasets.load_from_disk(str(snapshot))
