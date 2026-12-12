"""Shared, revision-pinned Parquet row-group cache independent of model progress.

Only row groups intersecting the requested unfiltered range are downloaded. Later ranges,
filters, tokenizers and models reuse the local row groups. Range snapshots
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


def _cached_full_shard(source, filename, hub_cache, token):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    try:
        return hf_hub_download(repo_id=source['repo'], repo_type='dataset', filename=filename,
                               revision=source['revision'], cache_dir=str(hub_cache),
                               token=token, local_files_only=True)
    except LocalEntryNotFoundError:
        return None


def _remote_file(source, filename, token):
    from huggingface_hub import HfFileSystem
    path = f"datasets/{source['repo']}@{source['revision']}/{filename}"
    # No read-ahead: fetch only the footer/column byte ranges Arrow requests.
    return HfFileSystem(token=token).open(path, 'rb', block_size=64 * 1024, cache_type='none')


def _parquet_metadata(source, entry, directory, hub_cache, token):
    import pyarrow.parquet as pq
    folder = directory / 'row-groups' / _digest(entry['filename'])
    folder.mkdir(parents=True, exist_ok=True)
    footer = folder / 'metadata.parquet'
    if footer.exists():
        return pq.read_metadata(footer)
    local = _cached_full_shard(source, entry['filename'], hub_cache, token)
    if local:
        metadata = pq.read_metadata(local)
    else:
        with _remote_file(source, entry['filename'], token) as file:
            metadata = pq.ParquetFile(file, pre_buffer=False).metadata
    temporary = footer.with_suffix('.tmp')
    try:
        metadata.write_metadata_file(temporary)
        os.replace(temporary, footer)
    finally:
        temporary.unlink(missing_ok=True)
    return metadata


def _read_remote_row_group(source, filename, group, metadata, token):
    import pyarrow.parquet as pq
    with _remote_file(source, filename, token) as file:
        return pq.ParquetFile(file, metadata=metadata, pre_buffer=False).read_row_group(group)


def _local_row_group(source, entry, group, metadata, directory, hub_cache, token):
    import pyarrow.parquet as pq
    from filelock import FileLock
    folder = directory / 'row-groups' / _digest(entry['filename'])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{group:06d}.parquet'
    if path.exists():
        return path
    with FileLock(str(folder / f'.{group:06d}.lock')):
        if path.exists():
            return path
        local = _cached_full_shard(source, entry['filename'], hub_cache, token)
        if local:
            table = pq.ParquetFile(local).read_row_group(group)
        else:
            print(f"Downloading row group {group}: {source['repo']}/{entry['filename']}")
            if metadata is None:
                metadata = _parquet_metadata(source, entry, directory, hub_cache, token)
            table = _read_remote_row_group(source, entry['filename'], group, metadata, token)
        temporary = path.with_suffix('.tmp')
        try:
            pq.write_table(table, temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def _validate_source_spec(spec):
    import re
    source = {key: spec[key] for key in ('repo', 'config', 'split', 'revision')}
    if not re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', source['revision'] or ''):
        raise ValueError('Pin the dataset revision to a full commit hash before caching source data')
    return source


def check_split_overlap(spec_a, start_a, count_a, spec_b, start_b, count_b, *,
                        name_a='train', name_b='evaluation'):
    """Raise ValueError if two splits point to the same dataset/split with overlapping rows."""
    key_a = (spec_a.get('repo'), spec_a.get('config'), spec_a.get('split'))
    key_b = (spec_b.get('repo'), spec_b.get('config'), spec_b.get('split'))
    if key_a != key_b:
        return
    if count_a <= 0 or count_b <= 0:
        return
    end_a = start_a + count_a
    end_b = start_b + count_b
    if start_a < end_b and start_b < end_a:
        raise ValueError(
            f'{name_a} rows [{start_a:,}, {end_a:,}) overlap with '
            f'{name_b} rows [{start_b:,}, {end_b:,}) in {key_a[0]} ({key_a[1]}/{key_a[2]})'
        )


def plan_row_groups(spec, *, cache_root, start_row=0, row_count, text_column='text'):
    """Resolve Parquet footers and return exact row-group packets for [start_row, start_row + row_count).

    Downloads only tiny metadata footers (cached on disk), never the row-group data.
    """
    from filelock import FileLock

    for name, value in (('start_row', start_row), ('row_count', row_count)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f'{name} must be a nonnegative integer')
    source = _validate_source_spec(spec)
    root = Path(cache_root).expanduser().resolve()
    directory = root / 'source-shards' / _digest(source)
    directory.mkdir(parents=True, exist_ok=True)
    hub_cache = root / 'hub'
    token = os.getenv('HF_TOKEN_1') or os.getenv('HF_TOKEN')
    with FileLock(str(directory / '.manifest.lock')):
        manifest = _source_manifest(source, directory, token)
        remaining_skip, remaining_take = start_row, row_count
        packets = []
        manifest_dirty = False
        for entry in manifest['files']:
            if remaining_take == 0:
                break
            if entry['rows'] is not None and remaining_skip >= entry['rows']:
                remaining_skip -= entry['rows']
                continue
            metadata = _parquet_metadata(source, entry, directory, hub_cache, token)
            if entry['rows'] is None:
                entry['rows'] = metadata.num_rows
                manifest_dirty = True
            if remaining_skip >= entry['rows']:
                remaining_skip -= entry['rows']
                continue
            for group in range(metadata.num_row_groups):
                count = metadata.row_group(group).num_rows
                if remaining_skip >= count:
                    remaining_skip -= count
                    continue
                slice_start = remaining_skip
                remaining_skip = 0
                take = min(count - slice_start, remaining_take)
                if take <= 0:
                    break
                packets.append({
                    'filename': entry['filename'],
                    'group': group,
                    'num_rows': count,
                    'slice_start': slice_start,
                    'slice_stop': slice_start + take,
                })
                remaining_take -= take
                if remaining_take == 0:
                    break
        if manifest_dirty:
            _write_json(directory / 'manifest.json', manifest)
    return {
        'source': source,
        'directory': directory,
        'hub_cache': hub_cache,
        'text_column': text_column,
        'start_row': start_row,
        'requested_row_count': row_count,
        'actual_row_count': sum(p['slice_stop'] - p['slice_start'] for p in packets),
        'packets': packets,
    }


def ensure_row_group(plan, packet, token=None):
    """Download and cache one Parquet row group from a plan, returning its local Path."""
    if token is None:
        token = os.getenv('HF_TOKEN_1') or os.getenv('HF_TOKEN')
    entry = {'filename': packet['filename']}
    metadata = _parquet_metadata(plan['source'], entry, plan['directory'], plan['hub_cache'], token)
    return _local_row_group(
        plan['source'], entry, packet['group'], metadata, plan['directory'], plan['hub_cache'], token,
    )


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
        metadata = _parquet_metadata(source, entry, directory, hub_cache, token)
        if entry['rows'] is None:
            entry['rows'] = metadata.num_rows
            _write_json(directory / 'manifest.json', manifest)
        if not filters and remaining_skip >= entry['rows']:
            remaining_skip -= entry['rows']
            continue
        for group in range(metadata.num_row_groups):
            count = metadata.row_group(group).num_rows
            if not filters and remaining_skip >= count:
                remaining_skip -= count
                continue
            path = _local_row_group(source, entry, group, metadata, directory, hub_cache, token)
            parquet = pq.ParquetFile(path)
            missing = set(columns) - set(parquet.schema_arrow.names)
            if missing:
                raise ValueError(f'Source row group lacks required columns: {sorted(missing)}')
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
    """Return a local row range, downloading only missing Parquet row groups.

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
        print(f'Cached source range: {len(data):,} rows selected from local row groups')
        return datasets.load_from_disk(str(snapshot))


def load_legacy_source(spec, *, cache_root, start_row, row_count, text_column):
    """Rebuild the original generator cache identity using locally cached row groups.

    Keep the original generator recipe/version for legacy resume checks, while
    supplying identical pinned rows from the new transport. No loader fingerprint
    check is disabled; the resulting packed dataset must still match its checkpoint.
    """
    import datasets
    from datasets.io.generator import GeneratorDatasetInputStream
    from .training_session import source_text_rows

    stream = GeneratorDatasetInputStream(
        source_text_rows, features=datasets.Features({text_column: datasets.Value('large_string')}),
        cache_dir=str(Path(cache_root) / 'source'),
        gen_kwargs={**{key: spec[key] for key in ('repo', 'config', 'split', 'revision')},
                    'start_row': start_row, 'row_count': row_count, 'text_column': text_column},
    )
    # GeneratorDatasetInputStream has already computed the legacy config identity.
    # Replace only the reader, before materialization, without global monkeypatches.
    def cached_rows(**kwargs):
        data = load_cached_source(spec, cache_root=cache_root, start_row=kwargs['start_row'],
                                  row_count=kwargs['row_count'], text_column=kwargs['text_column'])
        yield from data
    stream.builder.config.generator = cached_rows
    return stream.read()
