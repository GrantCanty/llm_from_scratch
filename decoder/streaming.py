"""Shuffled Parquet row-group streaming loader with disk caching and exact resume.

Downloads only tiny Parquet footers upfront to enumerate the row groups inside
[start_row, start_row + row_count), shuffles the row-group order deterministically,
and prefetches upcoming row groups into the shared local cache on a background
thread while training consumes already-cached packets.

Each row group is shuffled locally (deterministically by (seed, epoch, group_order_idx))
and packed independently with iter_packed_windows so resuming mid-run never needs
to touch earlier row groups or carry cross-group buffers.
"""
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from numbers import Integral
import threading

import numpy as np
import torch

from .packing import CausalLMCollator, PACKING_SCHEMA_VERSION, iter_packed_windows
from .source_cache import ensure_row_group, plan_row_groups


STREAM_FORMAT_VERSION = 1


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _nonneg_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return int(value)


class ShuffledRowGroupLoader:
    """Streaming DataLoader replacement backed by shuffled, cached Parquet row groups.

    Only committed optimizer updates advance the cursor via commit_batches().
    Background prefetching reads ahead into the disk cache only; it never mutates
    the committed cursor or training RNG.
    """

    def __init__(
        self,
        plan,
        tokenizer,
        *,
        batch_size,
        context_length,
        eot_id=None,
        shuffle=True,
        seed=123,
        drop_last=False,
        tokenization_batch_size=1000,
        prefetch_groups=2,
        tokenizer_id=None,
    ):
        self.plan = plan
        self.tokenizer = tokenizer
        self.batch_size = _positive_int(batch_size, 'batch_size')
        self.context_length = _positive_int(context_length, 'context_length')
        self.eot_id = int(tokenizer.eot_token if eot_id is None else eot_id)
        if not isinstance(shuffle, bool) or not isinstance(drop_last, bool):
            raise ValueError('shuffle and drop_last must be booleans')
        self.shuffle = shuffle
        self.seed = _nonneg_int(seed, 'seed')
        self.drop_last = drop_last
        self.tokenization_batch_size = _positive_int(tokenization_batch_size, 'tokenization_batch_size')
        self.prefetch_groups = _nonneg_int(prefetch_groups, 'prefetch_groups')
        self.num_workers = 0
        self.tokenizer_id = tokenizer_id
        self.collate_fn = CausalLMCollator(self.context_length, self.eot_id)

        self._packets = list(plan['packets'])
        self._num_groups = len(self._packets)

        # Committed cursor state.
        self.epoch = 0
        self.group_order_idx = 0
        self.example_idx = 0
        self.examples_consumed = 0
        self.batches_consumed = 0
        self.done = self._num_groups == 0
        self._group_order = None

        # Pending batch cursor snapshots queued when yielded, popped on commit_batches().
        self._pending_cursors = deque()
        self._pending_batches_base = 0
        self._stop_event = threading.Event()
        self._read_only = False

    @contextmanager
    def evaluation(self):
        previous = self._read_only
        self._read_only = True
        try:
            yield
        finally:
            self._read_only = previous

    @classmethod
    def from_source(
        cls,
        spec,
        tokenizer,
        *,
        cache_root,
        start_row=0,
        row_count,
        text_column='text',
        batch_size,
        context_length,
        eot_id=None,
        shuffle=True,
        seed=123,
        drop_last=False,
        tokenization_batch_size=1000,
        prefetch_groups=2,
        tokenizer_id=None,
    ):
        plan = plan_row_groups(
            spec,
            cache_root=cache_root,
            start_row=start_row,
            row_count=row_count,
            text_column=text_column,
        )
        return cls(
            plan,
            tokenizer,
            batch_size=batch_size,
            context_length=context_length,
            eot_id=eot_id,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
            tokenization_batch_size=tokenization_batch_size,
            prefetch_groups=prefetch_groups,
            tokenizer_id=tokenizer_id,
        )

    @property
    def num_groups(self):
        return self._num_groups

    @property
    def actual_row_count(self):
        return int(self.plan['actual_row_count'])

    def config_dict(self):
        return {
            'kind': 'shuffled_row_group_stream',
            'format_version': STREAM_FORMAT_VERSION,
            'packing_schema_version': PACKING_SCHEMA_VERSION,
            'source': dict(self.plan['source']),
            'text_column': self.plan['text_column'],
            'start_row': int(self.plan['start_row']),
            'requested_row_count': int(self.plan['requested_row_count']),
            'actual_row_count': int(self.plan['actual_row_count']),
            'num_groups': self._num_groups,
            'batch_size': self.batch_size,
            'context_length': self.context_length,
            'eot_id': self.eot_id,
            'shuffle': self.shuffle,
            'seed': self.seed,
            'drop_last': self.drop_last,
            'tokenization_batch_size': self.tokenization_batch_size,
            'tokenizer_id': self.tokenizer_id,
            'collator': asdict(self.collate_fn),
        }

    def _compute_group_order(self, epoch):
        order = np.arange(self._num_groups, dtype=np.int64)
        if self.shuffle and self._num_groups > 1:
            rng = np.random.default_rng((self.seed + epoch * 1_000_003) % (2 ** 63))
            rng.shuffle(order)
        return order.tolist()

    def set_epoch(self, epoch, *, reset=False):
        epoch = _nonneg_int(epoch, 'epoch')
        if epoch != self.epoch or self._group_order is None:
            self.epoch = epoch
            self._group_order = self._compute_group_order(epoch)
            self.group_order_idx = 0
            self.example_idx = 0
            self.examples_consumed = 0
            self.batches_consumed = 0
            self.done = self._num_groups == 0
        elif reset:
            self.group_order_idx = 0
            self.example_idx = 0
            self.examples_consumed = 0
            self.batches_consumed = 0
            self.done = self._num_groups == 0
        self._pending_cursors.clear()

    def state_dict(self):
        return {
            'format_version': STREAM_FORMAT_VERSION,
            'config': self.config_dict(),
            'epoch': self.epoch,
            'group_order_idx': self.group_order_idx,
            'example_idx': self.example_idx,
            'examples_consumed': self.examples_consumed,
            'batches_consumed': self.batches_consumed,
            'done': self.done,
        }

    def validate_state_dict(self, state):
        if not isinstance(state, dict) or state.get('format_version') != STREAM_FORMAT_VERSION:
            raise ValueError('Unsupported streaming cursor format version')
        if state.get('config') != self.config_dict():
            raise ValueError('Streaming data configuration differs from checkpoint')
        _nonneg_int(state['epoch'], 'epoch')
        group_idx = _nonneg_int(state['group_order_idx'], 'group_order_idx')
        example_idx = _nonneg_int(state['example_idx'], 'example_idx')
        _nonneg_int(state['examples_consumed'], 'examples_consumed')
        _nonneg_int(state.get('batches_consumed', 0), 'batches_consumed')
        done = state.get('done')
        if not isinstance(done, bool):
            raise ValueError('Streaming cursor done flag must be a bool')
        if done:
            if group_idx != self._num_groups:
                raise ValueError('Completed streaming cursor does not match group count')
        elif group_idx > self._num_groups:
            raise ValueError('Streaming cursor group_order_idx exceeds dataset groups')
        if group_idx == self._num_groups and example_idx != 0:
            raise ValueError('Streaming cursor has nonzero example_idx past final group')

    def load_state_dict(self, state):
        self.validate_state_dict(state)
        self.epoch = state['epoch']
        self._group_order = self._compute_group_order(self.epoch)
        self.group_order_idx = state['group_order_idx']
        self.example_idx = state['example_idx']
        self.examples_consumed = state['examples_consumed']
        self.batches_consumed = state.get('batches_consumed', 0)
        self.done = state['done']
        self._pending_cursors.clear()

    def is_complete(self):
        return self.done

    def commit_batches(self, count):
        count = _nonneg_int(count, 'count')
        if count == 0:
            return
        if count > len(self._pending_cursors):
            raise ValueError('Cannot commit more streaming batches than have been yielded')
        committed = None
        for _ in range(count):
            committed = self._pending_cursors.popleft()
        self.group_order_idx = committed['group_order_idx']
        self.example_idx = committed['example_idx']
        self.examples_consumed = committed['examples_consumed']
        self.batches_consumed += count
        self.done = committed['done']

    def close(self):
        self._stop_event.set()
        _release_arrow_memory()

    def _read_and_pack_group(self, local_path, packet, order_idx):
        import pyarrow.parquet as pq
        parquet = pq.ParquetFile(local_path)
        text_col = self.plan['text_column']
        if text_col not in parquet.schema_arrow.names:
            raise ValueError(f'Source row group lacks required column: {text_col!r}')
        table = parquet.read(columns=[text_col])
        start = packet['slice_start']
        stop = packet['slice_stop']
        texts = table.slice(start, stop - start).column(text_col).to_pylist()
        del table, parquet
        _release_arrow_memory()
        if self.shuffle and len(texts) > 1:
            rng = np.random.default_rng((self.seed + self.epoch * 1_000_003 + order_idx * 9_973) % (2 ** 63))
            perm = rng.permutation(len(texts))
            texts = [texts[i] for i in perm]
            del perm

        def tokenized_docs():
            nonlocal texts
            bs = self.tokenization_batch_size
            try:
                for i in range(0, len(texts), bs):
                    batch = texts[i:i + bs]
                    yield from self.tokenizer.encode_batch(batch, allowed_special='all')
            finally:
                texts = None

        return iter_packed_windows(tokenized_docs(), self.context_length, self.eot_id)

    def __iter__(self):
        if self._group_order is None:
            self.set_epoch(self.epoch)
        read_only = self._read_only
        if read_only:
            start_order_idx = 0
            start_example_idx = 0
            examples_consumed = 0
            stop_event = threading.Event()
        else:
            self._pending_cursors.clear()
            self._stop_event.clear()
            if self.done or self.group_order_idx >= self._num_groups:
                self.done = True
                return
            start_order_idx = self.group_order_idx
            start_example_idx = self.example_idx
            examples_consumed = self.examples_consumed
            stop_event = self._stop_event

        workers = max(1, min(self.prefetch_groups, 4)) if self.prefetch_groups > 0 else 0
        executor = ThreadPoolExecutor(max_workers=workers) if workers > 0 else None
        futures = {}

        def submit(idx):
            if executor is None or idx >= self._num_groups or idx in futures or stop_event.is_set():
                return
            packet = self._packets[self._group_order[idx]]
            futures[idx] = executor.submit(ensure_row_group, self.plan, packet)

        try:
            # Kick off initial prefetch window so downloads overlap immediately.
            for idx in range(start_order_idx, min(start_order_idx + max(1, self.prefetch_groups + 1), self._num_groups)):
                submit(idx)

            for order_idx in range(start_order_idx, self._num_groups):
                if stop_event.is_set():
                    return
                # Keep the prefetch window full ahead of the current group.
                for lookahead in range(1, self.prefetch_groups + 1):
                    submit(order_idx + lookahead)

                packet = self._packets[self._group_order[order_idx]]
                fut = futures.pop(order_idx, None)
                if fut is not None:
                    local_path = fut.result()
                else:
                    local_path = ensure_row_group(self.plan, packet)

                window_iter = self._read_and_pack_group(local_path, packet, order_idx)
                skip = start_example_idx if order_idx == start_order_idx else 0
                example_idx = 0
                for _ in range(skip):
                    try:
                        next(window_iter)
                        example_idx += 1
                    except StopIteration:
                        break

                batch_items = []
                for window in window_iter:
                    batch_items.append(window)
                    example_idx += 1
                    if len(batch_items) == self.batch_size:
                        examples_consumed += len(batch_items)
                        if not read_only:
                            self._pending_cursors.append({
                                'group_order_idx': order_idx,
                                'example_idx': example_idx,
                                'examples_consumed': examples_consumed,
                                'done': False,
                            })
                        yield self.collate_fn(batch_items)
                        batch_items = []

                if batch_items and not self.drop_last:
                    examples_consumed += len(batch_items)
                    is_last_group = (order_idx + 1) >= self._num_groups
                    if not read_only:
                        self._pending_cursors.append({
                            'group_order_idx': order_idx + 1,
                            'example_idx': 0,
                            'examples_consumed': examples_consumed,
                            'done': is_last_group,
                        })
                    yield self.collate_fn(batch_items)
                elif not read_only and self._pending_cursors and (order_idx + 1) >= self._num_groups:
                    # Exact multiple of batch_size on the final group: mark it done.
                    self._pending_cursors[-1]['group_order_idx'] = self._num_groups
                    self._pending_cursors[-1]['example_idx'] = 0
                    self._pending_cursors[-1]['done'] = True
                elif not read_only and not self._pending_cursors and (order_idx + 1) >= self._num_groups:
                    # Final group had no emitted batches (e.g., empty text or drop_last).
                    self.group_order_idx = self._num_groups
                    self.example_idx = 0
                    self.done = True
                del window_iter
        finally:
            if executor is not None:
                for fut in futures.values():
                    fut.cancel()
                executor.shutdown(wait=False, cancel_futures=True)
            futures.clear()
            _release_arrow_memory()


def _release_arrow_memory():
    import sys
    pa = sys.modules.get('pyarrow')
    if pa is not None:
        try:
            pa.default_memory_pool().release_unused()
        except Exception:
            pass


def streaming_loader(loader):
    return loader if isinstance(loader, ShuffledRowGroupLoader) else None
