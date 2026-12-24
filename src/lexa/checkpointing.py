"""Atomic checkpoint writes, in one background thread.

A payload is first copied to CPU on the caller's thread, so it is consistent with the
step that produced it, and written by a single worker while training continues. At most
one write is in flight: a new save and ``close`` block until the previous one finished,
and re-raise its error. Every write is a temporary file plus ``os.replace``, so an
interrupted write leaves the previous file.
"""
import copy
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch


def atomic_save(value, path):
    """Atomically replace a torch checkpoint in its destination directory."""
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def atomic_json_write(value, path):
    """Atomically replace a JSON artifact in its destination directory."""
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def cpu_snapshot(value):
    """Deep copy of a payload with every tensor as an independent CPU copy.

    Optimizer state dicts hold live references (GPU moments, or CPU views of a lazy
    bank's moments); the background writer must not see them change after the step.
    """
    if torch.is_tensor(value):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return type(value)((key, cpu_snapshot(item)) for key, item in value.items())
    if isinstance(value, list):
        return [cpu_snapshot(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_snapshot(item) for item in value)
    return copy.deepcopy(value)


class CheckpointWriter:
    def __init__(self):
        self._executor = None
        self._pending = None

    def save(self, writes):
        """``writes``: ``[(payload, path), ...]``, written in order by the worker."""
        if not writes:
            return
        self.wait()
        snapshots = [(cpu_snapshot(payload), path) for payload, path in writes]
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lexa-ckpt")
        self._pending = self._executor.submit(self._job, snapshots)

    @staticmethod
    def _job(snapshots):
        for payload, path in snapshots:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            atomic_save(payload, path)

    def wait(self):
        if self._pending is not None:
            pending, self._pending = self._pending, None
            pending.result()

    def close(self):
        self.wait()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
