"""Task-balanced frame sampling for individual LIBERO suites."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import islice
from typing import Iterable, Iterator

import dlimp as dl
import numpy as np
import tensorflow as tf

LIBERO_TEN_TASK_DATASETS = (
    "libero_object_no_noops",
    "libero_spatial_no_noops",
    "libero_goal_no_noops",
    "libero_10_no_noops",
)
LIBERO_TASK_COUNT = 10
QUOTA_POOL_SIZE = 50_000


def shuffled_frames(pool: list, rng: np.random.Generator) -> Iterator[dict]:
    while True:
        for index in rng.permutation(len(pool)):
            yield pool[index]


@dataclass(frozen=True)
class TaskQuota:
    batch_size: int
    seed: int

    def __post_init__(self) -> None:
        if self.batch_size < LIBERO_TASK_COUNT:
            raise ValueError(f"LIBERO task quotas require at least {LIBERO_TASK_COUNT} frames per batch.")

    def batches(self, frames: Iterable[dict]) -> Iterator[dict]:
        """Emit flat batches with every task represented and equal counts over each rotation."""
        pools = defaultdict(list)
        for frame in islice(frames, QUOTA_POOL_SIZE):
            task = frame["task"]["language_instruction"].strip().lower()
            if not task:
                raise ValueError("Task quota sampling requires nonempty language instructions.")
            pools[task].append(frame)
        if len(pools) != LIBERO_TASK_COUNT:
            raise ValueError(
                f"Expected {LIBERO_TASK_COUNT} LIBERO tasks in the first {QUOTA_POOL_SIZE:,} training frames, "
                f"found {len(pools)}. Check that the training split contains all tasks."
            )

        rng = np.random.default_rng(self.seed)
        streams = [shuffled_frames(pools[task], rng) for task in sorted(pools)]
        base, remainder = divmod(self.batch_size, LIBERO_TASK_COUNT)
        base_slots = np.tile(np.arange(LIBERO_TASK_COUNT), base)
        # Advance through the rotation until the offset wraps and every task has received the same number of extras.
        offset = 0
        while True:
            if offset == 0:
                rotation = rng.permutation(LIBERO_TASK_COUNT)
            extra_slots = rotation[(offset + np.arange(remainder)) % LIBERO_TASK_COUNT]
            for slot in rng.permutation(np.concatenate((base_slots, extra_slots))):
                yield next(streams[slot])
            offset = (offset + remainder) % LIBERO_TASK_COUNT

    def apply(self, dataset: dl.DLataset) -> dl.DLataset:
        # Build the pool from encoded frames so the existing decode and augmentation still run downstream.
        return dataset.apply(
            lambda source: tf.data.Dataset.from_generator(
                lambda: self.batches(source.as_numpy_iterator()), output_signature=source.element_spec
            )
        )
