"""Replay buffer utilities for continual learning."""
import random
from datasets import Dataset, concatenate_datasets


def build_replay_buffer(
    dataset: Dataset,
    buffer_ratio: float = 0.2,
    max_size: int = 100,
    seed: int = 42,
) -> Dataset:
    """Sample a fixed-size subset of dataset to use as a replay buffer."""
    random.seed(seed)
    n = min(max(1, int(len(dataset) * buffer_ratio)), max_size, len(dataset))
    indices = random.sample(range(len(dataset)), n)
    return dataset.select(indices)


def mix_with_replay(new_data: Dataset, replay_buffer: Dataset, seed: int = 42) -> Dataset:
    """Concatenate new task data with replay buffer and shuffle."""
    mixed = concatenate_datasets([new_data, replay_buffer])
    return mixed.shuffle(seed=seed)
