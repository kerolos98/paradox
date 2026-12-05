import numpy as np
import torch

from train import distributed_batch_cursors, get_batch


def test_distributed_batch_cursors_assign_distinct_batches_and_advance_globally():
    tokens = np.arange(64, dtype=np.uint16)
    batch_size = 2
    sequence_length = 4
    world_size = 2

    rank_batches = []
    next_cursors = []
    for rank in range(world_size):
        cursor, next_cursor = distributed_batch_cursors(
            0,
            rank,
            world_size,
            batch_size,
            sequence_length,
            len(tokens),
        )
        batch, _ = get_batch(
            tokens,
            cursor,
            batch_size,
            sequence_length,
            torch.device("cpu"),
        )
        rank_batches.append(batch)
        next_cursors.append(next_cursor)

    assert not torch.equal(rank_batches[0], rank_batches[1])
    assert next_cursors == [12, 12]
