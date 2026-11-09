"""Exact-size batches spanning shuffled-pass boundaries, without dropping tails."""
import random


def full_batches(indices, seed, updates, batch_size):
    if not indices or len(set(indices)) != len(indices) or updates < 1 or batch_size < 1:
        raise ValueError('Invalid fixed-size batch request')
    rng = random.Random(seed)
    pending = []
    count = 0
    while count < updates:
        order = list(indices)
        rng.shuffle(order)
        pending.extend(order)
        while len(pending) >= batch_size and count < updates:
            batch, pending = pending[:batch_size], pending[batch_size:]
            yield count, batch
            count += 1
