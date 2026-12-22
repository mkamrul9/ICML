"""Wire format for growing an interface without retransmitting its retained blocks."""

import numpy as np

from poisson_2d import coordinate


WIRE = ">f8"


def packed_values(rank):
    dimension = 2 * rank
    return dimension * (dimension + 1) // 2 + dimension


def is_expansion(rank, steps, previous_rank, previous_steps):
    return 0 < previous_rank < rank and steps == previous_steps


def expansion_mask(previous_rank, rank):
    """Select entries incident to new trace or multiplier axes, in wire order."""
    axes = np.arange(2 * rank) % rank >= previous_rank
    row, column = np.triu_indices(2 * rank)
    return np.r_[axes[row] | axes[column], axes]


def encode_upload(snapshot, rank, steps, previous_rank, previous_steps):
    """On the client, select only genuinely new entries from its local packet."""
    if not is_expansion(rank, steps, previous_rank, previous_steps):
        return snapshot
    values = np.frombuffer(snapshot, dtype=WIRE)
    return values[expansion_mask(previous_rank, rank)].astype(WIRE, copy=False).tobytes()


class InterfaceCache:
    """Keep the coordinator's aggregate triangle and right-hand side for one fit."""

    def __init__(self):
        self.rank = 0
        self.steps = 0
        self.aggregate = None

    def solve(self, uploads, rank, steps):
        records = [np.frombuffer(packet, dtype=WIRE) for packet in uploads]
        if is_expansion(rank, steps, self.rank, self.steps):
            mask = expansion_mask(self.rank, rank)
            expected = int(np.sum(mask))
        else:
            mask = None
            expected = packed_values(rank)
        if not records or any(record.size != expected for record in records):
            raise ValueError("Interface upload length does not match the coordinator cache.")
        received = np.sum(records, axis=0)
        if mask is None:
            aggregate = received
        else:
            aggregate = np.empty(packed_values(rank))
            aggregate[mask] = received
            # Both old axis groups keep their relative order inside the new packet.
            aggregate[~mask] = self.aggregate
        reply = coordinate((aggregate.astype(WIRE, copy=False).tobytes(),), rank)
        self.rank, self.steps, self.aggregate = rank, steps, aggregate
        return reply
