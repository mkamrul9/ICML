import unittest

import numpy as np

from poisson_2d import coordinate, pack_summary
from poisson_2d_interface_cache import InterfaceCache, encode_upload, packed_values


class InterfaceCacheTest(unittest.TestCase):
    def test_exact_index_remap_and_full_invalidation(self):
        cache = InterfaceCache()
        previous = (0, 0)
        # Mixed off-diagonal entries and distinct right-hand sides expose a
        # wrong mapping between old trace and multiplier positions.
        generators = (np.arange(1, 37).reshape(6, 6), np.arange(37, 73).reshape(6, 6))
        for rank, steps in ((1, 1), (2, 1), (2, 4), (3, 4), (3, 16)):
            indices = np.r_[0:rank, 3:3 + rank]
            snapshots = []
            for offset, latent in enumerate(generators):
                matrix = latent + latent.T + (300 + steps) * np.eye(6)
                rhs = np.arange(1, 7) * (offset + steps)
                snapshots.append(pack_summary(matrix[np.ix_(indices, indices)], rhs[indices]))
            uploads = [encode_upload(packet, rank, steps, *previous) for packet in snapshots]
            expected = packed_values(rank)
            if 0 < previous[0] < rank and previous[1] == steps:
                expected -= packed_values(previous[0])
            self.assertEqual([len(packet) for packet in uploads], [8 * expected] * 2)
            self.assertEqual(cache.solve(uploads, rank, steps), coordinate(snapshots, rank))
            previous = rank, steps

    def test_coordinator_rejects_a_partial_upload_after_local_update(self):
        cache = InterfaceCache()
        snapshot = pack_summary(np.eye(2), np.ones(2))
        cache.solve([snapshot, snapshot], 1, 1)
        new_snapshot = pack_summary(np.eye(4), np.ones(4))
        stale_upload = encode_upload(new_snapshot, 2, 1, 1, 1)
        with self.assertRaisesRegex(ValueError, "upload length"):
            cache.solve([stale_upload, stale_upload], 2, 4)
        self.assertEqual((cache.rank, cache.steps), (1, 1))


if __name__ == "__main__":
    unittest.main()
