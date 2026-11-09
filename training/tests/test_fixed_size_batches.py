import unittest
from training.fixed_size_batches import full_batches


class FixedSize(unittest.TestCase):
    def test_no_dropped_tails_and_complete_original_passes(self):
        batches = list(full_batches(list(range(5)), 17, 5, 3))
        self.assertTrue(all(len(ids) == 3 for _, ids in batches))
        stream = [i for _, ids in batches for i in ids]
        for start in [0, 5, 10]: self.assertEqual(sorted(stream[start:start + 5]), list(range(5)))

    def test_deterministic_prefix_and_shared_replay(self):
        a = list(full_batches(list(range(9)), 17, 12, 4))
        self.assertEqual(a[:3], list(full_batches(list(range(9)), 17, 3, 4)))
        self.assertNotEqual(a, list(full_batches(list(range(9)), 29, 12, 4)))

    def test_invalid_request(self):
        for args in [([], 1, 2, 3), ([1, 1], 1, 2, 3), ([1], 1, 0, 3)]:
            with self.assertRaises(ValueError): list(full_batches(*args))


if __name__ == '__main__': unittest.main()
