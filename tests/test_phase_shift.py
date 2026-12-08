"""Checks for the phase-shifting workload generator (phase_shift.py)."""
import unittest
from collections import Counter
from cache_rl import paired_workload
from phase_shift import OFFSET, PAIRS, dataset, phase_workload


class PhaseShift(unittest.TestCase):
    def test_phases_cycle_through_pairs(self):
        for seed in range(30):
            ordered, shuffled = phase_workload(seed)
            self.assertEqual(len(ordered), 500)
            self.assertEqual(Counter(ordered), Counter(shuffled))
            blocks = [ordered[i:i + 10] for i in range(0, 500, 10)]
            start = PAIRS.index(tuple(x for x in PAIRS if set(x) == set(blocks[0]))[0])
            for k, block in enumerate(blocks):
                pair = PAIRS[(start + k) % 3]
                self.assertEqual(Counter(block), Counter({pair[0]: 5, pair[1]: 5}))

    def test_request_shares_are_balanced(self):
        counts = Counter(x for seed in range(160) for x in phase_workload(seed)[0])
        for model in range(3):
            self.assertAlmostEqual(counts[model] / sum(counts.values()), 1 / 3, delta=.005)
        # The original generator is not balanced: B is in every template.
        original = Counter(x for seed in range(160) for x in paired_workload(seed)[0])
        self.assertGreater(original[1] / sum(original.values()), .40)

    def test_splits_are_reproducible_and_disjoint(self):
        self.assertEqual(dataset('test', 20, 3), dataset('test', 20, 3))
        self.assertEqual(len(set(OFFSET.values())), 3)
        train = {tuple(a) for a, _ in dataset('train', 20, 160)}
        test = {tuple(a) for a, _ in dataset('test', 20, 30)}
        self.assertFalse(train & test)


if __name__ == '__main__':
    unittest.main()
