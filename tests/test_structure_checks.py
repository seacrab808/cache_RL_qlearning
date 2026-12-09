"""Checks for the post-hoc structure checks (structure_checks.py)."""
import unittest
from collections import Counter
from cache_rl import LRU, run
from phase_shift import PAIRS, phase_workload
from structure_checks import PhaseRule, boundary_hits, random_order_workload


class StructureChecks(unittest.TestCase):
    def test_phase_rule_keeps_the_next_pair(self):
        rule = PhaseRule()
        self.assertEqual(rule.choose((0, 1), 2, [], [100] * 3), 0)
        self.assertEqual(rule.choose((1, 2), 0, [], [100] * 3), 1)
        self.assertEqual(rule.choose((2, 0), 1, [], [100] * 3), 2)

    def test_boundary_accuracy_uses_one_denominator(self):
        for seed in range(5):
            sequence = phase_workload(seed)[0]
            rule_hits = boundary_hits(PhaseRule(), sequence, 10, [100] * 3)
            lru_hits = boundary_hits(LRU(), sequence, 10, [100] * 3)
            self.assertEqual(len(rule_hits), 49)
            self.assertEqual(len(lru_hits), 49)
            self.assertTrue(all(rule_hits))
            # On a fixed cycle the rule only misses at boundaries: one reload per boundary plus the two first loads.
            self.assertEqual(run(PhaseRule(), sequence, [100] * 3)[0]['total_cost'], 100 * (49 + 2))

    def test_random_order_changes_pair_each_phase(self):
        for seed in range(20):
            sequence = random_order_workload(seed)
            blocks = [frozenset(sequence[i:i + 10]) for i in range(0, 500, 10)]
            self.assertTrue(all(b in {frozenset(p) for p in PAIRS} for b in blocks))
            self.assertTrue(all(a != b for a, b in zip(blocks, blocks[1:])))
            self.assertTrue(all(Counter(sequence[i:i + 10]) == Counter({m: 5 for m in blocks[i // 10]}) for i in range(0, 500, 10)))


if __name__ == '__main__':
    unittest.main()
