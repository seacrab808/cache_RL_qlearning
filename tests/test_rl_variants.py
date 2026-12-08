"""Checks for the bootstrap-target variants (rl_variants.py)."""
import unittest
from cache_rl import QLearning, dataset
from rl_variants import train

COSTS = (50, 150, 300)


def fit(rule, gamma, sequences, seed=7):
    model = QLearning(gamma, True)
    train(model, rule, sequences, COSTS, seed)
    return model


class Variants(unittest.TestCase):
    def setUp(self):
        self.train = [pair[0] for pair in dataset('train', 10, 8, 300)]

    def test_q_rule_reproduces_the_original_trainer(self):
        for gamma in (0., .9, .99):
            original = QLearning(gamma, True)
            original.train(self.train, COSTS, 7, [], [])
            copy = fit('q', gamma, self.train)
            self.assertEqual(original.fingerprint(), copy.fingerprint())
            self.assertEqual(original.visits, copy.visits)

    def test_rules_agree_without_bootstrapping(self):
        tables = [fit(rule, 0., self.train).fingerprint() for rule in ('q', 'sarsa', 'expected')]
        self.assertEqual(len(set(tables)), 1)

    def test_targets_differ_and_stay_bounded(self):
        tables = {rule: fit(rule, .9, self.train) for rule in ('q', 'sarsa', 'expected')}
        self.assertEqual(len({t.fingerprint() for t in tables.values()}), 3)
        for table in tables.values():
            self.assertTrue(all(-max(COSTS) / 100 / (1 - .9) <= v <= 0 for v in table.q.values()))


if __name__ == '__main__':
    unittest.main()
