"""Unit checks for the post-hoc follow-up policies (followup.py)."""
import itertools
import unittest
from cache_rl import AUTO, MODELS, LRU, Predictor, QLearning, optimum, paired_workload, run, state
from followup import CostOnly, Planner, TrainFreq, decision_trace


class FollowUp(unittest.TestCase):
    def test_cost_only_rule(self):
        p = CostOnly()
        self.assertEqual(p.choose((0, 1), 2, [], (50, 150, 300)), 0)    # A cheapest
        self.assertEqual(p.choose((1, 2), 0, [], (300, 150, 50)), 2)    # C cheapest
        self.assertEqual(p.choose((1, 0), 2, [], (100, 100, 100)), 1)   # tie -> least recent (B)
        self.assertEqual(p.choose((0, 1), 0, [], (50, 150, 300)), AUTO)  # hit
        self.assertEqual(p.choose((0,), 1, [], (50, 150, 300)), AUTO)    # empty slot

    def test_train_frequency_rule(self):
        p = TrainFreq([[1, 1, 0, 2, 1, 0]])                               # counts A2 B3 C1
        self.assertEqual(p.choose((0, 1), 2, [], (100, 100, 100)), 0)    # A rarer than B
        self.assertEqual(p.choose((1, 2), 0, [], (100, 100, 100)), 2)    # C rarest
        self.assertEqual(p.choose((0, 1), 2, [], (300, 150, 50)), 1)     # 3*150 < 2*300
        self.assertEqual(p.choose((0, 2), 1, [], (100, 100, 200)), 0)    # tie 200 -> smallest ID
        self.assertEqual(p.choose((0, 1), 1, [], (100, 100, 100)), AUTO)

    def test_cost_only_equals_lru_on_equal_costs(self):
        costs = (100, 100, 100)
        for n in range(1, 8):
            for seq in itertools.product(MODELS, repeat=n):
                a = run(CostOnly(), seq, costs, True)[1]
                b = run(LRU(), seq, costs, True)[1]
                self.assertEqual(a, b)

    def test_planner_bounds_and_predictor_equivalence(self):
        train = [paired_workload(i, 200)[0] for i in range(5)]
        for costs in [(100, 100, 100), (50, 150, 300), (300, 150, 50)]:
            planners = [Planner(train, d) for d in (1, 2, 3)]
            check = Planner(train, 1, context_length=2)
            for n in range(1, 7):
                for seq in itertools.product(MODELS, repeat=n):
                    opt = optimum(seq, costs)
                    for p in planners:
                        m, log = run(p, seq, costs, True)
                        self.assertGreaterEqual(m['total_cost'], opt)
                        self.assertEqual(m['total_cost'], sum(r['delay'] for r in log))
                    self.assertEqual(run(check, seq, costs, True)[1], run(Predictor(train), seq, costs, True)[1])

    def test_planner_is_causal(self):
        train = [paired_workload(i, 200)[0] for i in range(5)]
        p = Planner(train, 3)
        prefix = paired_workload(77, 40)[0]
        a = run(p, prefix + [0] * 20, (50, 150, 300), True)[1]
        b = run(p, prefix + [2] * 20, (50, 150, 300), True)[1]
        self.assertEqual(a[:40], b[:40])

    def test_gamma_zero_choice_mechanism(self):
        # gamma=0: a visited full-miss action holds exactly -cost/100, an unvisited one 0.
        costs = (50, 150, 300)
        q = QLearning(0.)
        q.train([[0, 1, 2]] * 50, costs, 3, [], [])
        s = state((0, 1), 2, [0, 1])
        self.assertEqual(q.q[s, 0], -3.0)
        self.assertEqual(q.q[s, 1], -3.0)
        self.assertEqual(q.choose((0, 1), 2, [0, 1], costs), 0)  # exact tie -> smallest ID
        q.q.pop((s, 1))
        q.visits.pop((s, 1))
        self.assertEqual(q.choose((0, 1), 2, [0, 1], costs), 1)  # unvisited 0 beats -3
        trace = decision_trace(q, [0, 1, 2], costs)
        self.assertEqual(trace[0]['chosen'], 'B')
        self.assertEqual(trace[0]['smallest_id'], 'A')
        self.assertEqual(trace[0]['cheapest'], 'A')
        self.assertEqual(trace[0]['visited'], '1|0')


if __name__ == '__main__':
    unittest.main()
