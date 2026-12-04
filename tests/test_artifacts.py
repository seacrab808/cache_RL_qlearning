"""Artifact consistency checks can also be run after experiments with validate_results.py."""
import unittest
from cache_rl import Predictor, Frequency, run


class PolicySemantics(unittest.TestCase):
    def test_predictor_fallback_and_current_context(self):
        p=Predictor([[0,1,2,0,1,2]]*10)
        # On requesting C after B, observed BC predicts A: preserve A, evict B.
        self.assertEqual(p.choose((0,1),2,[0,1],(50,150,300)),1)
        # Unseen CC falls back to C, whose observed continuation is A.
        self.assertEqual(p.choose((0,1),2,[2],(50,150,300)),1)
        self.assertEqual(p.counts[(1,2)][0],10)

    def test_frequency_window_includes_current_request(self):
        p=Frequency(5)
        self.assertEqual(p.choose((0,1),2,[0,0,0,0,1],(100,100,100)),1)
        self.assertEqual(p.choose((0,1),2,[0,0,0,0,1],(50,300,300)),0)


if __name__=='__main__':
    unittest.main()
