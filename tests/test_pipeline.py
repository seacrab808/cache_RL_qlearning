"""Small end-to-end reproducibility check; timings are intentionally excluded."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from cache_rl import experiment
from validate_results import validate


class Pipeline(unittest.TestCase):
    def test_reproduce_csv_and_replay_saved_q(self):
        config=dict(seed_start=90,seeds=3,length=20,train_episodes=4,validation_episodes=2,test_episodes=2,
                    costs={'weighted':[50,150,300]})
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            a,b=Path(temp)/'a',Path(temp)/'b'
            experiment(config,a); experiment(config,b)
            for filename in ['metrics.csv','selection.csv','workloads.csv','learning_curves.csv','summary.csv','paired_comparisons.csv']:
                self.assertEqual((a/filename).read_bytes(),(b/filename).read_bytes())
            validate(a)
            self.assertEqual(json.loads((a/'validation.json').read_text())['status'],'PASS')
            with self.assertRaises(SystemExit):
                experiment(config,a)


if __name__=='__main__':
    unittest.main()
