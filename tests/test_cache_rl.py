"""Independent exhaustive checks precede experiments (python -m unittest discover -s tests -v)."""
import copy
import itertools
import random
import unittest
from collections import Counter
from cache_rl import *


class Correctness(unittest.TestCase):
    costs=(50,150,300)

    def test_required_example(self):
        seq=[0,1,0,2,1]
        m,logs=run(LRU(),seq,self.costs,True)
        self.assertEqual(m['total_cost'],650)
        self.assertEqual(sum(m['misses_'+x] for x in NAMES),4)
        self.assertEqual([r['cache_after'] for r in logs],['A','AB','BA','AC','CB'])
        self.assertEqual([r['delay'] for r in logs],[50,150,0,300,150])
        self.assertEqual(optimum(seq,self.costs),500)
        cache,delay=transition((1,0),2,0,self.costs)
        self.assertIn(1,cache)
        self.assertEqual(transition(cache,1,AUTO,self.costs)[1],0)
        print('\nstep request before after cost')
        for r in logs:
            print(r['step']+1,r['request'],r['cache_before'] or 'empty',r['cache_after'],r['delay'])

    def test_exhaustive(self):
        # All 3,279 nonempty sequences through length 7; both cost settings + reverse.
        training=[paired_workload(17,200)[0]]
        for costs in [(100,100,100),self.costs,(300,150,50)]:
            q=QLearning(); q.train(training*3,costs,1,[],[])
            q_no_history=QLearning(.9,False); q_no_history.train(training*3,costs,1,[],[])
            q_zero=QLearning(0); q_zero.train(training*3,costs,1,[],[])
            policies=[LRU(),Frequency(5),Frequency(10),Frequency(20),Predictor(training),q,q_no_history,q_zero]
            for n in range(1,8):
                for seq in itertools.product(MODELS,repeat=n):
                    optimal=optimum(seq,costs)
                    self.assertEqual(optimal,brute_force(seq,costs))
                    for p in policies:
                        m,log=run(p,seq,costs,True)
                        self.assertGreaterEqual(m['total_cost'],optimal)
                        self.assertEqual(m['total_cost'],sum(m['misses_'+x]*costs[i] for i,x in enumerate(NAMES)))
                        self.assertEqual(m['total_cost'],sum(r['delay'] for r in log))

    def test_pair_splits(self):
        for seed in range(20):
            a,b=paired_workload(seed)
            self.assertEqual(len(a),500)
            self.assertEqual(Counter(a),Counter(b))
            self.assertEqual((a,b),paired_workload(seed))
        sets=[{tuple(p[0]) for p in dataset(split,0,10,500)} for split in ['train','validation','test']]
        self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])

    def test_invalid_actions(self):
        for cache,r,a in [((0,1),2,AUTO),((0,),1,0),((0,1),2,2),((0,0),1,AUTO),((0,1,2),1,AUTO)]:
            with self.assertRaises(AssertionError):
                transition(cache,r,a,self.costs)

    def test_frozen_reproducible_causal(self):
        train=[paired_workload(i,100)[0] for i in range(10)]
        for history in [False,True]:
            q1,q2=QLearning(.9,history),QLearning(.9,history)
            q1.train(train,self.costs,42,[],[]); q2.train(train,self.costs,42,[],[])
            self.assertEqual(q1.q,q2.q)
            saved=copy.deepcopy(q1.__dict__)
            for p in [LRU(),Frequency(10),Predictor(train),q1]:
                prefix=paired_workload(100,30)[0]
                a=run(p,prefix+[0]*30,self.costs,True)[1]
                b=run(p,prefix+[2]*30,self.costs,True)[1]
                self.assertEqual(a[:30],b[:30])
            self.assertEqual(q1.__dict__,saved)

    def test_gamma_zero_and_terminal(self):
        q=QLearning(0)
        q.train([[0,1,2]]*200,self.costs,42,[],[])
        s=state((0,1),2,[0,1])
        self.assertAlmostEqual(q.q[s,0],-3.)
        self.assertAlmostEqual(q.q[s,1],-3.)
        q=QLearning(.99)
        q.q[(state((),0,[]),AUTO)]=99
        q.train([[0]],self.costs,1,[],[])
        self.assertEqual(q.q[(state((),0,[]),AUTO)],-.5)

    def test_t_interval(self):
        avg,lo,hi=mean_ci(list(range(10)))
        self.assertAlmostEqual(avg,4.5)
        self.assertAlmostEqual(hi-avg,2.2621571628*statistics.stdev(range(10))/math.sqrt(10))


if __name__=='__main__':
    unittest.main()
