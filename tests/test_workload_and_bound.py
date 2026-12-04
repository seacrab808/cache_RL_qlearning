import unittest
from cache_rl import *


class BoundaryChecks(unittest.TestCase):
    def test_weighted_oracle_is_not_farthest_next_use(self):
        # Requesting C must preserve expensive A even though B is needed sooner.
        seq=[0,1,2,1,0]
        costs=(300,50,150)
        self.assertEqual(optimum(seq,costs),550)
        # Evicting A at C (farthest next use) reloads A and costs 800 instead.
        cache=(); total=0
        for i,r in enumerate(seq):
            actions=legal(cache,r)
            if actions==(AUTO,):
                a=AUTO
            else:
                def next_use(model):
                    return next((j for j in range(i+1,len(seq)) if seq[j]==model),float('inf'))
                a=max(actions,key=next_use)
            cache,cost=transition(cache,r,a,costs); total+=cost
        self.assertEqual(total,800)

    def test_warmup_and_recency(self):
        m,log=run(LRU(),[0,0,1,0,2],(50,150,300),True)
        self.assertEqual([r['action'] for r in log],['auto','auto','auto','auto','B'])
        self.assertEqual(m['total_cost'],500)


if __name__=='__main__':
    unittest.main()
