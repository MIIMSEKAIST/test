"""Small regression checks. No original project files required."""
import math
import unittest

from recompute import HERE, compare, compute, groups, losses, rank10


class Metrics(unittest.TestCase):
    def test_rounding_and_stable_ties(self):
        keys = [1]*5 + [2]*15 + [3]*25
        # Half-to-even selects 0, 2 and 2. First occurrences resolve ties.
        self.assertEqual(rank10([1]*45, groups(keys)), [5, 6, 20, 21])

    def test_quadrants_average_mse_before_sqrt(self):
        y = [0]*7
        pred = [2, 0, 0, 0, 0, 0, 0]
        v = losses(y,pred,groups([1]*7),groups([0,1,2,3,3,3,3]))
        self.assertAlmostEqual(v['rmse'],math.sqrt(4/7))
        self.assertAlmostEqual(v['equal_quad'],1)
        self.assertAlmostEqual(v['mae'],2/7)


class FrozenResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = compute(HERE/'data')

    def test_all_published_values(self):
        compare(self.t, HERE/'tables')

    def test_held_out_n_and_rmse(self):
        rows = self.t['progression']
        self.assertEqual(len(rows),24)
        self.assertEqual([r['n'] for r in rows[::4]], [14018,13984,14018,13984,2330,2330])
        self.assertEqual([round(r['rmse'],3) for r in rows[:4]], [9.649,8.821,8.177,8.071])
        self.assertEqual([round(r['equal_quad'],3) for r in rows[9:12]], [13.221,14.012,13.514])
        self.assertEqual(rows[3]['wins_vs_previous'],15)

    def test_direct_classifier_and_ranked_regression(self):
        z = {(r['task'],r['model']):r for r in self.t['selection']
             if r['src']=='tr' and r['mode']=='direct'}
        for task, counts in [('classification', [932,941]), ('regression',[923,926])]:
            for m, hits in zip(['r32','r33'], counts):
                row = z[task,m]
                self.assertEqual((row['events'],row['take'],row['hits']), (1586,1399,hits))
                self.assertAlmostEqual(row['recall'],hits/1586)
                self.assertAlmostEqual(row['precision'],hits/1399)
                self.assertLessEqual(row['strict'],hits)

    def test_controls(self):
        rows = self.t['ablation'][:5]
        self.assertEqual([round(r['gain'],3) for r in rows], [.107,.015,.361,.260,.078])
        self.assertEqual(rows[1]['joint_runs'],195)
        self.assertLess(rows[1]['joint_min'],0)
        self.assertGreater(rows[1]['joint_max'],0)
        late = [r for r in self.t['precursor'] if r['src']=='tr' and r['epoch']=='late']
        self.assertEqual([r['pairs'] for r in late], [2490,1821,190,1223])
        self.assertEqual([round(r['delta_pm'],3) for r in late], [-.115,-.155,.205,.003])


if __name__=='__main__':
    unittest.main(verbosity=2)
