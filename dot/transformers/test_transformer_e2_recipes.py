import unittest
import numpy as np
from transformer_e2_recipes import ARMS, Recipe, BASE_LR, BASE_WD, propose, promote


class Recipes(unittest.TestCase):
    def test_bounds_and_distinct_sums(self):
        sums = np.tile(np.arange(31), 3)
        logits = np.eye(31)[sums]
        base = Recipe(BASE_LR, BASE_WD, (0,1,2,3,4))
        for arm in ARMS:
            for g in range(1, 11):
                got, misses = propose(arm, base, sums, g, 777, logits)
                self.assertEqual(len(set(sums[list(got.ids)])), 5)
                self.assertEqual(misses, 0)
                self.assertEqual((got, misses), propose(arm, base, sums, g, 777, logits))
                if arm not in ("fixed","global_random"):
                    self.assertEqual(abs(got.lr-base.lr), g%2)
                    self.assertEqual(abs(got.wd-base.wd), 1-g%2)

    def test_no_correct_teacher(self):
        sums = np.arange(31)
        got, fallback = propose("adaptive", Recipe(0,0,(0,1,2,3,4)),
                                sums, 1, 0, -np.eye(31))
        self.assertEqual(fallback,5)
        self.assertEqual(got.lr,1)

    def test_promotion(self):
        good = dict(correct=15, spectral=.2, causal=.3, ce=.5)
        bad = dict(good, correct=50, causal=-.1)
        self.assertEqual(promote("adaptive",1,good,bad),0)
        self.assertEqual(promote("adaptive",1,bad,good),1)
        self.assertEqual(promote("adaptive",1,good,dict(good,ce=.48)),1)
        self.assertEqual(promote("fixed",1,bad,good),0)
        self.assertEqual(promote("adaptive",7,good,bad),0)


if __name__ == "__main__":
    unittest.main()
