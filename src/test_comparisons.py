"""Small exact examples and cross-checks for recurrence comparisons."""
from itertools import combinations
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from paired import deletion_range
from ablation import auc_kernel, design, fit_ridge
from conditional_tests import conditional, holm, age_test
from profiles import folds, profiles, rates, WEIGHTS

ROOT = Path(__file__).resolve().parents[1]


class Comparisons(unittest.TestCase):
    def test_deleting_a_record_removes_all_its_pairs(self):
        y = np.array([1, 0, 1, 0, 0, 1, 0], dtype=bool)
        p = np.array([.1, .2, .7, .3, .6, .6, .1])
        explicit = [auc_kernel(np.delete(p, j), np.delete(y, j)).mean()
                    for j in range(len(p))]
        np.testing.assert_allclose(deletion_range(auc_kernel(p, y)),
                                   [min(explicit), max(explicit)])

    def test_conditioning_on_margins(self):
        for n,a in [([3,2],[1,2]),([3,2,1],[0,2,1]),([2,5,1,1],[1,2,0,1])]:
            group = np.repeat(np.arange(len(n)),n)
            total = sum(a)
            def stat(c):
                p = total/len(group)
                return np.sum((c-np.asarray(n)*p)**2/(np.asarray(n)*p*(1-p)))
            tail = [stat(np.bincount(group[list(ids)],minlength=len(n)))>=stat(a)-1e-10
                    for ids in combinations(range(len(group)),total)]
            self.assertAlmostEqual(conditional(n,a),np.mean(tail))
            self.assertAlmostEqual(conditional(n,np.array(n)-a),np.mean(tail))
        np.testing.assert_allclose(holm([.08,.03,.02,.9]),[.16,.09,.08,.9])

    def test_age(self):
        data = pd.read_csv(ROOT/"data/Thyroid_Diff.csv")
        result = age_test(data.Age,data.Recurred.eq("Yes"))
        reference = json.loads((ROOT/"results/statistical_tests.json").read_text())
        self.assertAlmostEqual(result,reference["age_by_recurrence"]["p"],places=12)

    def test_equal_scores(self):
        y = np.array([True,False,False,True])
        p = np.array([2.,2.,1.,1.])
        np.testing.assert_array_equal(auc_kernel(p,y),[[.5,1],[0,.5]])

    def test_groups(self):
        data = pd.read_csv(ROOT/"data/Thyroid_Diff.csv")
        g = profiles(data)
        self.assertEqual(g.nunique(),356)
        for seed in range(5):
            ids = folds(data,seed)
            self.assertEqual(ids.groupby(g).nunique().max(),1)
            shuffled = data.sample(frac=1,random_state=seed)
            pd.testing.assert_series_equal(folds(shuffled,seed).sort_index(),ids)
            masked = data.assign(Recurred="No",Response="Excellent")
            pd.testing.assert_series_equal(folds(masked,seed),ids)

    def test_empty_cells(self):
        train = pd.DataFrame({"Response":["a","a","a","b"],"Risk":["u","u","v","u"],
                              "Recurred":["Yes","No","Yes","No"]})
        hold = pd.DataFrame({"Response":["a","a","b","c"],"Risk":["u","v","v","u"]})
        fit = rates(train,hold)
        np.testing.assert_allclose(fit[:,-1],[2/3,2/3,0,.5])
        np.testing.assert_allclose(fit[:,np.argmin(abs(WEIGHTS-2))],[7/12,7/9,0,.5])

    def test_fold_specific_encoding(self):
        data = pd.read_csv(ROOT/"data/Thyroid_Diff.csv")
        x,v = design(data.iloc[:200],data.iloc[200:].assign(Risk="unseen"))
        self.assertAlmostEqual(x[:,1].mean(),0.)
        self.assertEqual(x.shape[1],v.shape[1])
        y = data.Recurred.iloc[:200].eq("Yes").to_numpy(float)
        b = fit_ridge(x,y,.003)
        grad = x.T@(1/(1+np.exp(-x@b))-y)/len(y)
        grad[1:] += .003*b[1:]
        self.assertLess(abs(grad).max(),1e-8)


if __name__=="__main__":
    unittest.main()
