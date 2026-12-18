import unittest
import numpy as np
from src.portfolio import *

class PortfolioTests(unittest.TestCase):
    def setUp(self):
        x,m,s=synthetic_returns()
        self.mu,self.models,_=estimate_models(x,m)
        self.esg=s.to_numpy()
    def test_covariance(self):
        for cov in self.models.values():
            np.testing.assert_allclose(cov,cov.T,atol=1e-12)
            self.assertGreaterEqual(np.linalg.eigvalsh(cov).min(),-1e-10)
    def test_constraints_and_gmv(self):
        for cov in self.models.values():
            for rules in (Constraints(),Constraints(-.5,1.5,2,40),Constraints(esg_cap=40)):
                gmv=solve(self.mu,cov,self.esg,rules,"min_variance")
                tangent=solve(self.mu,cov,self.esg,rules,"max_sharpe",starts=[gmv])
                self.assertTrue(feasible(gmv,self.esg,rules))
                self.assertTrue(feasible(tangent,self.esg,rules))
                self.assertLessEqual(risk(gmv,cov),risk(tangent,cov)+1e-6)
                self.assertGreaterEqual(sharpe(tangent,self.mu,cov),sharpe(gmv,self.mu,cov)-1e-6)
    def test_frontier(self):
        cov=self.models["Markowitz"]
        f=frontier(self.mu,cov,self.esg,Constraints(),points=9)
        self.assertEqual(len(f),9)
        self.assertTrue(np.isfinite(f.annual_volatility).all())

if __name__=="__main__":
    unittest.main()
