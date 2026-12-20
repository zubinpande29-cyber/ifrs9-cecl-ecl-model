import unittest
import numpy as np
import pandas as pd
from src.ecl_model import loss_curve, stage_loans, calculate

class ECLTests(unittest.TestCase):
    def test_survival_and_discount(self):
        marginal, loss = loss_curve(.12, .5, 100, 0, 24)
        self.assertAlmostEqual(marginal[:12].sum(), .12)
        self.assertAlmostEqual(marginal.sum(), 1-.88**2)
        self.assertAlmostEqual(loss[0], (1-.88**(1/12))*50)
        self.assertGreater(loss.sum(), loss[:12].sum())
        self.assertLess(loss_curve(.12,.5,100,.1,24)[1].sum(), loss.sum())

    def test_zero_pd_and_lgd(self):
        self.assertEqual(loss_curve(0,.5,100,.1,36)[1].sum(), 0)
        self.assertEqual(loss_curve(.2,0,100,.1,36)[1].sum(), 0)

    def test_staging_boundaries(self):
        d = pd.DataFrame({'dpd':[0,30,90,0,0], 'pd_current':[.02,.02,.02,.06,.015],
                          'pd_origination':[.02,.02,.02,.02,.005]})
        np.testing.assert_array_equal(stage_loans(d),[1,2,3,2,1])

    def test_aggregation_and_default(self):
        d = pd.DataFrame({'loan_id':[1,2,3], 'stage':[1,2,3], 'remaining_months':[36]*3,
                          'pd_current':[.1]*3,'lgd':[.5]*3,'ccf':[.4]*3,
                          'balance':[100]*3,'limit':[200]*3,'annual_rate':[.1]*3})
        result = calculate(d)
        base = result[result.scenario.eq('base')].set_index('stage')
        self.assertEqual(base.loc[1,'ifrs_ecl'],base.loc[1,'ecl_12m'])
        self.assertEqual(base.loc[2,'ifrs_ecl'],base.loc[2,'ecl_lifetime'])
        self.assertEqual(base.loc[3,'ifrs_ecl'],50)
        self.assertAlmostEqual(result.groupby('loan_id').weight.sum().iloc[0],1)
        for stage in [1,2,3]:
            r = result[result.stage.eq(stage)].set_index('scenario')
            self.assertGreater(r.loc['downside','ifrs_ecl'],r.loc['base','ifrs_ecl'])
            self.assertGreater(r.loc['base','ifrs_ecl'],r.loc['upside','ifrs_ecl'])

if __name__ == '__main__':
    unittest.main()
