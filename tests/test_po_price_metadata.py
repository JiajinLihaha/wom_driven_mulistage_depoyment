"""Read-only metadata isolation for saved rival-price quotes and captions."""
import unittest
from pathlib import Path
from scripts.plot_po_adp_demand_weighted_prices import recorded_policy_caption


class PoPriceMetadataTests(unittest.TestCase):
    def test_all_four_captions_use_saved_rival_price_and_financing(self):
        for po in (6.,8.,12.,14.):
            with self.subTest(po=po):
                value=recorded_policy_caption({'p_o':po,'selected_phase':'train','selected_iteration':9,
                    'financing_parameters':{'credit_limit':50_000_000,'loan_annual_interest_rate':.03,
                    'funding_timing_version':'lease_upfront_interest_v1'}},Path.cwd())
                self.assertEqual(value['p_o'],po)
                self.assertIn(f'po={po:g}元/15分钟',value['caption'])
                self.assertIn('5000万元',value['caption'])
                self.assertIn('3%',value['caption'])

    def test_missing_or_historical_price_is_not_labeled_as_this_experiment(self):
        for po in (None,10.,-1.,float('nan')):
            with self.subTest(po=po),self.assertRaises(ValueError):
                recorded_policy_caption({'p_o':po,'selected_phase':'train','selected_iteration':9,
                    'financing_parameters':{'credit_limit':50_000_000,'loan_annual_interest_rate':.03}},Path.cwd())


if __name__=='__main__':unittest.main()
