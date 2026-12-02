"""Final-year opt-in preserves default locks and target-specific information timing."""
import unittest
import pandas as pd
from scripts.evaluation_scope import frozen_final_evaluation, last_feature_season
from scripts.multilevel_features import build_multilevel_features
from scripts.market_data import build_market_features
from tests import test_market_data as market_fixtures

class FinalScopeTests(unittest.TestCase):
    def test_default_boundary_restored_even_on_error(self):
        self.assertEqual(last_feature_season(),2023)
        with self.assertRaises(RuntimeError):
            with frozen_final_evaluation():
                self.assertEqual(last_feature_season(),2025)
                raise RuntimeError('abort')
        self.assertEqual(last_feature_season(),2023)

    def test_final_history_keeps_inclusive_21_day_cutoff(self):
        target=pd.DataFrame([dict(season=2024,tourney_date='2024-07-01',player_a_id='A',player_b_id='B',surface='Hard',a_won='UNUSED')])
        inv=pd.DataFrame([dict(match_id='tour:past:1',source='tour',season=2024,tourney_date='2024-06-10',player_a_id='A',player_b_id='B',a_won=1,surface='Hard'),dict(match_id='tour:future:2',source='tour',season=2024,tourney_date='2024-06-11',player_a_id='A',player_b_id='B',a_won=0,surface='Hard')])
        with self.assertRaises(ValueError):build_multilevel_features(target,inv)
        with frozen_final_evaluation():
            full=build_multilevel_features(target,inv)
            earlier=build_multilevel_features(target,inv.iloc[:1])
            pd.testing.assert_frame_equal(full,earlier)
            self.assertGreater(full.ml_common_overall_diff.iloc[0],0)
            flipped=inv.copy();flipped.loc[0,'a_won']=0
            alternative=build_multilevel_features(target,flipped)
            self.assertLess(alternative.ml_common_overall_diff.iloc[0],0)
        with self.assertRaises(ValueError):build_multilevel_features(target,inv)

    def test_final_market_linkage_ignores_outcomes(self):
        target,source=market_fixtures.MarketDataTests().fixture()
        target['season']=2024;target['tourney_date']='2024-02-01'
        source['source_season']=2024;source['date']=source.date.str.replace('2021','2024')
        with self.assertRaises(ValueError):build_market_features(target,market_rows=source)
        with frozen_final_evaluation():
            expected,_=build_market_features(target,market_rows=source)
            self.assertTrue(expected.market_open_available.eq(1).all())
            target['a_won']='POISON';source['vainqueur_id']='POISON';source['score']='POISON'
            actual,_=build_market_features(target,market_rows=source)
            pd.testing.assert_frame_equal(expected,actual)

if __name__=='__main__':unittest.main()
