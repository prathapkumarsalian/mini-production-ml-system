import json, shutil, tempfile, unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.config import ARTIFACT_DIR
from serving.inference import ChurnScorer
from serving import app as batch_app

REC = {"CustomerID": "C1", "AccountAge": 6, "MonthlyCharges": 17.5, "TotalCharges": 105.0,
       "SubscriptionType": "Basic", "PaymentMethod": "Electronic check", "PaperlessBilling": "Yes",
       "ContentType": "Both", "MultiDeviceAccess": "No", "DeviceRegistered": "Mobile",
       "ViewingHoursPerWeek": 4.0, "AverageViewingDuration": 20.0, "ContentDownloadsPerMonth": 3,
       "GenrePreference": "Comedy", "UserRating": 2.1, "SupportTicketsPerMonth": 8, "WatchlistSize": 2,
       "ParentalControl": "No", "SubtitlesEnabled": "No"}


class TestInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scorer = ChurnScorer()

    def test_model_loaded(self):
        self.assertTrue(self.scorer.healthy)

    def test_output_contract(self):
        out = self.scorer.score(pd.DataFrame([REC]))
        self.assertEqual(list(out.columns), ["CustomerID", "churn_probability", "churn_flag", "risk_band",
                                             "scoring_mode", "unseen_category", "model_version"])
        self.assertTrue(0 <= out.churn_probability.iloc[0] <= 1)
        self.assertEqual(out.scoring_mode.iloc[0], "model")

    def test_deterministic(self):
        df = pd.DataFrame([REC] * 3)
        a, b = self.scorer.score(df), self.scorer.score(df)
        np.testing.assert_array_equal(a.churn_probability, b.churn_probability)

    def test_missing_optional_values(self):
        rec = {k: REC[k] for k in ["CustomerID", "AccountAge", "MonthlyCharges", "SubscriptionType"]}
        out = self.scorer.score(pd.DataFrame([rec]))
        self.assertTrue(np.isfinite(out.churn_probability).all())

    def test_unseen_category_flagged_not_crashing(self):
        out = self.scorer.score(pd.DataFrame([{**REC, "PaymentMethod": "crypto wallet"}]))
        self.assertEqual(out.unseen_category.iloc[0], 1)
        self.assertEqual(out.scoring_mode.iloc[0], "model")

    def test_extreme_outlier_bounded(self):
        out = self.scorer.score(pd.DataFrame([{**REC, "MonthlyCharges": 999, "SupportTicketsPerMonth": 999}]))
        self.assertTrue(0 <= out.churn_probability.iloc[0] <= 1)

    def test_case_and_whitespace_normalised(self):
        a = self.scorer.score(pd.DataFrame([REC])).churn_probability.iloc[0]
        b = self.scorer.score(pd.DataFrame([{**REC, "SubscriptionType": " BASIC "}])).churn_probability.iloc[0]
        self.assertAlmostEqual(a, b)

    def test_fallback_on_corrupt_artifact(self):
        with tempfile.TemporaryDirectory() as d:
            for f in ARTIFACT_DIR.glob("*.json"):
                shutil.copy(f, d)
            Path(d, "churn_pipeline.joblib").write_bytes(b"not a model")
            s = ChurnScorer(d)
            self.assertFalse(s.healthy)
            out = s.score(pd.DataFrame([REC]))
            self.assertEqual(out.scoring_mode.iloc[0], "fallback_heuristic")
            self.assertEqual(out.churn_flag.iloc[0], 1)

    def test_batch_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d, "in.csv")
            pd.DataFrame([REC, {**REC, "CustomerID": "C2"}, {**REC, "CustomerID": "C3", "AccountAge": "bad"}]).to_csv(src, index=False)
            s = batch_app.run(src, Path(d, "out.csv"))
            self.assertEqual((s["rows_in"], s["rows_scored"], s["rows_rejected"]), (3, 2, 1))
            out = pd.read_csv(Path(d, "out.csv"), dtype={"CustomerID": str})
            self.assertEqual(sorted(out.CustomerID), ["C1", "C2"])
            self.assertTrue(Path(d, "out_rejected.csv").exists())


if __name__ == "__main__":
    unittest.main()


class TestBusinessCost(unittest.TestCase):
    def test_net_value_formula(self):
        import argparse
        import numpy as np
        from src.business_cost import net_value
        a = argparse.Namespace(contact_cost=2.0, offer_cost=10.0, success_rate=0.5, months=10)
        y = np.array([1, 0, 1, 0]); p = np.array([0.9, 0.8, 0.2, 0.1]); mc = np.array([10.0, 10.0, 10.0, 10.0])
        r = net_value(y, p, 0.5, mc, a)
        # contacts rows 0,1; one churner reached: 0.5*10*10 = 50 gain, 2*(2+10) = 24 cost
        self.assertEqual((r["contacted"], r["churners_reached"], r["false_alarms"]), (2, 1, 1))
        self.assertEqual(r["net_value"], 26.0)
