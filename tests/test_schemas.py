import unittest
import pandas as pd
from serving.schemas import validate_record, validate_frame

GOOD = {"CustomerID": "C1", "AccountAge": 12, "MonthlyCharges": 15.0, "SubscriptionType": "Premium"}


class TestSchemas(unittest.TestCase):
    def test_minimal_valid_record(self):
        self.assertEqual(validate_record(GOOD), [])

    def test_missing_required(self):
        self.assertTrue(any("CustomerID" in e for e in validate_record({**GOOD, "CustomerID": None})))

    def test_non_numeric(self):
        self.assertTrue(any("not numeric" in e for e in validate_record({**GOOD, "AccountAge": "abc"})))

    def test_out_of_range(self):
        self.assertTrue(validate_record({**GOOD, "UserRating": 6}))
        self.assertTrue(validate_record({**GOOD, "AccountAge": -1}))

    def test_infinite(self):
        self.assertTrue(validate_record({**GOOD, "MonthlyCharges": float("inf")}))

    def test_frame_split(self):
        df = pd.DataFrame([GOOD, {**GOOD, "CustomerID": "C2", "AccountAge": "x"}])
        ok, bad = validate_frame(df)
        self.assertEqual((len(ok), len(bad)), (1, 1))
        self.assertIn("reject_reason", bad.columns)

    def test_missing_required_column_raises(self):
        with self.assertRaises(ValueError):
            validate_frame(pd.DataFrame([{"CustomerID": "C1"}]))


if __name__ == "__main__":
    unittest.main()
