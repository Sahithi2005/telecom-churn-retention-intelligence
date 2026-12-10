import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from churn import data, train  # noqa: E402


class DataTest(unittest.TestCase):
    def test_shape_and_target(self):
        df = data.clean(data.load_raw())
        self.assertEqual(len(df), 7043)
        self.assertEqual(set(df[data.TARGET].unique()), {0, 1})

    def test_total_charges_numeric_no_nulls(self):
        df = data.clean(data.load_raw())
        self.assertEqual(df["TotalCharges"].isna().sum(), 0)
        self.assertTrue((df.loc[df.tenure == 0, "TotalCharges"] == 0).all())

    def test_risk_segment(self):
        self.assertEqual(train.risk_segment(0.9), "High")
        self.assertEqual(train.risk_segment(0.4), "Medium")
        self.assertEqual(train.risk_segment(0.05), "Low")


class TrainTest(unittest.TestCase):
    def test_model_beats_baseline_and_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            m, _ = train.run(out_dir=tmp)
            self.assertGreater(m["roc_auc"], 0.75)
            self.assertGreater(m["accuracy"], 1 - m["churn_rate"] - 0.02)  # >= majority-class baseline
            self.assertTrue((Path(tmp) / "scored_customers_for_powerbi.csv").exists())


if __name__ == "__main__":
    unittest.main()
