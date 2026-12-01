"""执行 python 线B_数据处理与文档/test_data_quality_report.py。"""
import json
from pathlib import Path
import unittest

import jsonschema
import numpy as np
import pandas as pd

from data_quality_report import quality_report

HERE = Path(__file__).resolve().parent


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.good = pd.read_csv(HERE / "fixtures/valid_raw.csv")
        self.schema = json.loads((HERE / "quality_report.schema.json").read_text(encoding="utf8"))

    def check(self, df):
        report = quality_report(df)
        jsonschema.validate(report, self.schema)
        json.dumps(report, allow_nan=False)
        return report

    def test_fixtures(self):
        self.assertTrue(self.check(self.good)["valid"])
        for file, code in [("E01_missing.csv","E01"), ("E02_type.csv","E02"),
                           ("E03_range.csv","E03"), ("E04_empty.csv","E04"),
                           ("E03_category.csv","E03")]:
            with self.subTest(file=file):
                report = self.check(pd.read_csv(HERE / "fixtures" / file))
                self.assertFalse(report["valid"])
                self.assertIn(code, [e["code"] for e in report["invalid"]])

    def test_boundaries(self):
        for value, valid in [(0,False), (100000,True), (100001,False),
                             (np.inf,False), (-np.inf,False)]:
            df = self.good.copy()
            df["TransactionAmt"] = value
            self.assertEqual(self.check(df)["valid"], valid)
        report = quality_report(self.good, max_rows=0)
        self.assertIn("E05", [e["code"] for e in report["invalid"]])

    def test_missing_duplicates_drift_and_no_mutation(self):
        df = pd.concat([self.good, self.good], ignore_index=True)
        df["addr1"] = np.nan
        df.index = ["arbitrary", "index"]
        before = df.copy(deep=True)
        report = self.check(df)
        self.assertTrue(report["valid"])
        self.assertTrue({"W01","W02"} <= {w["code"] for w in report["warnings"]})
        pd.testing.assert_frame_equal(df, before)
        baseline = {"id":"test", "product":dict.fromkeys("CHRSW", .2),
                    "numeric":{"TransactionAmt":{"mean":0,"std":0}}}
        self.assertTrue(quality_report(df, baseline=baseline)["drift"][0]["triggered"])
        duplicate = pd.concat([self.good, self.good[["card1"]]], axis=1)
        self.assertFalse(self.check(duplicate)["valid"])

    def test_error_cap(self):
        df = pd.concat([self.good] * 150, ignore_index=True)
        df["TransactionAmt"] = -5
        report = self.check(df)
        self.assertEqual(report["error_count"],150)
        self.assertEqual(len(report["errors"]),100)
        self.assertTrue(report["errors_truncated"])
        self.assertEqual(report["errors"][0]["row"],2)


if __name__ == "__main__":
    unittest.main()
