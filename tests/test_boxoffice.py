import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from boxoffice import (FEATURES, build_pipeline, clean_data, demo_data,
                       parse_main_genre, train_and_evaluate, run_experiment)


class BoxOfficeTests(unittest.TestCase):
    def test_extract_genre(self):
        self.assertEqual(parse_main_genre("[{'id': 12, 'name': 'Adventure'}]"), "Adventure")
        self.assertEqual(parse_main_genre("invalid"), "Unknown")
        self.assertEqual(parse_main_genre("[]"), "Unknown")

    def test_cleaning(self):
        frame = demo_data(n=80)
        frame.loc[2, "runtime"] = 0
        frame["budget"] = frame["budget"].astype(object)
        frame.loc[3, "budget"] = "invalid"
        cleaned, report = clean_data(frame)
        self.assertEqual(report["dropped_invalid_budget_or_revenue"], 3)
        self.assertTrue(cleaned["revenue"].gt(0).all())
        self.assertTrue(cleaned["budget"].gt(0).all())
        self.assertTrue(cleaned["runtime"].isna().any())
        self.assertEqual(report["unknown_main_genre"], 0)
        self.assertGreater(cleaned["main_genre"].nunique(), 1)

    def test_missing_columns(self):
        with self.assertRaises(ValueError):
            clean_data(pd.DataFrame({"budget": [1]}))

    def test_split_and_metrics(self):
        cleaned, _ = clean_data(demo_data())
        model, metrics, predictions = train_and_evaluate(cleaned, trees=15)
        self.assertEqual(metrics["train_rows"] + metrics["test_rows"], len(cleaned))
        self.assertEqual(metrics["test_rows"], int(np.ceil(len(cleaned) * .2)))
        self.assertEqual(len(predictions), metrics["test_rows"])
        self.assertTrue(all(np.isfinite(v) for v in metrics["random_forest"].values()))

    def test_unseen_genre_and_missing_duration(self):
        cleaned, _ = clean_data(demo_data(n=80))
        pipeline = build_pipeline(trees=10)
        pipeline.fit(cleaned[FEATURES], cleaned["revenue"])
        sample = pd.DataFrame({"budget": [5000000], "runtime": [np.nan],
                               "main_genre": ["Unseen"]})
        self.assertTrue(np.isfinite(pipeline.predict(sample)[0]))

    def test_imputation_fit_on_training_values_only(self):
        df = pd.DataFrame({"budget": [1, 2, 3, 4], "runtime": [80, 100, np.nan, 120],
                           "main_genre": ["A", "B", "A", "B"]})
        model = build_pipeline(trees=5)
        model.fit(df, [1, 2, 3, 4])
        imputer = model.named_steps["preprocess"].named_transformers_["numeric"].named_steps["impute"]
        self.assertEqual(imputer.statistics_[1], 100)

    def test_reproducibility(self):
        cleaned, _ = clean_data(demo_data(n=100))
        _, met1, p1 = train_and_evaluate(cleaned, seed=42, trees=10)
        _, met2, p2 = train_and_evaluate(cleaned, seed=42, trees=10)
        self.assertEqual(met1, met2)
        np.testing.assert_array_equal(p1["predicted_revenue"], p2["predicted_revenue"])

    def test_outputs_and_synthetic_label(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            result = run_experiment(demo_data(n=90), path, trees=10,
                                    source_label="synthetic_demo")
            self.assertEqual(result["source"], "synthetic_demo")
            for name in ("metrics.json", "eda_scatter.png", "genre_revenue.png",
                         "evaluation.png", "test_predictions.csv", "model.joblib",
                         "feature_importance.csv", "genre_summary.csv"):
                self.assertGreater((path / name).stat().st_size, 0)
