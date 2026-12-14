"""Test validation, imputation and feature generation on synthetic profiles."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd


if __name__ == "__main__":
    project_root = str(Path(__file__).resolve().parents[1])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from study.data import CATEGORIES, ID, NUMERIC_FIELDS, TARGET, TEXT, validate_splits
from study.experiments import predictors, validate, validation_splits
from study.preprocessing import numeric_imputer, prepare
from study.presentation import present


def profiles(size=15):
    frame = pd.DataFrame({c: np.ones(size) for c in NUMERIC_FIELDS})
    for c in CATEGORIES:
        frame[c] = "grup"
    frame[TEXT] = "test record"
    frame[ID] = [f"test-{i}" for i in range(size)]
    frame[TARGET] = np.arange(size, dtype=float)
    return frame


class StudyTests(unittest.TestCase):
    def test_schema_and_ids(self):
        train = profiles()
        test = train.drop(columns=TARGET).assign(student_id=lambda f: "dis-" + f[ID])
        sample = test.iloc[:2][[ID]].assign(career_success_score=0)
        validate_splits(train, test, sample)
        with self.assertRaises(ValueError):
            validate_splits(train.drop(columns="cgpa"), test.drop(columns="cgpa"), sample)
        test.loc[0, ID] = "  " + train.loc[0, ID]
        with self.assertRaises(ValueError):
            validate_splits(train, test, sample)
    def test_training_only_imputation_and_conflict_flags(self):
        raw = profiles(5)
        raw["internship_count"] = [0, 1, 1, 2, 0]
        raw["internship_duration_months"] = [np.nan, 2, np.nan, 6, 3]
        clean = prepare(raw)
        self.assertEqual(clean["internship_conflict"].tolist(), [0, 0, 0, 0, 1])
        self.assertEqual(clean["internship_duration_unreported"].tolist(), [1, 0, 1, 0, 0])
        self.assertTrue(pd.isna(raw.loc[0, "internship_duration_months"]))
        self.assertEqual(clean.loc[0, "internship_duration_months"], 0)
        fields = ["internship_count", "internship_duration_months"]
        imputer = numeric_imputer().fit(clean[fields])
        future = pd.DataFrame([[1, 100], [1, np.nan]], columns=fields)
        self.assertAlmostEqual(imputer.transform(future)[1, 1], 8 / 3)
    def test_repo_units_group_estimate_and_bounded_scores(self):
        train = profiles(4)
        train["github_repo_count"] = [1, 3, 0, 0]
        train["github_avg_stars"] = [2, 6, 99, np.nan]
        train["open_source_contribution_count"] = [2, 4, 7, np.nan]
        train["hr_interview_score"] = [20, 40, 60, 80]
        train["linkedin_profile_score"] = [10, 30, 50, 70]
        def numeric(frame):
            return prepare(frame).drop(columns=TARGET).select_dtypes("number")
        fit = numeric(train)
        imputer = numeric_imputer().fit(fit)
        test = train.copy()
        test["github_repo_count"] = [0, 1, 2, 3]
        test["github_avg_stars"] = [np.nan, np.nan, np.nan, 11]
        for field in ["open_source_contribution_count", "hr_interview_score", "linkedin_profile_score"]:
            test[field] = np.nan
        filled = pd.DataFrame(imputer.transform(numeric(test)), columns=imputer.get_feature_names_out())
        np.testing.assert_allclose(filled.github_avg_stars, [0, 5, 5, 11])
        np.testing.assert_allclose(filled.github_total_stars_estimate, [0, 5, 10, 33])
        np.testing.assert_allclose(filled.open_source_contribution_count, [7, 3, 3, 3])
        np.testing.assert_allclose(filled.hr_interview_score, 50)
        np.testing.assert_allclose(filled.linkedin_profile_score, 40)
    def test_role_and_sentiment_features_follow_their_raw_columns(self):
        raw = profiles(4)
        raw["target_role"] = ["Backend Developer", "Data Analyst", "DevOps Engineer", "other"]
        raw["backend_score"] = [82, 70, 90, 99]
        raw["coding_score"] = 70
        raw[TEXT] = ["güçlü", "ancak", "", "potansiyeli büyük"]
        processed = predictors(raw, True)
        self.assertEqual(processed.role_gap_backend_developer.tolist(), [12, 0, 0, 0])
        self.assertGreater(processed.sentiment_score.iloc[0], processed.sentiment_score.iloc[1])
        self.assertFalse({"role_gap_backend_developer", "sentiment_score"} & set(predictors(raw, False)))
    def test_folds_and_out_of_fold_alignment(self):
        frame = profiles().set_axis(range(20, 35))
        x = predictors(frame, False)
        self.assertFalse({ID, TARGET}.intersection(x.columns))
        folds = validation_splits(frame)
        metrics, predicted = validate(x, frame[TARGET], False, kind="Mean", splits=folds)
        self.assertEqual(len(metrics), 5)
        self.assertTrue(predicted.index.equals(frame.index))
        self.assertEqual(sorted(np.concatenate([v for _, v in folds])), list(range(len(frame))))
        for fit, valid in folds:
            self.assertFalse(set(fit).intersection(valid))
            np.testing.assert_allclose(predicted.iloc[valid], frame[TARGET].iloc[fit].mean())
    def test_spyder_cell_rerun_updates_dictionary(self):
        old = present({"result": 1}, {"result": "First run"})
        new = present({"result": 2}, {"result": "Repeat run"}, previous=old)
        self.assertEqual(new["description"].tolist(), ["Repeat run"])


if __name__ == "__main__":
    result = unittest.main(exit=False).result
    if not result.wasSuccessful():
        raise SystemExit(1)
