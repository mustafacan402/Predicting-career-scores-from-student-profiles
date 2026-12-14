"""Validate the competition schema and locate the three input CSVs."""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results"
ID, TARGET, TEXT = "student_id", "career_success_score", "mentor_feedback_text"
CATEGORIES = ["department", "university_tier", "target_role", "hobby", "preferred_social_media_platform"]
NUMERIC_FIELDS = """
    application_year age graduation_year cgpa english_exam_score attendance_rate failed_courses_count
    coding_score problem_solving_score data_structures_score sql_score machine_learning_score backend_score
    frontend_score cloud_score devops_score project_quality_score real_client_project_count internship_count
    internship_duration_months freelance_project_count hackathon_count hackathon_awards portfolio_score
    github_repo_count github_avg_stars open_source_contribution_count linkedin_profile_score cv_quality_score
    technical_interview_score hr_interview_score communication_score teamwork_score leadership_score
    presentation_score certification_count bootcamp_count applications_sent interviews_attended
""".split()


def validate_splits(train, test, sample):
    expected = {ID, TEXT, *CATEGORIES, *NUMERIC_FIELDS}
    for name, frame, fields in [
        ("Training", train, expected | {TARGET}), ("Test", test, expected),
        ("Submission template", sample, {ID, TARGET}),
    ]:
        missing, extra = fields - set(frame), set(frame) - fields
        if missing or extra or frame.empty:
            raise ValueError(f"{name}: rows={len(frame)}, missing columns={sorted(missing)}, "
                             f"unexpected columns={sorted(extra)}.")
    ids = []
    for name, frame in [("Training", train), ("Test", test)]:
        student_ids = frame[ID].astype("string").str.strip()
        if student_ids.isna().any() or student_ids.eq("").any() or not student_ids.is_unique:
            raise ValueError(f"{name} student IDs must be present and unique.")
        ids.append(pd.Index(student_ids))
    if len(ids[0].intersection(ids[1])):
        raise ValueError("Training and test IDs overlap.")
    target = pd.to_numeric(train[TARGET], errors="coerce")
    if target.isna().any() or not target.between(0, 100).all():
        raise ValueError("Training scores must be numeric and between 0 and 100.")


def load_data():
    cache = Path(os.getenv("KAGGLEHUB_CACHE", Path.home() / ".cache/kagglehub"))
    folders = [ROOT / "data/raw", ROOT / "data", ROOT, ROOT / "submission/data/raw", cache / "competitions/datathon-2026"]
    if os.getenv("DATA_DIR"):
        folders = [Path(os.environ["DATA_DIR"]).expanduser()]
    for folder in folders:
        for test_name in ("test_x.csv", "test.csv"):
            paths = [folder / name for name in ("train.csv", test_name, "sample_submission.csv")]
            if all(path.is_file() for path in paths):
                train, test, sample = [
                    pd.read_csv(path, dtype={ID: "string"}, keep_default_na=False, na_values=[""])
                    for path in paths
                ]
                validate_splits(train, test, sample)
                return paths, train, test, sample
    raise FileNotFoundError("Place all three competition CSVs under data/raw or set DATA_DIR.")
