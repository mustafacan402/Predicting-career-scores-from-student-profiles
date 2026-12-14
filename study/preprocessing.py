"""Audit missing values, flag conflicts and estimate missing profile fields."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    project_root = str(Path(__file__).resolve().parents[1])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    __package__ = "study"

from .data import CATEGORIES, ID, OUTPUT, TARGET, TEXT
from .mentor import SENTIMENT_COLUMNS, sentiment_features


def normalize(frame):
    clean = frame.copy()
    for col in clean:
        if col in [ID, TEXT, *CATEGORIES]:
            clean[col] = clean[col].astype("string").str.strip().replace("", pd.NA)
        else:
            values = pd.to_numeric(clean[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            clean[col] = values if col == TARGET else values.mask(values < 0)
            if col == "attendance_rate":
                clean[col] = clean[col].where(clean[col].le(100))
    if clean[ID].isna().any() or not clean[ID].is_unique:
        raise ValueError("Missing or duplicate student ID.")
    if TARGET in clean and (clean[TARGET].isna().any() or not clean[TARGET].between(0, 100).all()):
        raise ValueError("Invalid training score.")
    return clean


def prepare(frame):
    return prepare_normalized(normalize(frame))


# Apply row-level rules before fitting any statistics.
def prepare_normalized(normalized):
    out = normalized.copy()
    months, count = out["internship_duration_months"], out["internship_count"]
    # Preserve recorded durations and flag disagreements instead of deleting students.
    out["internship_conflict"] = (count.eq(0) & months.gt(0)).astype(int)
    out["internship_duration_unreported"] = months.isna().astype(int)
    out.loc[count.eq(0) & months.isna(), "internship_duration_months"] = 0
    repos = out["github_repo_count"]
    stars = "github_avg_stars"
    out.loc[repos.eq(0) & out[stars].isna(), stars] = 0
    out["github_total_stars_estimate"] = repos * out[stars]
    for col in CATEGORIES + [TEXT]:
        out[col] = out[col].fillna("(unknown)")
    # Only the chosen role receives a skill gap. All other role columns stay zero.
    for role, skill in ROLE_SKILLS.items():
        gap = out[skill] - out["coding_score"]
        out[role_column(role)] = gap.where(out["target_role"].eq(role), 0.0)
    return out.join(sentiment_features(out[TEXT]))


ROLE_SKILLS = {
    "Backend Developer": "backend_score",
    "Frontend Developer": "frontend_score",
    "Data Scientist": "machine_learning_score",
    "AI Engineer": "machine_learning_score",
    "Cloud Engineer": "cloud_score",
    "DevOps Engineer": "devops_score",
    "Data Analyst": "sql_score",
    "Product Analyst": "sql_score",
}


def role_column(role):
    return "role_gap_" + role.lower().replace(" ", "_")


STARS = "github_avg_stars"
REPOS = "github_repo_count"
MONTHS = "internship_duration_months"
COUNT = "internship_count"
TOTAL = "github_total_stars_estimate"
OPEN = "open_source_contribution_count"
SCORE_INPUTS = {
    "hr_interview_score": ["communication_score", "teamwork_score", "presentation_score"],
    "linkedin_profile_score": ["cv_quality_score", "communication_score", "certification_count"],
}


def repo_group(count):
    return pd.cut(count, [-1, 0, 3, 9, float("inf")], labels=["0", "1–3", "4–9", "10+"])


# Fit rates, group averages and auxiliary regressions on training rows only.
class ProfileImputer(SimpleImputer):
    def fit(self, X, y=None):
        super().fit(X, y)
        self.rates_ = {}
        for field, count in [(STARS, REPOS), (MONTHS, COUNT)]:
            if field not in X:
                continue
            known = X[field].notna() & X[count].gt(0)
            n = X.loc[known, count]
            if n.empty:
                raise ValueError(f"{field} has no positive counts in training.")
            values = X.loc[known, field]
            # Weight mean star counts by repo count. Internship duration is already a total.
            total = (values * n).sum() if field == STARS else values.sum()
            self.rates_[field] = total / n.sum()
        if OPEN in X:
            self.group_means_ = X[OPEN].groupby(repo_group(X[REPOS]), observed=True).mean()
            self.open_mean_ = X[OPEN].mean()
            if pd.isna(self.open_mean_):
                raise ValueError("At least one observed training contribution count is required.")
        # Auxiliary models predict interview and profile scores without the career target.
        self.models_ = {}
        for field, cols in SCORE_INPUTS.items():
            if field in X:
                known = X[field].notna()
                if not known.any():
                    raise ValueError(f"{field} has no observed training scores.")
                model = make_pipeline(SimpleImputer(strategy="mean", keep_empty_features=True),
                                      StandardScaler(), Ridge(alpha=1.0))
                self.models_[field] = model.fit(X.loc[known, cols], X.loc[known, field])
        return self
    def transform(self, X):
        result = super().transform(X)
        for field, rate in self.rates_.items():
            count = REPOS if field == STARS else COUNT
            missing = X[field].isna().to_numpy()
            counts = result[missing, X.columns.get_loc(count)]
            estimate = np.where(counts > 0, rate, 0) if field == STARS else counts * rate
            result[missing, X.columns.get_loc(field)] = estimate
        if TOTAL in X:
            result[:, X.columns.get_loc(TOTAL)] = result[:, X.columns.get_loc(REPOS)] * result[:, X.columns.get_loc(STARS)]
        if OPEN in X:
            missing = X[OPEN].isna()
            estimates = repo_group(X.loc[missing, REPOS]).map(self.group_means_).astype(float)
            result[missing, X.columns.get_loc(OPEN)] = np.rint(estimates.fillna(self.open_mean_))
        for field, model in self.models_.items():
            missing = X[field].isna()
            if missing.any():
                estimates = model.predict(X.loc[missing, SCORE_INPUTS[field]])
                result[missing, X.columns.get_loc(field)] = estimates.clip(0, 100)
        return result


def numeric_imputer():
    return ProfileImputer(strategy="median", add_indicator=True, keep_empty_features=True)


def field_quality(raw, normalized, prepared, exported, fill_values):
    rows = []
    for field in raw:
        before = int(raw[field].isna().sum())
        invalid = int((raw[field].notna() & normalized[field].isna()).sum())
        rule_filled = int((normalized[field].isna() & prepared[field].notna()).sum())
        imputed = int((prepared[field].isna() & exported[field].notna()).sum())
        after = int(exported[field].isna().sum())
        if before + invalid != rule_filled + imputed + after:
            raise ValueError(f"{field}: inconsistent missing counts.")
        rows.append({
            "field": field, "missing_before": before, "missing_before_pct": 100 * before / len(raw),
            "invalid_to_missing": invalid,
            "structural_zero": rule_filled if field in (MONTHS, STARS) else 0,
            "text_placeholder": rule_filled if field in CATEGORIES + [TEXT] else 0,
            "numeric_imputed": imputed, "method": fill_values.loc[field, "method"] if field in fill_values.index else "",
            "training_parameter": fill_values.loc[field, "training_parameter"] if field in fill_values.index else None,
            "missing_after": after,
        })
    return pd.DataFrame(rows)


def audit_rules(raw, normalized, prepared):
    count, months = normalized["internship_count"], normalized["internship_duration_months"]
    stars_missing = normalized["github_avg_stars"].isna()
    contributions_missing = normalized["open_source_contribution_count"].isna()
    # A student may meet multiple conditions. Do not sum the row counts.
    checks = [
        ("missing_any", raw.isna().any(axis=1), "At least one raw value is missing.", "Apply field-specific imputation."),
        ("duplicate_profile", raw.drop(columns=[ID, TARGET], errors="ignore").duplicated(),
         "Duplicate profile excluding ID and score.", "Inspect the source row."),
        ("zero_stints_missing_months", count.eq(0) & months.isna(),
         "No internships and no reported duration.", "Use zero months and retain the missing flag."),
        ("positive_stints_missing_months", count.gt(0) & months.isna(),
         "Positive internship count with missing duration.", "Multiply count by average months per internship."),
        ("zero_stints_positive_months", prepared["internship_conflict"].eq(1),
         "No internships but positive duration.", "Keep duration and flag conflict."),
        ("positive_stints_zero_months", count.gt(0) & months.eq(0),
         "Positive count but zero months.", "Retain possible short internships."),
        ("github_both_missing", stars_missing & contributions_missing,
         "Missing stars and contributions.", "Use stars per repo and mean contributions by repo group."),
        ("github_one_missing", stars_missing ^ contributions_missing,
         "Only one GitHub value missing.", "Inspect the missingness pattern."),
        ("zero_repos_positive_stars", normalized["github_repo_count"].eq(0) & normalized["github_avg_stars"].gt(0),
         "Zero repos but positive stars.", "Retain for review."),
    ]
    return pd.DataFrame([
        {"rule": key, "condition": condition, "action": action,
         "matching_rows": int(mask.sum()), "rows_pct": 100 * mask.mean()}
        for key, mask, condition, action in checks
    ])


# Use common training fences for both splits and both stages.
def outlier_screen(training, splits, processed_splits):
    fields = ["applications_sent", "github_repo_count", "github_avg_stars", "internship_duration_months",
              "english_exam_score", "portfolio_score", "project_quality_score"]
    # Freeze pre-imputation training fences for comparison across splits and stages.
    q1, q3 = training[fields].quantile(0.25), training[fields].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    rows = []
    for name, frame in splits.items():
        for field in fields:
            observed = frame[field].dropna()
            filled = processed_splits[name][field].dropna()
            row = dict(split=name, field=field, training_q1=q1[field], training_q3=q3[field],
                       lower_fence=lower[field], upper_fence=upper[field])
            for suffix, values in [("", observed), ("_after", filled)]:
                row["observed" + suffix] = len(values)
                low, high = np.nan, np.nan
                if pd.notna(lower[field]):
                    low = int(values.lt(lower[field]).sum())
                    high = int(values.gt(upper[field]).sum())
                row["below" + suffix] = low
                row["above" + suffix] = high
                row["flagged_pct" + suffix] = 100*(low + high)/len(values) if len(values) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


# Export descriptive profiles. Validation fits separate imputers inside each fold.
def export_processed(train, test):
    folder = OUTPUT / "03_preprocessing"
    folder.mkdir(parents=True, exist_ok=True)
    normalized = {"training": normalize(train), "test": normalize(test)}
    training = prepare_normalized(normalized["training"])
    numeric = training.drop(columns=TARGET).select_dtypes("number").columns
    imputer = numeric_imputer().fit(training[numeric])
    fill_values = pd.DataFrame({"method": "Training median", "training_parameter": imputer.statistics_}, index=numeric)
    fill_values.loc[STARS] = ["Zero for no repos, otherwise the repo-weighted mean", imputer.rates_[STARS]]
    fill_values.loc[TOTAL] = ["Repo count × stars per repo", imputer.rates_[STARS]]
    fill_values.loc[MONTHS] = ["Internships × months per internship", imputer.rates_[MONTHS]]
    fill_values.loc[OPEN] = ["Repo group mean with training mean fallback", np.nan]
    for role, field in ROLE_SKILLS.items():
        fill_values.loc[role_column(role), "method"] = f"{role} uses {field} minus coding_score, zero for other roles, training median for missing gaps"
    for field in SENTIMENT_COLUMNS:
        fill_values.loc[field] = ["Fixed phrase dictionary applied to mentor feedback", np.nan]
    for field in SCORE_INPUTS:
        fill_values.loc[field] = ["Auxiliary Ridge: " + ", ".join(SCORE_INPUTS[field]), np.nan]
    imputer.group_means_.to_csv(folder / "open_source_group_means.csv")
    cleaned, records, ledgers, rules = {}, [], [], []
    for name, raw in [("training", train), ("test", test)]:
        clean = training if name == "training" else prepare_normalized(normalized[name])
        transformed = pd.DataFrame(imputer.transform(clean[numeric]),
                                   columns=imputer.get_feature_names_out(), index=clean.index)
        cleaned[name] = pd.concat([clean.drop(columns=numeric), transformed], axis=1)
        result = cleaned[name]
        if not result[ID].equals(normalized[name][ID]) or result.isna().any().any():
            raise ValueError(f"{name}: row order or imputation check failed.")
        if TARGET in raw and not result[TARGET].equals(normalized[name][TARGET]):
            raise ValueError("Training scores changed during preprocessing.")
        ledgers.append(field_quality(raw, normalized[name], clean, result, fill_values).assign(split=name))
        rules.append(audit_rules(raw, normalized[name], clean).assign(split=name))
        cleaned[name].to_csv(folder / f"{name}.csv", index=False)
        profile_fields = raw.columns.drop([ID, TARGET], errors="ignore")
        csv_bytes = [len(frame.to_csv(index=False, lineterminator="\n").encode("utf-8"))
                     for frame in (raw, result)]
        records.append(dict(split=name, rows=len(raw), rows_after=len(result),
                            predictors_before=len(profile_fields),
                            predictors_after=len(result.columns.drop([ID, TARGET], errors="ignore")),
                            duplicate_profiles_before=int(raw[profile_fields].duplicated().sum()),
                            duplicate_profiles_after=int(result[profile_fields].duplicated().sum()),
                            csv_bytes_before=csv_bytes[0], csv_bytes_after=csv_bytes[1],
                            missing_before=raw.isna().sum().sum(),
                            missing_after=cleaned[name].isna().sum().sum(),
                            flagged_conflicts=int(clean.internship_conflict.sum()),
                            rows_with_missing_before=int(raw.isna().any(axis=1).sum()),
                            structural_zero=int(ledgers[-1]["structural_zero"].sum()),
                            numeric_imputed=int(ledgers[-1]["numeric_imputed"].sum())))
    pd.concat(ledgers, ignore_index=True).to_csv(folder / "field_quality.csv", index=False)
    pd.concat(rules, ignore_index=True).to_csv(folder / "quality_rules.csv", index=False)
    screen = outlier_screen(normalized["training"], normalized, cleaned)
    screen.to_csv(folder / "outlier_screen.csv", index=False)
    quality = pd.DataFrame(records)
    for suffix, stage in [("", "before"), ("_after", "after")]:
        totals = screen.groupby("split")[["below" + suffix, "above" + suffix]].sum(min_count=1)
        quality["iqr_flagged_cells_" + stage] = quality["split"].map(totals.sum(axis=1, min_count=1))
    quality.to_csv(folder / "quality_comparison.csv", index=False)
    fig, (ax, dist) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    display_quality = quality.set_index("split").rename(index={"training": "Training", "test": "Test"})
    display_quality[["missing_before", "missing_after"]].rename(
        columns={"missing_before": "Before", "missing_after": "After"}).plot.bar(ax=ax, rot=0)
    ax.set(xlabel="", ylabel="Missing cells", title="Before and after imputation")
    for bars in ax.containers:
        ax.bar_label(bars, padding=3)
    ax.set_ylim(0, max(1, quality["missing_before"].max() * 1.15))
    months = "internship_duration_months"
    original, filled = normalized["training"][months].dropna(), cleaned["training"][months]
    bins = np.histogram_bin_edges(filled, bins="auto")
    dist.hist(filled, bins=bins, color="#b1d5d2", label="After imputation")
    dist.hist(original, bins=bins, histtype="step", linewidth=1.7, color="#243e56", label="Recorded duration")
    dist.set(xlabel="Duration (months)", ylabel="Training students", title="Internship duration before and after imputation")
    dist.legend()
    plt.show()
    return quality, cleaned["training"], cleaned["test"], fill_values
