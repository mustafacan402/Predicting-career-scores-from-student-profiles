"""Compare minimal and full preprocessing using shared folds and Ridge regression."""
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    project_root = str(Path(__file__).resolve().parents[1])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    __package__ = "study"

from .data import CATEGORIES, ID, OUTPUT, TARGET, TEXT
from .mentor import SENTIMENT_COLUMNS, mentor_vectorizer
from .preprocessing import numeric_imputer, prepare

METRICS = ["MSE", "RMSE", "MAE", "R2"]
TIMES = ["fit_seconds", "predict_seconds"]


def predictors(frame, processed):
    data = prepare(frame) if processed else frame.copy()
    data = data.drop(columns=[ID, TARGET], errors="ignore")
    data[TEXT] = data[TEXT].fillna("")
    if not processed:
        numeric = data.columns.difference([*CATEGORIES, TEXT], sort=False)
        data[numeric] = data[numeric].apply(pd.to_numeric, errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        data[CATEGORIES] = data[CATEGORIES].fillna("(unknown)")
    return data


# Apply separate transformations to numeric, categorical and text inputs.
def estimator(features, processed, kind="Combined"):
    if kind == "Mean":
        return DummyRegressor(strategy="mean")
    steps = []
    if kind in ("Combined", "Tabular"):
        numeric = features.select_dtypes("number").columns
        if kind == "Tabular":
            numeric = numeric.drop(SENTIMENT_COLUMNS, errors="ignore")
        if processed:
            transform = make_pipeline(numeric_imputer(), StandardScaler())
        else:
            transform = SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True)
        steps.append(("numeric", transform, numeric))
        steps.append(("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORIES))
    if kind in ("Combined", "Text"):
        if kind == "Text" and processed:
            steps.append(("sentiment", StandardScaler(), SENTIMENT_COLUMNS))
        vectorizer = mentor_vectorizer() if processed else TfidfVectorizer(min_df=3, ngram_range=(1, 2))
        steps.append(("feedback", vectorizer, TEXT))
    return make_pipeline(ColumnTransformer(steps), Ridge(alpha=5, solver="lsqr", tol=1e-5))


def regression_scores(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {"MSE": mse, "RMSE": np.sqrt(mse),
            "MAE": mean_absolute_error(actual, predicted), "R2": r2_score(actual, predicted)}


# Reuse the same shuffled student partitions across experiments.
def validation_splits(frame):
    return list(KFold(n_splits=5, shuffle=True, random_state=42).split(frame))


# Fit a fresh estimator on each training partition and predict held-out students.
def validate(features, target, processed, kind="Combined", *, splits=None):
    if splits is None:
        splits = validation_splits(features)
    predictions = pd.Series(index=features.index, dtype=float)
    rows = []
    for fold, (fit, valid) in enumerate(splits, 1):
        x_fit, x_valid = features.iloc[fit], features.iloc[valid]
        y_fit, actual = target.iloc[fit], target.iloc[valid]
        model = estimator(x_fit, processed, kind)
        start = perf_counter()
        model.fit(x_fit, y_fit)
        fit_seconds = perf_counter() - start
        start = perf_counter()
        predicted = model.predict(x_valid).clip(0, 100)
        predict_seconds = perf_counter() - start
        predictions.iloc[valid] = predicted
        rows.append({"fold": fold, "train_n": len(fit), "validation_n": len(valid),
                     **regression_scores(actual, predicted),
                     "fit_seconds": fit_seconds, "predict_seconds": predict_seconds})
    return pd.DataFrame(rows), predictions


# Fit on all labeled students and preserve test ID order.
def fit_final(train, test, sample, processed, kind="Combined"):
    features = predictors(train, processed)
    model = estimator(features, processed, kind).fit(features, train[TARGET])
    predicted = model.predict(predictors(test, processed)[features.columns]).clip(0, 100)
    submission = pd.DataFrame({ID: test[ID], TARGET: predicted})[sample.columns]
    return model, submission


# Measure the change in validation MAE after shuffling each raw field.
def original_column_importance(train, processed, split):
    fit, valid = split
    training, validation = train.iloc[fit], train.iloc[valid]
    x_fit = predictors(training, processed)
    model = estimator(x_fit, processed).fit(x_fit, training[TARGET])
    def error(raw):
        x = predictors(raw, processed)
        return mean_absolute_error(validation[TARGET], model.predict(x).clip(0, 100))
    baseline = error(validation)
    rng = np.random.default_rng(42)
    # Apply the same three permutations to each raw field and rebuild its derived features.
    orders = [rng.permutation(len(validation)) for _ in range(3)]
    rows = []
    for column in train.columns:
        role = {ID: "ID", TARGET:  "Target"}.get(column, "Predictor")
        change = np.nan
        if role == "Predictor":
            shuffled = validation.copy()
            differences = []
            for order in orders:
                shuffled[column] = validation[column].iloc[order].to_numpy()
                differences.append(error(shuffled) - baseline)
            change = np.mean(differences)
        rows.append({"column": column, "role": role, "permutation_mae_change": change})
    return pd.DataFrame(rows).sort_values("permutation_mae_change", ascending=False, ignore_index=True)


def evaluate(train, test, sample, *, include_weights=False):
    folder = OUTPUT / "04_experimental_comparison"
    folder.mkdir(parents=True, exist_ok=True)
    splits = validation_splits(train)
    options = {"I - Minimal": False, "II - Full": True}
    tables = []
    for label, processed in options.items():
        metrics, _ = validate(predictors(train, processed), train[TARGET], processed, splits=splits)
        tables.append(metrics.assign(experiment=label))
    folds = pd.concat(tables, ignore_index=True)
    summary = folds.groupby("experiment", sort=False)[METRICS + TIMES].mean()
    folds.to_csv(folder / "fold_metrics.csv", index=False)
    summary.to_csv(folder / "mean_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for metric, unit, ax in zip(["MSE", "MAE"], ["points²", "points"], axes):
        summary[metric].plot.bar(ax=ax, rot=0, color=["#387879", "#c07a36"])
        ax.set(xlabel="", ylabel=f"{metric} ({unit})")
        ax.bar_label(ax.containers[0], fmt="%.2f", padding=2)
        ax.margins(y=0.14)
    fig.suptitle("Average error across the same five folds")
    plt.show()
    # Choose only between Experiments I and II by the lower mean validation MSE.
    choice = summary["MSE"].idxmin()
    print("\nMean metrics and times across folds\n", summary.round(4).to_string())
    differences = summary.iloc[1] - summary.iloc[0]
    print(f"Full minus minimal preprocessing: MSE {differences.MSE:+.3f} points², "
          f"MAE {differences.MAE:+.3f} points. Selected test pipeline: {choice}.")
    print("Times are seconds per fold and depend on hardware and system load.")
    processed = options[choice]
    model, submission = fit_final(train, test, sample, processed)
    submission.to_csv(folder / "submission.csv", index=False)
    vectorizer = model.named_steps["columntransformer"].named_transformers_["feedback"]
    document = predictors(train.iloc[:1], processed)[TEXT]
    vector = vectorizer.transform(document).tocoo()
    terms = pd.DataFrame({"term": vectorizer.get_feature_names_out()[vector.col],
                          "idf": vectorizer.idf_[vector.col], "tf_idf": vector.data})
    terms = terms.sort_values("tf_idf", ascending=False).reset_index(drop=True)
    if include_weights:
        weights = original_column_importance(train, processed, splits[0])
        weights.to_csv(folder / "raw_column_importance.csv", index=False)
        return folds, summary, submission, terms, weights
    return folds, summary, submission, terms
