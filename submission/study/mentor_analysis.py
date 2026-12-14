"""Describe associations and compare six mentor feature configurations."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    project_root = str(Path(__file__).resolve().parents[1])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    __package__ = "study"

from .data import ID, OUTPUT, TARGET, TEXT
from .experiments import METRICS, estimator, predictors, regression_scores, validation_splits
from .mentor import SENTIMENT_COLUMNS, mentor_vectorizer, mentor_word_vectorizer


def correlation_tables(features, target):
    numeric = features.select_dtypes("number")
    signals = pd.DataFrame({"n": numeric.count(), "pearson_r": numeric.corrwith(target)})
    signals["absolute_r_rank"] = signals.pearson_r.abs().rank(method="min", ascending=False)
    signals = signals.sort_values("absolute_r_rank").rename_axis("feature").reset_index()
    # Use all labels for this descriptive table only. Validation repeats selection per fold.
    vectorizer = mentor_vectorizer()
    matrix = vectorizer.fit_transform(features[TEXT], target)
    weights = pd.DataFrame(matrix.toarray(), columns=vectorizer.get_feature_names_out(),
                           index=features.index)
    appears = weights.gt(0)
    terms = pd.DataFrame({"document_count": appears.sum(), "tfidf_pearson_r": weights.corrwith(target),
                          "presence_pearson_r": appears.astype(float).corrwith(target)})
    terms = terms.sort_values("tfidf_pearson_r")
    terms["ascending_rank"] = terms.tfidf_pearson_r.rank(method="min")
    terms["selected_term"] = True
    if "ancak" not in terms.index:
        full = mentor_word_vectorizer()
        all_words = full.fit_transform(features[TEXT])
        if "ancak" in full.vocabulary_:
            weight = pd.Series(all_words[:, full.vocabulary_["ancak"]].toarray().ravel(),
                               index=features.index)
            occurs = weight.gt(0)
            terms.loc["ancak"] = {"document_count": occurs.sum(), "tfidf_pearson_r": weight.corr(target),
                                  "presence_pearson_r": occurs.astype(float).corr(target),
                                  "selected_term": False}
    return signals, terms.rename_axis("term").reset_index()


# Vary text, sentiment and role gaps with identical student splits.
def compare_mentor_features(features, target):
    sentiment = list(SENTIMENT_COLUMNS)
    roles = [field for field in features if field.startswith("role_gap_")]
    options = [
        ("Original TF-IDF", sentiment + roles, True),
        ("100 terms", sentiment + roles, False),
        ("100 terms + sentiment", roles, False),
        ("100 terms + role", sentiment, False),
        ("100 terms + sentiment + role", [], False),
        ("Original TF-IDF + sentiment + role", [], True),
    ]
    splits = validation_splits(features)
    rows = []
    for label, excluded, legacy in options:
        inputs = features.drop(columns=excluded)
        for fold, (fit, valid) in enumerate(splits, 1):
            model = estimator(inputs, True)
            if legacy:
                model.set_params(columntransformer__feedback=TfidfVectorizer(
                    min_df=3, ngram_range=(1, 2)))
            model.fit(inputs.iloc[fit], target.iloc[fit])
            predictions = model.predict(inputs.iloc[valid]).clip(0, 100)
            rows.append({"model": label, "fold": fold, "train_n": len(fit),
                         "validation_n": len(valid), **regression_scores(target.iloc[valid], predictions)})
    folds = pd.DataFrame(rows)
    reference = folds.loc[folds.model.eq(options[0][0])].set_index("fold").MSE
    folds["mse_difference_from_reference"] = folds.MSE - folds.fold.map(reference)
    summary = folds.groupby("model", sort=False)[METRICS + ["mse_difference_from_reference"]].mean()
    return folds, summary.reset_index()


def analyze_mentor(train):
    features = predictors(train, True)
    target = train[TARGET]
    mentor_rows = pd.concat([train[[ID, TEXT]], features[list(SENTIMENT_COLUMNS)], target], axis=1)
    signals, terms = correlation_tables(features, target)
    folds, summary = compare_mentor_features(features, target)
    tables = {"numeric_correlations": signals, "term_correlations": terms,
              "ablation_folds": folds, "ablation_summary": summary}
    folder = OUTPUT / "06_mentor_analysis"
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
    return {"mentor_rows": mentor_rows, **tables}
