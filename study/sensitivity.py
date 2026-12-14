"""Compare feature groups and analyze errors on held-out students."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    project_root = str(Path(__file__).resolve().parents[1])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    __package__ = "study"

from .data import ID, TARGET
from .experiments import predictors, validate, validation_splits


MODELS = ("Mean", "Text", "Tabular", "Combined")


def compare_modalities(train):
    features = predictors(train, True)
    splits = validation_splits(features)
    tables, predictions = [], {}
    for kind in MODELS:
        metrics, predictions[kind] = validate(features, train[TARGET], True, kind, splits=splits)
        tables.append(metrics.assign(Model=kind))
    return pd.concat(tables, ignore_index=True), pd.DataFrame(predictions)


# Define signed error as prediction minus actual score.
def subgroup_analysis(train, predictions, best):
    actual = train[TARGET]
    # Positive residuals represent overestimation.
    residual = predictions[best] - actual
    errors = pd.DataFrame({"absolute_error": residual.abs(), "bias": residual,
                           "text_gain": (predictions["Tabular"] - actual).abs()
                                           - (predictions["Combined"] - actual).abs()})
    # Keep perfect scores in a separate group to show the ceiling effect.
    bands = pd.cut(actual, [0, 50, 75, 90, np.nextafter(100., 0.), 100],
                   labels=["[0, 50]", "(50, 75]", "(75, 90]", "(90, 100)", "100"],
                   include_lowest=True)
    groups = {"role": train["target_role"],
              "internship_conflict": predictors(train, True)["internship_conflict"], "score_band": bands}
    summaries = {}
    for name, grouping in groups.items():
        summaries[name] = errors.groupby(grouping, observed=True, dropna=False).agg(
            count=("absolute_error", "size"), MAE=("absolute_error", "mean"),
            bias=("bias", "mean"), text_gain=("text_gain", "mean"))
    fig, ax = plt.subplots(figsize=(7.8, 3.8), layout="constrained")
    summaries["role"]["MAE"].sort_values().plot.barh(ax=ax, color="#26716a")
    ax.set(xlabel="Mean absolute error (points)", ylabel="Target role",
           title=f"Out-of-fold error by target role · {best}")
    plt.show()
    worst = pd.concat([train[[ID, TARGET, "target_role"]], predictions, errors], axis=1).nlargest(5, "absolute_error")
    errors.index = train[ID]
    return errors, pd.concat(summaries, names=["grouping", "value"]), worst
