"""Compare input groups and report out-of-fold errors by student group."""
# %% Compare four approaches on the same five folds.
from study.data import OUTPUT, load_data
from study.sensitivity import compare_modalities, subgroup_analysis
from study.experiments import METRICS

_, train, _, _ = load_data()
metrics, predictions = compare_modalities(train)
summary = metrics.groupby("Model")[METRICS].agg(["mean", "std"])
best = summary[("MSE", "mean")].idxmin()
text_gain = summary.loc["Tabular", ("MSE","mean")] - summary.loc["Combined", ("MSE","mean")]
# %% Inspect prediction errors by role, score band and internship conflict.
errors, groups, worst = subgroup_analysis(train, predictions, best)
folder = OUTPUT / "05_additional_experiments"
folder.mkdir(parents=True, exist_ok=True)
metrics.to_csv(folder / "ablation_metrics.csv", index=False)
groups.to_csv(folder / "subgroup_errors.csv")
print(summary.to_string(), groups.to_string(), sep="\n")
print(f"MSE reduction from adding feedback: {text_gain:.4f}")
