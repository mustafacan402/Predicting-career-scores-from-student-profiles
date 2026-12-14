"""Summarize raw inputs and compare numeric and text neighbors."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    project_root = str(Path(__file__).resolve().parents[1])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    __package__ = "study"

from .data import ID, TARGET, TEXT, OUTPUT
from .mentor import mentor_word_vectorizer


def summarize(train, test):
    splits = {"Training": train, "Test": test}
    numeric = train.select_dtypes(include="number")
    stats = numeric.describe().T
    stats["variance"] = numeric.var()
    stats["skewness"] = numeric.skew()
    stats["iqr"] = stats["75%"] - stats["25%"]
    low = stats["25%"] - 1.5 * stats["iqr"]
    high = stats["75%"] + 1.5 * stats["iqr"]
    stats["outside_iqr_fences"] = (numeric.lt(low) | numeric.gt(high)).sum()
    predictors = numeric.drop(columns=TARGET)
    target = train[TARGET]
    stats["paired_with_target"] = predictors.notna().loc[target.notna()].sum()
    stats["pearson_target"] = predictors.corrwith(target, method="pearson")
    stats["spearman_target"] = predictors.corrwith(target, method="spearman")
    missing = pd.DataFrame({name: frame.isna().mean() * 100 for name, frame in splits.items()})
    roles = pd.DataFrame({name: frame.target_role.value_counts(normalize=True) * 100
                          for name, frame in splits.items()}).fillna(0)
    lengths = pd.DataFrame({name: frame[TEXT].str.split().str.len()
                            for name, frame in splits.items()})
    folder = OUTPUT / "01_data_understanding"
    folder.mkdir(parents=True, exist_ok=True)
    stats.to_csv(folder / "training_statistics.csv")
    charts = [(train[TARGET], "hist", "Career score", "Points", "Students"),
              (missing.loc[missing.max(axis=1) > 0], "barh", "Missing values", "Students (%)", ""),
              (roles, "barh", "Target roles", "Students (%)", ""),
              (lengths, "hist", "Mentor feedback length", "Word count", "Students")]
    for values, kind, title, xlabel, ylabel in charts:
        if values.empty:
            continue
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        values.plot(kind=kind, ax=ax, alpha=0.7)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        plt.show()
    usable = stats["pearson_target"].dropna()
    if not usable.empty:
        feature = usable.abs().idxmax()
        observed = train[[feature, TARGET]].dropna()
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        density = ax.hexbin(observed[feature], observed[TARGET], gridsize=36,
                            mincnt=1, cmap="viridis")
        fig.colorbar(density, ax=ax, label="Students per bin")
        ax.set(xlabel=feature, ylabel="Career score (points)",
               title=f"Strongest linear association in training  |  r = {usable[feature]:.3f}")
        plt.show()
    return stats, missing, roles, lengths


# Standardize the complete profiles before drawing the display sample.
def compare_profiles(train):
    columns = ["coding_score", "sql_score", "problem_solving_score"]
    complete = train.set_index(ID)[columns].dropna()
    subset = complete.sample(min(12, len(complete)), random_state=42)
    scaler = StandardScaler().fit(complete)
    scaled = pd.DataFrame(scaler.transform(subset), index=subset.index, columns=columns)
    folder = OUTPUT / "02_similarity"
    folder.mkdir(parents=True, exist_ok=True)
    matrices = {}
    for metric in ("euclidean", "manhattan"):
        matrices[metric] = pd.DataFrame(pairwise_distances(scaled, metric=metric),
                                        index=subset.index, columns=subset.index)
        matrices[metric].to_csv(folder / f"{metric}.csv")
    return subset, scaled, matrices["euclidean"], matrices["manhattan"]


# Exclude self-matches from both nearest-neighbor rankings.
def profile_evidence(train, scaled, euclidean, manhattan):
    texts = train.set_index(ID)[TEXT].fillna("")
    vectorizer = mentor_word_vectorizer()
    vectorizer.fit(texts)
    vectors = vectorizer.transform(texts.loc[scaled.index])
    cosine = pd.DataFrame(cosine_similarity(vectors), index=scaled.index, columns=scaled.index)
    empty = vectors.getnnz(axis=1) == 0
    cosine.loc[empty, :] = np.nan
    cosine.loc[:, empty] = np.nan
    diagonal = np.eye(len(scaled), dtype=bool)
    euclidean_others = euclidean.mask(diagonal)
    manhattan_others = manhattan.mask(diagonal)
    cosine_others = cosine.mask(diagonal)
    neighbors = []
    for student in scaled.index:
        distances = euclidean_others.loc[student].dropna()
        if distances.empty:
            continue
        closest = distances.idxmin()
        farthest = distances.idxmax()
        similarities = cosine_others.loc[student].dropna()
        nearest_text = similarities.idxmax() if not similarities.empty else pd.NA
        neighbors.append({
            ID: student, "euclidean_neighbor": closest, "euclidean_min": distances[closest],
            "euclidean_farthest": farthest, "euclidean_max": distances[farthest],
            "manhattan_neighbor": manhattan_others.loc[student].idxmin(),
            "manhattan_min": manhattan_others.loc[student].min(),
            "mentor_neighbor": nearest_text, "mentor_cosine_max": similarities.max(),
            "mentor_cosine_for_euclidean_neighbor": cosine.loc[student, closest],
        })
    comparison = pd.DataFrame(neighbors)
    folder = OUTPUT / "02_similarity"
    folder.mkdir(parents=True, exist_ok=True)
    cosine.to_csv(folder / "mentor_cosine.csv")
    comparison.to_csv(folder / "neighbor_comparison.csv", index=False)
    if not comparison.empty:
        example = comparison.iloc[0]
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        for column, description, style in [(ID, "Reference", "-"),
                                           ("euclidean_neighbor", "Nearest", "--"),
                                           ("euclidean_farthest", "Farthest", ":")]:
            student = example[column]
            ax.plot(scaled.columns, scaled.loc[student], linestyle=style, marker="o",
                    label=f"{description} · {student}")
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set(title=f"Technical profiles by Euclidean distance (n = {len(scaled)})",
               ylabel="Distance from training mean (SD)")
        ax.legend()
        plt.show()
    return cosine, comparison
