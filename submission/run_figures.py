"""Recreate the English presentation graphics from the data and results."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import euclidean_distances, cosine_similarity
from study.mentor import mentor_word_vectorizer
from study.data import OUTPUT, TARGET, TEXT, load_data
from study.experiments import estimator, predictors, validate, validation_splits


TEAL = "#177E79"
GOLD = "#B45618"
DESTINATION = OUTPUT / "figures"


def save(fig, page):
    path = DESTINATION / f"slide_{page:02d}.png"
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print(path)


def panel(title):
    fig, ax = plt.subplots(figsize=(12.8, 7.2), layout="constrained")
    ax.set_title(title, loc="left", pad=16)
    return fig, ax


def profile_charts(train, test):
    scores = train[TARGET]
    fig, ax = panel("Career scores in the training set")
    ax.hist(scores, bins=np.arange(0, 105, 5), color=TEAL, edgecolor="white")
    for center, label, color in [(scores.mean(), "Mean", GOLD),
                                  (scores.median(), "Median", "#24364A")]:
        ax.axvline(center, color=color, linestyle="--", label=f"{label} ({center:.2f})")
    ax.legend()
    ax.set(xlabel="Career score (points)", ylabel="Students")
    save(fig, 3)
    fields = test.columns
    missing = pd.DataFrame({name: frame[fields].isna().mean() * 100
                            for name, frame in [("Training", train), ("Test", test)]})
    missing = missing.loc[missing.max(axis=1) > 0].sort_values("Training")
    fig, ax = panel("Missing values by field")
    ax.scatter(missing["Training"], missing.index, color=TEAL, label="Training")
    ax.scatter(missing["Test"], missing.index, color=GOLD, marker="x", label="Test")
    ax.set_xlabel("Students with a missing value (%)")
    ax.legend()
    save(fig, 4)
    feature = train["project_quality_score"]
    fig, ax = panel(f"Project quality and career score (Pearson r = {feature.corr(scores):.3f})")
    counts = ax.hexbin(feature, scores, gridsize=36, mincnt=1, cmap="viridis")
    fig.colorbar(counts, ax=ax, label="Students")
    ax.set(xlabel="Project quality (points)", ylabel="Career score (points)")
    save(fig, 5)


def correlation_chart():
    directory = OUTPUT / "06_mentor_analysis"
    numbers = pd.read_csv(directory / "numeric_correlations.csv", index_col="feature")
    terms = pd.read_csv(directory / "term_correlations.csv", index_col="term")
    values = numbers.loc[["project_quality_score", "sentiment_score", "potential_count"],
                         "pearson_r"].tolist() + [terms.loc["ancak", "tfidf_pearson_r"]]
    fig, ax = panel("Correlations with career score")
    bars = ax.barh(["Project quality", "Sentiment score", "Potential mentions", "“However” (TF-IDF)"],
                   values, color=[TEAL if value >= 0 else GOLD for value in values])
    ax.bar_label(bars, fmt="%.3f", padding=5)
    ax.axvline(0, color="gray", linewidth=1)
    ax.margins(x=.16)
    ax.invert_yaxis()
    ax.set_xlabel("Pearson correlation")
    save(fig, 6)


def distance_charts(train, splits):
    fields = ["coding_score", "sql_score", "problem_solving_score"]
    fit, valid = splits[0]
    sample = train.iloc[valid].dropna(subset=[*fields, TEXT]).sample(frac=1, random_state=42)
    scaler = StandardScaler().fit(train.iloc[fit][fields].dropna())
    z = scaler.transform(sample[fields])
    vectorizer = mentor_word_vectorizer().fit(train.iloc[fit][TEXT])
    vectors = vectorizer.transform(sample[TEXT])
    present = vectors.getnnz(axis=1) > 0
    # Use each distinct pair once and exclude self-comparisons.
    upper = np.triu_indices(int(present.sum()), k=1)
    technical = euclidean_distances(z[present])[upper]
    textual = 1 - cosine_similarity(vectors[present])[upper]
    rho = spearmanr(technical, textual).statistic
    directory = OUTPUT / "02_similarity"
    neighbors = pd.read_csv(directory / "neighbor_comparison.csv")
    matches = neighbors.euclidean_neighbor.eq(neighbors.mentor_neighbor).sum()
    small = pd.read_csv(directory / "mentor_cosine.csv", index_col=0).to_numpy()
    pairs = small[np.triu_indices(len(small), k=1)]
    summary = dict(n_small=len(small), matches=int(matches), median_cosine=np.nanmedian(pairs),
                   max_cosine=np.nanmax(pairs), n=int(present.sum()), pairs=len(textual), spearman=rho)
    pd.DataFrame([summary]).to_csv(DESTINATION / "similarity_summary.csv", index=False)
    fig, axes = plt.subplots(1, 4, figsize=(17, 5), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.55]})
    density = axes[3].hexbin(technical, textual, mincnt=1, gridsize=50, bins="log", cmap="cividis")
    axes[3].set(xlabel="Technical distance (Euclidean)", ylabel="1 − cosine similarity",
                title=f"First validation fold · n={summary['n']}\nSpearman ρ = {rho:.3f}")
    fig.colorbar(density, ax=axes[3], orientation="horizontal", label="Pairs (log scale)")
    for ax, filename, title in zip(axes, ["euclidean", "manhattan", "mentor_cosine"],
                                   ["Euclidean distance", "Manhattan distance", "Feedback similarity"]):
        matrix = pd.read_csv(OUTPUT / "02_similarity" / f"{filename}.csv", index_col=0)
        image = ax.imshow(matrix, cmap="viridis")
        positions = np.arange(len(matrix))
        ax.set(xticks=positions, yticks=positions, xticklabels=positions + 1,
               yticklabels=positions + 1, xlabel="Students", title=title)
        fig.colorbar(image, ax=ax, orientation="horizontal", shrink=.85)
    axes[0].set_ylabel("Students")
    save(fig, 7)


def fold_diagram(splits):
    fig, ax = panel("Each student appears in one validation fold")
    for row, (_, valid) in enumerate(splits):
        ax.barh(row, len(valid), left=sum(len(part) for _, part in splits[:row]), color=GOLD)
    ax.set(yticks=range(len(splits)), yticklabels=[f"Fold {i + 1}" for i in range(len(splits))],
           xlabel="Students grouped by validation fold",
           ylabel="Orange marks the validation set")
    ax.invert_yaxis()
    save(fig, 8)


def term_chart():
    """Show English glosses for the Turkish features ranked by signed correlation."""
    frame = pd.read_csv(OUTPUT / "06_mentor_analysis/term_correlations.csv").head(11)
    gloss = dict(zip(["ancak","daha fazla","fazla","daha","ancak teknik","ancak proje","gerekiyor","pratik","gerektiğini","ihtiyaç","fazla pratik"],
                     ["however","more","much","more","however, technical","however, project","is needed","practice","that it is necessary","need","more practice"]))
    rows = [[gloss[r.term], f"{r.document_count:,}", f"{r.tfidf_pearson_r:.3f}", f"{r.presence_pearson_r:.3f}", int(r.ascending_rank), "Yes" if r.selected_term else "No"] for r in frame.itertuples()]
    fig, ax = plt.subplots(figsize=(12,6.9))
    ax.set_axis_off()
    table = ax.table(cellText=rows,colLabels=["English gloss","Comments","TF-IDF r","Presence r","Rank","Selected"],colWidths=[.26,.17,.145,.16,.105,.16],loc="center",bbox=[0,0,1,1])
    table.auto_set_font_size(False)
    table.set_fontsize(15)
    for (i,j),cell in table.get_celld().items():
        cell.set_facecolor("#155E63" if i==0 else "#21394F" if j not in [2,3] else "#803847")
        cell.set_edgecolor("#557080")
        cell.get_text().set_color("white")
        if j==0: cell.get_text().set_ha("left")
    fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.01)
    save(fig,11)


def iqr_chart():
    _,train,test,_=load_data()
    field="internship_duration_months"
    fig, ax = plt.subplots(figsize=(11,7.4),layout="constrained")
    for label,raw,positions,color in [("training",train,[5,4],TEAL),("test",test,[2,1],GOLD)]:
        filled=pd.read_csv(OUTPUT/"03_preprocessing"/(label+".csv"))
        values=[raw[field].dropna(),filled[field]]
        ax.boxplot(values,positions=positions,vert=False,widths=.56,patch_artist=True,
                   boxprops=dict(facecolor=color,alpha=.35),medianprops=dict(color="black",linewidth=2),
                   flierprops=dict(marker="o",markersize=4,markeredgecolor=color))
        for pos,v in zip(positions,values):
            for x in v.quantile([.25,.5,.75]):
                ax.text(x,pos+.33,f"{x:g}",ha="center",color=color,weight="bold")
    ax.set_yticks([5,4,2,1],["Training, before","Training, after","Test, before","Test, after"])
    ax.set(ylim=(.3,5.85),xlabel="Internship duration (months)")
    ax.set_title("Median duration fell from 7 to 6 months in both sets",pad=14)
    ax.grid(axis="x",alpha=.15)
    fig.supxlabel("Boxes span the middle 50%. Circles mark values beyond the 1.5 × IQR fences.",fontsize=12)
    save(fig,12)


def comparison_chart():
    folds = pd.read_csv(OUTPUT / "04_experimental_comparison" / "fold_metrics.csv")
    fig, ax = panel("Validation MAE by preprocessing method")
    for (label, group), color, offset in zip(folds.groupby("experiment", sort=False),
                                             [GOLD, TEAL], [10, -18]):
        group = group.sort_values("fold")
        ax.plot(group.fold, group.MAE, marker="o", color=color, label=label)
        for row in group.itertuples():
            ax.annotate(f"{row.MAE:.3f}", (row.fold, row.MAE), xytext=(0, offset),
                        textcoords="offset points", ha="center")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.margins(y=.22)
    ax.set(xlabel="Validation fold", ylabel="Mean absolute error (points)")
    ax.legend()
    save(fig, 14)


def numeric_coefficients(model):
    names = model[0].get_feature_names_out()
    weights = pd.Series(model[-1].coef_, index=names).filter(regex="^numeric__")
    weights.index = weights.index.str.removeprefix("numeric__")
    return weights


def coefficient_chart(features, target, splits):
    full = numeric_coefficients(estimator(features, True).fit(features, target))
    ranking = full.loc[full.abs().nlargest(10).index].rename("coefficient")
    ranking.rename_axis("feature").to_csv(DESTINATION / "top_10_coefficients.csv")
    fold_weights = []
    for fit, _ in splits:
        subset = features.iloc[fit]
        model = estimator(subset, True).fit(subset, target.iloc[fit])
        fold_weights.append(numeric_coefficients(model))
    weights = pd.DataFrame(fold_weights)
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), layout="constrained")
    for ax, extreme, label in zip(axes, [full[full > 0].nlargest(10), full[full < 0].nsmallest(10)],
                                  ["Positive coefficients", "Negative coefficients"]):
        selected = weights[extreme.index]
        mean, spread = selected.mean(), selected.std()
        positions = np.arange(len(extreme))
        ax.hlines(positions, mean - spread, mean + spread, color="#788796", lw=3)
        ax.scatter(extreme, positions, color=TEAL, zorder=3)
        ax.set(yticks=positions, yticklabels=extreme.index, title=label, xlabel="Coefficient (points)")
        ax.invert_yaxis()
    fig.suptitle("Ridge coefficients and fold means ± one standard deviation")
    save(fig, 17)


def prediction_chart(actual, predicted):
    fig, ax = panel("Actual and out-of-fold career scores")
    counts = ax.hexbin(actual, predicted, gridsize=45, bins="log", mincnt=1, cmap="viridis")
    fig.colorbar(counts, ax=ax, label="Students per bin (log scale)")
    ax.plot([0, 100], [0, 100], "--", color=GOLD)
    ax.set(xlim=(0, 101), ylim=(0, 101), xlabel="Actual score", ylabel="Out-of-fold prediction")
    save(fig, 18)


def error_chart():
    summary = pd.read_csv(OUTPUT / "05_additional_experiments" / "subgroup_errors.csv")
    scores = summary.loc[summary["grouping"].eq("score_band")]
    fig, ax = panel("Absolute error and bias by actual score")
    positions = np.arange(len(scores))
    ax.bar(positions - .18, scores.MAE, .36, color=TEAL, label="Mean absolute error")
    ax.bar(positions + .18, scores.bias, .36, color=GOLD, label="Prediction minus actual")
    ax.axhline(0, color="gray", linewidth=1)
    ax.set_xticks(positions, [f"{r.value}\nn = {r.count}" for r in scores.itertuples()])
    ax.set(xlabel="Actual score range", ylabel="Points")
    ax.legend()
    save(fig, 19)


def main():
    _, train, test, _ = load_data()
    DESTINATION.mkdir(parents=True, exist_ok=True)
    splits = validation_splits(train)
    features = predictors(train, processed=True)
    target = train[TARGET]
    with plt.rc_context({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False}):
        profile_charts(train, test)
        correlation_chart()
        distance_charts(train, splits)
        fold_diagram(splits)
        term_chart()
        iqr_chart()
        comparison_chart()
        coefficient_chart(features, target, splits)
        _, predicted = validate(features, target, processed=True, splits=splits)
        prediction_chart(target, predicted)
        error_chart()


if __name__ == "__main__":
    main()
