"""Run the data audit, validation experiments and mentor feature comparisons."""
# %% Inspect the input files and summarize student profiles.
from study.data import load_data
from study.exploration import summarize, compare_profiles, profile_evidence
from study.preprocessing import export_processed
from study.experiments import evaluate
from study.mentor_analysis import analyze_mentor
from study.presentation import present

# Keep the main tables available in Spyder's Variable Explorer.
paths, train, test, template = load_data()
statistics, missing_percent, role_percent, word_counts = summarize(train, test)
# %% Compare technical skills and mentor feedback for the same students.
profiles, standardized, euclidean, manhattan = compare_profiles(train)
cosine, neighbors = profile_evidence(train, standardized, euclidean, manhattan)
# %% Inspect imputed values in their original units.
quality, processed_train, processed_test, fill_parameters = export_processed(train, test)
# %% Evaluation starts from raw data. Each fold fits its own transformations.
fold_metrics, mean_metrics, submission, first_terms, importance = evaluate(
    train, test, template, include_weights=True)
# %% Examine mentor phrases and compare six feature sets.
mentor_results = analyze_mentor(train)
ablation_summary = mentor_results["ablation_summary"]
first_comment = train.mentor_feedback_text.iloc[0]
variables = present(globals(), {
    "paths": "Paths to the training, test and example submission files.",
    "train": "Raw student profiles with observed career scores.",
    "test": "Raw student profiles for competition predictions.",
    "template": "Example submission columns.",
    "statistics": "Score distributions, outlier counts and target correlations.",
    "missing_percent": "Percentage of students with missing values in each field.",
    "role_percent": "Target role distribution in each dataset.",
    "word_counts": "Number of words per mentor comment.",
    "profiles": "Three technical scores for each of the 12 example profiles.",
    "standardized": "Technical scores in standard deviation units.",
    "euclidean": "Straight-line distance between standardized profiles.",
    "manhattan": "Sum of absolute differences across the three scores.",
    "cosine": "Cosine similarity between mentor comment vectors.",
    "processed_train": "Training data after imputation and before scaling.",
    "processed_test": "Test data with missing values filled using training information.",
    "fill_parameters": "Field-specific rules and training estimates.",
    "fold_metrics": "Validation errors for each fold and experiment.",
    "mean_metrics": "Mean errors across five folds.",
    "quality": "Training and test data quality before and after preprocessing.",
    "neighbors": "Nearest students by technical skills and feedback.",
    "first_terms": "Selected terms with positive weights in the first comment.",
    "importance": "Change in validation MAE after permuting each raw input.",
    "ablation_summary": "Mean errors for the six text and role configurations.",
    "submission": "Predictions in test file order."
})
print(ablation_summary.to_string(index=False))
