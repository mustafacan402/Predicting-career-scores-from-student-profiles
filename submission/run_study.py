"""Run the data audit, validation experiments and mentor feature comparisons."""
from study.data import load_data
from study.exploration import summarize, compare_profiles, profile_evidence
from study.preprocessing import export_processed
from study.experiments import evaluate
from study.mentor_analysis import analyze_mentor
from study.presentation import present

# Keep the main tables available in Spyder's Variable Explorer.
paths, train, test, template = load_data()
statistics, missing_percent, role_percent, word_counts = summarize(train, test)
profiles, standardized, euclidean, manhattan = compare_profiles(train)
cosine, neighbors = profile_evidence(train, standardized, euclidean, manhattan)
quality, processed_train, processed_test, fill_parameters = export_processed(train, test)
# Evaluation starts from raw data. Each fold fits its own transformations.
fold_metrics, mean_metrics, submission, first_terms, importance = evaluate(
    train, test, template, include_weights=True)
mentor_results = analyze_mentor(train)
ablation_summary = mentor_results["ablation_summary"]
first_comment = train.mentor_feedback_text.iloc[0]
variables = present(globals(), {
    "quality": "Training and test data quality before and after preprocessing.",
    "neighbors": "Nearest students by technical skills and feedback.",
    "first_terms": "Selected terms with positive weights in the first comment.",
    "importance": "Change in validation MAE after permuting each raw input.",
    "ablation_summary": "Mean errors for the six text and role configurations.",
    "submission": "Predictions in test file order."
})
print(ablation_summary.to_string(index=False))
