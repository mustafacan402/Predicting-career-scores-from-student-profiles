# Career score prediction study

## Data quality and similarity

Each record represents one student. The training set contains 10,000 known scores. The competition test set contains 10,000 additional profiles. The loader checks the expected columns, score bounds and student IDs. Project quality had the strongest linear association with the target among the numerical predictors, with Pearson r = 0.541. [Training statistics](../submission/results/01_data_understanding/training_statistics.csv)

Seven fields had missing values. In total, 4,294 training students and 4,219 test students lacked at least one value. We filled 6,242 training cells and 6,141 test cells. We retained the 1,429 training records with positive internship duration and zero internships and flagged the inconsistency. Interquartile range flags increased by 13 cells in each dataset. Flags identify observations for review. [Field audit](../submission/results/03_preprocessing/field_quality.csv) · [Before and after](../submission/results/03_preprocessing/quality_comparison.csv)

We standardized coding, SQL and problem-solving scores using the training means and standard deviations. Euclidean distance measures the straight-line distance between profiles, while Manhattan distance sums absolute differences. For the same 12 students we compared those distances with the cosine similarity of TF-IDF vectors. Only one student had the same nearest neighbor by Euclidean distance and mentor similarity. Across 1,999,000 pairs in the first validation fold, Spearman's correlation between Euclidean distance and text distance was 0.018. Technical proximity gave little information about how similar the comments were. [Nearest neighbors](../submission/results/02_similarity/neighbor_comparison.csv) · [Pairwise results](../submission/results/figures/similarity_summary.csv)

## Language and role features

The sentiment score ranked second by absolute Pearson correlation among the processed numeric predictors, behind project quality. Its correlation was 0.398. Mentions of potential had a correlation of 0.016.

The Turkish equivalent of “however” appeared in 5,831 training comments. Its TF-IDF weight had the strongest negative correlation among the 100 selected terms (r = −0.243). Its binary presence had a similar association (r = −0.241). The fixed dictionary can miss context. To check individual examples in Spyder, inspect `mentor_results["mentor_rows"]`. The descriptive analysis uses all labeled students. During validation, the pipeline selects terms separately within each training fold.

[Numeric correlations](../submission/results/06_mentor_analysis/numeric_correlations.csv) · [Term guide](../submission/TERM_GUIDE.md) · [Mentor analysis](../study/mentor_analysis.py)

## Comparing the same validation students

Every experiment uses the same five shuffled folds with seed 42 and Ridge regularization strength 5. The model learns fill values, scales, IDF weights and selected terms from the 8,000 training students in each fold. MSE uses squared points. MAE and RMSE use score points.

| Features added to the preprocessed table | Mean MSE |
|---|---:|
| Original word and word-pair TF-IDF | 86.358 |
| 100 selected terms | 87.355 |
| 100 terms and sentiment | 86.822 |
| 100 terms and role gaps | 86.709 |
| 100 terms, sentiment and role gaps | 86.202 |
| Original TF-IDF, sentiment and role gaps | **85.576** |

Adding sentiment and role gaps to the 100 terms lowered MSE by 1.154 squared points, calculated before rounding. The original TF-IDF representation with both feature groups had the lowest error in this exploratory comparison. In a separate experiment, median imputation with structural zeros reduced MSE by just 0.0202 compared with field-specific imputation.

[Six feature configurations](../submission/results/06_mentor_analysis/ablation_summary.csv) · [Imputation results](../submission/experiments/imputation/imputation_folds.csv)

## Main result and limitations

Full preprocessing reduced mean absolute error from 7.061 to 6.977 points. Because several transformations changed together, the main comparison measures their combined effect. We used the full pipeline for test predictions after comparing the two prespecified experiments by mean MSE.

For the 497 students scoring 50 or less, MAE reached 16.79 points and predictions averaged 16.55 points above the observed scores. For the 773 students scoring 100, predictions averaged 5.63 points below the observed scores. These results describe held-out training students. Competition test scores remain unavailable.

[Main comparison](../submission/results/04_experimental_comparison/mean_metrics.csv) · [Subgroup errors](../submission/results/05_additional_experiments/subgroup_errors.csv) · [Presentation guide](presentation-guide.md)
