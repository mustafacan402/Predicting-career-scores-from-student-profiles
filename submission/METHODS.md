# Methods and results

The model estimates the competition score `career_success_score` from student profiles and Turkish mentor comments. Scores range from 0 to 100. We use the same five shuffled folds (seed 42) across all years. Each validation prediction comes from a model that trained on the other 8,000 students. The separate 10,000-row competition test file has no scores. All error metrics below come from the labeled training data.

## Main comparison

| Experiment | MSE | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| I. Minimal preprocessing | 87.642 | 9.360 | 7.061 | 0.620 |
| II. Full preprocessing | 86.202 | 9.282 | 6.977 | 0.626 |

Source: results/04_experimental_comparison/mean_metrics.csv. Each metric is a mean over folds. MSE uses squared points. RMSE and MAE use score points. The presentation retains timings from its original run. The packaged tables record a new run, so times differ.

Both models use Ridge with alpha 5, the LSQR solver and tolerance 1e-5. Experiment I uses zero imputation, one-hot encoding and word and word-pair TF-IDF. Experiment II adds field-specific rules, missing indicators, numeric standardization, role gaps and sentiment features. It selects up to 100 TF-IDF terms by absolute correlation with the training target. Each fold learns imputation statistics, scaling, IDF and term selection on its training partition. The descriptive exports use the full labeled dataset.

The submission pipeline chooses the lower MSE of the two main experiments. The exploratory run with original TF-IDF, sentiment and role gaps reached 85.576 MSE. The median variant retained structural zeros and reached 86.1817 MSE. Neither exploratory configuration enters the main selection. See results/06_mentor_analysis/ablation_summary.csv and experiments/imputation/imputation_folds.csv.

## Source guide

| File | Purpose |
|---|---|
| study/data.py | Validate input columns, IDs and target bounds. |
| study/exploration.py | Calculate descriptive statistics and the 12-student neighbor comparisons. |
| study/preprocessing.py | Audit contradictions, create role gaps, fill missing fields and count IQR flags. |
| study/mentor.py | Match phrases and select training-fold terms. |
| study/experiments.py | Fit Ridge, evaluate shared folds, compute raw-column permutation importance and create the submission. |
| study/mentor_analysis.py | Calculate descriptive correlations and compare six feature configurations. |
| study/sensitivity.py | Compare feature groups and aggregate held-out errors by role, internship conflict and actual score. |
| study/presentation.py | Display named objects in Spyder. |
| run_figures.py | Generate the English slide graphics, pairwise distance analysis and standardized coefficient ranking. |
| experiments/imputation/compare.py | Replace the numeric imputer and verify field-specific results against Experiment II. |

Turkish strings in the language resources, examples and term data are model inputs. The presentation uses English glosses for those terms. Replacing the source tokens changes the fitted model. A negative coefficient describes an association conditional on the other inputs. Correlated features, especially repo count, average stars and their product, require joint interpretation. The competition score should not guide hiring decisions.

[Original project repository](https://github.com/ahmetcandedeagili/datathon-2026-kariyer-analizi/tree/final)


## Numerical reproducibility

The reference rerun used Python 3.11 with the versions in requirements.txt and the default local thread settings (16 OpenBLAS threads). A clean rerun matched the recorded fold metrics and all 10,000 test predictions exactly. When we limited OpenBLAS to one thread, the five-fold MSE changed to 87.633080 for Experiment I and 86.201782 for Experiment II. The experiment ranking stayed the same. The iterative LSQR solver can be sensitive to floating-point differences. Keep the reference tables when comparing runs.
