# Presentation guide

The [21-slide presentation](../submission/presentation/Career_Scores_EN.pptx) follows the analysis from the research question to the limitations of the final predictions. The table links each slide to the evidence used in the talk.

| Slide | Question | Evidence to discuss |
|---:|---|---|
| 1 | What do we predict? | The competition assigns each student a career score from 0 to 100. |
| 2 | What does the comparison measure? | We compare prediction errors on the same students while changing preprocessing. |
| 3 | What does one row represent? | One student profile with an ID, numerical features, five categorical fields and a mentor comment. Only the training set includes scores. |
| 4 | What is missing? | Contrast a missing duration for a student with zero internships with an unreported duration for someone who completed an internship. |
| 5 | Which scores move together? | Compare Pearson and Spearman correlations for project quality, interviews, communication and repository count. |
| 6 | What information does feedback contain? | Compare sentiment, mentions of potential and the term meaning “however.” Distinguish term frequency weights from simple presence. |
| 7 | Do similar students receive similar comments? | Explain standardized technical scores, Euclidean and Manhattan distances, cosine similarity and the pairwise rank correlation. |
| 8 | Why Ridge regression? | Explain the L2 penalty, fixed alpha and five rounds of 8,000 training and 2,000 validation students. |
| 9 | What does the baseline do? | Fill missing numbers with zero and encode categories and text. Mean absolute error was 7.061 points. |
| 10 | How do the seven fields differ? | Show months per internship, stars per repository, contribution averages by repository group, auxiliary Ridge models for HR and LinkedIn, and medians for exam and portfolio scores. |
| 11 | How do we encode mixed feedback? | Count praise, criticism and potential. Compute sentiment and the positive ratio. Explain TF-IDF, normalization and selection of 100 terms inside each training fold. |
| 12 | What changed after imputation? | Both datasets retained all students. The median internship duration fell from seven to six months in each. |
| 13 | How well did the full model perform? | Compare its MSE of 86.202 with the training-mean reference of 230.647. |
| 14 | Did the improvement hold across folds? | Read the paired MAE chart and compare MSE, RMSE, MAE and R² in the results tables. |
| 15 | Which features helped? | Compare the original vocabulary with selected terms, sentiment and role gaps. Then compare two imputation strategies. |
| 16 | How did we avoid leakage? | Trace model creation, training, prediction and scoring. Identify the rows used to fit each transformation. |
| 17 | How should we read a coefficient? | A one-standard-deviation increase in project quality adds about 5.89 predicted points with other inputs fixed. |
| 18 | Where do predictions miss? | Locate observations above and below the equality line in the out-of-fold prediction chart. |
| 19 | Which groups have the largest errors? | Compare group size, MAE and signed bias by score range. The lowest group has 497 students and an MAE of 16.79. |
| 20 | How can someone repeat the analysis? | Identify the dataset, source revision, scripts and result files. Explain why the competition test set has no reported error. |
| 21 | Who contributed to the project? | Summarize each team member’s work on the analysis, feature engineering, experiments and figures. |

[Project report](project-review.md) · [Run instructions](../README.md) · [Figures](../submission/results/figures/)
